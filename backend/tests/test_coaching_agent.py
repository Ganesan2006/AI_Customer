import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from backend.app.llm.agents import EscalationRiskMonitorAgent
from backend.app.llm.coaching import CoachingResponseSuggestionAgent
from backend.app.llm.llm_service import LiveLLMService
from backend.app.main import app as backend_app
from backend.app.routers.messages import get_message_service
from backend.app.schemas.agent_outputs import (
    CoachingAgentResponse,
    CoachingSuggestionOutput,
    CustomerSimulationOutput,
    EscalationRiskOutput,
    EvaluationScores,
    KnowledgeRecommendationOutput,
    Recommendation,
    ReplyEvaluationOutput,
    TurnAnalysis,
    TurnOutput,
)
from backend.app.schemas.message import MessageCreate
from backend.app.services.message_service import MessageService
from backend.app.services.turn_service import TurnService
from backend.app.supabase_client.turn_output_repo import TurnOutputRepository


def _sample_turn_analysis(
    intent: str = "technical_problem",
    emotion: str = "frustrated",
    frustration_level: int = 7,
    satisfaction_trend: str = "declining",
) -> TurnAnalysis:
    return TurnAnalysis(
        intent=intent,  # type: ignore[arg-type]
        emotion=emotion,  # type: ignore[arg-type]
        frustration_level=frustration_level,
        satisfaction_trend=satisfaction_trend,  # type: ignore[arg-type]
        confidence=0.91,
        reasoning="Customer is frustrated because ANC buzzing persists.",
    )


def _sample_knowledge(with_chunks: bool = True) -> KnowledgeRecommendationOutput:
    if not with_chunks:
        return KnowledgeRecommendationOutput(
            query_used="cracked earcup refund policy",
            recommendations=[],
            no_relevant_result=True,
            summary="",
        )
    return KnowledgeRecommendationOutput(
        query_used="AeroSound ANC buzzing reset replacement",
        recommendations=[
            Recommendation(
                chunk_id="KB-1",
                title="ANC Calibration & Reset",
                source="aerosound_manual.pdf",
                section="Troubleshooting",
                snippet="Hold the power button for 10 seconds to perform a factory reset. Items damaged on arrival qualify for 48-hour DOA replacement.",
                relevance_score=0.92,
                type="troubleshooting",
                reason="Provides official reset step and DOA replacement rule.",
            )
        ],
        no_relevant_result=False,
        summary="Reset via 10-second power hold or 48-hour DOA replacement [aerosound_manual.pdf#KB-1].",
    )


class _StubChatClient:
    def __init__(self, payloads):
        self._payloads = list(payloads)

    def __call__(self, _input):
        if not self._payloads:
            raise RuntimeError("No more stubbed LLM responses")
        item = self._payloads.pop(0)
        return SimpleNamespace(content=json.dumps(item))

    def invoke(self, _input):
        return self(_input)


def _make_stub_llm_service(monkeypatch, payloads) -> LiveLLMService:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    svc = object.__new__(LiveLLMService)
    svc.provider = "groq"
    svc._client_lock = __import__("threading").Lock()
    svc._clients = {}
    svc._model_cooldowns = {}
    stub = _StubChatClient(payloads)
    monkeypatch.setattr(svc, "_get_llm_client", lambda provider, model_name=None: stub)
    monkeypatch.setattr(svc, "_candidate_providers", lambda: ["groq"])
    monkeypatch.setattr(svc, "_groq_model_candidates", lambda: ["test-model"])
    return svc


# ==============================================================================
# 1. Schema Validation Tests
# ==============================================================================


def test_evaluation_scores_enforce_1_to_5_scale():
    scores = EvaluationScores(tone=5, empathy=4, clarity=4, accuracy=5, overall=1.0)
    assert scores.overall == 4.5

    with pytest.raises(ValidationError):
        EvaluationScores(tone=0, empathy=4, clarity=4, accuracy=5, overall=3.0)

    with pytest.raises(ValidationError):
        EvaluationScores(tone=5, empathy=6, clarity=4, accuracy=5, overall=4.0)


def test_coaching_suggestion_auto_populates_suggested_replies():
    out = CoachingSuggestionOutput(
        suggested_reply="Primary grounded reply.",
        alternative_reply="Alternative grounded reply.",
        coaching_tip="Acknowledge frustration first.",
    )
    assert out.suggested_replies == ["Primary grounded reply.", "Alternative grounded reply."]


# ==============================================================================
# 2. Suggestion Mode & Grounding Guardrail Tests
# ==============================================================================


def test_suggestion_mode_grounded_in_kb_and_filters_hallucinated_ids(monkeypatch):
    llm_payload = {
        "mode": "suggestion",
        "suggested_reply": (
            "I understand how frustrating that buzzing noise is. According to our manual, "
            "please hold the power button for 10 seconds to perform a factory reset, and note "
            "that items damaged on arrival qualify for 48-hour DOA replacement."
        ),
        "alternative_reply": (
            "I'm sorry you're dealing with ANC buzzing. Please try holding the power button "
            "for 10 seconds to reset the headphones and let me know if that clears it up."
        ),
        "coaching_tip": "Validate frustration immediately before giving the 10-second reset step.",
        "improvement_recommendations": [
            "Open with empathy for the customer's frustration.",
            "Cite the 10-second reset step before discussing DOA replacement.",
        ],
        "grounded_chunk_ids": ["KB-1", "FAKE-CHUNK-999"],
        "grounding_citations": ["[fake.pdf#FAKE-CHUNK-999]"],
        "knowledge_gaps": [],
    }
    llm_svc = _make_stub_llm_service(monkeypatch, [llm_payload])
    agent = CoachingResponseSuggestionAgent(llm_svc)

    result = agent.run(
        mode="suggestion",
        session={"product_name": "AeroSound Pro", "product_context": "Purchased yesterday", "persona": "Angry"},
        customer_message="ANC has a loud buzzing sound!",
        turn_analysis=_sample_turn_analysis(),
        knowledge_recommendation=_sample_knowledge(with_chunks=True),
    )

    assert isinstance(result, CoachingAgentResponse)
    assert result.mode == "suggestion"
    assert result.is_grounded is True
    assert result.grounded_chunk_ids == ["KB-1"]
    assert result.grounding_citations == ["[aerosound_manual.pdf#KB-1]"]
    assert "10 seconds" in result.suggested_reply
    assert "48-hour" in result.suggested_reply
    assert len(result.suggested_replies) == 2


def test_suggestion_mode_blocks_invented_timelines_and_policies(monkeypatch):
    llm_payload = {
        "mode": "suggestion",
        "suggested_reply": "We will ship a replacement within 24 hours and apply a $50 credit to your account.",
        "alternative_reply": "Expect your refund in 5 business days.",
        "coaching_tip": "Be reassuring.",
        "improvement_recommendations": ["Ask for order number."],
        "grounded_chunk_ids": ["KB-99"],
        "knowledge_gaps": [],
    }
    llm_svc = _make_stub_llm_service(monkeypatch, [llm_payload])
    agent = CoachingResponseSuggestionAgent(llm_svc)

    result = agent.suggest(
        session={"product_name": "AeroSound Pro", "product_context": "", "persona": "Angry"},
        customer_message="When will my replacement arrive?",
        turn_analysis=_sample_turn_analysis(intent="delivery_delay", emotion="angry", frustration_level=8),
        knowledge_recommendation=_sample_knowledge(with_chunks=False),
    )

    assert "24 hours" not in result.suggested_reply
    assert "$50" not in result.suggested_reply
    assert "5 business days" not in result.alternative_reply
    assert result.grounded_chunk_ids == []
    assert result.grounding_citations == []
    assert len(result.knowledge_gaps) >= 1


# ==============================================================================
# 3. Evaluation Mode Tests (1-5 Scale + Invented Claim Audit)
# ==============================================================================


def test_evaluation_mode_scores_1_to_5_and_flags_invented_claims(monkeypatch):
    llm_payload = {
        "mode": "evaluation",
        "actual_reply": "Calm down, your refund will arrive in 3 business days with a 25% discount.",
        "evaluation_scores": {
            "tone": 1,
            "empathy": 1,
            "clarity": 3,
            "accuracy": 4,  # Deliberately high from LLM; guardrail must cap it!
            "overall": 2.25,
        },
        "issues": [
            {
                "dimension": "tone",
                "severity": "high",
                "description": "Telling an upset customer to 'Calm down' escalates frustration.",
                "evidence": "Calm down",
            }
        ],
        "improvement_recommendations": [
            "Replace 'Calm down' with empathetic acknowledgment.",
        ],
        "coaching_tip": "Never tell a frustrated customer to calm down and never invent refund timelines.",
        "suggested_replies": [
            "I completely understand your frustration with your AeroSound Pro. Let me check your order details so we can find the right solution.",
        ],
        "grounding_citations": [],
        "invented_claims_detected": False,
    }
    llm_svc = _make_stub_llm_service(monkeypatch, [llm_payload])
    agent = CoachingResponseSuggestionAgent(llm_svc)

    res = agent.run(
        mode="evaluation",
        session={"product_name": "AeroSound Pro", "product_context": ""},
        customer_message="Why haven't I gotten my refund yet?",
        actual_reply="Calm down, your refund will arrive in 3 business days with a 25% discount.",
        turn_analysis=_sample_turn_analysis(intent="refund_status", emotion="angry", frustration_level=9),
        knowledge_recommendation=_sample_knowledge(with_chunks=False),
        evaluated_message_id="MSG-EMP-1",
    )

    assert res.mode == "evaluation"
    assert res.invented_claims_detected is True
    assert res.is_grounded is False
    assert res.evaluation_scores is not None
    assert res.evaluation_scores.tone == 1
    assert res.evaluation_scores.empathy == 1
    assert res.evaluation_scores.accuracy <= 2
    assert res.evaluation_scores.overall == round((1 + 1 + 3 + res.evaluation_scores.accuracy) / 4.0, 2)
    assert any(issue.dimension == "policy_grounding" for issue in res.issues)
    assert any("3 business days" in rec or "25% discount" in rec for rec in res.improvement_recommendations)
    assert res.evaluation is not None
    assert res.evaluation.evaluated_message_id == "MSG-EMP-1"


# ==============================================================================
# 4. Escalation Risk Monitor Agent Tests
# ==============================================================================


def test_escalation_risk_monitor_threshold_alerts():
    monitor = EscalationRiskMonitorAgent(threshold=70)

    low_risk = monitor.assess(
        session={"product_name": "AeroSound Pro"},
        customer_message="Could you tell me how to pair my headphones?",
        turn_analysis=_sample_turn_analysis(
            intent="general_inquiry", emotion="calm", frustration_level=1, satisfaction_trend="stable"
        ),
        knowledge_recommendation=_sample_knowledge(with_chunks=True),
    )
    assert low_risk.risk_level == "low"
    assert low_risk.alert is False
    assert low_risk.risk_score < 30

    high_risk = monitor.assess(
        session={"product_name": "AeroSound Pro"},
        customer_message="This is unacceptable! Get me a manager now or I will file a chargeback!",
        turn_analysis=_sample_turn_analysis(
            intent="complaint", emotion="angry", frustration_level=9, satisfaction_trend="declining"
        ),
        knowledge_recommendation=_sample_knowledge(with_chunks=False),
    )
    assert high_risk.risk_level in ("high", "critical")
    assert high_risk.alert is True
    assert high_risk.risk_score >= 70
    assert len(high_risk.triggers) >= 3


# ==============================================================================
# 5. Stage 2 Orchestration & Repository Fallback Tests
# ==============================================================================


@pytest.mark.anyio
async def test_turn_service_runs_stage1_then_stage2_in_parallel_and_persists():
    events = []

    async def on_event(name, payload):
        events.append((name, payload))

    session_data = {
        "session_id": "SES-TEST-1",
        "interaction_mode": "manual",
        "product_name": "AeroSound Pro",
        "product_context": "",
        "customer_scenario": "ANC buzzing",
        "persona": "Frustrated",
        "conversation_summary": "",
    }
    msg_record = {
        "message_id": "MSG-CUST-1",
        "session_id": "SES-TEST-1",
        "sender": "customer",
        "message_text": "My headphones buzz whenever ANC is on.",
        "timestamp": "2026-12-25T10:00:00Z",
    }

    sentiment_agent = MagicMock()
    sentiment_agent.analyze.return_value = _sample_turn_analysis()

    knowledge_agent = MagicMock()

    async def fake_recommend(*args, **kwargs):
        return _sample_knowledge(with_chunks=True)

    knowledge_agent.recommend = fake_recommend

    coaching_agent = MagicMock()
    coaching_agent.suggest.return_value = CoachingSuggestionOutput(
        suggested_reply="Hold power for 10 seconds to reset.",
        alternative_reply="Let's reset your ANC by holding power for 10 seconds.",
        coaching_tip="Lead with empathy.",
        grounded_chunk_ids=["KB-1"],
        grounding_citations=["[aerosound_manual.pdf#KB-1]"],
    )

    session_repo = MagicMock()
    session_repo.get_session.return_value = session_data
    message_repo = MagicMock()
    message_repo.get_messages_for_session.return_value = [msg_record]
    turn_output_repo = MagicMock()

    service = TurnService(
        llm_service=MagicMock(),
        rag_client=MagicMock(),
        message_repo=message_repo,
        session_repo=session_repo,
        turn_output_repo=turn_output_repo,
        sentiment_agent=sentiment_agent,
        knowledge_agent=knowledge_agent,
        coaching_agent=coaching_agent,
        risk_monitor_agent=EscalationRiskMonitorAgent(threshold=70),
    )

    output = await service.process_customer_turn(
        session=session_data,
        customer_message=msg_record,
        history=[msg_record],
        event_callback=on_event,
    )

    assert output.coaching_suggestion is not None
    assert output.coaching_suggestion.suggested_reply == "Hold power for 10 seconds to reset."
    assert output.escalation_risk is not None
    assert output.escalation_risk.risk_score >= 50
    turn_output_repo.save_turn_output.assert_called_once()
    saved_arg = turn_output_repo.save_turn_output.call_args[0][0]
    assert "coaching_suggestion" in saved_arg
    assert "escalation_risk" in saved_arg

    event_names = [e[0] for e in events]
    assert set(event_names) == {
        "turn_analysis",
        "knowledge_recommendation",
        "coaching_suggestion",
        "escalation_risk",
    }
    # Stage 1 events happen before Stage 2 events
    assert max(event_names.index("turn_analysis"), event_names.index("knowledge_recommendation")) < min(
        event_names.index("coaching_suggestion"), event_names.index("escalation_risk")
    )


@pytest.mark.anyio
async def test_message_service_evaluates_employee_reply_and_persists():
    session_data = {
        "session_id": "SES-TEST-2",
        "interaction_mode": "manual",
        "product_name": "AeroSound Pro",
        "product_context": "",
        "customer_scenario": "ANC buzzing",
        "persona": "Frustrated",
        "status": "active",
        "conversation_summary": "",
    }
    prior_cust = {
        "message_id": "MSG-CUST-1",
        "session_id": "SES-TEST-2",
        "sender": "customer",
        "message_text": "My headphones buzz whenever ANC is on.",
        "timestamp": "2026-12-25T10:00:00Z",
    }
    saved_emp = {
        "message_id": "MSG-EMP-1",
        "session_id": "SES-TEST-2",
        "sender": "employee",
        "message_text": "I'm sorry about the buzzing. Please hold power for 10 seconds to reset.",
        "timestamp": "2026-12-25T10:01:00Z",
    }

    session_repo = MagicMock()
    session_repo.get_session.return_value = session_data
    message_repo = MagicMock()
    message_repo.get_messages_for_session.return_value = [prior_cust]
    message_repo.create_message.return_value = saved_emp

    turn_output_repo = MagicMock()
    turn_output_repo.list_for_session.return_value = [
        {
            "message_id": "MSG-CUST-1",
            "session_id": "SES-TEST-2",
            "turn_number": 1,
            "turn_analysis": _sample_turn_analysis().model_dump(mode="json"),
            "knowledge_recommendation": _sample_knowledge(with_chunks=True).model_dump(mode="json"),
        }
    ]

    eval_out = ReplyEvaluationOutput(
        actual_reply=saved_emp["message_text"],
        evaluation_scores=EvaluationScores(tone=5, empathy=5, clarity=5, accuracy=5, overall=5.0),
        issues=[],
        improvement_recommendations=["Great grounded reply!"],
        coaching_tip="Keep up the empathetic, accurate responses.",
        suggested_replies=[saved_emp["message_text"]],
        grounding_citations=["[aerosound_manual.pdf#KB-1]"],
        invented_claims_detected=False,
    )
    coaching_agent = MagicMock()
    coaching_agent.evaluate.return_value = eval_out

    turn_service = TurnService(
        llm_service=MagicMock(),
        rag_client=MagicMock(),
        message_repo=message_repo,
        session_repo=session_repo,
        turn_output_repo=turn_output_repo,
        sentiment_agent=MagicMock(),
        knowledge_agent=MagicMock(),
        coaching_agent=coaching_agent,
        risk_monitor_agent=EscalationRiskMonitorAgent(),
    )
    msg_service = MessageService(
        message_repo=message_repo,
        session_repo=session_repo,
        llm_service=MagicMock(),
        simulator=MagicMock(),
        rag_client=MagicMock(),
        turn_service=turn_service,
    )

    resp = await msg_service.send_message(
        "SES-TEST-2",
        MessageCreate(sender="employee", message_text=saved_emp["message_text"]),
    )

    assert resp.reply_evaluation is not None
    assert resp.reply_evaluation.evaluated_message_id == "MSG-EMP-1"
    assert resp.reply_evaluation.evaluation_scores.overall == 5.0
    turn_output_repo.attach_reply_evaluation.assert_called_once()
    assert turn_output_repo.attach_reply_evaluation.call_args[0][0] == "MSG-CUST-1"


def test_turn_output_repo_falls_back_if_stage2_columns_missing():
    mock_client = MagicMock()
    table_mock = MagicMock()
    mock_client.table.return_value = table_mock

    def upsert_side_effect(record, on_conflict=None):
        exec_mock = MagicMock()
        if "coaching_suggestion" in record:
            exec_mock.execute.side_effect = Exception("PGRST204: Could not find the 'coaching_suggestion' column")
        else:
            exec_mock.execute.return_value = SimpleNamespace(data=[record])
        return exec_mock

    table_mock.upsert.side_effect = upsert_side_effect
    repo = TurnOutputRepository(client=mock_client)
    saved = repo.save_turn_output(
        {
            "message_id": "MSG-1",
            "session_id": "SES-1",
            "turn_number": 1,
            "turn_analysis": {},
            "knowledge_recommendation": {},
            "coaching_suggestion": {"mode": "suggestion"},
            "escalation_risk": {"risk_score": 10},
        }
    )
    assert "coaching_suggestion" not in saved
    assert saved["message_id"] == "MSG-1"


# ==============================================================================
# 6. REST Endpoints & SSE Streaming Tests
# ==============================================================================


@pytest.mark.anyio
async def test_coaching_run_endpoint_validates_and_returns_structured_json(monkeypatch):
    llm_payload = {
        "mode": "suggestion",
        "suggested_reply": "Hold the power button for 10 seconds to reset.",
        "alternative_reply": "Please try a 10-second reset on your AeroSound Pro.",
        "coaching_tip": "Lead with empathy and give the exact reset duration.",
        "improvement_recommendations": ["Confirm if LED flashes after reset."],
        "grounded_chunk_ids": ["KB-1"],
        "knowledge_gaps": [],
    }
    stub_llm = _make_stub_llm_service(monkeypatch, [llm_payload])
    monkeypatch.setattr("backend.app.llm.coaching.get_llm_service", lambda: stub_llm)

    async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
        res = await client.post(
            "/api/coaching/run",
            json={
                "mode": "suggestion",
                "customer_message": "ANC buzzes loudly",
                "turn_analysis": _sample_turn_analysis().model_dump(mode="json"),
                "knowledge_recommendation": _sample_knowledge(with_chunks=True).model_dump(mode="json"),
                "product_name": "AeroSound Pro",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["mode"] == "suggestion"
        assert len(body["suggested_replies"]) == 2
        assert body["grounded_chunk_ids"] == ["KB-1"]

        bad_eval = await client.post(
            "/api/coaching/run",
            json={
                "mode": "evaluation",
                "customer_message": "ANC buzzes loudly",
                "turn_analysis": _sample_turn_analysis().model_dump(mode="json"),
                "knowledge_recommendation": _sample_knowledge(with_chunks=True).model_dump(mode="json"),
            },
        )
        assert bad_eval.status_code == 422


@pytest.mark.anyio
async def test_streaming_message_endpoint_emits_stage_events():
    session_data = {
        "session_id": "SES-STREAM-1",
        "interaction_mode": "manual",
        "product_name": "AeroSound Pro",
        "product_context": "",
        "customer_scenario": "ANC buzzing",
        "persona": "Angry",
        "status": "active",
        "conversation_summary": "",
    }
    cust_msg = {
        "message_id": "MSG-C1",
        "session_id": "SES-STREAM-1",
        "sender": "customer",
        "message_text": "This buzzing is unacceptable, get me a manager!",
        "timestamp": "2026-12-25T10:00:00Z",
    }

    session_repo = MagicMock()
    session_repo.get_session.return_value = session_data
    message_repo = MagicMock()
    message_repo.create_message.return_value = cust_msg
    message_repo.get_messages_for_session.return_value = [cust_msg]
    turn_output_repo = MagicMock()

    sentiment_agent = MagicMock()
    sentiment_agent.analyze.return_value = _sample_turn_analysis(
        intent="complaint", emotion="angry", frustration_level=9, satisfaction_trend="declining"
    )
    knowledge_agent = MagicMock()

    async def fake_recommend(*args, **kwargs):
        return _sample_knowledge(with_chunks=True)

    knowledge_agent.recommend = fake_recommend

    coaching_agent = MagicMock()
    coaching_agent.suggest.return_value = CoachingSuggestionOutput(
        suggested_reply="I sincerely apologize for the buzzing. Let's reset it by holding power for 10 seconds.",
        alternative_reply="I hear your frustration. Please try a 10-second power hold reset.",
        coaching_tip="De-escalate immediately and offer the verified reset.",
        grounded_chunk_ids=["KB-1"],
        grounding_citations=["[aerosound_manual.pdf#KB-1]"],
    )

    turn_service = TurnService(
        llm_service=MagicMock(),
        rag_client=MagicMock(),
        message_repo=message_repo,
        session_repo=session_repo,
        turn_output_repo=turn_output_repo,
        sentiment_agent=sentiment_agent,
        knowledge_agent=knowledge_agent,
        coaching_agent=coaching_agent,
        risk_monitor_agent=EscalationRiskMonitorAgent(threshold=70),
    )
    fake_msg_service = MessageService(
        message_repo=message_repo,
        session_repo=session_repo,
        llm_service=MagicMock(),
        simulator=MagicMock(),
        rag_client=MagicMock(),
        turn_service=turn_service,
    )

    backend_app.dependency_overrides[get_message_service] = lambda: fake_msg_service
    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
            res = await client.post(
                "/api/sessions/SES-STREAM-1/messages/stream",
                json={"sender": "customer", "message_text": cust_msg["message_text"]},
            )
            assert res.status_code == 200
            assert "text/event-stream" in res.headers.get("content-type", "")
            text = res.text
            assert "event: turn_analysis" in text
            assert "event: knowledge_recommendation" in text
            assert "event: coaching_suggestion" in text
            assert "event: escalation_risk" in text
            assert "event: complete" in text
            assert '"alert": true' in text.lower()
    finally:
        backend_app.dependency_overrides.clear()
