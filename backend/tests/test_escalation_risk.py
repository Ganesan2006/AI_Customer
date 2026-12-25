import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from backend.app.llm.agents import EscalationRiskMonitorAgent
from backend.app.llm.llm_service import LiveLLMService
from backend.app.main import app as backend_app
from backend.app.schemas.agent_outputs import (
    CoachingSuggestionOutput,
    EscalationRiskOutput,
    EvaluationIssue,
    EvaluationScores,
    KnowledgeRecommendationOutput,
    ReplyEvaluationOutput,
    TurnAnalysis,
    classify_escalation_risk_level,
)
from backend.app.services.turn_service import TurnService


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


def _turn_analysis(
    intent="technical_problem",
    emotion="frustrated",
    frustration_level=6,
    satisfaction_trend="declining",
) -> TurnAnalysis:
    return TurnAnalysis(
        intent=intent,  # type: ignore[arg-type]
        emotion=emotion,  # type: ignore[arg-type]
        frustration_level=frustration_level,
        satisfaction_trend=satisfaction_trend,  # type: ignore[arg-type]
        confidence=0.9,
        reasoning="Customer is dissatisfied with unresolved issue.",
    )


def _knowledge(no_relevant=False) -> KnowledgeRecommendationOutput:
    return KnowledgeRecommendationOutput(
        query_used="headphone reset",
        recommendations=[],
        no_relevant_result=no_relevant,
        summary="",
    )


def test_risk_classification_bands_exact_boundaries():
    assert classify_escalation_risk_level(0) == "low"
    assert classify_escalation_risk_level(39) == "low"
    assert classify_escalation_risk_level(40) == "medium"
    assert classify_escalation_risk_level(69) == "medium"
    assert classify_escalation_risk_level(70) == "high"
    assert classify_escalation_risk_level(89) == "high"
    assert classify_escalation_risk_level(90) == "critical"
    assert classify_escalation_risk_level(100) == "critical"

    with pytest.raises(ValidationError):
        EscalationRiskOutput(risk_score=-1, risk_level="low", reasoning="bad")
    with pytest.raises(ValidationError):
        EscalationRiskOutput(risk_score=101, risk_level="critical", reasoning="bad")


def test_hybrid_risk_uses_history_repeated_requests_evaluations_and_llm(monkeypatch):
    llm_payload = {
        "llm_score": 84,
        "reasoning": (
            "Customer has repeated the same ANC buzzing issue across multiple turns, "
            "frustration spiked from 4/10 to 8/10, and the prior agent reply scored low on empathy "
            "while introducing unverified timeline claims."
        ),
        "contributing_signals": [
            "Repeated unresolved hardware complaint",
            "Prior reply lacked empathy and included invented claims",
        ],
        "recommended_strategies": [
            "Acknowledge all prior failed attempts without repeating basic steps.",
            "Issue a grounded apology and escalate to Tier 2 hardware replacement.",
        ],
    }
    stub_llm = _make_stub_llm_service(monkeypatch, [llm_payload])
    agent = EscalationRiskMonitorAgent(llm_service=stub_llm, threshold=70)

    history = [
        {"sender": "customer", "message_text": "My AeroSound headphones have loud buzzing in ANC mode."},
        {"sender": "employee", "message_text": "Calm down, we will replace it within 24 hours."},
        {"sender": "customer", "message_text": "I already told you the buzzing is still broken, same issue again!"},
    ]
    prior_eval = ReplyEvaluationOutput(
        actual_reply="Calm down, we will replace it within 24 hours.",
        evaluation_scores=EvaluationScores(tone=1, empathy=1, clarity=3, accuracy=1, overall=1.5),
        issues=[
            EvaluationIssue(
                dimension="policy_grounding",
                severity="high",
                description="Invented 24-hour replacement promise.",
                evidence="24 hours",
            )
        ],
        improvement_recommendations=["Do not invent timelines."],
        coaching_tip="Acknowledge frustration and stick to verified KB facts.",
        suggested_replies=["I apologize for the buzzing. Let me check your warranty details."],
        invented_claims_detected=True,
    )
    prior_turn_outputs = [
        {
            "message_id": "MSG-1",
            "turn_number": 1,
            "turn_analysis": _turn_analysis(emotion="worried", frustration_level=4, satisfaction_trend="stable").model_dump(mode="json"),
            "knowledge_recommendation": _knowledge(no_relevant=False).model_dump(mode="json"),
            "reply_evaluation": prior_eval.model_dump(mode="json"),
            "escalation_risk": EscalationRiskOutput(
                risk_score=32,
                risk_level="low",
                reasoning="Initial worried turn.",
                alert=False,
                alert_state="none",
            ).model_dump(mode="json"),
        }
    ]

    result = agent.assess(
        session={"product_name": "AeroSound Pro", "persona": "Angry"},
        customer_message="I already told you the buzzing is still broken, same issue again!",
        turn_analysis=_turn_analysis(intent="complaint", emotion="angry", frustration_level=8, satisfaction_trend="declining"),
        knowledge_recommendation=_knowledge(no_relevant=True),
        history=history,
        prior_turn_outputs=prior_turn_outputs,
    )

    assert result.rule_score is not None and result.rule_score >= 70
    assert result.llm_score == 84
    assert 70 <= result.risk_score <= 100
    assert result.risk_level in ("high", "critical")
    assert result.repeated_request_detected is True
    assert "invented claims" in result.evaluation_impact_summary.lower()
    assert result.alert is True
    assert result.alert_suppressed is False
    assert result.alert_state == "triggered"
    assert len(result.recommended_strategies) >= 2
    assert len(result.contributing_signals) >= 3


def test_prevent_repeated_alerts_across_consecutive_high_critical_turns():
    agent = EscalationRiskMonitorAgent(use_llm=False, threshold=70)
    ta_low = _turn_analysis(intent="general_inquiry", emotion="calm", frustration_level=1, satisfaction_trend="stable")
    ta_high = _turn_analysis(intent="complaint", emotion="angry", frustration_level=8, satisfaction_trend="declining")
    ta_med = _turn_analysis(intent="technical_problem", emotion="worried", frustration_level=5, satisfaction_trend="improving")
    kb = _knowledge(no_relevant=False)

    # Turn 1: Low risk (< 70) -> no alert
    r1 = agent.assess({"product_name": "Watch"}, "How do I charge it?", ta_low, kb)
    assert r1.risk_level == "low"
    assert r1.alert is False
    assert r1.alert_suppressed is False
    assert r1.alert_state == "none"

    prior = [{"message_id": "M1", "turn_number": 1, "turn_analysis": ta_low.model_dump(), "escalation_risk": r1.model_dump()}]

    # Turn 2: Crosses threshold -> High/Critical alert fires!
    r2 = agent.assess(
        {"product_name": "Watch"},
        "This is unacceptable, get me a manager right now!",
        ta_high,
        kb,
        prior_turn_outputs=prior,
    )
    assert r2.risk_score >= 70
    assert r2.risk_level in ("high", "critical")
    assert r2.alert is True
    assert r2.alert_suppressed is False
    assert r2.alert_state == "triggered"

    prior.append({"message_id": "M2", "turn_number": 2, "turn_analysis": ta_high.model_dump(), "escalation_risk": r2.model_dump()})

    # Turn 3: Still High/Critical -> repeat alert is SUPPRESSED
    r3 = agent.assess(
        {"product_name": "Watch"},
        "Get me a supervisor now, I want to cancel!",
        ta_high,
        kb,
        prior_turn_outputs=prior,
    )
    assert r3.risk_score >= 70
    assert r3.risk_level in ("high", "critical")
    assert r3.alert is False
    assert r3.alert_suppressed is True
    assert r3.alert_state == "suppressed"

    prior.append({"message_id": "M3", "turn_number": 3, "turn_analysis": ta_high.model_dump(), "escalation_risk": r3.model_dump()})

    # Turn 4: Drops below threshold -> alert CLEARED
    r4 = agent.assess(
        {"product_name": "Watch"},
        "Okay, let me try restarting it.",
        ta_med,
        kb,
        prior_turn_outputs=prior,
    )
    assert r4.risk_score < 70
    assert r4.alert is False
    assert r4.alert_suppressed is False
    assert r4.alert_state == "cleared"

    prior.append({"message_id": "M4", "turn_number": 4, "turn_analysis": ta_med.model_dump(), "escalation_risk": r4.model_dump()})

    # Turn 5: Re-crosses threshold after cooling down -> alert fires again!
    r5 = agent.assess(
        {"product_name": "Watch"},
        "Still broken! Transfer me to a manager!",
        ta_high,
        kb,
        prior_turn_outputs=prior,
    )
    assert r5.risk_score >= 70
    assert r5.alert is True
    assert r5.alert_suppressed is False
    assert r5.alert_state == "triggered"


@pytest.mark.anyio
async def test_turn_service_passes_prior_turns_to_prevent_repeated_alerts():
    session_data = {
        "session_id": "SES-RISK-1",
        "interaction_mode": "manual",
        "product_name": "AeroSound Pro",
        "product_context": "",
        "customer_scenario": "Buzzing ANC",
        "persona": "Angry",
        "conversation_summary": "",
    }
    msg1 = {
        "message_id": "MSG-1",
        "session_id": "SES-RISK-1",
        "sender": "customer",
        "message_text": "Unacceptable! Get me a manager!",
        "timestamp": "2026-12-25T10:00:00Z",
    }
    msg2 = {
        "message_id": "MSG-2",
        "session_id": "SES-RISK-1",
        "sender": "customer",
        "message_text": "I already told you, transfer me to a supervisor!",
        "timestamp": "2026-12-25T10:02:00Z",
    }

    ta_high = _turn_analysis(intent="complaint", emotion="angry", frustration_level=9, satisfaction_trend="declining")
    kb = _knowledge(no_relevant=True)

    prior_turn_row = {
        "message_id": "MSG-1",
        "session_id": "SES-RISK-1",
        "turn_number": 1,
        "turn_analysis": ta_high.model_dump(mode="json"),
        "knowledge_recommendation": kb.model_dump(mode="json"),
        "escalation_risk": EscalationRiskOutput(
            risk_score=92,
            risk_level="critical",
            reasoning="Initial critical risk.",
            alert=True,
            alert_suppressed=False,
            alert_state="triggered",
        ).model_dump(mode="json"),
    }

    session_repo = MagicMock()
    session_repo.get_session.return_value = session_data
    message_repo = MagicMock()
    message_repo.get_messages_for_session.return_value = [msg1, msg2]
    turn_output_repo = MagicMock()
    turn_output_repo.list_for_session.return_value = [prior_turn_row]

    sentiment_agent = MagicMock()
    sentiment_agent.analyze.return_value = ta_high
    knowledge_agent = MagicMock()

    async def fake_recommend(*args, **kwargs):
        return kb

    knowledge_agent.recommend = fake_recommend
    coaching_agent = MagicMock()
    coaching_agent.suggest.return_value = CoachingSuggestionOutput(
        suggested_reply="I understand your frustration.",
        alternative_reply="Let me look into this right away.",
        coaching_tip="De-escalate empathetically.",
    )

    service = TurnService(
        llm_service=MagicMock(),
        rag_client=MagicMock(),
        message_repo=message_repo,
        session_repo=session_repo,
        turn_output_repo=turn_output_repo,
        sentiment_agent=sentiment_agent,
        knowledge_agent=knowledge_agent,
        coaching_agent=coaching_agent,
        risk_monitor_agent=EscalationRiskMonitorAgent(use_llm=False, threshold=70),
    )

    output = await service.process_customer_turn(
        session=session_data,
        customer_message=msg2,
        history=[msg1, msg2],
    )

    assert output.escalation_risk is not None
    assert output.escalation_risk.risk_level in ("high", "critical")
    assert output.escalation_risk.alert is False
    assert output.escalation_risk.alert_suppressed is True
    assert output.escalation_risk.alert_state == "suppressed"
    saved_record = turn_output_repo.save_turn_output.call_args[0][0]
    assert saved_record["escalation_risk"]["alert_suppressed"] is True


@pytest.mark.anyio
async def test_escalation_risk_assess_endpoint_returns_validated_json(monkeypatch):
    llm_payload = {
        "llm_score": 76,
        "reasoning": "Declining satisfaction with repeated complaint.",
        "contributing_signals": ["Repeated complaint"],
        "recommended_strategies": ["Acknowledge frustration and summarize next step."],
    }
    stub_llm = _make_stub_llm_service(monkeypatch, [llm_payload])
    monkeypatch.setattr("backend.app.llm.agents.get_llm_service", lambda: stub_llm)

    async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
        res = await client.post(
            "/api/escalation-risk/assess",
            json={
                "customer_message": "This is still broken, I need a supervisor!",
                "turn_analysis": _turn_analysis(intent="complaint", emotion="angry", frustration_level=8).model_dump(mode="json"),
                "knowledge_recommendation": _knowledge(no_relevant=True).model_dump(mode="json"),
                "product_name": "AeroSound Pro",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert 70 <= body["risk_score"] <= 100
        assert body["risk_level"] in ("high", "critical")
        assert body["alert"] is True
        assert body["alert_state"] == "triggered"
        assert len(body["recommended_strategies"]) >= 1
