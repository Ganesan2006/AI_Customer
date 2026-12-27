import threading
import time
from typing import Any, Dict, List

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.llm.agents import EscalationRiskMonitorAgent
from backend.app.main import app as backend_app
from backend.app.routers.messages import get_message_service
from backend.app.routers.sessions import get_session_service
from backend.app.schemas.agent_outputs import (
    CoachingSuggestionOutput,
    CustomerSimulationOutput,
    EvaluationScores,
    KnowledgeRecommendationOutput,
    Recommendation,
    ReplyEvaluationOutput,
    TurnAnalysis,
    TurnOutput,
)
from backend.app.services.message_service import MessageService
from backend.app.services.session_service import SessionService
from backend.app.services.turn_service import TurnService


class _InMemorySessionRepo:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.counter = 0

    def create_session(self, data: Any) -> Dict[str, Any]:
        self.counter += 1
        sid = f"SES-E2E-{self.counter:03d}"
        rec = data.model_dump(exclude_none=True) if hasattr(data, "model_dump") else dict(data)
        rec.setdefault("product_context", "")
        rec["session_id"] = sid
        rec["status"] = "active"
        rec["created_at"] = "2026-12-25T10:00:00Z"
        rec["conversation_summary"] = ""
        rec["summary_through_message_id"] = None
        self.sessions[sid] = rec
        return dict(rec)

    def get_session(self, session_id: str):
        rec = self.sessions.get(session_id)
        return dict(rec) if rec else None

    def list_sessions(self, limit: int = 100):
        return [dict(v) for v in self.sessions.values()][:limit]

    def update_session(self, session_id: str, updates: Any):
        if session_id not in self.sessions:
            return None
        upd = updates.model_dump(exclude_none=True) if hasattr(updates, "model_dump") else dict(updates)
        self.sessions[session_id].update(upd)
        return dict(self.sessions[session_id])

    def delete_session(self, session_id: str) -> bool:
        return self.sessions.pop(session_id, None) is not None


class _InMemoryMessageRepo:
    def __init__(self):
        self.client = None
        self.messages: List[Dict[str, Any]] = []
        self.counter = 0

    def create_message(self, session_id: str, sender: str, message_text: str, message_id=None, timestamp=None):
        self.counter += 1
        mid = message_id or f"MSG-E2E-{self.counter:03d}"
        ts = timestamp or f"2026-12-25T10:00:{self.counter:02d}Z"
        rec = {
            "message_id": mid,
            "session_id": session_id,
            "sender": sender,
            "message_text": message_text,
            "timestamp": ts,
        }
        self.messages.append(rec)
        return dict(rec)

    def get_messages_for_session(self, session_id: str):
        return [dict(m) for m in self.messages if m["session_id"] == session_id]

    def get_message_by_id(self, message_id: str):
        return next((dict(m) for m in self.messages if m["message_id"] == message_id), None)

    def delete_message(self, message_id: str) -> bool:
        before = len(self.messages)
        self.messages = [m for m in self.messages if m["message_id"] != message_id]
        return len(self.messages) < before

    def delete_for_session(self, session_id: str) -> None:
        self.messages = [m for m in self.messages if m["session_id"] != session_id]


class _InMemoryTurnOutputRepo:
    def __init__(self):
        self.rows: Dict[str, Dict[str, Any]] = {}

    def save_turn_output(self, record: Dict[str, Any]) -> Dict[str, Any]:
        self.rows[record["message_id"]] = dict(record)
        return dict(record)

    def attach_reply_evaluation(self, message_id: str, reply_evaluation: Dict[str, Any]):
        if message_id in self.rows:
            self.rows[message_id]["reply_evaluation"] = dict(reply_evaluation)
            return dict(self.rows[message_id])
        return None

    def list_for_session(self, session_id: str) -> List[Dict[str, Any]]:
        matched = [dict(r) for r in self.rows.values() if r["session_id"] == session_id]
        matched.sort(key=lambda r: r["turn_number"])
        return matched


class _FakeSimulator:
    def __init__(self):
        self.calls = 0

    def generate_turn(self, session, messages=None, conversation_summary="", turn_number=1):
        self.calls += 1
        if turn_number == 1:
            return CustomerSimulationOutput(
                customer_message="My AeroSound headphones are buzzing loudly in ANC mode!",
                turn_number=1,
                current_emotion="frustrated",
                conversation_state="continuing",
            )
        return CustomerSimulationOutput(
            customer_message="This is unacceptable! Get me a manager right now!",
            turn_number=turn_number or self.calls,
            current_emotion="angry",
            conversation_state="continuing",
        )


class _FakeSentimentAgent:
    def __init__(self, fail=False):
        self.fail = fail

    def analyze(self, session, customer_message, history=None, conversation_summary=""):
        if self.fail:
            raise RuntimeError("Sentiment LLM connection error")
        angry = "manager" in customer_message.lower() or "unacceptable" in customer_message.lower()
        return TurnAnalysis(
            intent="complaint" if angry else "technical_problem",
            emotion="angry" if angry else "frustrated",
            frustration_level=9 if angry else 6,
            satisfaction_trend="declining",
            confidence=0.92,
            reasoning="Simulated sentiment analysis.",
        )


class _FakeKnowledgeAgent:
    def __init__(self, fail=False):
        self.fail = fail

    async def recommend(self, session, customer_message, history=None, conversation_summary=""):
        if self.fail:
            raise RuntimeError("RAG retrieval unreachable")
        return KnowledgeRecommendationOutput(
            query_used="AeroSound ANC buzzing reset",
            recommendations=[
                Recommendation(
                    chunk_id="KB-1",
                    title="ANC Reset Guide",
                    source="aerosound_manual.pdf",
                    section="Troubleshooting",
                    snippet="Hold the power button for 10 seconds to reset ANC.",
                    relevance_score=0.94,
                    type="troubleshooting",
                    reason="Covers ANC buzzing reset.",
                )
            ],
            no_relevant_result=False,
            summary="Hold power for 10 seconds [aerosound_manual.pdf#KB-1].",
        )


class _FakeCoachingAgent:
    def __init__(self, fail_suggest=False, hang_suggest=False, fail_eval=False):
        self.fail_suggest = fail_suggest
        self.hang_suggest = hang_suggest
        self.fail_eval = fail_eval

    def suggest(self, session, customer_message, turn_analysis, knowledge_recommendation, history=None, conversation_summary=""):
        if self.hang_suggest:
            time.sleep(0.5)
        if self.fail_suggest:
            raise RuntimeError("Coaching suggestion model error")
        return CoachingSuggestionOutput(
            suggested_reply="I'm sorry about the buzzing. Please hold the power button for 10 seconds to reset ANC.",
            alternative_reply="I understand how frustrating that is. Try holding the power button for 10 seconds.",
            coaching_tip="Acknowledge frustration first and guide through the 10-second reset.",
            improvement_recommendations=["Use empathetic opening."],
            grounding_citations=["[aerosound_manual.pdf#KB-1]"],
            grounded_chunk_ids=["KB-1"],
            is_grounded=True,
        )

    def evaluate(
        self,
        session,
        customer_message,
        actual_reply,
        turn_analysis,
        knowledge_recommendation,
        history=None,
        conversation_summary="",
        evaluated_message_id=None,
    ):
        if self.fail_eval:
            raise RuntimeError("Coaching evaluation service unavailable")
        return ReplyEvaluationOutput(
            evaluated_message_id=evaluated_message_id,
            actual_reply=actual_reply,
            evaluation_scores=EvaluationScores(tone=5, empathy=5, clarity=5, accuracy=5, overall=5.0),
            issues=[],
            improvement_recommendations=["Strong empathetic and grounded reply."],
            coaching_tip="Great job following the retrieved KB.",
            suggested_replies=[actual_reply],
            grounding_citations=["[aerosound_manual.pdf#KB-1]"],
            invented_claims_detected=False,
        )


def _wire_harness(
    *,
    fail_sentiment=False,
    fail_knowledge=False,
    fail_coaching=False,
    hang_coaching=False,
    fail_eval=False,
    agent_timeout=5.0,
):
    session_repo = _InMemorySessionRepo()
    message_repo = _InMemoryMessageRepo()
    turn_output_repo = _InMemoryTurnOutputRepo()
    simulator = _FakeSimulator()

    turn_service = TurnService(
        llm_service=object(),  # type: ignore[arg-type]
        rag_client=object(),  # type: ignore[arg-type]
        message_repo=message_repo,  # type: ignore[arg-type]
        session_repo=session_repo,  # type: ignore[arg-type]
        turn_output_repo=turn_output_repo,  # type: ignore[arg-type]
        sentiment_agent=_FakeSentimentAgent(fail=fail_sentiment),  # type: ignore[arg-type]
        knowledge_agent=_FakeKnowledgeAgent(fail=fail_knowledge),  # type: ignore[arg-type]
        coaching_agent=_FakeCoachingAgent(
            fail_suggest=fail_coaching,
            hang_suggest=hang_coaching,
            fail_eval=fail_eval,
        ),  # type: ignore[arg-type]
        risk_monitor_agent=EscalationRiskMonitorAgent(use_llm=False, threshold=70),
        agent_timeout=agent_timeout,
    )
    session_service = SessionService(
        session_repo=session_repo,  # type: ignore[arg-type]
        message_repo=message_repo,  # type: ignore[arg-type]
        llm_service=object(),  # type: ignore[arg-type]
        simulator=simulator,  # type: ignore[arg-type]
        turn_service=turn_service,
    )
    message_service = MessageService(
        message_repo=message_repo,  # type: ignore[arg-type]
        session_repo=session_repo,  # type: ignore[arg-type]
        llm_service=object(),  # type: ignore[arg-type]
        simulator=simulator,  # type: ignore[arg-type]
        rag_client=object(),  # type: ignore[arg-type]
        turn_service=turn_service,
    )
    return session_service, message_service


@pytest.mark.anyio
async def test_e2e_simulator_manual_and_replay_modes_full_pipeline():
    session_service, message_service = _wire_harness()
    backend_app.dependency_overrides[get_session_service] = lambda: session_service
    backend_app.dependency_overrides[get_message_service] = lambda: message_service

    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
            # 1. Simulator Mode: create session -> initial turn -> stream employee reply -> turn-outputs
            sim_res = await client.post(
                "/api/sessions",
                json={
                    "interaction_mode": "simulator",
                    "product_name": "AeroSound Pro",
                    "product_context": "Purchased 1 month ago",
                    "customer_scenario": "ANC buzzing noise",
                    "persona": "Frustrated",
                },
            )
            assert sim_res.status_code == 201
            sim_session = sim_res.json()
            sim_id = sim_session["session_id"]
            assert sim_session["initial_turn"]["coaching_suggestion"]["is_grounded"] is True
            assert sim_session["initial_turn"]["escalation_risk"]["risk_level"] in ("low", "medium", "high", "critical")

            stream_res = await client.post(
                f"/api/sessions/{sim_id}/messages/stream",
                json={"sender": "employee", "message_text": "I apologize for the buzzing. Please hold power for 10 seconds."},
            )
            assert stream_res.status_code == 200
            stream_body = stream_res.text
            for expected_ev in (
                "event: reply_evaluation",
                "event: saved_message",
                "event: customer_message",
                "event: turn_analysis",
                "event: knowledge_recommendation",
                "event: coaching_suggestion",
                "event: escalation_risk",
                "event: complete",
            ):
                assert expected_ev in stream_body

            turns_res = await client.get(f"/api/sessions/{sim_id}/turn-outputs")
            assert turns_res.status_code == 200
            sim_turns = [TurnOutput(**t) for t in turns_res.json()["outputs"]]
            assert len(sim_turns) == 2
            assert sim_turns[0].reply_evaluation is not None
            assert sim_turns[0].reply_evaluation.evaluation_scores.overall == 5.0
            assert sim_turns[1].escalation_risk is not None
            assert sim_turns[1].escalation_risk.alert is True  # angry + manager phrase

            # 2. Manual Mode: create session -> employee reply -> manual customer follow-up
            man_res = await client.post(
                "/api/sessions",
                json={
                    "interaction_mode": "manual",
                    "product_name": "AeroSound Pro",
                    "product_context": "Purchased last week",
                    "customer_scenario": "Right earcup has buzzing sound",
                },
            )
            assert man_res.status_code == 201
            man_id = man_res.json()["session_id"]

            emp_msg_res = await client.post(
                f"/api/sessions/{man_id}/messages",
                json={"sender": "employee", "message_text": "Hold the power button for 10 seconds."},
            )
            assert emp_msg_res.status_code == 201
            assert emp_msg_res.json()["reply_evaluation"]["evaluation_scores"]["accuracy"] == 5

            cust_msg_res = await client.post(
                f"/api/sessions/{man_id}/messages",
                json={"sender": "customer", "message_text": "Thanks, I will try that now."},
            )
            assert cust_msg_res.status_code == 201
            assert cust_msg_res.json()["turn_output"]["turn_number"] == 2

            # 3. Replay Mode: transcript with customer + employee + customer runs full pipeline
            rep_res = await client.post(
                "/api/sessions",
                json={
                    "interaction_mode": "replay",
                    "product_name": "AeroSound Pro",
                    "product_context": "Warranty active",
                    "customer_scenario": "Replay transcript",
                    "replay_transcript": (
                        "Customer: My headphones buzz whenever ANC is on.\n"
                        "Employee: I'm sorry to hear that. Please hold power for 10 seconds to reset.\n"
                        "Customer: Still buzzing! Let me talk to a manager!"
                    ),
                },
            )
            assert rep_res.status_code == 201
            rep_id = rep_res.json()["session_id"]
            rep_turns = await client.get(f"/api/sessions/{rep_id}/turn-outputs")
            assert rep_turns.status_code == 200
            rep_outputs = rep_turns.json()["outputs"]
            assert len(rep_outputs) == 2
            assert rep_outputs[0]["reply_evaluation"] is not None
            assert rep_outputs[1]["escalation_risk"]["alert"] is True
    finally:
        backend_app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_partial_agent_failures_and_timeout_degrade_gracefully():
    # Case A: Intent & Sentiment fails, Knowledge fails, Coaching times out, Reply Eval fails
    session_service, message_service = _wire_harness(
        fail_sentiment=True,
        fail_knowledge=True,
        hang_coaching=True,
        fail_eval=True,
        # Below the 0.5 s hang, but well above a garbage collection pause (about 60 ms), which made this flaky.
        agent_timeout=0.25,
    )
    backend_app.dependency_overrides[get_session_service] = lambda: session_service
    backend_app.dependency_overrides[get_message_service] = lambda: message_service

    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
            res = await client.post(
                "/api/sessions",
                json={
                    "interaction_mode": "manual",
                    "product_name": "AeroSound Pro",
                    "product_context": "",
                    "customer_scenario": "My device is broken and unacceptable, get me a manager!",
                },
            )
            assert res.status_code == 201
            initial = res.json()["initial_turn"]
            statuses = initial["agent_statuses"]
            assert statuses["intent_sentiment"]["status"] == "fallback"
            assert statuses["knowledge_recommendation"]["status"] == "fallback"
            assert statuses["coaching_suggestion"]["status"] == "fallback"
            # Escalation Risk Monitor still succeeds despite Stage 1 & Coaching fallbacks!
            assert statuses["escalation_risk"]["status"] == "completed"
            assert initial["escalation_risk"]["risk_score"] >= 70
            assert initial["escalation_risk"]["alert"] is True
            assert initial["coaching_suggestion"]["is_grounded"] is True

            sid = res.json()["session_id"]
            # Employee reply with ungrounded claim when Evaluation Agent fails -> deterministic fallback catches it!
            emp_res = await client.post(
                f"/api/sessions/{sid}/messages",
                json={"sender": "employee", "message_text": "We will ship a replacement within 24 hours."},
            )
            assert emp_res.status_code == 201
            eval_out = emp_res.json()["reply_evaluation"]
            assert eval_out["evaluation_status"]["status"] == "fallback"
            assert eval_out["invented_claims_detected"] is True
            assert eval_out["evaluation_scores"]["accuracy"] <= 2
    finally:
        backend_app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_stage_two_agents_run_at_the_same_time():
    """Each agent waits for the other to start, so running them one after the other breaks the barrier."""
    session_service, _ = _wire_harness()
    both_started = threading.Barrier(2, timeout=2)
    turn_service = session_service.turn_service

    def wait_for_the_other(run):
        def wrapped(*args, **kwargs):
            both_started.wait()
            return run(*args, **kwargs)
        return wrapped

    turn_service.coaching_agent.suggest = wait_for_the_other(turn_service.coaching_agent.suggest)
    turn_service.risk_monitor_agent.assess = wait_for_the_other(turn_service.risk_monitor_agent.assess)
    backend_app.dependency_overrides[get_session_service] = lambda: session_service
    try:
        async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
            res = await client.post("/api/sessions", json={
                "interaction_mode": "manual", "product_name": "AeroSound Pro", "product_context": "",
                "customer_scenario": "My device is broken.",
            })
        assert res.status_code == 201
        statuses = res.json()["initial_turn"]["agent_statuses"]
        assert statuses["coaching_suggestion"]["status"] == "completed"
        assert statuses["escalation_risk"]["status"] == "completed"
    finally:
        backend_app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_live_console_serves_three_panels_copy_and_alert_overlay():
    async with AsyncClient(transport=ASGITransport(app=backend_app), base_url="http://test") as client:
        res = await client.get("/live-console")
        assert res.status_code == 200
        html = res.text
        for required_marker in (
            "Conversation Window",
            "Real-time Coaching Feed",
            "Knowledge Recommendation Panel",
            "riskAlertOverlay",
            "copySuggestedReplyBtn",
            "copyAlternativeReplyBtn",
            "copyEvalReplyBtn",
            "copyRiskReplyBtn",
            "consoleErrorBanner",
            "agentFallbackNotice",
            "turnSelector",
        ):
            assert required_marker in html
