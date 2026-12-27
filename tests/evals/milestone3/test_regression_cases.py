"""Run regression_cases.json against the real application code, with the offline doubles.

Cases with control=false describe bugs known on 2026-12-27. They FAIL until the application is fixed.
That is intended: they are not skipped or marked as expected failures. This folder is outside the
CI test paths, so CI stays usable meanwhile.
"""

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.app.llm.agents import EscalationRiskMonitorAgent
from backend.app.schemas.agent_outputs import classify_escalation_risk_level
from tests.e2e.helpers import create_test_session, get_turn_outputs, send_test_message
from tests.e2e.mocks import mock_llm_service

GROUPS = {
    group["area"]: group["cases"]
    for group in json.loads(Path(__file__).with_name("regression_cases.json").read_text(encoding="utf-8"))["groups"]
}
ANALYSIS = {
    "intent": "other", "emotion": "calm", "frustration_level": 1, "satisfaction_trend": "stable",
    "confidence": 0.9, "reasoning": "Neutral label, so that only the behaviour under test matters.",
}
SESSION = {"session_id": "SES-REG", "product_name": "Product", "product_context": "", "persona": "Standard"}


def cases(area):
    return pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in GROUPS[area]])


@cases("alert_on_level_increase")
def test_alert_on_level_increase(case):
    agent, prior, alerts = EscalationRiskMonitorAgent(use_llm=False, threshold=70), [], []
    for score in case["input"]["risk_scores"]:
        alert, _, _ = agent._compute_alert_state(score, prior)
        alerts.append(alert)
        level = classify_escalation_risk_level(score)
        prior.append({"escalation_risk": {"risk_score": score, "risk_level": level, "alert": alert}})
    assert alerts == case["expected"]["alerts"], f"{case['title']}: scores {case['input']['risk_scores']}"


@cases("reply_evaluation_reaches_next_risk_score")
def test_reply_evaluation_reaches_next_risk_score(case, client, monkeypatch):
    mode, reply_scores = case["input"]["mode"], case["input"]["reply_scores"]
    session_id = create_test_session(client, interaction_mode=mode)["session_id"]

    system_prompt = next(k for k, v in mock_llm_service._HANDLERS.items() if v is mock_llm_service._evaluate_reply)
    for number, score in enumerate(reply_scores, start=1):
        def evaluate(prompt, score=score):
            return {
                "evaluation_scores": dict.fromkeys(("tone", "empathy", "clarity", "accuracy"), score),
                "issues": [], "coaching_tip": "Scripted.", "suggested_replies": ["Scripted."],
            }

        monkeypatch.setitem(mock_llm_service._HANDLERS, system_prompt, evaluate)
        send_test_message(client, session_id, f"Employee reply {number}.", sender="employee")
        if mode == "manual":
            send_test_message(client, session_id, f"Customer answer {number}.", sender="customer")

    summaries = [t["escalation_risk"]["evaluation_impact_summary"] for t in get_turn_outputs(client, session_id)]
    expected = case["expected"]["scores_used_by_turn"]
    assert len(summaries) == len(expected)
    for turn, (summary, score) in enumerate(zip(summaries, expected), start=1):
        wanted = "" if score is None else f"Latest reply evaluation: {float(score)}/5"
        assert summary.startswith(wanted) and bool(summary) == bool(wanted), (
            f"{case['title']}: turn {turn} should use {wanted or 'no evaluation'!r}, but used {summary!r}"
        )


def _suggest(fake_llm, monkeypatch, chunks, reply, cited_chunk_ids):
    """Real suggestion code with a scripted model answer."""
    answer = {
        "suggested_reply": reply, "alternative_reply": "Could you share your order number?",
        "coaching_tip": "Scripted.", "grounded_chunk_ids": cited_chunk_ids, "grounding_citations": [],
        "knowledge_gaps": [],
    }
    monkeypatch.setattr(
        fake_llm, "_get_llm_client", lambda *a, **k: RunnableLambda(lambda _: AIMessage(content=json.dumps(answer)))
    )
    recommendations = [
        {
            "chunk_id": c["id"], "title": c["source"], "source": c["source"], "section": "", "snippet": c["content"],
            "relevance_score": 0.9, "type": "policy", "reason": "Scripted.",
        }
        for c in chunks
    ]
    knowledge = {
        "query_used": "scripted", "recommendations": recommendations, "no_relevant_result": not chunks, "summary": "",
    }
    return fake_llm.suggest_coaching_response(SESSION, "What happens next?", ANALYSIS, knowledge, [])


@cases("grounding_flag")
def test_grounding_flag(case, fake_llm, monkeypatch):
    result = _suggest(
        fake_llm, monkeypatch, case["input"]["chunks"], "Could you tell me more?", case["input"]["cited_chunk_ids"]
    )
    assert result.is_grounded is case["expected"]["is_grounded"], (
        f"{case['title']}: is_grounded={result.is_grounded}, verified citations={result.grounding_citations}"
    )


@cases("unsupported_claims")
def test_unsupported_claims(case, fake_llm, monkeypatch):
    chunks = case["input"]["chunks"]
    result = _suggest(fake_llm, monkeypatch, chunks, case["input"]["suggested_reply"], [c["id"] for c in chunks])
    kept = [text for text in case["expected"].get("must_not_contain", []) if text in result.suggested_reply]
    assert not kept, f"{case['title']}: unsupported claims shown to the agent: {kept}"
    for text in case["expected"].get("must_contain", []):
        assert text in result.suggested_reply, f"{case['title']}: supported claim was removed"


def _create_replay(client, transcript):
    return client.post("/api/sessions", json={
        "interaction_mode": "replay", "product_name": "Product", "customer_scenario": "Replayed conversation.",
        "replay_transcript": transcript,
    })


@cases("invalid_replay_transcript")
def test_invalid_replay_transcript(case, client):
    response = _create_replay(client, case["input"]["transcript"])
    if case["expected"]["accepted"]:
        assert response.status_code == 201, response.text
    else:
        assert response.status_code in (400, 422), f"{case['title']}: accepted with HTTP {response.status_code}"
        assert "transcript" in json.dumps(response.json()["detail"]).lower(), "The message must name the transcript"


@cases("no_stray_session_after_rejection")
def test_no_stray_session_after_rejection(case, client, fake_db):
    response = _create_replay(client, case["input"]["transcript"])
    assert (response.status_code == 201) is case["expected"]["accepted"], response.text[:300]
    sessions, messages = fake_db.tables["sessions"], fake_db.tables["messages"]
    assert len(sessions) == case["expected"]["sessions_left"], (
        f"{case['title']}: HTTP {response.status_code}, but sessions left: {[(s['session_id'], s['status']) for s in sessions]}"
    )
    assert bool(messages) is case["expected"]["accepted"]


@cases("escalation_keywords")
def test_escalation_keywords(case):
    agent = EscalationRiskMonitorAgent(use_llm=False, threshold=70)
    knowledge = {"query_used": "scripted", "recommendations": [], "no_relevant_result": False, "summary": ""}
    result = agent.assess(SESSION, case["input"]["message"], ANALYSIS, knowledge)
    detected = [signal for signal in result.contributing_signals if signal.startswith("Escalation language")]
    assert bool(detected) is case["expected"]["escalation_language"], (
        f"{case['title']}: {case['input']['message']!r} gave signals {result.contributing_signals}"
    )
