"""Send the benchmark inputs through the app and turn each answer into one record. No scoring happens here."""

import json
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .harness import EvaluationApp, redact

COACHING, REPLY, RISK = "coaching", "reply", "risk"
TURN_AGENTS = ("intent_sentiment", "knowledge_recommendation", "coaching_suggestion", "escalation_risk")
_HIDDEN_FAILURES = {
    "knowledge_recommendation": ("hidden_query_failure", "hidden_selection_failure"),
    "escalation_risk": ("hidden_risk_failure",),
}


def _source(app: EvaluationApp, tasks: Tuple[str, ...]) -> str:
    """The run's mode if a model answered one of the tasks, else fallback."""
    return app.mode if any(c["ok"] for c in app.recorder.llm_calls if c["task"] in tasks) else "fallback"


def classify_turn_agents(app: EvaluationApp, output: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per agent: live, mocked, fallback or no_llm_needed, including fallbacks the app reports as completed."""
    events, result = app.recorder.events, {}
    for agent in TURN_AGENTS:
        status = (output.get("agent_statuses") or {}).get(agent) or {}
        reported = status.get("status", "missing")
        hidden = [e for e in _HIDDEN_FAILURES.get(agent, ()) if events.get(e)]
        if agent == "knowledge_recommendation":
            source = _source(app, ("knowledge_selection",))
            retrieved = [c for r in app.recorder.retrievals for c in r["chunks"]]
            asked = any(c["task"] == "knowledge_selection" for c in app.recorder.llm_calls)
            if source == "fallback" and not asked and reported == "completed" and not hidden:
                # Nothing relevant was found, so the app rightly had nothing for the model to choose from.
                source = "no_llm_needed" if _source(app, ("knowledge_query",)) != "fallback" else "fallback"
        else:
            source, retrieved = _source(app, (agent,)), None
        if agent == "escalation_risk" and (output.get("escalation_risk") or {}).get("llm_score") is None:
            source = "fallback"
        if reported != "completed" or hidden:
            source = "fallback"
        result[agent] = {
            "reported_status": reported, "source": source, "latency_ms": status.get("latency_ms"),
            "timed_out": status.get("error") == "Timed out",
            "hidden_fallback": source == "fallback" and reported == "completed",
        }
        if retrieved is not None:
            result[agent]["retrieved_chunks"] = len(retrieved)
    return result


def _call(app: EvaluationApp, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One HTTP request with its outcome, wall-clock time and everything seen at the model boundary."""
    app.recorder.clear()
    started, response, error = time.perf_counter(), None, None
    try:
        response = app.client.request(method, path, json=body)
    except Exception as exc:  # the test client re-raises errors a server would turn into HTTP 500
        error = f"{type(exc).__name__}: {exc}"
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    data: Any = None
    if response is not None:
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.status_code >= 400:
            error = f"HTTP {response.status_code}: {json.dumps(data)[:300]}"
    return {
        "http_status": response.status_code if response is not None else None,
        "error": redact(error) if error else None, "latency_ms": elapsed,
        "data": data if error is None else None,
        "llm_calls": list(app.recorder.llm_calls), "retrievals": list(app.recorder.retrievals),
        "events": dict(app.recorder.events),
    }


def _record(track: str, kind: str, group: str, item: str, turn: int, call: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
    call = dict(call)
    call.pop("data")
    return {
        "track": track, "kind": kind, "group_id": group, "item_id": item, "turn": turn,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **call, **extra,
    }


def _turn_record(app, track, group, turn_no, turn, conversation, call, output) -> Dict[str, Any]:
    if call["error"] is None and not output:
        call["error"] = "the response contained no turn output"
    agents = classify_turn_agents(app, output) if output else {}
    return _record(
        track, "customer_turn", group, turn["id"], turn_no, call,
        customer_message=turn["customer_message"], conversation_so_far=list(conversation), output=output, agents=agents,
    )


def run_conversation(app: EvaluationApp, track: str, scenario: Dict[str, Any], refs: Dict[str, List[str]], pause: Callable[[], None]) -> List[Dict[str, Any]]:
    """Full pipeline: a manual session, sending the customer message then the scripted agent reply of each turn."""
    group, turns, records, conversation = scenario["id"], scenario["turns"], [], []
    session_id = None
    for number, turn in enumerate(turns, start=1):
        app.supply_knowledge(refs[turn["id"]])
        if number == 1:
            # The app analyses the scenario text of a manual session as the first customer message.
            call = _call(app, "POST", "/api/sessions", {
                "interaction_mode": "manual", "product_name": scenario["product_name"],
                "product_context": scenario.get("product_context") or "",
                "customer_scenario": turn["customer_message"], "persona": scenario.get("persona") or "Standard",
            })
            data = call["data"] or {}
            session_id, output = data.get("session_id"), data.get("initial_turn")
        else:
            call = _call(app, "POST", f"/api/sessions/{session_id}/messages",
                         {"sender": "customer", "message_text": turn["customer_message"]})
            output = (call["data"] or {}).get("turn_output")
        records.append(_turn_record(app, track, group, number, turn, conversation, call, output))
        conversation.append({"sender": "customer", "text": turn["customer_message"]})
        pause()
        if session_id is None:
            break  # later turns are reported as not run
        if number < len(turns):
            reply = turn["scripted_agent_reply"]
            call = _call(app, "POST", f"/api/sessions/{session_id}/messages", {"sender": "employee", "message_text": reply})
            evaluation = (call["data"] or {}).get("reply_evaluation")
            status = ((evaluation or {}).get("evaluation_status") or {})
            source = "failed" if not evaluation else (
                _source(app, ("reply_evaluation",)) if status.get("status", "completed") == "completed" else "fallback")
            records.append(_record(
                track, "scripted_reply", group, turn["id"] + "-reply", number, call, agent_reply=reply, output=evaluation,
                agents={"reply_evaluation": {
                    "reported_status": status.get("status", "completed" if evaluation else "missing"), "source": source,
                    "latency_ms": status.get("latency_ms"), "timed_out": status.get("error") == "Timed out",
                    "hidden_fallback": False,
                }},
            ))
            conversation.append({"sender": "employee", "text": reply})
            pause()
    return records


def run_isolated_risk(app: EvaluationApp, scenario: Dict[str, Any], pause: Callable[[], None]) -> List[Dict[str, Any]]:
    """Risk agent alone, fed with the dataset's intent and emotion labels, so Stage 1 mistakes cannot affect it.

    Knowledge is passed as "nothing selected, nothing missing" and no reply evaluations are passed: the
    dataset has no reference values for them and none are invented here.
    """
    records, conversation, history, prior = [], [], [], []
    knowledge = {"query_used": "customer request", "recommendations": [], "no_relevant_result": False, "summary": ""}
    for number, turn in enumerate(scenario["turns"], start=1):
        analysis = {**turn["stage1_labels"], "confidence": 1.0, "reasoning": "Based on the customer's message."}
        call = _call(app, "POST", "/api/escalation-risk/assess", {
            "customer_message": turn["customer_message"], "turn_analysis": analysis, "knowledge_recommendation": knowledge,
            "product_name": scenario["product_name"], "conversation_history": history, "prior_turn_outputs": prior,
        })
        risk = call["data"]
        source = "failed" if not risk else ("fallback" if risk.get("llm_score") is None else _source(app, ("escalation_risk",)))
        records.append(_record(
            RISK, "customer_turn", scenario["id"], turn["id"], number, call, customer_message=turn["customer_message"],
            conversation_so_far=list(conversation), output={"escalation_risk": risk} if risk else None,
            agents={"escalation_risk": {
                "reported_status": "completed" if risk else "missing", "source": source, "latency_ms": call["latency_ms"],
                "timed_out": False, "hidden_fallback": source == "fallback",
            }},
        ))
        if risk:
            prior.append({
                "message_id": turn["id"], "turn_number": number, "turn_analysis": analysis,
                "knowledge_recommendation": knowledge, "escalation_risk": risk,
            })
        for sender, text in (("customer", turn["customer_message"]), ("employee", turn["scripted_agent_reply"])):
            if text:
                history.append({"message_id": f"{turn['id']}-{sender}", "sender": sender, "message_text": text})
                conversation.append({"sender": sender, "text": text})
        pause()
    return records


def run_reply_item(app: EvaluationApp, item: Dict[str, Any], knowledge: Dict[str, Dict[str, Any]], pause: Callable[[], None]) -> List[Dict[str, Any]]:
    """Reply evaluation alone, with the dataset's context and knowledge, so retrieval cannot affect it."""
    recommendations = [{
        "chunk_id": ref, "title": knowledge[ref]["title"], "source": knowledge[ref]["source"], "section": "",
        "snippet": knowledge[ref]["text"], "relevance_score": 1.0, "type": "policy", "reason": "Covers the customer's topic.",
    } for ref in item["kb_refs"]]
    call = _call(app, "POST", "/api/coaching/run", {
        "mode": "evaluation", "customer_message": item["customer_message"], "actual_reply": item["agent_reply"],
        "turn_analysis": {**item["context"], "satisfaction_trend": "stable", "confidence": 1.0,
                          "reasoning": "Based on the customer's message."},
        "knowledge_recommendation": {
            "query_used": item["customer_message"][:200], "recommendations": recommendations,
            "no_relevant_result": not recommendations, "summary": "",
        },
        "conversation_history": [{"message_id": item["id"], "sender": "customer", "message_text": item["customer_message"]}],
    })
    evaluation = (call["data"] or {}).get("evaluation")
    pause()
    return [_record(
        REPLY, "reply_evaluation", item["situation"], item["id"], 1, call, customer_message=item["customer_message"],
        agent_reply=item["agent_reply"], output=evaluation,
        agents={"reply_evaluation": {
            "reported_status": "completed" if evaluation else "missing",
            "source": _source(app, ("reply_evaluation",)) if evaluation else "failed",
            "latency_ms": call["latency_ms"], "timed_out": False, "hidden_fallback": False,
        }},
    )]


def selected_items(datasets: Dict[str, Any], track: str, limit: Optional[int]) -> List[Any]:
    """The first `limit` scenarios, conversations or reply situations. A situation has a good, average and poor reply."""
    if track == COACHING:
        return datasets["coaching"]["scenarios"][:limit]
    if track == RISK:
        return datasets["risk"]["conversations"][:limit]
    items = datasets["reply"]["items"]
    situations = list(dict.fromkeys(i["situation"] for i in items))[:limit]
    return [i for i in items if i["situation"] in situations]


def turn_references(datasets: Dict[str, Any]) -> Dict[str, List[str]]:
    """Knowledge entries for each conversation turn."""
    coaching = {t["id"]: t["expected"]["kb_refs"] for s in datasets["coaching"]["scenarios"] for t in s["turns"]}
    return {**coaching, **datasets["risk_refs"]["refs"]}


def work_units(datasets: Dict[str, Any], tracks: List[str], risk_mode: str, limit: Optional[int]) -> Iterator[Tuple[str, str, Any]]:
    """(unit key, track, input). A unit is saved whole or not at all, so a resumed conversation starts clean."""
    for track in tracks:
        for item in selected_items(datasets, track, limit):
            yield f"{track}:{item['id']}", track, item


def run_unit(app: EvaluationApp, track: str, item: Any, risk_mode: str, datasets: Dict[str, Any], pause: Callable[[], None]) -> List[Dict[str, Any]]:
    if track == REPLY:
        return run_reply_item(app, item, datasets["kb"]["entries"], pause)
    if track == RISK and risk_mode == "isolated":
        return run_isolated_risk(app, item, pause)
    return run_conversation(app, track, item, turn_references(datasets), pause)


def planned_llm_calls(datasets: Dict[str, Any], tracks: List[str], risk_mode: str, limit: Optional[int]) -> int:
    """5 per customer turn and 1 per evaluated reply, without retries, history summaries or skipped selections."""
    total = 0
    for _, track, item in work_units(datasets, tracks, risk_mode, limit):
        if track == REPLY:
            total += 1
        elif track == RISK and risk_mode == "isolated":
            total += len(item["turns"])
        else:
            total += 6 * len(item["turns"]) - 1
    return total
