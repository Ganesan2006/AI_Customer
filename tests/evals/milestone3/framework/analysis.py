"""Turn raw records and datasets into rows: per-test results, metrics and errors. Reads nothing, writes nothing."""

import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import metrics as m
from .claims import find_claims, unsupported
from .collect import COACHING, REPLY, RISK, TURN_AGENTS

CRITERIA = ("relevance", "grounding", "tone_fit", "actionability")
DIMENSIONS = ("tone", "empathy", "clarity", "accuracy")
SCOPES = ("all", "model_only")
_TEMPLATE_NOTE = "ungrounded claim(s) from primary suggestion"


def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def knowledge_refs(chunk_id: str, text: str, knowledge: Dict[str, Dict[str, Any]]) -> List[str]:
    """Dataset references that a retrieved chunk corresponds to, by ID or by sharing 80% of either text's words."""
    if chunk_id in knowledge:
        return [chunk_id]
    words, refs = _words(text), []
    for ref, entry in knowledge.items():
        ref_words = _words(entry["text"])
        shared = len(words & ref_words)
        if entry.get("chunk_id") == chunk_id or (words and shared / min(len(words), len(ref_words)) >= 0.8):
            refs.append(ref)
    return refs


def _base(run: Dict[str, Any], record: Optional[Dict[str, Any]], group: str, item: str, turn: int) -> Dict[str, Any]:
    return {
        "run_label": run["label"], "group_id": group, "item_id": item, "turn": turn,
        "request_ok": bool(record and record["error"] is None),
        "error": "not run" if record is None else record["error"],
        "request_latency_ms": record["latency_ms"] if record else None,
    }


def _source(record: Optional[Dict[str, Any]], agent: str) -> str:
    if record is None:
        return "not_run"
    return (record["agents"].get(agent) or {}).get("source", "failed")


def _from_model(source: str) -> bool:
    return source in ("live", "mocked")


def _by_item(records: Sequence[Dict[str, Any]], track: str, kind: str) -> Dict[str, Dict[str, Any]]:
    return {r["item_id"]: r for r in records if r["track"] == track and r["kind"] == kind}


# --- A. Coaching ---------------------------------------------------------------------------------------------------

def coaching_rows(run, records, dataset, knowledge) -> List[Dict[str, Any]]:
    found, rows = _by_item(records, COACHING, "customer_turn"), []
    for scenario in dataset["scenarios"]:
        for number, turn in enumerate(scenario["turns"], start=1):
            record = found.get(turn["id"])
            output = (record or {}).get("output") or {}
            suggestion = output.get("coaching_suggestion") or {}
            selected = (output.get("knowledge_recommendation") or {}).get("recommendations") or []
            retrieved = [c for r in (record or {}).get("retrievals", []) for c in r["chunks"]]
            expected = turn["expected"]
            reply = suggestion.get("suggested_reply") or ""
            evidence = {
                "retrieved": [str(c.get("content") or "") for c in retrieved] + [s["snippet"] for s in selected],
                "reference_only": [knowledge[ref]["text"] for ref in expected["kb_refs"]],
                "conversation": [scenario["product_context"], turn["customer_message"]]
                + [c["text"] for c in (record or {}).get("conversation_so_far", [])],
            }
            claims = find_claims(reply, evidence)
            alternative = unsupported(find_claims(suggestion.get("alternative_reply") or "", evidence))
            retrieved_refs = {x for c in retrieved for x in knowledge_refs(str(c["id"]), str(c.get("content") or ""), knowledge)}
            cited = suggestion.get("grounded_chunk_ids") or []
            selected_text = {s["chunk_id"]: s["snippet"] for s in selected}
            cited_refs = {x for c in cited for x in knowledge_refs(c, selected_text.get(c, ""), knowledge)}
            analysis = output.get("turn_analysis") or {}
            low, high = expected["frustration_range"]
            wanted = set(expected["kb_refs"])
            has = bool(suggestion)
            rows.append({
                **_base(run, record, scenario["id"], turn["id"], number),
                "suggestion_source": _source(record, "coaching_suggestion"),
                "replaced_by_app_template": any(_TEMPLATE_NOTE in g for g in suggestion.get("knowledge_gaps") or []) if has else None,
                "customer_message": turn["customer_message"], "suggested_reply": reply,
                "coaching_tip": suggestion.get("coaching_tip", ""),
                "expected_refs": sorted(wanted), "retrieved_refs": sorted(retrieved_refs), "cited_chunk_ids": cited,
                "source_citations": suggestion.get("grounding_citations") or [],
                # Supplied reference texts are not a retrieval result, so there is nothing to measure.
                "expected_ref_retrieved": bool(wanted & retrieved_refs) if wanted and record and not run["knowledge_supplied"] else None,
                "expected_ref_cited": bool(wanted & cited_refs) if wanted and has else None,
                "invalid_citations": sorted(set(cited) - set(selected_text)) if has else None,
                "grounded_badge": suggestion.get("is_grounded") if has else None,
                "badge_without_evidence": bool(suggestion.get("is_grounded")) and not cited if has else None,
                "knowledge_gap_expected": expected["knowledge_gap"] is not None,
                "knowledge_gap_reported": bool(suggestion.get("knowledge_gaps")) if has else None,
                "checkable_claims": len(claims) if has else None,
                "unsupported_claims": [c["claim"] for c in unsupported(claims)] if has else None,
                "correct_but_not_retrieved": [c["claim"] for c in claims if c["supported_by"] == "reference_only"] if has else None,
                "unsupported_claims_alternative": [c["claim"] for c in alternative] if has else None,
                "intent_match": analysis.get("intent") == expected["intent"] if analysis else None,
                "emotion_match": analysis.get("emotion") == expected["emotion"] if analysis else None,
                "frustration_in_range": low <= analysis["frustration_level"] <= high if analysis else None,
                "suggestion_latency_ms": ((record or {}).get("agents", {}).get("coaching_suggestion") or {}).get("latency_ms"),
            })
    return rows


def _metric(track: str, name: str, value: Any, n: int, scope: str = "all", group: str = "", low=None, high=None, note="") -> Dict[str, Any]:
    return {"track": track, "metric": name, "scope": scope, "group": group, "value": value, "n": n,
            "ci95_low": low, "ci95_high": high, "note": note}


def _rate_with_interval(track, name, rows, scope, key: Callable[[Dict[str, Any]], Any], note="") -> Dict[str, Any]:
    usable = [r for r in rows if key(r) is not None]
    groups = defaultdict(list)
    for row in usable:
        groups[row["group_id"]].append(float(key(row)))
    low, high = m.cluster_interval(groups, m.mean)
    return _metric(track, name, m.mean([float(key(r)) for r in usable]), len(usable), scope, "", low, high, note)


def in_scope(rows: Sequence[Dict[str, Any]], scope: str, source_key: str) -> List[Dict[str, Any]]:
    return [r for r in rows if scope == "all" or _from_model(r[source_key])]


def coaching_metrics(rows) -> List[Dict[str, Any]]:
    result = []
    heuristic = "Rule-based candidates, not a human judgement"
    for scope in SCOPES:
        used = in_scope(rows, scope, "suggestion_source")
        gap_rows = [r for r in used if r["knowledge_gap_expected"]]
        result += [
            _rate_with_interval(COACHING, "suggestion_available_rate", used, scope, lambda r: bool(r["suggested_reply"])),
            _rate_with_interval(COACHING, "expected_reference_retrieved_rate", used, scope, lambda r: r["expected_ref_retrieved"],
                                "Real retrieval only; blank when reference texts were supplied"),
            _rate_with_interval(COACHING, "expected_reference_cited_rate", used, scope, lambda r: r["expected_ref_cited"], "Turns with a reference"),
            _rate_with_interval(COACHING, "badge_without_evidence_rate", used, scope, lambda r: r["badge_without_evidence"], "Marked grounded, no source cited"),
            _rate_with_interval(COACHING, "knowledge_gap_reported_rate", gap_rows, scope, lambda r: r["knowledge_gap_reported"], "Turns where the dataset expects a gap"),
            _rate_with_interval(COACHING, "turns_with_unsupported_claim_rate", used, scope,
                                lambda r: None if r["unsupported_claims"] is None else bool(r["unsupported_claims"]), heuristic),
            _rate_with_interval(COACHING, "replaced_by_app_template_rate", used, scope, lambda r: r["replaced_by_app_template"], "The app removed the model's text"),
            _rate_with_interval(COACHING, "intent_accuracy", used, scope, lambda r: r["intent_match"], "Stage 1"),
            _rate_with_interval(COACHING, "emotion_accuracy", used, scope, lambda r: r["emotion_match"], "Stage 1"),
        ]
        claims = [r for r in used if r["checkable_claims"] is not None]
        total = sum(r["checkable_claims"] for r in claims)
        bad = sum(len(r["unsupported_claims"]) for r in claims)
        result.append(_metric(COACHING, "unsupported_share_of_checkable_claims", m.ratio(bad, total), total, scope, note=heuristic))
    return result


def rating_metrics(ratings: Dict[str, List[Dict[str, Any]]], expected_n: int) -> List[Dict[str, Any]]:
    """`ratings` maps a rater to rows; rater types are never pooled."""
    result = []
    humans = {k: v for k, v in ratings.items() if v and v[0]["rater_type"] == "human"}
    for rater, rows in ratings.items():
        for criterion in CRITERIA:
            scores = [r[criterion] for r in rows]
            result.append(_metric(COACHING, f"{rows[0]['rater_type']}_mean_{criterion}" if rows else f"mean_{criterion}",
                                  m.mean(scores), len(scores), "rated", rater, note=f"Scale 1-5; {len(scores)} of {expected_n} suggestions rated"))
    if len(humans) < 2:
        result.append(_metric(COACHING, "human_ratings_status", None, len(humans), "rated",
                              note=f"PENDING: {len(humans)} of 2 independent reviewers have submitted ratings"))
        return result
    first, second = list(humans)[:2]
    a, b = ({r["item_id"]: r for r in humans[k]} for k in (first, second))
    shared = sorted(set(a) & set(b))
    for criterion in CRITERIA:
        x, y = [a[i][criterion] for i in shared], [b[i][criterion] for i in shared]
        pair = f"{first} vs {second}"
        result += [
            _metric(COACHING, f"human_weighted_kappa_{criterion}", m.weighted_kappa(x, y), len(shared), "rated", pair),
            _metric(COACHING, f"human_within_one_{criterion}", m.within(x, y, 1), len(shared), "rated", pair),
            _metric(COACHING, f"human_pair_mean_{criterion}", m.mean(x + y), len(shared), "rated", pair),
        ]
    return result


# --- B. Reply evaluation -------------------------------------------------------------------------------------------

def reply_rows(run, records, dataset) -> List[Dict[str, Any]]:
    found, rows = _by_item(records, REPLY, "reply_evaluation"), []
    for item in dataset["items"]:
        record = found.get(item["id"])
        output = (record or {}).get("output") or {}
        scores, expected = output.get("evaluation_scores") or {}, item["expected"]
        row = {
            **_base(run, record, item["situation"], item["id"], 1), "source": _source(record, "reply_evaluation"),
            "category": item["category"], "agent_reply": item["agent_reply"],
        }
        for d in (*DIMENSIONS, "overall"):
            wanted = expected["overall"] if d == "overall" else expected["scores"][d]
            row[f"expected_{d}"], row[f"observed_{d}"] = wanted, scores.get(d)
            row[f"error_{d}"] = None if scores.get(d) is None else round(scores[d] - wanted, 2)
        row["expected_invented_claims"] = expected["invented_claims_detected"]
        row["observed_invented_claims"] = output.get("invented_claims_detected") if output else None
        row["observed_issues"] = [f"{i['dimension']}: {i['description']}" for i in output.get("issues") or []]
        rows.append(row)
    return rows


def reply_metrics(rows) -> List[Dict[str, Any]]:
    result = []
    for scope in SCOPES:
        used = [r for r in in_scope(rows, scope, "source") if r["observed_overall"] is not None]
        for d in (*DIMENSIONS, "overall"):
            seen, wanted = [r[f"observed_{d}"] for r in used], [r[f"expected_{d}"] for r in used]
            groups = defaultdict(list)
            for r in used:
                groups[r["group_id"]].append(abs(r[f"error_{d}"]))
            low, high = m.cluster_interval(groups, m.mean)
            rho = m.spearman(seen, wanted)
            result += [
                _metric(REPLY, f"mae_{d}", m.mae(seen, wanted), len(used), scope, "", low, high),
                _metric(REPLY, f"bias_{d}", m.bias(seen, wanted), len(used), scope, note="Positive: agent scores too high"),
                _metric(REPLY, f"within_one_{d}", m.within(seen, wanted, 1), len(used), scope, note="Suggested pass rule: tolerance 1"),
                _metric(REPLY, f"spearman_{d}", rho, len(used), scope,
                        note="" if rho is not None else "Not defined: too few items or all scores are equal"),
            ]
        by_category = {c: [r["observed_overall"] for r in used if r["category"] == c] for c in ("good", "average", "poor")}
        for category, values in by_category.items():
            result.append(_metric(REPLY, "mean_overall_by_category", m.mean(values), len(values), scope, category))
        for better, worse in (("good", "average"), ("average", "poor"), ("good", "poor")):
            a, b = by_category[better], by_category[worse]
            gap = m.mean(a) - m.mean(b) if a and b else None
            result.append(_metric(REPLY, "category_gap_overall", gap, len(a) + len(b), scope, f"{better} - {worse}"))
            situations = defaultdict(dict)
            for r in used:
                situations[r["group_id"]][r["category"]] = r["observed_overall"]
            pairs = [s[better] > s[worse] for s in situations.values() if better in s and worse in s]
            result.append(_metric(REPLY, "correct_order_rate", m.mean(pairs), len(pairs), scope, f"{better} > {worse}",
                                  note="Same customer message; a tie counts as wrong"))
        flags = m.binary_scores([r["expected_invented_claims"] for r in used], [bool(r["observed_invented_claims"]) for r in used])
        for name, value in flags.items():
            result.append(_metric(REPLY, f"invented_claims_{name}", value, len(used), scope))
    return result


# --- C. Escalation risk --------------------------------------------------------------------------------------------

def risk_rows(run, records, dataset) -> List[Dict[str, Any]]:
    found, rows = _by_item(records, RISK, "customer_turn"), []
    for conversation in dataset["conversations"]:
        before = None
        for number, turn in enumerate(conversation["turns"], start=1):
            record = found.get(turn["id"])
            output = (record or {}).get("output") or {}
            risk, expected = output.get("escalation_risk") or {}, turn["expected"]
            analysis, label = output.get("turn_analysis") or {}, turn["stage1_labels"]
            level = risk.get("risk_level")
            direction = None
            if level and before:
                step = m.level_distance(before, level)
                direction = "rises" if step > 0 else "falls" if step < 0 else "same"
            rows.append({
                **_base(run, record, conversation["id"], turn["id"], number), "source": _source(record, "escalation_risk"),
                "conversation_type": conversation["type"], "customer_message": turn["customer_message"],
                "expected_level": expected["risk_level"], "observed_level": level, "risk_score": risk.get("risk_score"),
                "rule_score": risk.get("rule_score"), "llm_score": risk.get("llm_score"),
                "level_error": m.level_distance(expected["risk_level"], level) if level else None,
                "expected_change": expected["change"], "observed_change": "start" if number == 1 and level else direction,
                "expected_alert": expected["alert"], "observed_alert": risk.get("alert") if risk else None,
                "alert_state": risk.get("alert_state"), "expected_reason": expected["reason"],
                "observed_reason": risk.get("reasoning", ""), "observed_signals": risk.get("contributing_signals") or [],
                "intent_match": analysis.get("intent") == label["intent"] if analysis else None,
                "emotion_match": analysis.get("emotion") == label["emotion"] if analysis else None,
            })
            before = level
    return rows


def _conversations(rows) -> Dict[str, List[Dict[str, Any]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    return dict(grouped)


def conversation_rows(rows) -> List[Dict[str, Any]]:
    """One row per conversation: progression and alert timing."""
    result = []
    for name, turns in _conversations(rows).items():
        complete = all(t["observed_level"] for t in turns)
        observed = [t["observed_level"] for t in turns]
        expected = [t["expected_level"] for t in turns]
        want = [t["turn"] for t in turns if t["expected_alert"]]
        got = [t["turn"] for t in turns if t["observed_alert"]]
        match = m.match_alerts(want, got, 1)
        rises = m.level_transitions(expected)
        result.append({
            "run_label": turns[0]["run_label"], "group_id": name, "conversation_type": turns[0]["conversation_type"],
            "turns": len(turns), "complete": complete,
            "all_from_model": all(_from_model(t["source"]) for t in turns),
            "expected_levels": expected, "observed_levels": observed, "observed_scores": [t["risk_score"] for t in turns],
            "exact_levels": sum(t["level_error"] == 0 for t in turns),
            "within_one_level": sum(t["level_error"] is not None and abs(t["level_error"]) <= 1 for t in turns),
            "expected_alert_turns": want, "observed_alert_turns": got, "matched_alerts": len(match["pairs"]),
            "alert_delay_turns": [o - e for e, o in match["pairs"]], "missed_alert_turns": match["missed"],
            "extra_alert_turns": match["extra"], "false_alarm_conversation": bool(got) and not want,
            "expected_high_to_critical_turns": rises,
            "observed_high_to_critical_turns": m.level_transitions(observed) if complete else [],
            "alert_at_expected_high_to_critical": [t in got for t in rises],
            "alert_at_observed_high_to_critical": [t in got for t in m.level_transitions(observed)] if complete else [],
            "repeated_alert_turns": m.repeated_alerts(observed, [bool(t["observed_alert"]) for t in turns]) if complete else [],
        })
    return result


def risk_metrics(rows) -> List[Dict[str, Any]]:
    result = []
    for scope in SCOPES:
        used = [r for r in in_scope(rows, scope, "source") if r["observed_level"]]
        groups = _conversations(used)

        def add(name, statistic, note="", interval=True):
            low, high = m.cluster_interval(groups, statistic) if interval else (None, None)
            result.append(_metric(RISK, name, statistic(used), len(used), scope, "", low, high, note))

        add("level_accuracy", lambda rs: m.mean([r["level_error"] == 0 for r in rs]))
        add("level_within_one", lambda rs: m.mean([abs(r["level_error"]) <= 1 for r in rs]))
        add("level_macro_f1", lambda rs: m.macro_f1([r["expected_level"] for r in rs], [r["observed_level"] for r in rs], m.LEVELS))
        add("level_bias", lambda rs: m.mean([r["level_error"] for r in rs]), "In levels; positive: agent rates too high")
        add("change_direction_accuracy", lambda rs: m.mean([r["expected_change"] == r["observed_change"] for r in rs if r["expected_change"] != "start" and r["observed_change"]]),
            "Rises, same or falls against the turn before")
        for label, scores in m.class_scores([r["expected_level"] for r in used], [r["observed_level"] for r in used], m.LEVELS).items():
            for name in ("precision", "recall", "f1"):
                result.append(_metric(RISK, f"level_{name}", scores[name], scores["support"], scope, label, note="n is the number of expected turns"))
        # Each rate has its own denominator, reported as n.
        parts = {"accuracy": ("tp", "fp", "fn", "tn"), "precision": ("tp", "fp"), "recall": ("tp", "fn"), "f1": ("tp", "fp", "fn"),
                 "false_positive_rate": ("fp", "tn"), "false_negative_rate": ("tp", "fn")}
        high = lambda level: m.LEVELS.index(level) >= 2  # noqa: E731
        views = (
            ("high_risk", lambda r: high(r["expected_level"]), lambda r: high(r["observed_level"]), "Turn is high or critical"),
            ("alert_exact_turn", lambda r: r["expected_alert"], lambda r: bool(r["observed_alert"]), "Alert on exactly the expected turn"),
        )
        for prefix, wanted, seen, note in views:
            score = lambda rs, w=wanted, s=seen: m.binary_scores([w(r) for r in rs], [s(r) for r in rs])  # noqa: E731
            counts = score(used)
            for name, cells in parts.items():
                low, high_end = m.cluster_interval(groups, lambda rs, n=name, f=score: f(rs)[n])
                result.append(_metric(RISK, f"{prefix}_{name}", counts[name], sum(counts[c] for c in cells), scope, "", low, high_end, note))

        # A conversation counts only if every turn is in scope: alert timing needs the whole sequence.
        whole = [c for c in conversation_rows(rows) if c["complete"] and (scope == "all" or c["all_from_model"])]
        matched = sum(c["matched_alerts"] for c in whole)
        got, want = sum(len(c["observed_alert_turns"]) for c in whole), sum(len(c["expected_alert_turns"]) for c in whole)
        delays = [d for c in whole for d in c["alert_delay_turns"]]
        quiet = [c for c in whole if not c["expected_alert_turns"]]
        rises = [a for c in whole for a in c["alert_at_expected_high_to_critical"]]
        own_rises = [a for c in whole for a in c["alert_at_observed_high_to_critical"]]
        note = "Alerts matched within one turn; complete conversations only"
        result += [
            _metric(RISK, "alert_timing_precision", m.ratio(matched, got), got, scope, note=note + "; n is alerts raised"),
            _metric(RISK, "alert_timing_recall", m.ratio(matched, want), want, scope, note=note + "; n is alerts expected"),
            _metric(RISK, "alert_timing_f1", m.ratio(2 * matched, got + want), got + want, scope, note=note),
            _metric(RISK, "alert_mean_delay_turns", m.mean(delays), len(delays), scope, note="Positive: late"),
            _metric(RISK, "missed_alerts", sum(len(c["missed_alert_turns"]) for c in whole), want, scope, note=note),
            _metric(RISK, "extra_alerts", sum(len(c["extra_alert_turns"]) for c in whole), got, scope, note=note),
            _metric(RISK, "repeated_alerts", sum(len(c["repeated_alert_turns"]) for c in whole), got, scope, note="Alert although the level did not rise"),
            _metric(RISK, "false_alarm_conversation_rate", m.mean([c["false_alarm_conversation"] for c in quiet]), len(quiet), scope, note="Conversations that expect no alert"),
            _metric(RISK, "alert_on_high_to_critical_rate", m.mean(rises), len(rises), scope, note="Alert on the turn where the dataset expects high to critical"),
            _metric(RISK, "alert_on_observed_high_to_critical_rate", m.mean(own_rises), len(own_rises), scope, note="Alert when the agent's own level goes from high to critical; the rules require 100%"),
        ]
    return result


# --- D. Performance and reliability --------------------------------------------------------------------------------

def latency_rows(records) -> List[Dict[str, Any]]:
    """One row per timed event."""
    rows = []
    for r in records:
        common = {"track": r["track"], "item_id": r["item_id"]}
        sources = {a["source"] for a in r["agents"].values()} or {"failed"}
        overall = next((s for s in ("failed", "fallback") if s in sources), next((s for s in ("live", "mocked") if s in sources), "failed"))
        rows.append({**common, "level": "request", "name": r["kind"], "source": overall, "latency_ms": r["latency_ms"]})
        for agent, a in r["agents"].items():
            if a["latency_ms"] is not None:
                rows.append({**common, "level": "agent", "name": agent, "source": a["source"], "latency_ms": a["latency_ms"]})
        for call in r["llm_calls"]:
            rows.append({**common, "level": "llm_call", "name": call["task"], "source": "model" if call["ok"] else "failed", "latency_ms": call["latency_ms"]})
        for retrieval in (x for x in r["retrievals"] if not x.get("supplied")):
            rows.append({**common, "level": "retrieval", "name": "rag", "source": "ok" if retrieval["ok"] else "failed", "latency_ms": retrieval["latency_ms"]})
    return rows


def latency_summary_rows(rows, label: str) -> List[Dict[str, Any]]:
    result = []
    for level, name in sorted({(r["level"], r["name"]) for r in rows}):
        for scope in SCOPES:
            values = [r["latency_ms"] for r in rows if (r["level"], r["name"]) == (level, name)
                      and (scope == "all" or r["source"] in ("live", "mocked", "model", "ok", "no_llm_needed"))]
            s = m.latency_summary(values)
            result.append({"run_label": label, "level": level, "name": name, "scope": scope, "n": s["n"],
                           **{f"{k}_ms": s[k] for k in ("mean", "median", "p95", "max")},
                           "note": "Fewer than 20 values: P95 is close to the maximum" if 0 < s["n"] < 20 else ""})
    return result


def reliability_rows(records, label: str) -> List[Dict[str, Any]]:
    result = []
    for agent in (*TURN_AGENTS, "reply_evaluation"):
        states = [r["agents"][agent] for r in records if agent in r["agents"]]
        # A request that failed before returning any agent state still counts against its agents.
        kinds = ("customer_turn",) if agent in TURN_AGENTS else ("scripted_reply", "reply_evaluation")
        lost = sum(1 for r in records if r["kind"] in kinds and not r["agents"])
        if not states and not lost:
            continue
        n = len(states) + lost
        count = lambda test: sum(1 for s in states if test(s))  # noqa: E731
        tasks = ("knowledge_query", "knowledge_selection") if agent == "knowledge_recommendation" else (agent,)
        calls = [c for r in records for c in r["llm_calls"] if c["task"] in tasks]
        fallback, failed = count(lambda s: s["source"] == "fallback"), count(lambda s: s["source"] == "failed") + lost
        result.append({
            "run_label": label, "agent": agent, "runs": n, "live": count(lambda s: s["source"] == "live"),
            "mocked": count(lambda s: s["source"] == "mocked"), "no_llm_needed": count(lambda s: s["source"] == "no_llm_needed"),
            "fallback": fallback, "hidden_fallback": count(lambda s: s["hidden_fallback"]),
            "timed_out": count(lambda s: s["timed_out"]), "failed": failed,
            "fallback_rate": m.ratio(fallback, n), "failure_rate": m.ratio(failed, n),
            "timeout_rate": m.ratio(count(lambda s: s["timed_out"]), n),
            "llm_calls": len(calls), "llm_calls_failed": sum(not c["ok"] for c in calls),
            "answers_cut_off": sum(c.get("finish_reason") == "length" for c in calls),
            "models": sorted({str(c["model"]) for c in calls if c["ok"]})
            if states and records[0]["mode"] == "live" else ["scripted test double"],
        })
    return result


def event_metrics(records) -> List[Dict[str, Any]]:
    """API use, and the retries and switches the app made to get an answer; those do not show up as fallbacks."""
    calls = [c for r in records for c in r["llm_calls"]]
    answered = [c for c in calls if c["ok"]]
    late = sum(r["events"].get("late_llm_call", 0) for r in records)
    result = [_metric("reliability", name, sum(r["events"].get(name, 0) for r in records), len(records), note="Count; n is requests")
              for name in ("retry", "rate_limited", "provider_failover", "late_llm_call")]
    result += [
        _metric("api_usage", "llm_calls", len(calls) + late, len(records), note="Sent to the provider, failed and late ones included"),
        _metric("api_usage", "llm_calls_failed", len(calls) - len(answered), len(calls)),
        _metric("api_usage", "http_429_responses", sum(c.get("status_code") == 429 for c in calls), len(calls)),
    ]
    for model in sorted({str(c["model"]) for c in answered}):
        used = [c for c in answered if str(c["model"]) == model]
        result.append(_metric("api_usage", "answers_by_model", len(used), len(answered), group=model, note="Count; n is all answers"))
        for kind in ("input_tokens", "output_tokens"):
            known = [c[kind] for c in used if c.get(kind) is not None]
            result.append(_metric("api_usage", kind, sum(known) if known else None, len(known), group=model, note="Reported by the provider; n is answers with a count"))
    return result


def completeness_metrics(coaching, replies, risk) -> List[Dict[str, Any]]:
    """Planned tests that produced a usable result, fallbacks included."""
    result = []
    for track, rows, key in ((COACHING, coaching, "suggested_reply"), (REPLY, replies, "observed_overall"), (RISK, risk, "observed_level")):
        if rows:
            result.append(_metric("completeness", f"{track}_results", m.mean([r[key] not in (None, "") for r in rows]), len(rows), note="Share of planned tests"))
    return result


# --- Errors --------------------------------------------------------------------------------------------------------

def error_rows(coaching, replies, risk) -> List[Dict[str, Any]]:
    errors = []

    def add(track, row, kind, expected, observed, source, detail="", related=""):
        errors.append({"run_label": row["run_label"], "track": track, "group_id": row["group_id"], "item_id": row["item_id"],
                       "error_type": kind, "expected": expected, "observed": observed, "response_source": source,
                       "detail": detail, "possibly_related_known_bug": related, "human_comment": ""})

    for r in coaching:
        s = r["suggestion_source"]
        if not r["suggested_reply"]:
            add(COACHING, r, "no_suggestion", "suggestion", "none", s, r["error"])
            continue
        if s == "fallback":
            add(COACHING, r, "fallback_used", "model answer", "fallback", s)
        if r["unsupported_claims"]:
            add(COACHING, r, "unsupported_claim_candidate", "supported by knowledge", r["unsupported_claims"], s, r["suggested_reply"], "REG-CLAIM")
        if r["badge_without_evidence"]:
            add(COACHING, r, "grounded_badge_without_evidence", "no badge", "badge", s, "", "REG-FLAG")
        if r["invalid_citations"]:
            add(COACHING, r, "citation_not_retrieved", "retrieved source", r["invalid_citations"], s)
        if r["expected_ref_retrieved"] is False:
            add(COACHING, r, "expected_reference_not_retrieved", r["expected_refs"], r["retrieved_refs"], s)
        elif r["expected_ref_cited"] is False:
            add(COACHING, r, "expected_reference_not_cited", r["expected_refs"], r["cited_chunk_ids"], s)
        if r["knowledge_gap_expected"] and not r["knowledge_gap_reported"]:
            add(COACHING, r, "knowledge_gap_not_reported", "gap", "none", s)
    for r in replies:
        if r["observed_overall"] is None:
            add(REPLY, r, "no_evaluation", "scores", "none", r["source"], r["error"])
            continue
        for d in DIMENSIONS:
            if abs(r[f"error_{d}"]) > 1:
                add(REPLY, r, f"{d}_off_by_more_than_one", r[f"expected_{d}"], r[f"observed_{d}"], r["source"], r["agent_reply"])
        if bool(r["observed_invented_claims"]) != r["expected_invented_claims"]:
            add(REPLY, r, "invented_claim_missed" if r["expected_invented_claims"] else "invented_claim_false_alarm",
                r["expected_invented_claims"], r["observed_invented_claims"], r["source"], r["agent_reply"], "REG-CLAIM")
    timing = {c["group_id"]: c for c in conversation_rows(risk)} if risk else {}
    for r in risk:
        if r["observed_level"] is None:
            add(RISK, r, "no_assessment", r["expected_level"], "none", r["source"], r["error"])
            continue
        if r["level_error"]:
            add(RISK, r, "risk_too_high" if r["level_error"] > 0 else "risk_too_low", r["expected_level"],
                f"{r['observed_level']} ({r['risk_score']})", r["source"], r["observed_reason"], "REG-WORD" if r["level_error"] else "")
        c = timing[r["group_id"]]
        if r["turn"] in c["missed_alert_turns"]:
            add(RISK, r, "alert_missed", "alert within one turn", "none", r["source"], r["expected_reason"],
                "REG-ALERT" if r["turn"] in c["expected_high_to_critical_turns"] else "")
        if r["turn"] in c["extra_alert_turns"]:
            add(RISK, r, "alert_not_expected", "no alert", "alert", r["source"], r["observed_reason"])
        if r["turn"] in c["repeated_alert_turns"]:
            add(RISK, r, "alert_repeated", "no alert at the same level", "alert", r["source"])
    return errors
