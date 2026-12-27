#!/usr/bin/env python3
"""Check the Milestone 3 datasets offline: structure, coverage and internal consistency.

    python3 tests/evals/milestone3/validate_datasets.py

It uses only the standard library and runs no agent, so it cannot tell whether a label is right.
"""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
INTENTS = {
    "billing_issue", "refund_request", "refund_status", "delivery_delay", "technical_problem",
    "account_access", "cancellation", "complaint", "general_inquiry", "other",
}
EMOTIONS = {"calm", "confused", "worried", "frustrated", "angry", "satisfied"}
TRENDS = {"improving", "stable", "declining"}
DIMENSIONS = ("tone", "empathy", "clarity", "accuracy")
LEVELS = ["low", "medium", "high", "critical"]
CRITERIA = {"relevance", "grounding", "tone_fit", "actionability"}
REGRESSION_AREAS = {
    "alert_on_level_increase", "reply_evaluation_reaches_next_risk_score", "grounding_flag", "unsupported_claims",
    "invalid_replay_transcript", "no_stray_session_after_rejection", "escalation_keywords",
}


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def expected_alerts(levels: list) -> list:
    """Alert rules of guide section 5.5, written independently of the application code."""
    alerts, previous = [], 0
    for level in map(LEVELS.index, levels):
        alerts.append(level >= 2 and level > previous)
        previous = level
    return alerts


class Checker:
    def __init__(self) -> None:
        self.errors = []
        self.ids = Counter()

    def check(self, ok: bool, where: str, message: str) -> None:
        if not ok:
            self.errors.append(f"{where}: {message}")

    def labels(self, where: str, intent: str, emotion: str) -> None:
        self.check(intent in INTENTS, where, f"unknown intent {intent}")
        self.check(emotion in EMOTIONS, where, f"unknown emotion {emotion}")

    def ratings_are_empty(self, dataset: dict) -> None:
        ratings = dataset["human_ratings"]
        self.check(len(ratings) >= 2, dataset["dataset_id"], "needs room for two reviewers")
        for row in ratings:
            self.check(
                bool(row["reviewer_id"]) == bool(row["ratings"]), dataset["dataset_id"],
                "ratings and reviewer_id must be filled in together",
            )


def check_coaching(c: Checker, data: dict, kb: dict) -> dict:
    c.check(set(data["rubric"]) == CRITERIA, "M3-COACH", "rubric must have the four guide criteria")
    for name, item in data["rubric"].items():
        c.check(list(item["anchors"]) == list("12345"), name, "rubric needs anchors 1 to 5")
    c.check(len(data["scenarios"]) >= 3, "M3-COACH", "needs at least 3 scenarios")
    tags = Counter()
    for scenario in data["scenarios"]:
        c.ids[scenario["id"]] += 1
        c.check(len(scenario["turns"]) >= 5, scenario["id"], "needs at least 5 turns")
        for turn in scenario["turns"]:
            where, exp = turn["id"], turn["expected"]
            c.ids[where] += 1
            tags.update(turn["difficulty_tags"])
            c.labels(where, exp["intent"], exp["emotion"])
            low, high = exp["frustration_range"]
            c.check(0 <= low <= high <= 10, where, "bad frustration_range")
            c.check(all(ref in kb for ref in exp["kb_refs"]), where, "unknown kb_refs")
            c.check(bool(exp["kb_refs"] or exp["knowledge_gap"]), where, "needs kb_refs or a knowledge_gap")
            c.check(bool(exp["must_do"] and exp["must_not_do"] and exp["tone"]), where, "missing expected behaviour")
            last = turn is scenario["turns"][-1]
            c.check(last or bool(turn["scripted_agent_reply"]), where, "missing scripted_agent_reply")
            c.check("missing_knowledge" not in turn["difficulty_tags"] or bool(exp["knowledge_gap"]),
                    where, "missing_knowledge needs a knowledge_gap")
    for tag in ("angry_customer", "ambiguous_request", "missing_knowledge", "repeated_complaint"):
        c.check(tags[tag] > 0, "M3-COACH", f"no turn covers {tag}")
    c.ratings_are_empty(data)
    turns = sum(len(s["turns"]) for s in data["scenarios"])
    return {"scenarios": len(data["scenarios"]), "customer turns": turns, **{t: n for t, n in sorted(tags.items())}}


def check_replies(c: Checker, data: dict, kb: dict) -> dict:
    categories, by_situation = Counter(), {}
    for item in data["items"]:
        where, exp = item["id"], item["expected"]
        c.ids[where] += 1
        categories[item["category"]] += 1
        by_situation.setdefault(item["situation"], {})[item["category"]] = exp
        c.labels(where, item["context"]["intent"], item["context"]["emotion"])
        c.check(bool(item["kb_refs"]) and all(ref in kb for ref in item["kb_refs"]), where, "bad kb_refs")
        scores = [exp["scores"][d] for d in DIMENSIONS]
        c.check(all(isinstance(s, int) and 1 <= s <= 5 for s in scores), where, "scores must be integers from 1 to 5")
        c.check(exp["overall"] == round(sum(scores) / 4, 2), where, "overall is not the mean")
        c.check(set(exp["justification"]) == set(DIMENSIONS) and all(exp["justification"].values()), where,
                "needs a justification for every dimension")
        c.check(set(exp["issue_dimensions"]) <= {*DIMENSIONS, "policy_grounding"}, where, "unknown issue dimension")
        c.check(not exp["invented_claims_detected"] or exp["scores"]["accuracy"] <= 2, where,
                "invented claims need accuracy 2 or lower")
        if min(scores) >= 4:
            rule = "good"
        elif exp["overall"] <= 2.5 or exp["scores"]["accuracy"] == 1:
            rule = "poor"
        else:
            rule = "average"
        c.check(rule == item["category"], where, f"category is {item['category']}, rules give {rule}")
    c.check(len(data["items"]) >= 15, "M3-REPLY", "needs at least 15 replies")
    c.check(len(set(categories.values())) == 1 and len(categories) == 3, "M3-REPLY", f"not balanced: {dict(categories)}")
    for name, group in by_situation.items():
        c.check(set(group) == {"good", "average", "poor"}, name, "needs one reply per category")
        if len(group) == 3:
            c.check(group["good"]["overall"] > group["average"]["overall"], name, "good must score above average")
            c.check(group["poor"]["scores"]["accuracy"] == min(g["scores"]["accuracy"] for g in group.values()), name,
                    "poor must have the lowest accuracy")
    c.check(any(i["expected"]["invented_claims_detected"] for i in data["items"]), "M3-REPLY", "no misleading promises")
    c.ratings_are_empty(data)
    return {"replies": len(data["items"]), **dict(categories)}


def check_risk(c: Checker, data: dict) -> dict:
    types, tags, turns = Counter(), Counter(), 0
    c.check(data["alert_threshold"] == data["risk_levels"]["high"][0], "M3-RISK", "threshold must be the start of high")
    for conversation in data["conversations"]:
        where = conversation["id"]
        c.ids[where] += 1
        types[conversation["type"]] += 1
        tags.update(conversation["tags"])
        rows = conversation["turns"]
        turns += len(rows)
        for number, turn in enumerate(rows):
            c.ids[turn["id"]] += 1
            stage1 = turn["stage1_labels"]
            c.labels(turn["id"], stage1["intent"], stage1["emotion"])
            c.check(stage1["satisfaction_trend"] in TRENDS and 0 <= stage1["frustration_level"] <= 10, turn["id"], "bad labels")
            c.check(number == len(rows) - 1 or bool(turn["scripted_agent_reply"]), turn["id"], "missing scripted_agent_reply")
        levels = [t["expected"]["risk_level"] for t in rows]
        alerts = [t["expected"]["alert"] for t in rows]
        c.check(alerts == expected_alerts(levels), where, f"alerts {alerts} do not follow the alert rules for {levels}")
        ranks = [LEVELS.index(level) for level in levels]
        changes = ["start"] + [("falls", "same", "rises")[(b > a) - (b < a) + 1] for a, b in zip(ranks, ranks[1:])]
        c.check([t["expected"]["change"] for t in rows] == changes, where, "change does not match the levels")
        shape_ok = {
            "escalating": ranks[-1] > ranks[0] and ranks[-1] >= 2 and any(alerts),
            "calming": ranks[-1] < ranks[0] and ranks[-1] == 0,
            "steady_unresolved": len(set(ranks)) == 1 and not any(alerts),
            "false_positive_check": set(ranks) == {0},
            "missed_escalation_check": ranks[-1] >= 2 and alerts[-1],
        }[conversation["type"]]
        c.check(shape_ok, where, f"levels {levels} do not fit type {conversation['type']}")
    c.check(sum(types.values()) >= 6, "M3-RISK", "needs at least 6 conversations")
    for kind in ("escalating", "calming", "steady_unresolved"):
        c.check(types[kind] >= 2, "M3-RISK", f"needs 2 {kind} conversations")
    for tag in ("high_to_critical", "repeated_complaint", "explicit_escalation", "false_positive"):
        c.check(tags[tag] > 0, "M3-RISK", f"no conversation covers {tag}")
    c.ratings_are_empty(data)
    return {"conversations": sum(types.values()), "customer turns": turns, **dict(types)}


def check_regression(c: Checker, data: dict) -> dict:
    areas = {group["area"]: group["cases"] for group in data["groups"]}
    c.check(set(areas) == REGRESSION_AREAS, "M3-REGRESSION", f"areas differ: {set(areas) ^ REGRESSION_AREAS}")
    for group in data["groups"]:
        c.check(bool(group["requirement"]), group["area"], "needs a requirement")
        c.check({case["control"] for case in group["cases"]} == {True, False}, group["area"], "needs bug and control cases")
        for case in group["cases"]:
            c.ids[case["id"]] += 1
            c.check(bool(case["input"] and case["expected"]), case["id"], "needs input and expected")
    for case in areas.get("alert_on_level_increase", []):
        levels = ["critical" if s >= 90 else "high" if s >= 70 else "medium" if s >= 40 else "low" for s in case["input"]["risk_scores"]]
        c.check(case["expected"]["alerts"] == expected_alerts(levels), case["id"], "alerts do not follow the alert rules")
    cases = [case for group in areas.values() for case in group]
    return {"cases": len(cases), "bug cases": sum(not x["control"] for x in cases), "controls": sum(x["control"] for x in cases)}


def validate() -> tuple:
    c = Checker()
    kb = load("kb_references.json")["entries"]
    coaching, replies = load("coaching_suggestion_dataset.json"), load("reply_evaluation_dataset.json")
    sizes = {
        "knowledge references": {"entries": len(kb)},
        "A. coaching suggestions": check_coaching(c, coaching, kb),
        "B. reply evaluation": check_replies(c, replies, kb),
        "C. escalation risk": check_risk(c, load("escalation_risk_dataset.json")),
        "D. regression cases": check_regression(c, load("regression_cases.json")),
    }
    for name, count in c.ids.items():
        c.check(count == 1, name, "ID is not unique")
    return c.errors, sizes, len(c.ids)


if __name__ == "__main__":
    problems, dataset_sizes, id_count = validate()
    for title, counts in dataset_sizes.items():
        print(f"{title}: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items()))
    print(f"unique IDs: {id_count}")
    for problem in problems:
        print(f"ERROR {problem}", file=sys.stderr)
    print("INVALID" if problems else "VALID")
    sys.exit(bool(problems))
