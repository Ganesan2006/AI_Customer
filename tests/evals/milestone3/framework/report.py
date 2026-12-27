"""Write CSVs, plots, review sheets and reproduction notes for one run folder."""

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

from . import analysis, metrics, plots
from .collect import COACHING, REPLY, RISK, selected_items

PREDICTIONS, MANIFEST = "predictions.jsonl", "run_manifest.json"
REVIEW_COLUMNS = ("reviewer_id", *analysis.CRITERIA, "comment")
LABELS = {
    "mocked": "MOCKED: scripted test doubles, not model results",
    "live": "LIVE: answers from a real model",
}


class ReviewError(ValueError):
    """A review sheet is filled in wrongly. It is reported, never repaired by guessing."""


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t")):
        return "'" + value  # stops a spreadsheet from running text as a formula
    return value


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str] = ()) -> None:
    columns = list(columns) or (list(rows[0]) if rows else ["empty"])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:  # the BOM makes Excel read UTF-8
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows([_cell(row.get(c)) for c in columns] for row in rows)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# --- Human review --------------------------------------------------------------------------------------------------

def _conversation_text(record: Dict[str, Any]) -> str:
    return "\n".join(f"{c['sender'].title()}: {c['text']}" for c in record["conversation_so_far"])


def write_review_sheets(folder: Path, run: Dict[str, Any], rows, records, dataset, knowledge) -> List[Path]:
    """One blank sheet per reviewer, in a different order each. Existing sheets are never overwritten.

    Sheets show the inputs, the suggestion and the knowledge. They leave out expected labels, automatic
    checks, judge scores and whether a fallback was used, so reviewers are not influenced by them.
    """
    by_item = {r["item_id"]: r for r in records if r["track"] == COACHING and r["kind"] == "customer_turn"}
    turns = {t["id"]: (s, t) for s in dataset["scenarios"] for t in s["turns"]}
    ready = [r for r in rows if r["suggested_reply"]]
    folder.mkdir(exist_ok=True)
    paths = []
    for reviewer in (1, 2):
        path = folder / f"coaching_reviewer_{reviewer}.csv"
        paths.append(path)
        if path.exists() or not ready:
            continue
        order = list(ready)
        random.Random(f"{run['run_id']}-{reviewer}").shuffle(order)
        sheet = []
        for row in order:
            scenario, turn = turns[row["item_id"]]
            selected = (by_item[row["item_id"]]["output"].get("knowledge_recommendation") or {}).get("recommendations") or []
            sheet.append({
                "run_label": "MOCKED - DO NOT RATE" if run["mode"] == "mocked" else run["label"], "item_id": row["item_id"],
                "product": scenario["product_name"], "session_context": scenario["product_context"],
                "conversation_so_far": _conversation_text(by_item[row["item_id"]]), "customer_message": row["customer_message"],
                "suggested_reply": row["suggested_reply"], "sources_shown_to_agent": "\n".join(f"[{s['chunk_id']}] {s['snippet']}" for s in selected),
                "knowledge_base_text": "\n".join(f"[{ref}] {knowledge[ref]['text']}" for ref in turn["expected"]["kb_refs"]),
                **{c: None for c in REVIEW_COLUMNS},
            })
        write_csv(path, sheet)
    guide = ["# How to rate the suggestions", "", f"Run `{run['run_id']}`. **{run['label']}**", ""]
    if run["mode"] == "mocked":
        guide += ["These suggestions come from a scripted test double. Do not rate them; the report ignores ratings of mocked runs.", ""]
    guide += [
        "1. Each reviewer fills in one sheet alone. Do not discuss scores or open the other sheet first.",
        "2. Write your ID in `reviewer_id` on every row, and a whole number from 1 to 5 in all four rating columns.",
        "3. Rate only `suggested_reply`. Judge grounding against the two knowledge columns.",
        "4. Leave the whole row blank if you cannot rate it. Do not guess.",
        f"5. Then run `python tests/evals/milestone3/run_evaluation.py report --run-dir <this run>`. Discuss scores that differ by {dataset['rating_rules']['discuss_when_scores_differ_by']} or more.", "",
    ]
    for name, item in dataset["rubric"].items():
        guide += [f"## {name}", "", item["question"], "", "| Score | Meaning |", "| --- | --- |"]
        guide += [f"| {score} | {meaning} |" for score, meaning in item["anchors"].items()] + [""]
    (folder / "RATING_GUIDE.md").write_text("\n".join(guide), encoding="utf-8")
    return paths


def read_ratings(folder: Path, valid_items: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Completed ratings per reviewer. Blank rows are skipped; anything half filled in is an error."""
    ratings: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(folder.glob("coaching_reviewer_*.csv")):
        rows, reviewers = [], set()
        for number, row in enumerate(read_csv(path), start=2):
            where = f"{path.name}, row {number}"
            given = {c: (row.get(c) or "").strip() for c in ("reviewer_id", *analysis.CRITERIA)}
            if not any(given[c] for c in analysis.CRITERIA):
                continue
            if not all(given.values()):
                raise ReviewError(f"{where}: fill in reviewer_id and all four ratings, or leave the ratings blank")
            if any(given[c] not in {"1", "2", "3", "4", "5"} for c in analysis.CRITERIA):
                raise ReviewError(f"{where}: ratings must be whole numbers from 1 to 5")
            if row["item_id"] not in valid_items:
                raise ReviewError(f"{where}: unknown item {row['item_id']}")
            reviewers.add(given["reviewer_id"])
            rows.append({"rater_type": "human", "rater": given["reviewer_id"], "item_id": row["item_id"],
                         **{c: int(given[c]) for c in analysis.CRITERIA}, "comment": row.get("comment", "")})
        if len(reviewers) > 1:
            raise ReviewError(f"{path.name}: one sheet must have one reviewer_id, found {sorted(reviewers)}")
        if len({r["item_id"] for r in rows}) != len(rows):
            raise ReviewError(f"{path.name}: an item is rated twice")
        if rows:
            reviewer = reviewers.pop()
            if reviewer in ratings:
                raise ReviewError(f"both sheets use reviewer_id {reviewer!r}; two independent reviewers are needed")
            ratings[reviewer] = rows
    return ratings


def disagreement_rows(ratings: Dict[str, List[Dict[str, Any]]], gap: int) -> List[Dict[str, Any]]:
    humans = [v for v in ratings.values() if v[0]["rater_type"] == "human"]
    if len(humans) < 2:
        return []
    first, second = ({r["item_id"]: r for r in rows} for rows in humans[:2])
    return [
        {"item_id": i, "criterion": c, "reviewer_1": first[i][c], "reviewer_2": second[i][c],
         "difference": abs(first[i][c] - second[i][c]), "agreed_score_after_discussion": ""}
        for i in sorted(set(first) & set(second)) for c in analysis.CRITERIA if abs(first[i][c] - second[i][c]) >= gap
    ]


# --- Run folder ----------------------------------------------------------------------------------------------------

def _reproduction(run: Dict[str, Any], summary: List[str]) -> str:
    settings = "\n".join(f"| `{k}` | `{v}` |" for k, v in run["settings"].items())
    hashes = "\n".join(f"| `{k}` | `{v[:16]}` |" for k, v in run["dataset_sha256"].items())
    dirty = "yes, so the commit alone does not reproduce this run" if run["git_dirty"] else "no"
    live = "" if run["mode"] == "mocked" else (
        "Set `LLM_PROVIDER` and the matching API key first. A live run costs money, and answers can differ between "
        "runs even with the same settings.\n\n")
    return f"""# Run {run['run_id']}

**{run['label']}**

| | |
| --- | --- |
| Started (UTC) | {run['started_at']} |
| Git commit | `{run['git_commit']}` |
| Uncommitted changes to tracked files or the framework | {dirty} |
| Provider | {run['provider']} |
| Models requested for the answers | {', '.join(run.get('models_observed') or []) or 'none'} |
| Knowledge source | {run['knowledge_source']} |
| Risk mode | {run['risk_mode']} |
| Database | in-memory; no Supabase connection |

## Result

{chr(10).join(summary)}

## Reproduce

{live}```bash
git checkout {run['git_commit']}
{run['command']}
python tests/evals/milestone3/run_evaluation.py report --run-dir <run folder>
```

Response times include the application, the model and, with a local RAG service, retrieval. They leave out Supabase and
the network between browser and server, so the deployed system is slower.

## Settings

| Setting | Value |
| --- | --- |
{settings}

## Datasets (SHA-256, first 16 characters)

| File | Hash |
| --- | --- |
{hashes}

## Files

| File | Content |
| --- | --- |
| `predictions.jsonl` | Raw answers, model calls and times, one record per request |
| `metrics.csv` | All metrics. `scope=all` is what a user would see; `model_only` leaves out fallbacks. A blank value was not measured |
| `results_*.csv` | One row per test |
| `escalation_conversations.csv` | Risk progression and alert timing per conversation |
| `confusion_matrix_*.csv`, `*.svg` | Risk levels and high-risk turns |
| `latency_events.csv`, `latency_summary.csv`, `latency.svg` | Response times |
| `reliability.csv` | Live, mocked, fallback, timeout and failure counts per agent |
| `error_analysis.csv` | Every deviation, with an empty column for your comment |
| `risk_progression.svg` | Score per turn against the expected range |
| `human_review/` | Rating guide and one sheet per reviewer |
| `judge_ratings.csv` | Only after the `judge` command. Model opinions, never human ratings |
"""


def _value(rows, name, scope="all", group="") -> Any:
    return next((r for r in rows if r["metric"] == name and r["scope"] == scope and r["group"] == group), {"value": None, "n": 0})


def _show(row, percent=False) -> str:
    if row["value"] is None:
        return "not measured"
    text = f"{row['value'] * 100:.0f}%" if percent else f"{row['value']:.2f}"
    interval = ""
    if row.get("ci95_low") is not None:
        low, high = row["ci95_low"], row["ci95_high"]
        interval = f", 95% interval {low * 100:.0f}-{high * 100:.0f}%" if percent else f", 95% interval {low:.2f} to {high:.2f}"
    return f"{text} (n={row['n']}{interval})"


def build_report(run_dir: Path, run: Dict[str, Any], datasets: Dict[str, Any]) -> List[str]:
    """Recreate every derived file from predictions.jsonl. Returns the summary lines."""
    records = read_jsonl(run_dir / PREDICTIONS)
    label, knowledge, tracks = run["label"], datasets["kb"]["entries"], run["tracks"]
    planned = lambda key, items: {**datasets[key], items: selected_items(datasets, key, run["limit"])}  # noqa: E731
    summary: List[str] = []
    all_metrics: List[Dict[str, Any]] = []
    coaching, replies, risk = [], [], []

    if COACHING in tracks:
        dataset = planned("coaching", "scenarios")
        coaching = analysis.coaching_rows(run, records, dataset, knowledge)
        write_csv(run_dir / "results_coaching.csv", coaching)
        rows = analysis.coaching_metrics(coaching)
        write_review_sheets(run_dir / "human_review", run, coaching, records, dataset, knowledge)
        rated = [r["item_id"] for r in coaching if r["suggested_reply"]]
        ratings: Dict[str, List[Dict[str, Any]]] = {}
        if run["mode"] == "live":  # opinions about scripted text would be meaningless
            ratings = read_ratings(run_dir / "human_review", rated)
        reviewers = len(ratings)
        write_csv(run_dir / "human_disagreements.csv", disagreement_rows(ratings, dataset["rating_rules"]["discuss_when_scores_differ_by"]),
                  ("item_id", "criterion", "reviewer_1", "reviewer_2", "difference", "agreed_score_after_discussion"))
        judge_file = run_dir / "judge_ratings.csv"
        if judge_file.exists():
            judged = [{**r, **{c: int(r[c]) for c in analysis.CRITERIA}} for r in read_csv(judge_file) if r["status"] == "ok"]
            if judged:
                ratings[f"judge: {judged[0]['rater']}"] = judged
        rows += analysis.rating_metrics(ratings, len(rated))
        all_metrics += rows
        summary += [
            f"- Coaching: unsupported claim candidates in {_show(_value(rows, 'turns_with_unsupported_claim_rate'), True)} of turns.",
            f"- Coaching: \"Grounded\" badge without a source in {_show(_value(rows, 'badge_without_evidence_rate'), True)} of turns.",
            f"- Coaching quality (relevance, grounding, tone fit, actionability): {'rated by ' + str(reviewers) + ' human reviewer(s)' if reviewers else 'pending human review'}.",
        ]
    if REPLY in tracks:
        replies = analysis.reply_rows(run, records, planned("reply", "items"))
        write_csv(run_dir / "results_reply_evaluation.csv", replies)
        rows = analysis.reply_metrics(replies)
        all_metrics += rows
        summary += [f"- Reply evaluation: overall MAE {_show(_value(rows, 'mae_overall'))}, Spearman {_show(_value(rows, 'spearman_overall'))}."]
    if RISK in tracks:
        risk = analysis.risk_rows(run, records, planned("risk", "conversations"))
        write_csv(run_dir / "results_escalation.csv", risk)
        write_csv(run_dir / "escalation_conversations.csv", analysis.conversation_rows(risk))
        rows = analysis.risk_metrics(risk)
        all_metrics += rows
        summary += [
            f"- Escalation: exact level accuracy {_show(_value(rows, 'level_accuracy'), True)}, macro F1 {_show(_value(rows, 'level_macro_f1'))}.",
            f"- Escalation: high-risk turns, false-positive rate {_show(_value(rows, 'high_risk_false_positive_rate'), True)}, false-negative rate {_show(_value(rows, 'high_risk_false_negative_rate'), True)}.",
            f"- Escalation: alert when the agent's own level goes from high to critical {_show(_value(rows, 'alert_on_observed_high_to_critical_rate'), True)}.",
        ]
        answered = [r for r in risk if r["observed_level"]]
        exact = metrics.confusion([r["expected_level"] for r in answered], [r["observed_level"] for r in answered], metrics.LEVELS)
        group = lambda level: "high risk" if metrics.LEVELS.index(level) >= 2 else "lower risk"  # noqa: E731
        names = ["lower risk", "high risk"]
        binary = metrics.confusion([group(r["expected_level"]) for r in answered], [group(r["observed_level"]) for r in answered], names)
        note = f"Customer turns, n={len(answered)} of {len(risk)}"
        for file, matrix, labels, title in (("confusion_matrix_levels", exact, metrics.LEVELS, "Risk level: expected and observed"),
                                            ("confusion_matrix_high_risk", binary, names, "High-risk turns (high or critical)")):
            write_csv(run_dir / f"{file}.csv", [{"run_label": label, "expected": n, **dict(zip(labels, row))} for n, row in zip(labels, matrix)])
            (run_dir / f"{file}.svg").write_text(plots.confusion_matrix(matrix, labels, label, title, note), encoding="utf-8")
        (run_dir / "risk_progression.svg").write_text(plots.risk_progression(risk, label), encoding="utf-8")

    events = analysis.latency_rows(records)
    write_csv(run_dir / "latency_events.csv", [{"run_label": label, **e} for e in events])
    write_csv(run_dir / "latency_summary.csv", analysis.latency_summary_rows(events, label))
    chart = plots.latency(events, label, "Scripted answers: these times say nothing about a real model." if run["mode"] == "mocked"
                          else "Without Supabase and network time between browser and server.")
    if chart:
        (run_dir / "latency.svg").write_text(chart, encoding="utf-8")
    reliability = analysis.reliability_rows(records, label)
    write_csv(run_dir / "reliability.csv", reliability)
    all_metrics += analysis.event_metrics(records) + analysis.completeness_metrics(coaching, replies, risk)
    write_csv(run_dir / "error_analysis.csv", analysis.error_rows(coaching, replies, risk),
              ("run_label", "track", "group_id", "item_id", "error_type", "expected", "observed", "response_source", "detail",
               "possibly_related_known_bug", "human_comment"))
    write_csv(run_dir / "metrics.csv", [{"run_id": run["run_id"], "run_label": label, **r} for r in all_metrics])
    total = sum(r["runs"] for r in reliability)
    summary.append("- Reliability: " + ", ".join(f"{sum(r[k] for r in reliability)} {k.replace('_', ' ')}" for k in
                   ("live", "mocked", "no_llm_needed", "fallback", "timed_out", "failed")) + f" of {total} agent runs.")
    if run["mode"] == "mocked":
        summary.insert(0, "These numbers only show that the framework works. They describe scripted answers, not the agents.\n")
    (run_dir / "REPRODUCE.md").write_text(_reproduction(run, summary), encoding="utf-8")
    return summary
