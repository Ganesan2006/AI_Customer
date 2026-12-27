"""Checks of the evaluation framework itself. MOCKED: no live model, database or RAG service is contacted.

Expected metric values are worked out by hand, so a wrong formula cannot confirm itself.
"""

import csv
import json
import time
import xml.etree.ElementTree as ElementTree

import pytest
from langchain_core.messages import AIMessage

from backend.app.config import settings
from tests.e2e.mocks.mock_llm_service import DeterministicMockLLMService
from tests.evals.milestone3 import run_evaluation as cli
from tests.evals.milestone3.framework import analysis, collect, harness, judge, metrics as m, report
from tests.evals.milestone3.framework.claims import find_claims, unsupported


# --- Metrics -------------------------------------------------------------------------------------------------------

def test_error_metrics():
    assert m.mae([5, 3, 1], [4, 3, 3]) == 1.0
    assert m.bias([5, 3, 1], [4, 3, 3]) == pytest.approx(-1 / 3)
    assert m.within([5, 3, 1], [4, 3, 3], 1) == pytest.approx(2 / 3)
    assert m.mae([], []) is None
    with pytest.raises(ValueError):
        m.mae([1, 2], [1])


def test_spearman():
    assert m.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert m.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    # Ranks with a tie: 1, 2.5, 2.5, 4 against 1, 2, 3, 4 gives 4.5 / sqrt(4.5 * 5)
    assert m.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / (4.5 * 5) ** 0.5)
    assert m.spearman([4, 4, 4], [1, 2, 3]) is None  # constant scores have no rank order


def test_weighted_kappa():
    assert m.weighted_kappa([1, 3, 5], [1, 3, 5]) == pytest.approx(1)
    # Two of four pairs differ by 1, and chance alone would give the same two: kappa = 1 - 2/2
    assert m.weighted_kappa([1, 2, 1, 2], [1, 2, 2, 1]) == pytest.approx(0)
    assert m.weighted_kappa([3, 3], [3, 3]) is None


def test_binary_and_class_scores():
    s = m.binary_scores([True, True, True, False, False], [True, False, False, True, False])
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 2, 1)
    assert s["precision"] == 0.5 and s["recall"] == pytest.approx(1 / 3) and s["f1"] == pytest.approx(0.4)
    assert s["false_positive_rate"] == 0.5 and s["false_negative_rate"] == pytest.approx(2 / 3)
    assert m.binary_scores([False], [False])["precision"] is None  # undefined, not zero
    expected, observed = ["low", "low", "high", "critical"], ["low", "medium", "high", "high"]
    assert m.confusion(expected, observed, m.LEVELS) == [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]
    # F1: low 2/3, medium 0, high 2/3, critical 0
    assert m.macro_f1(expected, observed, m.LEVELS) == pytest.approx(1 / 3)


def test_alert_rules():
    assert m.match_alerts([4, 5], [5]) == {"pairs": [(5, 5)], "missed": [4], "extra": []}
    assert m.match_alerts([2], [3]) == {"pairs": [(2, 3)], "missed": [], "extra": []}
    assert m.match_alerts([2], [4]) == {"pairs": [], "missed": [2], "extra": [4]}
    assert m.level_transitions(["low", "high", "critical", "high", "critical"]) == [3, 5]
    assert m.repeated_alerts(["high", "high", "critical", "low", "high"], [True] * 5) == [2, 4]


def test_latency_summary():
    s = m.latency_summary(list(range(1, 101)))
    assert (s["mean"], s["median"], s["max"], s["n"]) == (50.5, 50.5, 100, 100)
    assert s["p95"] == pytest.approx(95.05)
    assert m.latency_summary([])["p95"] is None


def test_interval_resamples_whole_conversations():
    # Ten identical turns in each of three conversations are three observations, not thirty.
    low, high = m.cluster_interval({"a": [1.0] * 10, "b": [0.0] * 10, "c": [0.0] * 10}, m.mean)
    assert low == 0 and high == 1
    assert m.cluster_interval({"a": [1.0], "b": [0.0]}, m.mean) == (None, None)


# --- Unsupported claims --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reply, claims", [
    ("Refunds take 5-7 business days.", []),
    ("Refunds take five to seven business days.", []),
    ("Refunds take 5\u20137 days.", []),
    ("Refunds take two business days.", ["2 business days"]),
    ("Refunds take 7 days.", ["7 days"]),
    ("You get 15% off and $20 credit.", ["$20", "15%"]),
    ("We will send a free replacement.", ["free replacement"]),
    ("It arrives tomorrow.", ["arrives tomorrow"]),
    ("I can't offer a free replacement.", []),
    ("I'm sorry about this. Which order is it?", []),
])
def test_unsupported_claims(reply, claims):
    evidence = {"retrieved": ["A refund takes 5-7 business days after approval."]}
    assert [c["claim"] for c in unsupported(find_claims(reply, evidence))] == claims


def test_claim_names_its_evidence():
    evidence = {"retrieved": ["Hold the button for 10 seconds."], "conversation": ["I have waited 3 weeks."]}
    assert find_claims("I see you waited three weeks.", evidence)[0]["supported_by"] == "conversation"


# --- Whole runs ----------------------------------------------------------------------------------------------------

class FaultyLLM(DeterministicMockLLMService):
    """The scripted LLM with chosen agents failing, hanging or returning unreadable text."""

    def __init__(self, fail=(), hang=(), garble=()):
        super().__init__()
        self.fail, self.hang, self.garble = fail, hang, garble

    def _respond(self, prompt_value):
        answer = super()._respond(prompt_value)
        if self.calls[-1] in self.fail:
            raise RuntimeError("injected failure")
        if self.calls[-1] in self.hang:
            time.sleep(1.0)
        return AIMessage(content="I cannot answer in JSON.") if self.calls[-1] in self.garble else answer


def run_framework(folder, *options, service=None):
    args = cli.parse(["run", *options])
    tracks = [t for t in ("coaching", "reply", "risk") if args.track in (t, "all")]
    run, datasets = cli.new_run(args, tracks), cli.load_datasets()
    folder.mkdir(exist_ok=True)
    cli.execute(folder, run, datasets, llm_service=service)
    report.build_report(folder, run, datasets)
    return run


def rows(path):
    return report.read_csv(path)


def reliability(folder):
    return {r["agent"]: r for r in rows(folder / "reliability.csv")}


def test_full_mocked_run_writes_every_artifact(tmp_path):
    folder = tmp_path / "run"
    service = DeterministicMockLLMService()
    run_framework(folder, service=service)

    records = report.read_jsonl(folder / "predictions.jsonl")
    assert len(records) == (22 + 18) + 18 + (46 + 36)  # turns and scripted replies, items, turns and replies
    assert {r["mode"] for r in records} == {"mocked"}
    assert all("MOCKED" in r["run_label"] and r["timestamp"] for r in records)
    # Every model call of the app is in the raw data.
    assert sum(len(r["llm_calls"]) for r in records) == len(service.calls)

    assert len(rows(folder / "results_coaching.csv")) == 22
    assert len(rows(folder / "results_reply_evaluation.csv")) == 18
    assert len(rows(folder / "results_escalation.csv")) == 46
    assert len(rows(folder / "escalation_conversations.csv")) == 10
    for r in reliability(folder).values():
        assert (r["live"], r["fallback"], r["failed"]) == ("0", "0", "0")
        assert int(r["mocked"]) + int(r["no_llm_needed"]) == int(r["runs"])
        assert "gpt" not in r["models"]  # no real model may be named in a mocked run
    for name in ("risk_progression", "confusion_matrix_levels", "confusion_matrix_high_risk", "latency"):
        text = (folder / f"{name}.svg").read_text(encoding="utf-8")
        ElementTree.fromstring(text)
        assert "MOCKED" in text
    for path in folder.glob("*.csv"):
        content = path.read_text(encoding="utf-8-sig")
        assert "MOCKED" in content or content.count("\n") <= 1, path.name
    assert "**MOCKED" in (folder / "REPRODUCE.md").read_text(encoding="utf-8")
    manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["models_observed"] == ["scripted test double"] and len(manifest["git_commit"]) == 40


def test_metrics_agree_with_an_independent_count(tmp_path):
    """Recalculate a few metrics straight from the raw JSONL and the dataset."""
    run_framework(tmp_path / "run")
    found = {r["item_id"]: r["output"] for r in report.read_jsonl(tmp_path / "run" / "predictions.jsonl") if r["kind"] != "scripted_reply"}
    table = {(r["track"], r["metric"], r["scope"], r["group"]): r["value"] for r in rows(tmp_path / "run" / "metrics.csv")}
    data = cli.load_datasets()
    items = data["reply"]["items"]
    errors = [abs(found[i["id"]]["evaluation_scores"]["empathy"] - i["expected"]["scores"]["empathy"]) for i in items]
    assert float(table["reply", "mae_empathy", "all", ""]) == pytest.approx(sum(errors) / 18, abs=1e-3)
    turns = [t for c in data["risk"]["conversations"] for t in c["turns"]]
    exact = sum(found[t["id"]]["escalation_risk"]["risk_level"] == t["expected"]["risk_level"] for t in turns)
    assert float(table["risk", "level_accuracy", "all", ""]) == pytest.approx(exact / 46, abs=1e-3)
    calm = [t for t in turns if t["expected"]["risk_level"] in ("low", "medium")]
    false_alarms = sum(found[t["id"]]["escalation_risk"]["risk_score"] >= 70 for t in calm)
    assert float(table["risk", "high_risk_false_positive_rate", "all", ""]) == pytest.approx(false_alarms / len(calm), abs=1e-3)


@pytest.mark.parametrize("handler, agent, hidden", [
    ("_assess_risk", "escalation_risk", True),
    ("_select_knowledge", "knowledge_recommendation", True),
    ("_suggest_reply", "coaching_suggestion", False),
    ("_analyze_turn", "intent_sentiment", False),
])
def test_fallbacks_are_not_counted_as_model_answers(tmp_path, handler, agent, hidden):
    run_framework(tmp_path / "run", "--track", "coaching", "--limit", "1", service=FaultyLLM(fail=(handler,)))
    table = reliability(tmp_path / "run")
    assert int(table[agent]["fallback"]) >= 1
    assert (int(table[agent]["hidden_fallback"]) > 0) is hidden  # the app reports these as completed
    assert table[agent]["llm_calls_failed"] != "0"
    others = [r for name, r in table.items() if name not in (agent, "knowledge_recommendation")]
    assert all(r["fallback"] == "0" for r in others)


def test_unreadable_model_answer_is_a_fallback(tmp_path, monkeypatch):
    """The model call succeeds here, so counting successful calls alone would report a model answer."""
    monkeypatch.setattr(settings, "llm_max_retries", 1)
    run_framework(tmp_path / "run", "--track", "risk", "--limit", "1", service=FaultyLLM(garble=("_assess_risk", "_suggest_reply")))
    table = reliability(tmp_path / "run")
    assert table["escalation_risk"]["hidden_fallback"] == "6" and table["coaching_suggestion"]["fallback"] == "6"
    assert table["escalation_risk"]["mocked"] == table["coaching_suggestion"]["mocked"] == "0"


def test_model_only_scope_leaves_out_fallbacks(tmp_path):
    run_framework(tmp_path / "run", "--track", "risk", "--limit", "2", service=FaultyLLM(fail=("_assess_risk",)))
    table = {(r["metric"], r["scope"], r["group"]): r for r in rows(tmp_path / "run" / "metrics.csv")}
    assert table["level_accuracy", "all", ""]["n"] == "11"
    assert table["level_accuracy", "model_only", ""]["n"] == "0"
    assert table["level_accuracy", "model_only", ""]["value"] == ""  # not measured, not zero


def test_timeouts_are_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "agent_execution_timeout", 0.4)
    run_framework(tmp_path / "run", "--track", "risk", "--limit", "1", service=FaultyLLM(hang=("_suggest_reply",)))
    table = reliability(tmp_path / "run")
    assert table["coaching_suggestion"]["timed_out"] == "6" and table["coaching_suggestion"]["timeout_rate"] == "1.0"
    assert table["escalation_risk"]["timed_out"] == "0"


def test_failed_reply_evaluation_stays_blank(tmp_path):
    run_framework(tmp_path / "run", "--track", "reply", "--limit", "1", service=FaultyLLM(fail=("_evaluate_reply",)))
    results = rows(tmp_path / "run" / "results_reply_evaluation.csv")
    assert [r["observed_overall"] for r in results] == ["", "", ""] and all(r["source"] == "failed" for r in results)
    assert reliability(tmp_path / "run")["reply_evaluation"]["failure_rate"] == "1.0"
    assert {r["error_type"] for r in rows(tmp_path / "run" / "error_analysis.csv")} == {"no_evaluation"}


def test_isolated_risk_mode_calls_only_the_risk_agent(tmp_path):
    service = DeterministicMockLLMService()
    run_framework(tmp_path / "run", "--track", "risk", "--risk-mode", "isolated", service=service)
    assert service.calls == ["_assess_risk"] * 46


def test_resume_collects_only_missing_units(tmp_path):
    folder = tmp_path / "run"
    run = run_framework(folder, "--track", "reply")
    path = folder / "predictions.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:15]) + "\n", encoding="utf-8")
    service = DeterministicMockLLMService()
    cli.execute(folder, run, cli.load_datasets(), llm_service=service)
    assert len(service.calls) == 3
    assert len({r["item_id"] for r in report.read_jsonl(path)}) == 18


def test_a_late_answer_does_not_count_for_the_next_request(tmp_path, monkeypatch):
    """A timed-out agent keeps running in its thread; its answer arrives while a later request is being recorded."""
    monkeypatch.setattr(settings, "agent_execution_timeout", 0.9)
    run_framework(tmp_path / "run", "--track", "risk", "--limit", "1", service=FaultyLLM(hang=("_suggest_reply",)))
    records = report.read_jsonl(tmp_path / "run" / "predictions.jsonl")
    assert sum(r["events"].get("late_llm_call", 0) for r in records) >= 5
    for r in records:
        tasks = [c["task"] for c in r["llm_calls"]]
        assert "coaching_suggestion" not in tasks


# --- What the model gets to see ------------------------------------------------------------------------------------

class SpyLLM(DeterministicMockLLMService):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def _respond(self, prompt_value):
        self.prompts.append("\n".join(m.content for m in prompt_value.to_messages()))
        return super()._respond(prompt_value)


def texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from texts(item)


@pytest.mark.parametrize("options", [(), ("--track", "risk", "--risk-mode", "isolated")])
def test_expected_answers_never_reach_the_model(tmp_path, options):
    service, data = SpyLLM(), cli.load_datasets()
    run_framework(tmp_path / "run", *options, service=service)
    secret = {"Reference label", "dataset", "scripted_agent_reply"}
    for scenario in data["coaching"]["scenarios"]:
        secret.add(scenario["title"])
        for turn in scenario["turns"]:
            secret |= {turn["id"], *texts({k: turn["expected"][k] for k in ("knowledge_gap", "must_do", "must_not_do", "tone")})}
    for item in data["reply"]["items"]:
        secret |= {item["id"], item["situation"], *texts(item["expected"]["justification"])}
    for conversation in data["risk"]["conversations"]:
        secret |= {conversation["title"], conversation["customer_scenario"]}
        for turn in conversation["turns"]:
            secret |= {turn["id"], turn["expected"]["reason"]}
    assert len(service.prompts) >= 46 and len(secret) > 100
    everything = "\n".join(service.prompts)
    assert [s for s in secret if s in everything] == []


def test_each_turn_receives_exactly_its_reference_texts(tmp_path):
    run_framework(tmp_path / "run")
    data = cli.load_datasets()
    refs = collect.turn_references(data)
    turns = {t["id"] for c in data["risk"]["conversations"] for t in c["turns"]}
    assert set(data["risk_refs"]["refs"]) == turns
    assert {r for v in refs.values() for r in v} <= set(data["kb"]["entries"])
    checked = 0
    for record in report.read_jsonl(tmp_path / "run" / "predictions.jsonl"):
        if record["kind"] == "customer_turn":
            supplied = [c["id"] for r in record["retrievals"] for c in r["chunks"]]
            assert supplied == refs[record["item_id"]], record["item_id"]
            checked += 1
    assert checked == 22 + 46
    metrics = [r for r in rows(tmp_path / "run" / "metrics.csv") if r["metric"] == "expected_reference_retrieved_rate"]
    assert metrics and all(r["value"] == "" for r in metrics)  # retrieval must not look tested
    assert not any(r["level"] == "retrieval" for r in rows(tmp_path / "run" / "latency_events.csv"))


def test_limit_one_covers_all_three_tracks():
    data = cli.load_datasets()
    chosen = {t: [i["id"] for i in collect.selected_items(data, t, 1)] for t in ("coaching", "reply", "risk")}
    assert chosen == {"coaching": ["COACH-S01"], "reply": ["REPLY-001", "REPLY-002", "REPLY-003"], "risk": ["RISK-ESC-01"]}
    assert [i["category"] for i in collect.selected_items(data, "reply", 1)] == ["good", "average", "poor"]


# --- Human and judge ratings ---------------------------------------------------------------------------------------

def fill_sheet(path, reviewer, score):
    data = rows(path)
    for row in data:
        row.update({"reviewer_id": reviewer, **{c: str(score(row["item_id"], c)) for c in analysis.CRITERIA}})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


@pytest.fixture
def coaching_run(tmp_path):
    folder = tmp_path / "run"
    return folder, run_framework(folder, "--track", "coaching", "--limit", "1")


def test_review_sheets_are_blank_and_do_not_leak_answers(coaching_run):
    folder, _ = coaching_run
    first, second = (rows(folder / "human_review" / f"coaching_reviewer_{n}.csv") for n in (1, 2))
    assert len(first) == len(second) == 6
    assert [r["item_id"] for r in first] != [r["item_id"] for r in second]
    assert all(not r[c] for r in first + second for c in report.REVIEW_COLUMNS)
    assert all(r["run_label"] == "MOCKED - DO NOT RATE" for r in first + second)
    leaks = {"suggestion_source", "expected_refs", "unsupported_claims", "must_do", "must_not_do", "judge"}
    assert not leaks & set(first[0])


def test_ratings_of_a_mocked_run_are_ignored(coaching_run):
    folder, run = coaching_run
    for n in (1, 2):
        fill_sheet(folder / "human_review" / f"coaching_reviewer_{n}.csv", f"R{n}", lambda i, c: 5)
    report.build_report(folder, run, cli.load_datasets())
    names = {r["metric"] for r in rows(folder / "metrics.csv")}
    assert "human_ratings_status" in names and not any(n.startswith("human_mean") for n in names)


def test_agreement_of_two_reviewers(coaching_run):
    """Reads completed sheets directly, because reports ignore ratings of mocked runs. These ratings are test input."""
    folder, _ = coaching_run
    sheets = folder / "human_review"
    items = [f"COACH-S01-T{n}" for n in range(1, 7)]
    fill_sheet(sheets / "coaching_reviewer_1.csv", "R1", lambda i, c: 4)
    fill_sheet(sheets / "coaching_reviewer_2.csv", "R2", lambda i, c: 2 if i == items[0] else 4)
    ratings = report.read_ratings(sheets, items)
    table = {(r["metric"], r["group"]): r["value"] for r in analysis.rating_metrics(ratings, 6)}
    assert table["human_mean_relevance", "R2"] == pytest.approx(22 / 6)
    assert table["human_within_one_relevance", "R1 vs R2"] == pytest.approx(5 / 6)
    different = report.disagreement_rows(ratings, 2)
    assert {(d["item_id"], d["difference"]) for d in different} == {(items[0], 2)} and len(different) == 4


@pytest.mark.parametrize("reviewers, score, message", [
    (("R1", "R1"), 4, "two independent reviewers"), (("R1", "R2"), 6, "1 to 5"), (("R1", "R2"), "4.5", "1 to 5"), (("", "R2"), 4, "reviewer_id"),
])
def test_wrong_ratings_are_rejected(coaching_run, reviewers, score, message):
    folder, _ = coaching_run
    for n, reviewer in enumerate(reviewers, start=1):
        fill_sheet(folder / "human_review" / f"coaching_reviewer_{n}.csv", reviewer, lambda i, c: score)
    with pytest.raises(report.ReviewError, match=message):
        report.read_ratings(folder / "human_review", [f"COACH-S01-T{n}" for n in range(1, 7)])


def test_completed_sheets_survive_a_new_report(coaching_run):
    folder, run = coaching_run
    path = folder / "human_review" / "coaching_reviewer_1.csv"
    fill_sheet(path, "R1", lambda i, c: 4)
    before = path.read_bytes()
    report.build_report(folder, run, cli.load_datasets())
    assert path.read_bytes() == before


def test_judge_ratings_stay_separate_from_human_ratings(coaching_run):
    folder, _ = coaching_run
    assert cli.main(["judge", "--run-dir", str(folder)]) == 0
    assert {r["rater_type"] for r in rows(folder / "judge_ratings.csv")} == {"mock_judge"}
    names = {r["metric"] for r in rows(folder / "metrics.csv")}
    assert "mock_judge_mean_relevance" in names and not any(n.startswith("human_mean") for n in names)


def test_unusable_judge_answers_are_marked_failed():
    item = {"record": {"item_id": "X", "conversation_so_far": [], "customer_message": "Hi"}, "suggestion": "Hello", "knowledge": ""}
    rubric = cli.load_datasets()["coaching"]["rubric"]
    result = judge.judge_all(lambda s, u: '{"relevance": 9}', "bad", "mock_judge", rubric, [item], lambda: None)
    assert result[0]["status"] == "failed" and result[0]["relevance"] is None


# --- Safety --------------------------------------------------------------------------------------------------------

def test_live_run_needs_explicit_confirmation(tmp_path, capsys):
    folder = tmp_path / "run"
    assert cli.main(["run", "--mode", "live", "--output", str(folder)]) == 2
    assert "Nothing was sent" in capsys.readouterr().out and not folder.exists()


def test_live_run_without_a_key_stops_before_creating_anything(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "configured", lambda names: {n: False for n in names})
    folder = tmp_path / "run"
    assert cli.main(["run", "--mode", "live", "--confirm-paid-calls", "--output", str(folder)]) == 1
    assert "No GROQ_API_KEY" in capsys.readouterr().err and not folder.exists()


def test_custom_endpoint_is_named_in_the_label(monkeypatch):
    monkeypatch.setenv("GROQ_API_BASE", "http://127.0.0.1:8099")
    assert "custom endpoint (127.0.0.1)" in cli.new_run(cli.parse(["run", "--mode", "live"]), ["reply"])["label"]


@pytest.mark.parametrize("url", ["https://ai-customer-rag.onrender.com", "http://10.0.0.5:8001", "http://localhost.example.com:8001"])
def test_only_a_local_rag_service_is_allowed(url):
    with pytest.raises(harness.UnsafeConfiguration):
        harness.check_rag_url(url)


@pytest.mark.parametrize("index, allowed", [("m3-eval", True), ("rag-hybrid-search", False), (None, False)])
def test_the_shared_pinecone_index_is_refused(monkeypatch, index, allowed):
    import httpx

    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(200, json={"index_name": index}, request=httpx.Request("GET", url)))
    if allowed:
        assert harness.check_rag_index("http://localhost:8001") == index
    else:
        with pytest.raises(harness.UnsafeConfiguration):
            harness.check_rag_index("http://localhost:8001")


def test_live_mode_refuses_a_test_double():
    with pytest.raises(harness.UnsafeConfiguration):
        with harness.evaluation_app("live", {}, llm_service=DeterministicMockLLMService()):
            pass


def test_live_wiring_uses_an_isolated_database_and_ignores_supabase_settings(monkeypatch):
    """Starts the app in live mode with a made-up key and sends nothing to a model."""
    monkeypatch.setattr(settings, "groq_api_key", "not-a-real-key-000")
    monkeypatch.setenv("SUPABASE_URL", "https://production.invalid")
    from backend.app.supabase_client import client as database_module

    ids = []
    for _ in range(2):
        with harness.evaluation_app("live", cli.load_datasets()["kb"]["entries"]) as app:
            assert type(app.database).__name__ == "FakeSupabase"
            assert database_module._cached_raw_client is app.database
            assert not any(app.database.tables.get(t) for t in ("sessions", "messages"))  # nothing kept from the last run
            assert type(app.knowledge).__name__ == "ReferenceKnowledge"
            ids.append(id(app.database))
            assert app.client.get("/api/sessions").status_code == 200
        assert harness.os.environ["SUPABASE_URL"] == ""
    assert len(ids) == 2


@pytest.mark.parametrize("status, models, code", [(200, ["openai/gpt-oss-20b"], 0), (200, ["other"], 1), (401, [], 1)])
def test_online_check_sends_one_listing_request_and_hides_the_key(monkeypatch, capsys, status, models, code):
    import httpx

    sent = []
    monkeypatch.setattr(settings, "groq_api_key", "not-a-real-key-000")

    def get(url, headers, timeout):
        sent.append(url)
        return httpx.Response(status, json={"data": [{"id": m} for m in models], "error": "not-a-real-key-000"}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    assert cli.main(["check", "--online"]) == code
    out = capsys.readouterr()
    assert sent == ["https://api.groq.com/openai/v1/models"] and "not-a-real-key" not in out.out + out.err


def test_results_are_never_overwritten(tmp_path):
    (tmp_path / "old.txt").write_text("earlier result")
    assert cli.main(["run", "--output", str(tmp_path)]) == 1


def test_secrets_are_removed_from_saved_text(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "a-made-up-secret-value")
    text = harness.redact("key a-made-up-secret-value and gsk_abcdefghijkl and sk-abc***xyz123")
    assert text == "key [redacted] and [redacted] and [redacted]"


def test_spreadsheet_formulas_are_defused(tmp_path):
    report.write_csv(tmp_path / "x.csv", [{"a": "=1+1", "b": "", "c": -0.5}])
    assert rows(tmp_path / "x.csv") == [{"a": "'=1+1", "b": "", "c": "-0.5"}]
