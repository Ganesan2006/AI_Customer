#!/usr/bin/env python3
"""Milestone 3 evaluation runner. See EVALUATION.md.

    python tests/evals/milestone3/run_evaluation.py check
    python tests/evals/milestone3/run_evaluation.py run --mode mocked
    python tests/evals/milestone3/run_evaluation.py run --mode live --confirm-paid-calls
"""

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.evals.milestone3.framework import collect, harness, judge, report  # noqa: E402

DATASETS = {
    "coaching": "coaching_suggestion_dataset.json", "reply": "reply_evaluation_dataset.json",
    "risk": "escalation_risk_dataset.json", "kb": "kb_references.json",
    "risk_refs": "risk_reference_knowledge.json",
}
RESULTS = HERE / "results"


class RunError(RuntimeError):
    pass


def load_datasets() -> Dict[str, Any]:
    return {key: json.loads((HERE / name).read_text(encoding="utf-8")) for key, name in DATASETS.items()}


def dataset_hashes() -> Dict[str, str]:
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in DATASETS.values()}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def git_state() -> Dict[str, Any]:
    framework = _git("status", "--porcelain", "--", "tests/evals/milestone3", ":!tests/evals/milestone3/results")
    return {"git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no") or framework)}


def configured(names: List[str]) -> Dict[str, bool]:
    """Whether each variable has a value, in the environment or a .env file the app reads. Never the value."""
    found = {n: bool(os.environ.get(n, "").strip()) for n in names}
    for path in (REPO_ROOT / "backend" / ".env", REPO_ROOT / ".env"):
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                name, _, value = line.partition("=")
                name = name.strip().removeprefix("export ").strip()
                if name in found and value.strip().strip("\"'"):
                    found[name] = True
    return found


def check_online() -> bool:
    """Ask Groq which models this key can use. A free listing request: no text is generated and no tokens are used."""
    import httpx

    harness._prepare_environment(harness.LIVE)
    from backend.app.config import settings

    if settings.llm_provider.strip().lower() != "groq":
        raise RunError("--online supports only LLM_PROVIDER=groq")
    key = settings.groq_api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise RunError("GROQ_API_KEY is not set. Nothing was sent.")
    try:
        answer = httpx.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    except httpx.HTTPError as exc:
        raise RunError(f"Groq could not be reached ({type(exc).__name__}).") from None
    if answer.status_code != 200:
        raise RunError(f"Groq refused the request with HTTP {answer.status_code}. " + ("The key is not valid." if answer.status_code == 401 else ""))
    available = {m["id"] for m in answer.json()["data"] if m.get("active", True)}
    wanted = list(dict.fromkeys([settings.groq_model, settings.fast_tier_groq_model, "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]))
    print("Groq accepted the key. Models the app can use:")
    for name in filter(None, wanted):
        print(f"  {name:28} {'available' if name in available else 'NOT AVAILABLE'}")
    print("Your own rate limits: https://console.groq.com/settings/limits\n")
    return settings.groq_model in available


def command_check(args: argparse.Namespace) -> int:
    datasets = load_datasets()
    if args.online and not check_online():
        raise RunError("The main model is not available for this key.")
    print("Credentials (only whether they are set):")
    for name, present in configured(["GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "PINECONE_API_KEY", "RAG_INTERNAL_SECRET",
                                     "SUPABASE_URL", "SUPABASE_KEY", "SUPABASE_SERVICE_ROLE_KEY"]).items():
        print(f"  {name:28} {'set' if present else 'NOT SET'}")
    print("A live run needs GROQ_API_KEY or OPENAI_API_KEY. Supabase values are ignored: the database is always in-memory.\n")
    print("Planned paid calls (retries and history summaries add some; turns without a matching document need one less):")
    for track in ("coaching", "reply", "risk"):
        print(f"  {track:9} {collect.planned_llm_calls(datasets, [track], 'pipeline', args.limit)}")
    print(f"  risk with --risk-mode isolated: {collect.planned_llm_calls(datasets, ['risk'], 'isolated', args.limit)}")
    return 0


def _pause(seconds: float):
    return (lambda: time.sleep(seconds)) if seconds > 0 else (lambda: None)


def _only_fallbacks(records: List[Dict[str, Any]]) -> bool:
    return not any(call["ok"] for r in records for call in r["llm_calls"])


def execute(run_dir: Path, run: Dict[str, Any], datasets: Dict[str, Any], pace: float = 0, llm_service: Any = None,
            rag_url: Optional[str] = None) -> None:
    """Collect answers for every unit that is not saved yet."""
    path, knowledge = run_dir / report.PREDICTIONS, datasets["kb"]["entries"]
    done = {r["unit"] for r in report.read_jsonl(path)}
    units = [u for u in collect.work_units(datasets, run["tracks"], run["risk_mode"], run["limit"]) if u[0] not in done]
    with harness.evaluation_app(run["mode"], knowledge, rag_url, llm_service) as app:
        run["settings"] = app.settings
        run["provider"] = "test double" if run["mode"] == harness.MOCKED else app.settings["llm_provider"]
        report_path = run_dir / report.MANIFEST
        for position, (key, track, item) in enumerate(units, start=1):
            print(f"[{run['mode'].upper()}] {position}/{len(units)} {key}", flush=True)
            records = collect.run_unit(app, track, item, run["risk_mode"], datasets, _pause(pace))
            if run["mode"] == harness.LIVE and _only_fallbacks(records):
                raise RunError(f"{key}: no model call succeeded, so the run stopped and this unit was not saved. "
                               "Check the API key, provider and rate limits, then use --resume.")
            with path.open("a", encoding="utf-8") as handle:
                for record in records:
                    record = {"run_id": run["run_id"], "run_label": run["label"], "mode": run["mode"], "unit": key, **record}
                    handle.write(harness.redact(json.dumps(record, ensure_ascii=False)) + "\n")
            models = {str(c["model"]) for r in records for c in r["llm_calls"] if c["ok"]}
            run["models_observed"] = sorted(models | set(run.get("models_observed") or [])) if run["mode"] == harness.LIVE else ["scripted test double"]
            report_path.write_text(json.dumps(run, indent=2), encoding="utf-8")


def new_run(args: argparse.Namespace, tracks: List[str]) -> Dict[str, Any]:
    started, label = datetime.now(timezone.utc), report.LABELS[args.mode]
    if args.mode == harness.LIVE and harness.custom_endpoint():
        label = f"LIVE, but answered by a custom endpoint ({harness.custom_endpoint()}), not the provider's own address"
    return {
        "run_id": f"{args.mode}-{started:%Y%m%dT%H%M%SZ}", "mode": args.mode, "label": label,
        "started_at": started.isoformat(timespec="seconds"), **git_state(), "tracks": tracks, "risk_mode": args.risk_mode,
        "limit": args.limit, "pace_seconds": args.pace_seconds,
        "knowledge_source": f"local RAG service {args.rag_url}" if args.rag_url else
        "reference texts chosen for each turn; retrieval was NOT evaluated",
        "knowledge_supplied": not args.rag_url,
        "dataset_sha256": dataset_hashes(), "python": platform.python_version(),
        "command": "python tests/evals/milestone3/run_evaluation.py " + shlex.join(sys.argv[1:]),
    }


def _open_run(run_dir: Path) -> Dict[str, Any]:
    manifest = run_dir / report.MANIFEST
    if not manifest.exists():
        raise RunError(f"{run_dir} is not a run folder")
    run = json.loads(manifest.read_text(encoding="utf-8"))
    if run["dataset_sha256"] != dataset_hashes():
        raise RunError("The datasets changed after this run. Check out the run's commit, or start a new run.")
    return run


def command_run(args: argparse.Namespace) -> int:
    datasets = load_datasets()
    tracks = [t for t in ("coaching", "reply", "risk") if args.track in (t, "all")]
    if args.rag_url:
        harness.check_rag_url(args.rag_url)
    if args.mode == harness.LIVE:
        calls = collect.planned_llm_calls(datasets, tracks, args.risk_mode, args.limit)
        print(f"Live run: about {calls} paid model calls, plus any retries and history summaries.")
        if not args.confirm_paid_calls:
            print("Nothing was sent. Add --confirm-paid-calls to start.")
            return 2
        if not any(configured([names[0] for names in harness.LLM_KEYS.values()]).values()):
            raise RunError("No GROQ_API_KEY or OPENAI_API_KEY is set. Nothing was sent.")
        if args.rag_url:
            print(f"RAG index: {harness.check_rag_index(args.rag_url)}")
    if args.resume:
        run_dir = args.resume.resolve()
        run, state = _open_run(run_dir), git_state()
        wanted = {"mode": args.mode, "tracks": tracks, "risk_mode": args.risk_mode, "limit": args.limit, "git_commit": state["git_commit"]}
        different = [k for k, v in wanted.items() if run[k] != v]
        if different or run["git_dirty"] != state["git_dirty"]:
            raise RunError(f"Cannot resume: {', '.join(different) or 'uncommitted changes'} differ from the first part of the run.")
    else:
        run = new_run(args, tracks)
        run_dir = (args.output or RESULTS / run["run_id"]).resolve()
        if run_dir.exists() and any(run_dir.iterdir()):
            raise RunError(f"{run_dir} is not empty; earlier results are never overwritten")
        run_dir.mkdir(parents=True, exist_ok=True)
    execute(run_dir, run, datasets, args.pace_seconds, rag_url=args.rag_url)
    print(f"\n{run['label']}\n" + "\n".join(report.build_report(run_dir, run, datasets)) + f"\n\nResults: {run_dir}")
    return 0


def command_report(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    run = _open_run(run_dir)
    print(f"{run['label']}\n" + "\n".join(report.build_report(run_dir, run, load_datasets())))
    return 0


def command_judge(args: argparse.Namespace) -> int:
    run_dir, datasets = args.run_dir.resolve(), load_datasets()
    run, path = _open_run(run_dir), run_dir / "judge_ratings.csv"
    if path.exists():
        raise RunError(f"{path} exists; move it away to judge again")
    records = [r for r in report.read_jsonl(run_dir / report.PREDICTIONS) if r["track"] == "coaching" and r["kind"] == "customer_turn"]
    turns = {t["id"]: t for s in datasets["coaching"]["scenarios"] for t in s["turns"]}
    knowledge, items = datasets["kb"]["entries"], []
    for record in records:
        suggestion = ((record["output"] or {}).get("coaching_suggestion") or {}).get("suggested_reply")
        if suggestion:
            refs = turns[record["item_id"]]["expected"]["kb_refs"]
            items.append({"record": record, "suggestion": suggestion, "knowledge": "\n".join(f"[{r}] {knowledge[r]['text']}" for r in refs)})
    if run["mode"] == harness.MOCKED:
        ask, rater, kind = judge.scripted_judge, "scripted test double", "mock_judge"
    else:
        if not (args.provider and args.model):
            raise RunError("Choose --provider and --model. Prefer a different model from the one that wrote the suggestions: "
                           + ", ".join(run["models_observed"]))
        if args.model in run["models_observed"]:
            print("Warning: this model also wrote suggestions; it may favour its own text.")
        print(f"Live judge: {len(items)} paid model calls.")
        if not args.confirm_paid_calls:
            print("Nothing was sent. Add --confirm-paid-calls to start.")
            return 2
        key = harness.LLM_KEYS[args.provider][0]
        if not os.environ.get(key):
            raise RunError(f"{key} must be set in the environment for the judge")
        ask, rater, kind = judge.live_judge(args.provider, args.model), f"{args.provider}/{args.model}", "llm_judge"
    rows = judge.judge_all(ask, rater, kind, datasets["coaching"]["rubric"], items, _pause(args.pace_seconds))
    report.write_csv(path, rows)
    report.build_report(run_dir, run, datasets)
    print(f"{sum(r['status'] == 'ok' for r in rows)} of {len(rows)} suggestions judged by {rater} ({kind}). These are not human ratings.")
    return 0


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 3 agent evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="show configured credentials and planned calls; sends nothing")
    run = commands.add_parser("run", help="collect answers and write the report")
    check.add_argument("--online", action="store_true", help="also ask Groq whether the key works and the models exist (free)")
    for sub in (check, run):
        sub.add_argument("--limit", type=int, help="only the first N scenarios, reply situations (3 replies each) and conversations")
    run.add_argument("--mode", choices=(harness.MOCKED, harness.LIVE), default=harness.MOCKED)
    run.add_argument("--track", choices=("all", "coaching", "reply", "risk"), default="all")
    run.add_argument("--risk-mode", choices=("pipeline", "isolated"), default="pipeline",
                     help="isolated: risk agent alone, with the dataset's intent and emotion labels")
    run.add_argument("--rag-url", help="RAG service on this machine; default is the reference texts")
    run.add_argument("--output", type=Path, help="new folder for the results")
    run.add_argument("--resume", type=Path, help="continue an interrupted run folder")
    rep = commands.add_parser("report", help="rebuild the report, for example after reviewers filled in their sheets")
    jud = commands.add_parser("judge", help="optional model ratings of the coaching suggestions")
    for sub in (rep, jud):
        sub.add_argument("--run-dir", type=Path, required=True)
    jud.add_argument("--provider", choices=tuple(harness.LLM_KEYS))
    jud.add_argument("--model")
    for sub in (run, jud):
        sub.add_argument("--pace-seconds", type=float, default=0, help="wait after each request, for provider rate limits")
        sub.add_argument("--confirm-paid-calls", action="store_true", help="required before anything is sent to a paid model")
    args = parser.parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse(argv)
    try:
        return {"check": command_check, "run": command_run, "report": command_report, "judge": command_judge}[args.command](args)
    except (RuntimeError, report.ReviewError) as exc:  # includes the app's own "API key is required"
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
