#!/usr/bin/env python3
"""Rebuild the report's figures and summary.json from the saved live results. Sends nothing. Needs matplotlib.

    python tests/evals/milestone3/reports/individual_testing_report/build_figures.py
"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1]
PILOT, REPLY, RISK, COACH = "live-20261227T075854Z", "live-reply-12", "live-risk-isolated-7", "live-coaching-3"
LEVELS = ["low", "medium", "high", "critical"]
BANDS = {"low": (0, 39), "medium": (40, 69), "high": (70, 89), "critical": (90, 100)}
BLUE, ORANGE, INK, MUTED, GRID, BAND = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#dfe3e8"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def load():
    """Every record once. The resumed folders contain copies of pilot records, which keep the pilot's run_id."""
    records, seen, copies = [], set(), Counter()
    for folder in (PILOT, REPLY, RISK, COACH):
        for line in (EVAL / "results" / folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = (r["run_id"], r["unit"], r["item_id"])
            if key in seen:
                copies[folder] += 1
                continue
            seen.add(key)
            records.append({**r, "folder": folder})
    return records, dict(copies)


def dataset(name):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "figures" / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def reply_figure(records):
    items = {i["id"]: i for i in dataset("reply_evaluation_dataset.json")["items"]}
    rows = [(items[r["item_id"]], r["output"]["evaluation_scores"]) for r in records if r["track"] == "reply"]
    order = {"good": 0, "average": 1, "poor": 2}
    rows.sort(key=lambda x: (order[x[0]["category"]], x[0]["id"]))
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    y, ticks, labels = 0, [], []
    out = []
    for n, (item, seen) in enumerate(rows):
        if n and rows[n - 1][0]["category"] != item["category"]:
            y += 0.9
        want = expected_scores(item)
        ax.plot([want["overall"], seen["overall"]], [y, y], color="#b9bec5", lw=2, zorder=1)
        same = want["overall"] == seen["overall"]
        ax.scatter(want["overall"], y, s=95 if same else 58, color=BLUE, edgecolor="white", lw=1.5, zorder=2)
        ax.scatter(seen["overall"], y, s=30 if same else 58, color=ORANGE, edgecolor="white", lw=1 if same else 1.5, zorder=3)
        ticks.append(y); labels.append(f"{item['category'].capitalize()}  {item['id']}")
        out.append({"id": item["id"], "category": item["category"], "expected": want, "predicted": seen})
        y += 1
    ax.set_yticks(ticks, labels); ax.invert_yaxis(); ax.tick_params(length=0)
    ax.set_xlim(0.9, 5.15); ax.set_xticks([1, 2, 3, 4, 5]); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.set_xlabel("Overall score (1 to 5)"); ax.spines["left"].set_visible(False)
    dots = [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=7.5, color=c, label=n) for c, n in ((BLUE, "Expected"), (ORANGE, "Predicted by the agent"))]
    ax.legend(handles=dots, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), handletextpad=0.2)
    save(fig, "1_reply_scores")
    return out


def expected_scores(item):
    e = item["expected"]
    s = e.get("scores") or e
    keys = ("tone", "empathy", "clarity", "accuracy")
    return {**{k: s[k] for k in keys}, "overall": sum(s[k] for k in keys) / 4}


def risk_rows(records, conversations, folder):
    turns = {t["id"]: t for c in conversations for t in c["turns"]}
    rows = []
    for r in records:
        if r["track"] == "risk" and r["kind"] == "customer_turn" and r["folder"] == folder:
            e, o = turns[r["item_id"]]["expected"], r["output"]["escalation_risk"]
            rows.append({"group": r["group_id"], "turn": r["turn"], "expected": e["risk_level"], "level": o["risk_level"], "score": o["risk_score"],
                         "rule_score": o["rule_score"], "llm_score": o["llm_score"], "expected_alert": e["alert"], "alert": o["alert"],
                         "model": next(c["model"] for c in r["llm_calls"] if c["ok"] and c["task"] == "escalation_risk")})
    return rows


def confusion_figure(isolated, integrated):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), gridspec_kw={"wspace": 0.42})
    for ax, rows, title in ((axes[0], isolated, "Isolated risk agent"), (axes[1], integrated, "Integrated pipeline")):
        counts = Counter((r["expected"], r["level"]) for r in rows)
        grid = [[counts[e, p] for p in LEVELS] for e in LEVELS]
        ax.imshow(grid, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f5f8fc", "#9dc8f7", "#1b64be"]), vmin=0, vmax=max(map(max, grid)))
        for i in range(4):
            for j in range(4):
                v = grid[i][j]
                ax.text(j, i, v, ha="center", va="center", fontsize=13, fontweight="bold" if i == j else "normal",
                        color="white" if v > 0.6 * max(map(max, grid)) else (INK if v else "#a0a0a0"))
        names = [x.capitalize() for x in LEVELS]
        ax.set_xticks(range(4), names); ax.set_yticks(range(4), names); ax.tick_params(length=0)
        ax.set_xticks([x - .5 for x in range(1, 4)], minor=True); ax.set_yticks([x - .5 for x in range(1, 4)], minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_xlabel("Predicted level"); ax.set_ylabel("Expected level")
        ax.set_title(f"{title}\n{len({r['group'] for r in rows})} conversation{'s' if len({r['group'] for r in rows}) > 1 else ''}, {len(rows)} turns")
    save(fig, "2_risk_confusion")


def progression_figure(isolated, integrated, conversations):
    groups = [(c["id"], isolated, "isolated") for c in conversations if any(r["group"] == c["id"] for r in isolated)] + [("RISK-ESC-01", integrated, "integrated")]
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.2), sharey=True, gridspec_kw={"hspace": 0.48, "wspace": 0.1})
    for ax, (gid, source, mode) in zip(axes.flat, groups):
        rows = [r for r in source if r["group"] == gid]
        for r in rows:
            lo, hi = BANDS[r["expected"]]
            ax.fill_between([r["turn"] - .5, r["turn"] + .5], lo, hi + (1 if hi < 100 else 0), color=BAND, lw=0)
        ax.axhline(70, color=MUTED, lw=1.2, ls=(0, (6, 4)))
        ax.plot([r["turn"] for r in rows], [r["score"] for r in rows], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        for r in rows:
            if r["alert"]:
                ax.scatter(r["turn"], 111, marker="v", s=48, color=ORANGE, zorder=4, clip_on=False)
            if r["expected_alert"]:
                ax.scatter(r["turn"], 111, marker="v", s=125, facecolor="none", edgecolor=INK, lw=1.1, zorder=3, clip_on=False)
        ax.set_xlim(.5, 6.5); ax.set_ylim(0, 118); ax.set_xticks(range(1, len(rows) + 1)); ax.set_yticks([0, 40, 70, 100]); ax.tick_params(length=0)
        ax.set_title(f"{gid}\n{mode}", fontsize=9.5)
        ax.spines["left"].set_visible(False)
    for ax in axes[1]: ax.set_xlabel("Customer turn")
    for ax in axes[:, 0]: ax.set_ylabel("Risk score")
    L = matplotlib.lines.Line2D
    fig.legend(handles=[L([], [], color=BLUE, lw=2, marker="o", ms=6, label="Agent's score"), matplotlib.patches.Patch(color=BAND, label="Expected level"),
                        L([], [], color=MUTED, lw=1.2, ls="--", label="Alert threshold, 70"), L([], [], ls="", marker="v", ms=7, color=ORANGE, label="Alert fired"),
                        L([], [], ls="", marker="v", ms=11, mfc="none", mec=INK, label="Alert expected")],
               frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, "3_risk_progression")


def latency_figure(records):
    names = [("intent_sentiment", "Intent and sentiment"), ("knowledge_recommendation", "Knowledge (2 calls)"), ("coaching_suggestion", "Coaching suggestion"),
             ("escalation_risk", "Escalation risk"), ("turn", "Complete customer turn"), ("reply_evaluation", "Reply evaluation")]
    result, panels = {}, []
    for title, folder in (("Pilot: no rate limits, 12 customer turns", PILOT), ("Coaching run: rate limited, 11 turns", COACH)):
        values = {k: [] for k, _ in names}
        for r in records:
            if r["folder"] != folder: continue
            if r["kind"] == "customer_turn": values["turn"].append(r["latency_ms"] / 1000)
            for agent, a in r["agents"].items():
                # for a reply, the whole request is the evaluation; the app reports no time of its own when it falls back
                ms = r["latency_ms"] if agent == "reply_evaluation" else a["latency_ms"]
                values[agent].append(ms / 1000)
        panels.append((title, values))
        result[folder] = {k: {"n": len(v), "median_s": round(st.median(v), 2), "min_s": round(min(v), 2), "max_s": round(max(v), 2)} for k, v in values.items()}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (title, values) in zip(axes, panels):
        for y, (k, _) in enumerate(names):
            v = sorted(values[k]); m = st.median(v)
            ax.scatter(v, [y + ((i % 3) - 1) * .13 for i in range(len(v))], s=22, color=BLUE, alpha=.45, lw=0)
            ax.plot([m, m], [y - .3, y + .3], color=ORANGE, lw=3, solid_capstyle="round")
            ax.text(1.0, y, f"{m:.1f} s", va="center", ha="right", fontsize=9.5, transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(names)), [n for _, n in names]); ax.tick_params(length=0); ax.set_xlim(0, max(max(v) for v in values.values()) * 1.2)
        ax.text(1.0, -.75, "Median", ha="right", fontsize=9, color=MUTED, transform=ax.get_yaxis_transform())
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.spines["left"].set_visible(False); ax.set_title(title); ax.set_xlabel("Seconds (scales differ)")
    axes[0].invert_yaxis()
    L = matplotlib.lines.Line2D
    fig.legend(handles=[L([], [], ls="", marker="o", ms=5, color=BLUE, alpha=.5, label="One run"), L([], [], color=ORANGE, lw=3, label="Median")],
               frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, .98))
    save(fig, "4_latency")
    return result


def coaching_figure(records):
    import csv
    with (EVAL / "results" / COACH / "results_coaching.csv").open(encoding="utf-8-sig") as handle:
        table = {r["item_id"]: r for r in csv.DictReader(handle)}
    want = {t["id"]: t["expected"] for s in dataset("coaching_suggestion_dataset.json")["scenarios"] for t in s["turns"]}
    turns = [r for r in records if r["track"] == "coaching" and r["kind"] == "customer_turn"]
    model = [r for r in turns if r["agents"]["coaching_suggestion"]["source"] == "live"]
    out = lambda r: r["output"]["coaching_suggestion"]  # noqa: E731
    with_ref, gaps = [r for r in model if want[r["item_id"]]["kb_refs"]], [r for r in model if want[r["item_id"]]["knowledge_gap"]]
    claims = {e["item_id"] for e in csv.DictReader((EVAL / "results" / COACH / "error_analysis.csv").open(encoding="utf-8-sig")) if e["error_type"] == "unsupported_claim_candidate"}
    checks = [
        ("Badge “Grounded in KB” backed by a cited source", sum(bool(out(r)["grounded_chunk_ids"]) for r in model), len(model)),
        ("Expected reference cited", sum(bool(set(out(r)["grounded_chunk_ids"]) & set(want[r["item_id"]]["kb_refs"])) for r in with_ref), len(with_ref)),
        ("Expected knowledge gap reported", sum(bool(out(r)["knowledge_gaps"]) for r in gaps), len(gaps)),
        ("No unsupported-claim candidate found by the rules", sum(r["item_id"] not in claims for r in model), len(model)),
    ]
    assert all(out(r)["is_grounded"] for r in turns) and len(table) == len(turns)
    fig, ax = plt.subplots(figsize=(8, 2.5))
    for y, (_, ok, n) in enumerate(checks):
        ax.barh(y, ok, height=.46, color=BLUE, label="Met" if not y else None)
        ax.barh(y, n - ok, left=ok + .06, height=.46, color=ORANGE, label="Not met" if not y else None)
        ax.text(n + .25, y, f"{ok} of {n}", va="center")
    ax.set_yticks(range(len(checks)), [c[0] for c in checks]); ax.invert_yaxis(); ax.tick_params(length=0)
    ax.set_xlim(0, 17); ax.set_xticks([0, 5, 10, 15]); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Suggestions written by a model (applicable turns only)")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "5_coaching_grounding")
    return {"turns": len(turns), "model_written": len(model), "fallback": [r["item_id"] for r in turns if r not in model],
            "badge_shown": sum(out(r)["is_grounded"] for r in turns), "checks": [{"check": c, "met": a, "of": n} for c, a, n in checks],
            "badge_without_source": [r["item_id"] for r in turns if not out(r)["grounded_chunk_ids"]], "claim_candidates": sorted(claims)}


def reliability(records):
    agents, calls = Counter(), Counter()
    fallbacks, tokens = [], Counter()
    for r in records:
        for name, a in r["agents"].items():
            agents[a["source"]] += 1
            agents["timed_out"] += bool(a["timed_out"])
            if a["source"] == "fallback":
                task = "reply_evaluation" if name == "reply_evaluation" else name
                fallbacks.append({"item": r["item_id"], "agent": name, "request_s": round(r["latency_ms"] / 1000, 1),
                                  "calls": [f"{c['model']}: " + ("truncated at %s tokens" % c["output_tokens"] if c.get("finish_reason") == "length" else "ok" if c["ok"] else f"HTTP {c['status_code']}")
                                            for c in r["llm_calls"] if c["task"] == task]})
        for c in r["llm_calls"]:
            calls[f"{r['folder']} | {c['model']} | {'answered' if c['ok'] else 'HTTP %s' % c['status_code']}"] += 1
            calls["truncated answers"] += c.get("finish_reason") == "length"
            for k in ("input_tokens", "output_tokens"): tokens[f"{c['model']} {k}"] += c.get(k) or 0
    return {"requests": len(records), "http_failures": sum(r["http_status"] >= 400 for r in records), "agent_runs": sum(v for k, v in agents.items() if k != "timed_out"),
            "agent_sources": dict(agents), "calls": dict(calls), "tokens": dict(tokens), "fallbacks": fallbacks}


def main():
    records, copies = load()
    conversations = dataset("escalation_risk_dataset.json")["conversations"]
    isolated, integrated = risk_rows(records, conversations, RISK), risk_rows(records, conversations, PILOT)
    confusion_figure(isolated, integrated)
    progression_figure(isolated, integrated, conversations)
    summary = {"unique_records": len(records), "copied_records_ignored": copies, "reply": reply_figure(records), "risk_isolated": isolated,
               "risk_integrated": integrated, "latency": latency_figure(records), "coaching": coaching_figure(records), "reliability": reliability(records)}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
