"""Charts as SVG text, because no plotting library is installed. Hover text is in <title>; values are also in the CSVs."""

from html import escape
from typing import Any, Dict, List, Optional, Sequence

from .metrics import LEVELS, latency_summary

SURFACE, TEXT, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, BAND = "#257de0", "#f47230", "#257de0"
RAMP = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
BANDS = {"low": (0, 40), "medium": (40, 70), "high": (70, 90), "critical": (90, 100)}


def _text(x, y, value, size=12, fill=TEXT, anchor="start", weight="400") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(str(value))}</text>')


def _line(x1, y1, x2, y2, color=GRID, width=1.0, dash="") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{extra}/>'


def _document(width: int, height: int, title: str, subtitle: str, label: str, parts: Sequence[str]) -> str:
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-label="{escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        _text(24, 30, title, 16, weight="600"), _text(24, 50, label, 12, weight="600"), _text(24, 68, subtitle, 12, MUTED),
    ]
    return "\n".join([*head, *parts, "</svg>"]) + "\n"


def risk_progression(rows: Sequence[Dict[str, Any]], label: str) -> str:
    """One small chart per conversation: observed score, expected range, threshold and alerts."""
    names: List[str] = list(dict.fromkeys(r["group_id"] for r in rows))
    columns, cell_w, cell_h, top = 3, 330, 216, 124
    width, height = 24 + columns * cell_w + 64, top + -(-len(names) // columns) * cell_h + 12
    parts = [  # legend
        f'<rect x="24" y="82" width="22" height="12" fill="{BAND}" fill-opacity="0.14"/>', _text(52, 92, "Expected range"),
        _line(160, 88, 184, 88, BLUE, 2), f'<circle cx="172" cy="88" r="4" fill="{BLUE}" stroke="{SURFACE}" stroke-width="2"/>', _text(192, 92, "Observed score"),
        f'<path d="M306 82 l6 11 h-12 z" fill="{ORANGE}"/>', _text(318, 92, "Alert raised"),
        f'<path d="M418 83.5 l5 9 h-10 z" fill="none" stroke="{MUTED}" stroke-width="1.5"/>', _text(430, 92, "Alert expected"),
        _line(536, 88, 560, 88, MUTED, 1.5, "6 4"), _text(568, 92, "Alert threshold 70"),
    ]
    for index, name in enumerate(names):
        turns = [r for r in rows if r["group_id"] == name]
        left, y0 = 24 + (index % columns) * cell_w + 28, top + (index // columns) * cell_h + 34
        plot_w, plot_h = cell_w - 62, 116
        step = plot_w / len(turns)
        x = lambda i: left + step * (i + 0.5)  # noqa: E731
        y = lambda v: y0 + plot_h * (1 - v / 100)  # noqa: E731
        parts.append(_text(left - 28, y0 - 20, name, 12, weight="600"))
        for tick in (0, 50, 100):
            parts += [_line(left, y(tick), left + plot_w, y(tick)), _text(left - 6, y(tick) + 4, tick, 11, MUTED, "end")]
        for i, t in enumerate(turns):
            low, high = BANDS[t["expected_level"]]
            parts.append(f'<rect x="{x(i) - step / 2:.1f}" y="{y(high):.1f}" width="{step:.1f}" height="{y(low) - y(high):.1f}" fill="{BAND}" fill-opacity="0.14"/>')
        parts.append(_line(left, y(70), left + plot_w, y(70), MUTED, 1.5, "6 4"))
        path: List[str] = []
        for i, t in enumerate(turns):
            if t["risk_score"] is None:
                path.append("")  # a missing score breaks the line instead of being drawn through
            else:
                path.append(f'{"L" if path and path[-1] else "M"}{x(i):.1f} {y(t["risk_score"]):.1f}')
        parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for i, t in enumerate(turns):
            parts.append(_text(x(i), y0 + plot_h + 15, f"T{i + 1}", 11, MUTED, "middle"))
            if t["risk_score"] is None:
                parts.append(_text(x(i), y(50) - 4, "no score", 11, MUTED, "middle"))
            else:
                hover = f'{t["item_id"]}: score {t["risk_score"]} ({t["observed_level"]}), expected {t["expected_level"]}, source {t["source"]}'
                hollow = t["source"] not in ("live", "mocked")
                fill, stroke = (SURFACE, BLUE) if hollow else (BLUE, SURFACE)
                parts.append(f'<circle cx="{x(i):.1f}" cy="{y(t["risk_score"]):.1f}" r="4.5" fill="{fill}" stroke="{stroke}" stroke-width="2"><title>{escape(hover)}</title></circle>')
            base = y0 + plot_h + 32
            if t["expected_alert"]:
                parts.append(f'<path d="M{x(i) + (8 if t["observed_alert"] else 0):.1f} {base - 10:.1f} l5 9 h-10 z" fill="none" stroke="{MUTED}" stroke-width="1.5"><title>{t["item_id"]}: alert expected</title></path>')
            if t["observed_alert"]:
                parts.append(f'<path d="M{x(i) - (8 if t["expected_alert"] else 0):.1f} {base - 11:.1f} l6 11 h-12 z" fill="{ORANGE}"><title>{t["item_id"]}: alert raised</title></path>')
    return _document(width, height, "Escalation risk by turn", "Score 0-100. A hollow point is a rule-only fallback without a model answer.", label, parts)


def confusion_matrix(matrix: Sequence[Sequence[int]], names: Sequence[str], label: str, title: str, subtitle: str) -> str:
    cell, left, top = 84, 128, 128
    largest = max((v for row in matrix for v in row), default=0)
    size = cell * len(names)
    parts = [_text(left + size / 2, top - 30, "Observed", 12, MUTED, "middle"), _text(24, top - 10, "Expected", 12, MUTED)]
    for i, name in enumerate(names):
        parts += [_text(left + cell * (i + 0.5), top - 10, name, 12, anchor="middle"), _text(left - 12, top + cell * (i + 0.5) + 4, name, 12, anchor="end")]
        for j, other in enumerate(names):
            value = matrix[i][j]
            shade = 0 if not largest else round(value / largest * (len(RAMP) - 1))
            fill = "#f5f5f5" if value == 0 else RAMP[shade]
            parts.append(f'<rect x="{left + cell * j + 1}" y="{top + cell * i + 1}" width="{cell - 2}" height="{cell - 2}" fill="{fill}"><title>expected {name}, observed {other}: {value}</title></rect>')
            parts.append(_text(left + cell * (j + 0.5), top + cell * (i + 0.5) + 6, value, 16, "#ffffff" if value and shade >= 7 else TEXT, "middle", "600"))
    return _document(max(left + size + 40, 560), top + size + 32, title, subtitle, label, parts)


def _ticks(largest: float) -> List[float]:
    raw, power = max(largest, 1e-6) / 4, 1.0
    while power * 10 <= raw:
        power *= 10
    while power > raw:
        power /= 10
    step = next(s * power for s in (1, 2, 5, 10) if s * power >= raw)
    return [step * i for i in range(int(largest / step) + 2)]


def latency(rows: Sequence[Dict[str, Any]], label: str, note: str) -> Optional[str]:
    """Every request and agent time as a dot, with median and P95 marks."""
    order = [("request", "customer_turn"), ("request", "scripted_reply"), ("request", "reply_evaluation"),
             ("agent", "intent_sentiment"), ("agent", "knowledge_recommendation"), ("agent", "coaching_suggestion"),
             ("agent", "escalation_risk"), ("agent", "reply_evaluation")]
    groups = [(key, [r for r in rows if (r["level"], r["name"]) == key]) for key in order]
    groups = [(key, items) for key, items in groups if items]
    if not groups:
        return None
    ticks = _ticks(max(r["latency_ms"] for _, items in groups for r in items))
    left, top, row_h, plot_w = 300, 130, 40, 600
    bottom = top + row_h * len(groups)
    x = lambda v: left + plot_w * v / ticks[-1]  # noqa: E731
    parts = [
        f'<circle cx="30" cy="88" r="4" fill="{BLUE}" fill-opacity="0.45"/>', _text(42, 92, "One response"),
        f'<circle cx="150" cy="88" r="4" fill="{ORANGE}" fill-opacity="0.7"/>', _text(162, 92, "Fallback or failure"),
        _line(294, 80, 294, 96, TEXT, 2), _text(302, 92, "Median"), _line(368, 80, 368, 96, MUTED, 2, "3 2"), _text(376, 92, "P95"),
    ]
    for tick in ticks:
        parts += [_line(x(tick), top, x(tick), bottom), _text(x(tick), bottom + 18, f"{tick:g}", 11, MUTED, "middle")]
    parts.append(_text(left + plot_w / 2, bottom + 38, "Milliseconds", 12, MUTED, "middle"))
    for index, ((level, name), items) in enumerate(groups):
        y = top + row_h * (index + 0.5)
        s = latency_summary([r["latency_ms"] for r in items])
        parts.append(_text(24, y + 4, f"{name.replace('_', ' ')} ({level}, n={s['n']})"))
        for i, r in enumerate(items):
            bad = r["source"] in ("fallback", "failed")
            parts.append(f'<circle cx="{x(r["latency_ms"]):.1f}" cy="{y + (i % 5 - 2) * 3:.1f}" r="4" fill="{ORANGE if bad else BLUE}" fill-opacity="{0.7 if bad else 0.45}"><title>{escape(r["item_id"])}: {r["latency_ms"]:g} ms, {r["source"]}</title></circle>')
        for value, color, dash, title in ((s["median"], TEXT, "", "median"), (s["p95"], MUTED, "3 2", "P95")):
            parts.append(f'<g>{_line(x(value), y - 14, x(value), y + 14, color, 2, dash)}<title>{title} {value:.0f} ms</title></g>')
    return _document(left + plot_w + 40, bottom + 56, "Response time", note, label, parts)


__all__ = ["LEVELS", "confusion_matrix", "latency", "risk_progression"]
