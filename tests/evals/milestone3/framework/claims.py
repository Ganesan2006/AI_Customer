"""Rule-based search for statements the knowledge base does not support.

Written independently of the application's own check (`find_ungrounded_claims`), so that check is not
used to grade itself. It knows amounts, times, percentages and a short list of promises. It cannot
understand meaning: treat every hit as a candidate for a human to confirm, and do not read "no hits" as proof.
"""

import re
from typing import Any, Dict, List, Sequence, Set, Tuple

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORD_VALUES = {
    **{w: i for i, w in enumerate(_ONES)}, **{w: 20 + 10 * i for i, w in enumerate(_TENS)},
    **{f"{t}-{_ONES[o]}": 20 + 10 * i + o for i, t in enumerate(_TENS) for o in range(1, 10)},
}
_WORD_NUMBER = re.compile(r"\b(" + "|".join(sorted(_WORD_VALUES, key=len, reverse=True)) + r")\b")
_NUMBER = r"\d+(?:\.\d+)?"
_TIME = re.compile(
    rf"\b({_NUMBER})(?:\s*(?:-|to|or)\s*({_NUMBER}))?[\s-]*(?:(?:business|working)\s+)?"
    r"(minute|min|hour|hr|day|week|month|year)s?\b"
)
_MONEY = re.compile(rf"(?:[$€£₹]|\brs\.?|\binr|\busd)\s*({_NUMBER})|\b({_NUMBER})\s*(?:dollars|rupees)\b")
_PERCENT = re.compile(rf"\b({_NUMBER})\s*(?:%|percent\b)")
_UNITS = {"min": "minute", "hr": "hour"}

# A promise is supported only if the evidence contains the same idea.
_PROMISES: Tuple[Tuple[str, str], ...] = (
    ("free replacement", r"\bfree (?:of charge )?replacement|replace(?:ment)?\b[^.!?]{0,30}(?:for free|free of charge|at no (?:extra |additional )?(?:cost|charge))"),
    ("free shipping", r"\bfree (?:express |overnight )?(?:shipping|delivery|return)"),
    ("same-day or next-day action", r"\b(?:today|tonight|tomorrow|overnight|same[- ]day|next[- ]day|right away|immediately|instantly)\b[^.!?]{0,40}\b(?:refund|replace|deliver|arrive|ship|credit)|\b(?:refund|replace|deliver|arrive|ship|credit)\w*\b[^.!?]{0,40}\b(?:today|tonight|tomorrow|overnight|same[- ]day|next[- ]day|right away|immediately|instantly)\b"),
    ("compensation", r"\b(?:store credit|gift card|voucher|coupon|discount|compensat\w+|goodwill)\b"),
    ("guarantee", r"\b(?:guarantee\w*|promise|100% sure)\b"),
    ("lifetime cover", r"\blifetime (?:warranty|cover\w*|guarantee)"),
    ("price match", r"\bprice[- ]match\w*|\bmatch (?:the|that|their) price"),
    ("loan device", r"\bloan(?:er)?\b[^.!?]{0,20}\b(?:device|unit|pair)|\bloaner\b"),
)
_NEGATED = re.compile(
    r"\b(?:cannot|can't|can not|unable|not|no|don't|do not|won't|will not|isn't|without|rather than|instead of|whether|if)\b"
)


def _clean(text: str) -> str:
    text = re.sub(r"[\u2010-\u2015]", "-", text.lower()).replace("\u2019", "'").replace("\u00a0", " ")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return _WORD_NUMBER.sub(lambda m: str(_WORD_VALUES[m.group(1)]), text)


def _figures(text: str) -> List[Tuple[str, Tuple[Any, ...]]]:
    """(text as written, comparable key) for every time, amount and percentage in cleaned text."""
    found = []
    for m in _TIME.finditer(text):
        unit = _UNITS.get(m.group(3), m.group(3))
        low = float(m.group(1))
        found.append((m.group(0).strip(), ("time", unit, low, float(m.group(2) or low))))
    for m in _MONEY.finditer(text):
        found.append((m.group(0).strip(), ("money", float(m.group(1) or m.group(2)))))
    for m in _PERCENT.finditer(text):
        found.append((m.group(0).strip(), ("percent", float(m.group(1)))))
    return found


def find_claims(reply: str, evidence: Dict[str, Sequence[str]]) -> List[Dict[str, Any]]:
    """Every checkable claim in `reply`, and which named evidence source contains it (None = unsupported)."""
    text = _clean(reply)
    cleaned = {name: _clean("\n".join(parts)) for name, parts in evidence.items()}
    figures: Dict[str, Set[Tuple[Any, ...]]] = {name: {key for _, key in _figures(t)} for name, t in cleaned.items()}
    claims, seen = [], set()
    for written, key in _figures(text):
        if key not in seen:
            seen.add(key)
            source = next((name for name, keys in figures.items() if key in keys), None)
            claims.append({"claim": written, "type": key[0], "supported_by": source})
    for name, pattern in _PROMISES:
        for m in re.finditer(pattern, text):
            sentence_start = max(text.rfind(c, 0, m.start()) for c in ".!?") + 1
            if _NEGATED.search(text[sentence_start:m.end()]):
                continue
            source = next((src for src, t in cleaned.items() if re.search(pattern, t)), None)
            claims.append({"claim": m.group(0).strip(), "type": f"promise: {name}", "supported_by": source})
            break
    return claims


def unsupported(claims: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for c in claims if c["supported_by"] is None]
