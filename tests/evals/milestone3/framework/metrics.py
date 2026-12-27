"""Metric functions. Pure: numbers in, numbers out. `None` means "cannot be calculated", never zero."""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

LEVELS = ["low", "medium", "high", "critical"]
BOOTSTRAP_SEED = 20261227


def ratio(part: float, whole: float) -> Optional[float]:
    return part / whole if whole else None


def mean(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if len(values) else None


def mae(predicted: Sequence[float], expected: Sequence[float]) -> Optional[float]:
    return mean([abs(p - e) for p, e in zip(predicted, expected, strict=True)])


def bias(predicted: Sequence[float], expected: Sequence[float]) -> Optional[float]:
    """Average signed error: positive means the agent scores too high."""
    return mean([p - e for p, e in zip(predicted, expected, strict=True)])


def within(predicted: Sequence[float], expected: Sequence[float], tolerance: float) -> Optional[float]:
    return mean([abs(p - e) <= tolerance for p, e in zip(predicted, expected, strict=True)])


def average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.array([(array < v).sum() + ((array == v).sum() + 1) / 2 for v in array])


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Rank correlation with average ranks for ties. None if fewer than 3 pairs or a side is constant."""
    if len(a) != len(b):
        raise ValueError("spearman needs two sequences of equal length")
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(np.corrcoef(average_ranks(a), average_ranks(b))[0, 1])


def weighted_kappa(a: Sequence[int], b: Sequence[int], low: int = 1, high: int = 5) -> Optional[float]:
    """Cohen's kappa with quadratic weights, for two raters on an ordered scale."""
    if not a or len(a) != len(b):
        return None
    size = high - low + 1
    observed = np.zeros((size, size))
    for x, y in zip(a, b):
        observed[x - low, y - low] += 1
    chance = np.outer(observed.sum(1), observed.sum(0)) / len(a)
    weights = np.array([[(i - j) ** 2 for j in range(size)] for i in range(size)], dtype=float)
    disagreement = (weights * chance).sum()
    return None if disagreement == 0 else float(1 - (weights * observed).sum() / disagreement)


def confusion(expected: Sequence[Any], observed: Sequence[Any], labels: Sequence[Any]) -> List[List[int]]:
    """Rows are expected labels, columns are observed labels."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for e, o in zip(expected, observed, strict=True):
        matrix[index[e]][index[o]] += 1
    return matrix


def binary_scores(expected: Sequence[bool], observed: Sequence[bool]) -> Dict[str, Optional[float]]:
    pairs = list(zip(expected, observed, strict=True))
    tp = sum(e and o for e, o in pairs)
    fp = sum(o and not e for e, o in pairs)
    fn = sum(e and not o for e, o in pairs)
    tn = len(pairs) - tp - fp - fn
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": ratio(tp + tn, len(pairs)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, fn + tp),
    }


def class_scores(expected: Sequence[str], observed: Sequence[str], labels: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Precision, recall and F1 for each label, each label against the rest."""
    return {
        label: {
            **binary_scores([e == label for e in expected], [o == label for o in observed]),
            "support": sum(e == label for e in expected),
        }
        for label in labels
    }


def macro_f1(expected: Sequence[str], observed: Sequence[str], labels: Sequence[str]) -> Optional[float]:
    """Mean F1 over labels that occur in the expected or observed values."""
    return mean([s["f1"] for s in class_scores(expected, observed, labels).values() if s["f1"] is not None])


def level_distance(expected: str, observed: str) -> int:
    """Positive: the agent rated the risk too high."""
    return LEVELS.index(observed) - LEVELS.index(expected)


def match_alerts(expected: Sequence[int], observed: Sequence[int], tolerance: int = 1) -> Dict[str, list]:
    """Pair alerts of ONE conversation by turn number, closest first, each alert used once."""
    free_e, free_o, pairs = set(expected), set(observed), []
    for _, e, o in sorted((abs(e - o), e, o) for e in free_e for o in free_o if abs(e - o) <= tolerance):
        if e in free_e and o in free_o:
            free_e.discard(e)
            free_o.discard(o)
            pairs.append((e, o))
    return {"pairs": sorted(pairs), "missed": sorted(free_e), "extra": sorted(free_o)}


def level_transitions(levels: Sequence[str], before: str = "high", after: str = "critical") -> List[int]:
    """Turn numbers (from 1) where the level moves from `before` to `after` in consecutive turns."""
    return [i + 1 for i in range(1, len(levels)) if levels[i - 1] == before and levels[i] == after]


def repeated_alerts(levels: Sequence[str], alerts: Sequence[bool]) -> List[int]:
    """Turns whose alert is not allowed by the rules: the level did not rise into or within high/critical."""
    return [
        i + 1 for i, alert in enumerate(alerts)
        if alert and i and LEVELS.index(levels[i]) <= LEVELS.index(levels[i - 1])
    ]


def latency_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=float)
    return {
        "n": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)), "max": float(array.max()),
    }


def cluster_interval(
    groups: Dict[str, List[Any]],
    statistic: Callable[[List[Any]], Optional[float]],
    resamples: int = 2000,
) -> Tuple[Optional[float], Optional[float]]:
    """95% bootstrap interval that resamples whole groups, because turns in one conversation are related."""
    names = sorted(name for name, rows in groups.items() if rows)
    if len(names) < 3:
        return None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = []
    for _ in range(resamples):
        rows = [row for name in rng.choice(names, len(names)) for row in groups[name]]
        value = statistic(rows)
        if value is not None and not math.isnan(value):
            results.append(value)
    if len(results) < resamples * 0.9:  # the statistic is undefined too often to trust
        return None, None
    return float(np.percentile(results, 2.5)), float(np.percentile(results, 97.5))
