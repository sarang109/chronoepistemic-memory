"""The statistics the experiments report."""
from __future__ import annotations

import math
import random
from collections.abc import Hashable, Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def brier(probabilities: Sequence[float], outcomes: Sequence[float]) -> float:
    return mean([(p - y) ** 2 for p, y in zip(probabilities, outcomes)])


def auroc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Probability that a random positive outranks a random negative; ties count half."""
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + 1 + j) / 2
        i = j
    positives = sum(1 for y in labels if y)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    return (sum(r for r, y in zip(ranks, labels) if y) - positives * (positives + 1) / 2) / (positives * negatives)


def ece(probabilities: Sequence[float], outcomes: Sequence[float], bins: int = 10) -> float:
    total = 0.0
    for b in range(bins):
        members = [(p, y) for p, y in zip(probabilities, outcomes)
                   if b / bins <= p < (b + 1) / bins or (b == bins - 1 and p == 1.0)]
        if members:
            total += abs(sum(p - y for p, y in members))
    return total / len(probabilities) if probabilities else float("nan")


def paired_bootstrap(a: Sequence[float], b: Sequence[float], clusters: Sequence[Hashable] | None = None,
                     resamples: int = 10000, seed: int = 0) -> dict:
    """Mean of a - b with a 95% percentile interval and a two-sided p-value,
    resampling whole clusters of dependent items."""
    groups: dict[Hashable, list[float]] = {}
    for i, (x, y) in enumerate(zip(a, b)):
        entry = groups.setdefault(i if clusters is None else clusters[i], [0.0, 0.0])
        entry[0] += x - y
        entry[1] += 1
    totals = list(groups.values())
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = rng.choices(totals, k=len(totals))
        draws.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    below = sum(d <= 0 for d in draws)
    above = sum(d >= 0 for d in draws)
    return {"difference": sum(d for d, _ in totals) / sum(n for _, n in totals),
            "ci95": [draws[int(0.025 * (resamples - 1))], draws[round(0.975 * (resamples - 1))]],
            "p": min(1.0, 2 * (min(below, above) + 1) / (resamples + 1))}


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided p-value for paired right/wrong outcomes."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    adjusted, running = {}, 0.0
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * p))
        adjusted[name] = running
    return adjusted
