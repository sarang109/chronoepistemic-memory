"""Online source-reliability estimation (Dawid-Skene-lite).

A report is scored against the filter's belief only when that belief was
already confident (MAP prob >= gate) *before* seeing the report, which avoids a
source grading itself.  Beta(a, b) prior keeps estimates sane for rare sources.
"""
from __future__ import annotations

import copy
from collections import defaultdict


class SourceReliability:
    def __init__(self, prior_a: float = 8.0, prior_b: float = 2.0, gate: float = 0.9,
                 floor: float = 0.05, ceil: float = 0.995):
        self.a0, self.b0, self.gate = prior_a, prior_b, gate
        self.floor, self.ceil = floor, ceil
        self.agree = defaultdict(float)
        self.total = defaultdict(float)
        self.fixed = {}

    def reset(self) -> None:
        """Forget learned counts (pinned values are configuration and stay)."""
        self.agree.clear()
        self.total.clear()

    def fork(self) -> SourceReliability:
        """An independent copy of the track records."""
        twin = copy.copy(self)
        twin.agree, twin.total, twin.fixed = self.agree.copy(), self.total.copy(), self.fixed.copy()
        return twin

    def fix(self, source: str, rho: float) -> None:
        """Pin a reliability (e.g. a verified tool API or an explicit user correction)."""
        if not 0.0 <= rho <= 1.0:
            raise ValueError("reliability must be in [0, 1]")
        self.fixed[source] = rho

    def rho(self, source: str) -> float:
        if source in self.fixed:
            return self.fixed[source]
        r = (self.a0 + self.agree[source]) / (self.a0 + self.b0 + self.total[source])
        return min(max(r, self.floor), self.ceil)

    def record(self, source: str, agreed: bool) -> None:
        self.total[source] += 1
        if agreed:
            self.agree[source] += 1

    def score(self, source: str, reported, map_value, map_prob: float, negated: bool = False) -> None:
        if map_value is None or map_prob < self.gate:
            return
        self.record(source, (reported == map_value) != negated)


class DerivationReliability:
    """Learn q for each kind of inference from later checks of its conclusions.

    A conclusion drawn from premises of joint confidence c is valid with
    probability q*c, so q is the MAP estimate over (c, outcome) pairs under a
    Beta prior.  Outcomes are keyed by derived id so erasure can remove them."""

    def __init__(self, prior_a: float = 9.0, prior_b: float = 1.0):
        self.a, self.b = prior_a, prior_b
        self.outcomes: dict[str, list[tuple[str, float, bool]]] = {}  # rule -> [(did, c, valid)]

    def record(self, rule: str, did: str, premise_confidence: float, valid: bool) -> None:
        self.outcomes.setdefault(rule, []).append((did, min(max(premise_confidence, 0.0), 1.0), valid))

    def forget(self, did: str) -> None:
        for rule, rows in self.outcomes.items():
            self.outcomes[rule] = [row for row in rows if row[0] != did]

    def q(self, rule: str) -> float:
        rows = self.outcomes.get(rule, [])

        def score(q: float) -> float:  # derivative of the log posterior, decreasing in q
            total = (self.a - 1) / q - (self.b - 1) / (1 - q)
            for _, c, valid in rows:
                if c > 0:
                    total += 1 / q if valid else -c / (1 - q * c)
            return total

        lo, hi = 1e-6, 1 - 1e-9
        if score(hi) >= 0:
            return hi
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if score(mid) > 0 else (lo, mid)
        return (lo + hi) / 2
