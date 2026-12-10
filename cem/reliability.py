"""Online source-reliability estimation (Dawid-Skene-lite).

A report is scored against the filter's belief only when that belief was
already confident (MAP prob >= gate) *before* seeing the report, which avoids a
source grading itself.  Beta(a, b) prior keeps estimates sane for rare sources.
"""
from __future__ import annotations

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
