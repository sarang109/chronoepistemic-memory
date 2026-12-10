"""Entity and value canonicalisation.

A wrong slot key undoes everything downstream, so matching is conservative:
exact alias first, then near-identical spelling, then an optional confirmation
callback for the doubtful band; otherwise the name is treated as new.
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Callable


def fold(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().strip(".,;:!?\"'")).casefold()


class Resolver:
    def __init__(self, auto: float = 0.92, ask: float = 0.75,
                 confirm: Callable[[str, str], bool] | None = None):
        self.auto, self.ask, self.confirm = auto, ask, confirm
        self._canonical: dict[str, str] = {}  # folded surface form -> canonical name
        self._learned: set[str] = set()       # names that came from stored data, not configuration

    def add_alias(self, alias: str, canonical: str) -> None:
        self._canonical.setdefault(fold(canonical), canonical)
        self._canonical[fold(alias)] = canonical

    def forget(self, canonical: str) -> None:
        self._canonical = {k: v for k, v in self._canonical.items() if v != canonical}
        self._learned.discard(canonical)

    def learn(self, name: str) -> None:
        self._learned.add(name)
        self.add_alias(name, name)

    def retain(self, live: set[str]) -> None:
        """Drop names learned from data that is no longer stored."""
        for name in self._learned - live:
            self.forget(name)

    def resolve(self, name: str) -> str:
        key = fold(name)
        if key in self._canonical:
            return self._canonical[key]
        close = difflib.get_close_matches(key, self._canonical, n=1, cutoff=self.ask)
        if close:
            candidate = self._canonical[close[0]]
            score = difflib.SequenceMatcher(None, key, close[0]).ratio()
            same_digits = re.findall(r"\d+", key) == re.findall(r"\d+", close[0])  # v18 is not v19
            if same_digits and (score >= self.auto or (self.confirm and self.confirm(name, candidate))):
                self._canonical[key] = candidate
                return candidate
        display = re.sub(r"\s+", " ", str(name).strip().strip(".,;:!?\"'"))
        self._canonical[key] = display
        self._learned.add(display)
        return display
