"""How much context a reader gets.

Arms are compared on equal budgets counted in tokens.  `tiktoken` is used when it
is installed; otherwise tokens are estimated from word and punctuation pieces,
and every run records which of the two it used.  The "chars" unit reproduces the
runs published before token budgets existed.
"""
from __future__ import annotations

import re
from collections.abc import Callable

LIMITS = {"tokens": 4000, "chars": 16000}
ENCODING = "o200k_base"
# a word of up to eight letters, three digits, or one other sign, with the space before it
PIECE = re.compile(r"\s*(?:[A-Za-z]{1,8}|\d{1,3}|[^\sA-Za-z\d])|\s+")


def _encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding(ENCODING)
    except Exception:  # not installed, or its vocabulary cannot be fetched
        return None


class Budget:
    def __init__(self, unit: str = "tokens", limit: int | None = None, encoder: Callable | None = _encoder):
        if unit not in LIMITS:
            raise ValueError(f"unit must be one of {tuple(LIMITS)}")
        self.unit, self.limit = unit, LIMITS[unit] if limit is None else limit
        self._encoding = encoder() if encoder and unit == "tokens" else None

    def size(self, text: str) -> int:
        if self.unit == "chars":
            return len(text)
        if self._encoding is None:
            return sum(1 for _ in PIECE.finditer(text))
        return len(self._encoding.encode(text, disallowed_special=()))

    def truncate(self, text: str, n: int) -> str:
        """The longest start of `text` within n units."""
        if self.unit == "chars":
            return text[:n]
        if self._encoding is None:
            end = 0
            for i, piece in enumerate(PIECE.finditer(text)):
                if i >= n:
                    break
                end = piece.end()
            return text[:end]
        ids = self._encoding.encode(text, disallowed_special=())
        return text if len(ids) <= n else self._encoding.decode(ids[:n])

    def describe(self) -> dict:
        how = "characters" if self.unit == "chars" else (
            f"tiktoken {ENCODING}" if self._encoding is not None else "estimate from word and punctuation pieces")
        return {"unit": self.unit, "limit": self.limit, "counted with": how}


_current = Budget("chars")


def use(unit: str) -> Budget:
    """Set the budget of this run (the experiment scripts call this once)."""
    global _current
    _current = Budget(unit)
    return _current


def current() -> Budget:
    return _current
