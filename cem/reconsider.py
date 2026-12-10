"""Reconsideration before acting (Algorithm 6).

`before_act` asks the one question that most raises the joint validity of what a
decision rests on per unit of cost, folds the answer into the ledger as ordinary
evidence, and repeats until acting is cheaper than asking, nothing useful is
left to ask, or the user-burden budget is spent.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .ledger import Slot
from .memory import ChronoEpistemicMemory

VERIFIED_SOURCE = "verification"

# verify(subject, relation, believed_value) -> True (confirmed), False (denied),
# any other value (the correct one), or None (no answer)
Verifier = Callable[[str, str, object], object]


@dataclass
class Question:
    slot: Slot
    value: object
    confidence: float
    gain: float    # rise in joint validity if confirmed
    cost: float

    @property
    def priority(self) -> float:
        return self.gain / self.cost if self.cost > 0 else math.inf


@dataclass
class Decision:
    act: bool
    validity: float
    reason: str
    asked: list[Question] = field(default_factory=list)


class VerificationBudget:
    """At most `limit` questions in any window of `window` days."""

    def __init__(self, limit: int, window: float = 7.0):
        self.limit, self.window = limit, window
        self._asked: list[float] = []

    def remaining(self, t: float) -> int:
        self._asked = [a for a in self._asked if a > t - self.window]
        return max(0, self.limit - len(self._asked))

    def spend(self, t: float) -> None:
        self._asked.append(t)


def _cost_of(cost_verify: float | dict[str, float], relation: str) -> float:
    if isinstance(cost_verify, dict):
        return cost_verify.get(relation, cost_verify.get("*", 1.0))
    return cost_verify


def rank_questions(memory: ChronoEpistemicMemory, beliefs: Sequence[object],
                   cost_verify: float | dict[str, float] = 1.0, t: float | None = None,
                   min_gain: float = 1e-3) -> list[Question]:
    t = memory.now if t is None else t
    current = memory.validity(beliefs, t)
    premises = memory.support(beliefs)
    for b in beliefs:  # a bare premise tuple is its own support
        if not isinstance(b, str):
            premises.setdefault(f"direct:{b!r}", (b[0], b[1], b[2]))
    out = []
    for pid, (s, r, v) in premises.items():
        p = memory.prop_conf_of(s, r, v, t)
        if pid.startswith("direct:"):
            gain = current / p - current if p > 0 else 1.0
        else:
            gain = memory.validity(beliefs, t, assume=[pid]) - current
        if gain > min_gain:
            out.append(Question((s, r), v, p, gain, _cost_of(cost_verify, r)))
    return sorted(out, key=lambda q: (-q.priority, repr(q.slot)))


def batch_by_subject(questions: Sequence[Question], size: int = 3) -> list[list[Question]]:
    """Group questions about one subject so they can be asked in one turn."""
    groups: dict[str, list[Question]] = {}
    for q in questions:
        groups.setdefault(q.slot[0], []).append(q)
    return [g[i:i + size] for g in groups.values() for i in range(0, len(g), size)]


def before_act(memory: ChronoEpistemicMemory, beliefs: Sequence[object], cost_error: float,
               cost_verify: float | dict[str, float] = 1.0, verify: Verifier | None = None,
               t: float | None = None, budget: VerificationBudget | None = None) -> Decision:
    t = memory.now if t is None else t
    memory.reliability.fixed.setdefault(VERIFIED_SOURCE, 0.995)
    asked: list[Question] = []
    done: set[tuple[Slot, object]] = set()
    while True:
        p = memory.validity(beliefs, t)
        open_questions = [q for q in rank_questions(memory, beliefs, cost_verify, t) if (q.slot, q.value) not in done]
        cheapest = min((q.cost for q in open_questions), default=_cost_of(cost_verify, "*"))
        if (1.0 - p) * cost_error <= cheapest:
            return Decision(True, p, "expected error cost is below the cost of checking", asked)
        if not open_questions:
            return Decision(False, p, "nothing left to check would make this safe", asked)
        if verify is None:
            return Decision(False, p, "verification needed", open_questions[:1])
        if budget is not None and not budget.remaining(t):
            return Decision(False, p, "verification budget spent", asked)
        q = open_questions[0]
        done.add((q.slot, q.value))
        answer = verify(q.slot[0], q.slot[1], q.value)
        if budget is not None:
            budget.spend(t)
        asked.append(q)
        if answer is None:
            continue
        when = max(t, memory.now)
        if answer is False:
            memory.observe(*q.slot, q.value, VERIFIED_SOURCE, when, modality="negate")
        else:
            memory.observe(*q.slot, q.value if answer is True else answer, VERIFIED_SOURCE, when)
        t = when
