"""What a verifier says: one model, used to price a question, to simulate a
verifier and, through `slot_filter.likelihoods`, to learn from the answer.

An open question, "is it still v?" about a value that excludes the others: the
verifier has a value in mind, the true one with probability rho and otherwise
one of the D - 1 others.  It says yes (True), names that value, or, in a share
`deny_share` of its disagreements, says only "no" (False), which therefore means
"some value other than v".

A closed question (did it happen, is it among them): yes or no, right with
probability rho.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence

from .slot_filter import likelihoods

UNSEEN = object()  # stands for any value never reported


def open_answers(prob: Callable[[object], float], believed, values: Iterable, domain: int, rho: float,
                 deny_share: float) -> list[tuple[object, float]]:
    """(answer, probability) for each answer to "is it `believed`?" when the
    truth is distributed as `prob`.  `values` are those that can be told apart;
    `UNSEEN` stands for all the others.  With nothing believed there is nothing
    to confirm or deny, and the verifier names a value."""
    hit, miss = likelihoods(rho, domain)

    def named(value) -> float:
        p = prob(value)
        return hit * p + miss * (1.0 - p)

    others = [v for v in values if v != believed]
    unseen = domain - len(others) - (believed is not None)
    out, share = [], 1.0
    if believed is not None:
        yes = named(believed)
        out, share = [(True, yes), (False, deny_share * (1.0 - yes))], 1.0 - deny_share
    out += [(v, share * named(v)) for v in others]
    if unseen > 0:
        out.append((UNSEEN, share * unseen * named(UNSEEN)))
    return out


def closed_answers(p: float, rho: float) -> list[tuple[bool, float]]:
    """(answer, probability) for a yes/no question about something of probability p."""
    hit, miss = likelihoods(rho, 2, question="closed")
    yes = hit * p + miss * (1.0 - p)
    return [(True, yes), (False, 1.0 - yes)]


def ask_open(truth, believed, domain: Sequence, rho: float, deny_share: float, rng: random.Random):
    """Draw one answer to an open question; `domain` lists every possible value."""
    wrong = rng.random() < 1.0 - rho
    named = rng.choice([v for v in domain if v != truth]) if wrong else truth
    if believed is None:
        return named
    if named == believed:
        return True
    return False if rng.random() < deny_share else named


def ask_closed(truth: bool, rho: float, rng: random.Random) -> bool:
    return truth != (rng.random() < 1.0 - rho)
