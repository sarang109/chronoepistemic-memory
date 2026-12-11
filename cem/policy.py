"""Reconsideration policy: act, ask, plan again or stand down.

A decision rests on beliefs that are valid with some probability.  Four things
can be done: act on them; replan around the values now believed (when those
differ); abstain; or first ask a question.  With no question left to ask the
best of the first three is taken (`terminal`).  A question is worth asking when
the expected loss after its answer, plus its cost, is below the loss of deciding
now (`value_of_asking`): the value of information, one step ahead, over every
answer including none.  Nothing here depends on how the probabilities were
obtained, so the same rule can be applied to any memory.

`should_verify` is the special case of a perfect check and no other option
(Theorem 8): verify iff (1 - p) * C_err > C_v.  Under the slot process the
validity of the current MAP value decays as p(t) ~= p0 * exp(-lam * t) for large
domains, giving a closed-form re-verification horizon per relation class.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

ACTIONS = ("act", "verify", "replan", "abstain")


@dataclass(frozen=True)
class Costs:
    error: float                  # acting, or replanning, on something that is wrong
    verify: float = 1.0           # one question
    abstain: float | None = None  # leaving the task undone (default: half an error)
    replan: float | None = None   # changing the plan (default: a tenth of an error)

    def __post_init__(self):
        if self.abstain is None:
            object.__setattr__(self, "abstain", self.error / 2)
        if self.replan is None:
            object.__setattr__(self, "replan", self.error / 10)
        if not all(x >= 0 and not math.isnan(x) for x in (self.error, self.verify, self.abstain, self.replan)):
            raise ValueError("costs must not be negative")


@dataclass(frozen=True)
class Choice:
    action: str   # "act" | "replan" | "abstain"
    loss: float   # expected


def terminal(validity: float, alternative: float | None, costs: Costs) -> Choice:
    """The best thing to do without asking.  `validity` is P(the plan is right),
    `alternative` P(the new plan is right), or None if there is no other plan."""
    options = [Choice("act", (1.0 - validity) * costs.error)]
    if alternative is not None:
        options.append(Choice("replan", costs.replan + (1.0 - alternative) * costs.error))
    options.append(Choice("abstain", costs.abstain))
    return min(options, key=lambda c: c.loss)  # ties keep the order above


@dataclass(frozen=True)
class Outcome:
    """One possible answer to a question and what would be believed after it."""
    label: str                 # "confirm" | "replace" | "deny" | "no answer"
    probability: float
    validity: float
    alternative: float | None


def value_of_asking(loss_now: float, outcomes: Iterable[Outcome], costs: Costs, cost_verify: float) -> float:
    """Expected saving from asking before deciding; positive means ask."""
    after = sum(o.probability * terminal(o.validity, o.alternative, costs).loss for o in outcomes)
    return loss_now - cost_verify - after


def should_verify(p_valid: float, cost_error: float, cost_verify: float) -> bool:
    return (1.0 - p_valid) * cost_error > cost_verify


def reverification_horizon(p0: float, lam: float, cost_error: float, cost_verify: float) -> float:
    """Time after the last confirmation at which verification becomes optimal."""
    if cost_verify >= cost_error:
        return math.inf
    target = 1.0 - cost_verify / cost_error  # verify once p(t) drops below this
    if p0 <= target:
        return 0.0
    if lam <= 0:
        return math.inf
    return math.log(p0 / target) / lam


def expected_decision_cost(p_valid: float, cost_error: float, cost_verify: float) -> float:
    return cost_verify if should_verify(p_valid, cost_error, cost_verify) else (1.0 - p_valid) * cost_error
