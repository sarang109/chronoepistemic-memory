"""Reconsideration policy: when should the agent re-verify instead of acting?

Single-decision value-of-information rule (Theorem 8): with a perfect
verification of cost C_v and a loss C_err for acting on an invalid belief,
verify iff (1 - p) * C_err > C_v.

Under the slot process the validity of the current MAP value decays as
p(t) ~= p0 * exp(-lam * t) for large domains, giving a closed-form
re-verification horizon per relation class.
"""
from __future__ import annotations

import math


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
