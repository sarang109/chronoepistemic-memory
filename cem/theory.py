"""Closed forms of the theory results, as functions that can be tested and plotted."""
from __future__ import annotations

import math


def change_odds(rho_new: float, lam: float, dt: float, p: float) -> float:
    """Theorem 2: posterior odds of a newly reported, previously unseen value
    against the value held with confidence p, dt after the last evidence
    (large-domain limit)."""
    survived = p * math.exp(-lam * dt)
    return rho_new / (1.0 - rho_new) * (1.0 - survived) / survived


def accepts_change(rho_new: float, lam: float, dt: float, p: float) -> bool:
    """The newcomer wins exactly when its reliability exceeds the surviving
    confidence in the incumbent."""
    return rho_new > p * math.exp(-lam * dt)


def separation_floor(r: float) -> float:
    """Theorem 3 corollary: the smallest excess Brier score any evidence-triggered
    memory can reach, for exponential query delays of mean r validity times."""
    return r * r / ((1 + 2 * r) * (1 + r) ** 2)


def time_aware_excess(c: float, r: float) -> float:
    """Theorem 10: excess Brier score of a time-aware memory whose change rate is
    off by a factor c."""
    return 2 * r * r * (c - 1) ** 2 / ((1 + 2 * c * r) * (1 + 2 * r) * (1 + r * (1 + c)))


def rate_tolerance(r: float) -> tuple[float, float]:
    """Theorem 10: the misestimation factors c = lambda_hat / lambda for which a
    time-aware memory beats every evidence-triggered memory."""
    root = math.sqrt(9 * r * r + 16 * r + 8)
    return (3 * r + 4 - root) / 4, (3 * r + 4 + root) / 4
