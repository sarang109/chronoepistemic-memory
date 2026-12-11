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


# --------------------------------------------------------------- shared premises
# A conclusion with several justifications that all rest on the same premises is
# a disjunction of routes that are not independent.  Scoring each route on its
# own and combining them as if they were independent (what a store does when it
# keeps one confidence per route) never underestimates, and the excess can flip
# a decision.  Routes: s is the joint probability of the shared premises and
# r_k that of the premises only route k has, all premises independent.

def shared_route_probability(s: float, routes: list[float]) -> float:
    """Exact P(the conclusion holds) = s * (1 - prod_k (1 - r_k))."""
    return s * (1.0 - math.prod(1.0 - r for r in routes))


def independent_route_probability(s: float, routes: list[float]) -> float:
    """The same conclusion with every route scored alone and the routes taken as
    independent: 1 - prod_k (1 - s * r_k)."""
    return 1.0 - math.prod(1.0 - s * r for r in routes)


def route_overestimate(s: float, routes: list[float]) -> float:
    """Independent minus exact.  Never negative; for two routes exactly
    s * (1 - s) * r_1 * r_2, so (a, b, c) with routes ab and ac gives a(1-a)bc."""
    return independent_route_probability(s, routes) - shared_route_probability(s, routes)


def route_overestimate_bound(s: float, routes: list[float]) -> float:
    """s * (1 - s) * e_2(r), where e_2 is the second elementary symmetric
    polynomial (the sum of r_j * r_k over pairs).  Tight for two routes."""
    pairs = (sum(routes) ** 2 - sum(r * r for r in routes)) / 2.0
    return s * (1.0 - s) * pairs


def worst_shared_support(routes: list[float]) -> tuple[float, float]:
    """The shared-premise probability at which two routes are overestimated most
    (one half, for any two routes) and the size of that overestimate, r_1 r_2 / 4."""
    if len(routes) != 2:
        raise ValueError("a closed form is given for two routes")
    return 0.5, routes[0] * routes[1] / 4.0


def act_threshold(cost_error: float, cost_abstain: float, cost_verify: float | None = None) -> float:
    """The probability from which acting is cheapest: 1 - min(abstain, verify) / error."""
    cheapest = cost_abstain if cost_verify is None else min(cost_abstain, cost_verify)
    return max(0.0, 1.0 - cheapest / cost_error)


def best_action(p: float, cost_error: float, cost_abstain: float, cost_verify: float | None = None) -> str:
    """act, verify or abstain, whichever has the least expected cost at validity p
    (a check settles the truth, so it costs only itself); ties keep that order."""
    options = [("act", (1.0 - p) * cost_error), ("abstain", cost_abstain)]
    if cost_verify is not None:
        options.insert(1, ("verify", cost_verify))
    return min(options, key=lambda o: o[1])[0]


def action_cost(action: str, p: float, cost_error: float, cost_abstain: float, cost_verify: float | None) -> float:
    """Expected cost of an action when the conclusion holds with probability p."""
    return {"act": (1.0 - p) * cost_error, "abstain": cost_abstain, "verify": cost_verify or 0.0}[action]


def plug_in_regret(p_true: float, p_estimated: float, cost_error: float, cost_abstain: float,
                   cost_verify: float | None = None) -> float:
    """Extra expected cost of choosing the action that is best at p_estimated when
    the truth is p_true.  At most cost_error * |p_estimated - p_true|, and zero
    unless the two probabilities lie on different sides of a decision threshold."""
    chosen = best_action(p_estimated, cost_error, cost_abstain, cost_verify)
    best = best_action(p_true, cost_error, cost_abstain, cost_verify)
    return (action_cost(chosen, p_true, cost_error, cost_abstain, cost_verify)
            - action_cost(best, p_true, cost_error, cost_abstain, cost_verify))


def shared_premise_regret(s: float, routes: list[float], cost_error: float, cost_abstain: float,
                          cost_verify: float | None = None) -> float:
    """Regret of deciding on the independent-route probability instead of the exact one."""
    return plug_in_regret(shared_route_probability(s, routes), independent_route_probability(s, routes),
                          cost_error, cost_abstain, cost_verify)
