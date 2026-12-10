"""Learning how fast facts go stale, from the agent's own ledger.

The change rate lam_r of a relation class r is fitted by type-II maximum
likelihood: the marginal likelihood of every observed report sequence under the
slot process is computed exactly by the forward filter (prediction-error
decomposition), and maximised over lam on a log grid followed by golden-section
refinement.  No labels are needed: supersessions, confirmations and noise in the
ledger are themselves the training signal (self-supervised hazard learning).
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, List, Sequence, Tuple

from .slot_filter import SlotFilter

Report = Tuple[float, object, float]  # (time, value, reliability)


def log_marginal_likelihood(sequences: Iterable[Sequence[Report]], lam: float, domain_size: int) -> float:
    ll = 0.0
    for seq in sequences:
        f = SlotFilter(domain_size)
        for t, v, rho in seq:
            ll += math.log(max(f.observe(t, v, rho, lam), 1e-300))
    return ll


def fit_rate(sequences: List[Sequence[Report]], domain_size: int,
             lo: float = 1.0 / 5000, hi: float = 2.0, grid: int = 15, refine: int = 12) -> float:
    """Type-II ML estimate of the change rate of one relation class."""
    if not sequences or sum(len(s) for s in sequences) < 3:
        return math.sqrt(lo * hi)
    xs = [math.log(lo) + i * (math.log(hi) - math.log(lo)) / (grid - 1) for i in range(grid)]
    f: Callable[[float], float] = lambda x: log_marginal_likelihood(sequences, math.exp(x), domain_size)
    vals = [f(x) for x in xs]
    i = max(range(grid), key=vals.__getitem__)
    a, b = xs[max(i - 1, 0)], xs[min(i + 1, grid - 1)]
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(refine):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return math.exp((a + b) / 2)


def half_life(lam: float) -> float:
    return math.log(2) / lam if lam > 0 else float("inf")
