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
from collections.abc import Iterable, Sequence

from .slot_filter import SlotFilter

Report = tuple  # (time, value, reliability[, negated])


def log_marginal_likelihood(sequences: Iterable[Sequence[Report]], lam: float, domain_size: int) -> float:
    ll = 0.0
    for seq in sequences:
        f = SlotFilter(domain_size)
        for t, v, rho, *negated in seq:
            ll += math.log(max(f.observe(t, v, rho, lam, *negated), 1e-300))
    return ll


def fit_rate(sequences: list[Sequence[Report]], domain_size: int,
             lo: float = 1.0 / 5000, hi: float = 2.0, grid: int = 15, refine: int = 12,
             prior: tuple[float, float] | None = None) -> float:
    """Type-II ML estimate of the change rate of one relation class.

    `prior = (rate, sd)` adds a log-normal prior (sd on the natural-log scale),
    giving the MAP estimate.  It matters for slow relations, where a short
    ledger contains few changes and maximum likelihood is poorly determined."""
    if not sequences or sum(len(s) for s in sequences) < 3:
        return prior[0] if prior else math.sqrt(lo * hi)
    xs = [math.log(lo) + i * (math.log(hi) - math.log(lo)) / (grid - 1) for i in range(grid)]
    def f(x: float) -> float:
        ll = log_marginal_likelihood(sequences, math.exp(x), domain_size)
        if prior:
            ll -= (x - math.log(prior[0])) ** 2 / (2 * prior[1] ** 2)
        return ll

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


def fit_hierarchical(groups: dict[str, list[Sequence[Report]]], domain_size: int,
                     sd: float = 0.7, **kw) -> tuple[float, dict[str, float]]:
    """Partial pooling of one relation across users or tenants: fit the pooled
    rate, then give each group a MAP estimate shrunk towards it."""
    pooled = fit_rate([s for seqs in groups.values() for s in seqs], domain_size, **kw)
    return pooled, {g: fit_rate(seqs, domain_size, prior=(pooled, sd), **kw) for g, seqs in groups.items()}


def half_life(lam: float) -> float:
    return math.log(2) / lam if lam > 0 else float("inf")
