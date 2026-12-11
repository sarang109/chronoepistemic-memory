"""Learning how fast facts go stale, from the agent's own ledger.

The change rate lam_r of a relation class r is fitted by type-II maximum
likelihood: the marginal likelihood of every observed report sequence under the
slot process is computed exactly by the forward filter (prediction-error
decomposition), and maximised over lam on a log grid followed by golden-section
refinement.  No labels are needed: supersessions, confirmations and noise in the
ledger are themselves the training signal (self-supervised hazard learning).

Where a rate comes from is explicit (`RATE_MODES`), and a learned one carries the
evidence it rests on (`RateEstimate`).  History-learned rates are refitted on a
`RefitSchedule`, from reports recorded before the boundary only.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .slot_filter import SlotFilter

Report = tuple  # (time, value, reliability[, negated])

# fixed: configured rates, never estimated.  model_estimated: a model's estimate per relation.
# history_learned: fitted from the agent's own earlier reports.
RATE_MODES = ("fixed", "model_estimated", "history_learned")


@dataclass(frozen=True)
class RateEstimate:
    """A change rate per day, where it came from and what supports it."""
    relation: str
    rate: float
    source: str                  # "default" | "configured" | "model" | "fitted" | "pooled"
    sequences: int = 0           # slots whose reports entered the fit
    reports: int = 0
    changes: int = 0             # reports giving another value than the one before in the same slot
    prior: float | None = None   # the rate the fit was shrunk towards
    through: float | None = None  # latest recording day of any report the fit saw


@dataclass(frozen=True)
class RefitSchedule:
    """When history-learned rates are refitted: every `every_days`, after every
    `every_reports` reports, and at the days listed in `at`.  A refit at a day uses
    only reports recorded before it."""
    every_days: float | None = 30.0
    every_reports: int | None = None
    at: tuple[float, ...] = ()

    def __post_init__(self):
        if self.every_days is not None and not self.every_days > 0:
            raise ValueError("every_days must be positive")
        if self.every_reports is not None and self.every_reports < 1:
            raise ValueError("every_reports must be at least 1")

    def usable(self, recorded: Sequence[float], now: float) -> int:
        """How many of the reports, in ascending recording day, the fit in force at `now` may use."""
        boundaries = [day for day in self.at if day <= now]
        if self.every_days:
            boundaries.append(math.floor(now / self.every_days) * self.every_days)
        n = bisect_left(recorded, max(boundaries)) if boundaries else 0
        if self.every_reports:
            n = max(n, len(recorded) // self.every_reports * self.every_reports)
        return n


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


def evidence(sequences: Sequence[Sequence[Report]]) -> tuple[int, int, int]:
    """(sequences, reports, observed changes of value)."""
    reports = changes = 0
    for seq in sequences:
        last: tuple = ()
        for _, value, _, *negated in seq:
            reports += 1
            if negated and negated[0]:
                continue
            changes += bool(last) and last[0] != value
            last = (value,)
    return len(sequences), reports, changes


def fit_rates(by_relation: dict[str, list[Sequence[Report]]], domain_size: int, default_rate: float,
              configured: dict[str, float] | None = None, priors: dict[str, tuple[float, float]] | None = None,
              spread: float = 1.0, min_changes: int = 3,
              through: float | None = None) -> tuple[RateEstimate, dict[str, RateEstimate]]:
    """Fit every relation with a prior to fall back on: its own configured prior or
    rate, else the rate pooled over all relations (itself anchored weakly at the
    default).  A relation with fewer than `min_changes` observed changes is
    labelled "pooled": its estimate rests mostly on that prior."""
    configured, priors = configured or {}, priors or {}
    everything = [seq for seqs in by_relation.values() for seq in seqs]
    pooled = fit_rate(everything, domain_size, prior=(default_rate, 1.5) if default_rate > 0 else None)
    overall = RateEstimate("*", pooled, "pooled", *evidence(everything), default_rate, through)
    out = {}
    for relation, seqs in sorted(by_relation.items()):
        own = configured.get(relation)
        prior = priors.get(relation) or ((own, spread) if own else (pooled, spread))
        counts = evidence(seqs)
        out[relation] = RateEstimate(relation, fit_rate(seqs, domain_size, prior=prior),
                                     "fitted" if counts[2] >= min_changes else "pooled", *counts, prior[0], through)
    return overall, out


def half_life(lam: float) -> float:
    return math.log(2) / lam if lam > 0 else float("inf")
