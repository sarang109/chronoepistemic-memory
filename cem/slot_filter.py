"""Exact Bayesian forward filter for one memory slot (subject, relation).

Generative model (the "slot process"):
  * The true value X(t) of a slot takes values in a domain of size D (D may be
    very large; unseen values are tracked as one symmetric residual).
  * X(t) is a continuous-time Markov jump process: at rate `lam` the value jumps
    to a uniformly random *different* value.  1/lam is the mean validity time of
    a fact of this relation class ("half-life" = ln2/lam).  The prediction step
    uses the exact transition law of this chain (see `_decay`).
  * A source s reports value v with reliability rho_s:
        P(report = v | X = v) = rho_s
        P(report = v | X = u != v) = (1 - rho_s) / (D - 1)

A source may also *deny* a value ("I no longer live in Seattle").  It answers
the yes/no question "is X = v?" correctly with probability rho_s, so the
likelihood of the denial is 1 - rho_s if X = v and rho_s otherwise.

An answer to a check is a different observation (see `cem.verifier`): a "no" from
a verifier that would otherwise have named the value says only that it has some
other value in mind.  `likelihoods` holds all of these.

This single model contains the two most common production heuristics as limits
(Theorem 1):
  * rho -> 1            : last-write-wins (supersession)
  * lam = 0, rho fixed  : reliability-weighted majority vote (static Bayes)

The representation is sparse: only values that were ever observed are stored;
all never-observed values are exchangeable and share the residual mass `r`.
The domain is closed: once D distinct values have been seen there is no unseen
value left (r = 0), and a further new value is refused rather than counted,
which would make the probabilities sum to more than one.
"""
from __future__ import annotations

import math


class DomainExhausted(ValueError):
    """A value outside a domain that is already full of other values."""


def check_rate(lam: float) -> float:
    if not (math.isfinite(lam) and lam >= 0):
        raise ValueError(f"a change rate must be finite and not negative, got {lam!r}")
    return lam


def check_probability(p: float, what: str) -> float:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{what} must be in [0, 1]")
    return p


def likelihoods(rho: float, domain: int, negated: bool = False, question: str | None = None) -> tuple[float, float]:
    """(P(report | X = v), P(report | X = u != v)) for a report about value v.

    question: None for a report a source volunteers; "open" for the answer to a
    check that could have named another value; "closed" for a yes/no check."""
    wrong = (1.0 - rho) / (domain - 1)
    if question == "closed":
        return (1.0 - rho, rho) if negated else (rho, 1.0 - rho)
    if negated:
        return (1.0 - rho, 1.0 - wrong) if question == "open" else (1.0 - rho, rho)
    return rho, wrong


class SlotFilter:
    __slots__ = ("D", "p", "r", "t")

    def __init__(self, domain_size: int = 1000):
        if not (isinstance(domain_size, int) and domain_size >= 2):
            raise ValueError("domain_size must be an integer >= 2")
        self.D = domain_size
        self.p: dict[object, float] = {}
        self.r = 1.0 / domain_size  # mass of EACH never-observed value
        self.t: float | None = None

    # ------------------------------------------------------------------ time
    def _decay(self, dt: float, lam: float) -> tuple[float, float]:
        """Exact transition of the uniform-jump CTMC over a gap dt:
            P(X(t+dt) = v) = 1/D + (P(X(t) = v) - 1/D) * exp(-lam * D/(D-1) * dt)
        written as  a * p + c * (1 - p)  with  c = (1 - A)/D,  a = A + c.
        (Includes paths that leave v and later return; -> exp(-lam*dt) as D -> inf.)"""
        A = math.exp(-check_rate(lam) * self.D / (self.D - 1) * dt)
        c = (1.0 - A) / self.D
        return A + c, c

    @property
    def full(self) -> bool:
        return len(self.p) >= self.D

    def advance(self, t: float, lam: float) -> None:
        """Propagate the belief forward to time t (prediction step)."""
        check_rate(lam)
        if self.t is None:
            self.t = t
            return
        dt = t - self.t
        if dt < 0:
            raise ValueError("observations must arrive in time order; replay the slot instead")
        if dt > 0:
            a, c = self._decay(dt, lam)
            for v, pv in self.p.items():
                self.p[v] = a * pv + c * (1.0 - pv)
            self.r = 0.0 if self.full else a * self.r + c * (1.0 - self.r)
            self.t = t

    def shock(self, t: float, q: float, lam: float = 0.0) -> None:
        """An event elsewhere that changes this slot with probability q (a new
        employer probably means a new manager): mix towards uniform."""
        check_probability(q, "the probability of an implied change")
        self.advance(t, lam)
        for v in self.p:
            self.p[v] = (1.0 - q) * self.p[v] + q / self.D
        self.r = 0.0 if self.full else (1.0 - q) * self.r + q / self.D

    def jump_probability(self, t: float, v, rho: float, lam: float, negated: bool = False,
                         question: str | None = None) -> float:
        """P(the slot jumped at least once between its filter's clock and t | a report of `v` at t).

        The slot jumps at rate lam, so with no jump the value at t is the value at
        the clock and the report is scored against it (a jump and a return count as
        a jump, which is what a slot that depends on this one reacts to).  Then
            P(no jump | report) = exp(-lam*dt) * (hit*pi(v) + miss*(1 - pi(v))) / P(report)
        where pi is the belief at the clock and P(report) the predictive probability
        of the report at t.  A report that only repeats what is believed leaves little
        doubt that anything changed; a surprising one soon after the clock is more
        likely an error than a change; the same report after a long gap is more likely
        a change.  Zero before any evidence.  Does not change the filter."""
        if self.t is None or t <= self.t:
            return 0.0
        dt = t - self.t
        hit, miss = likelihoods(min(max(rho, 1e-12), 1.0 - 1e-12), self.D, negated, question)
        prior = self.p.get(v, self.r)
        quiet = math.exp(-check_rate(lam) * dt) * (hit * prior + miss * (1.0 - prior))
        a, c = self._decay(dt, lam)
        now = a * prior + c * (1.0 - prior)
        total = hit * now + miss * (1.0 - now)
        return 0.0 if total <= 0.0 else min(1.0, max(0.0, 1.0 - quiet / total))

    # ----------------------------------------------------------- observation
    def predictive(self, v, rho: float, negated: bool = False, question: str | None = None) -> float:
        pv = self.p.get(v, self.r)
        hit, miss = likelihoods(rho, self.D, negated, question)
        return hit * pv + miss * (1.0 - pv)

    def observe(self, t: float, v, rho: float, lam: float, negated: bool = False,
                question: str | None = None) -> float:
        """Condition on a report; returns its predictive probability (for
        marginal-likelihood fitting of lam and rho)."""
        check_probability(rho, "reliability")
        rho = min(max(rho, 1e-12), 1.0 - 1e-12)  # certainty would leave nothing to renormalise
        if v not in self.p and self.full:
            raise DomainExhausted(f"all {self.D} values of this domain are taken")
        self.advance(t, lam)
        if v not in self.p:
            self.p[v] = self.r
            if self.full:
                self.r = 0.0
        lik = self.predictive(v, rho, negated, question)
        hit, miss = likelihoods(rho, self.D, negated, question)
        for u in self.p:
            self.p[u] *= hit if u == v else miss
        self.r *= miss
        z = sum(self.p.values()) + self.r * (self.D - len(self.p))
        for u in self.p:
            self.p[u] /= z
        self.r /= z
        return lik

    # ----------------------------------------------------------------- query
    def prob(self, v, t: float | None = None, lam: float = 0.0) -> float:
        """P(X(t) = v | reports so far), without mutating the filter."""
        if v not in self.p and self.full:
            return 0.0
        pv = self.p.get(v, self.r)
        if t is None or self.t is None or t <= self.t:
            return pv
        a, c = self._decay(t - self.t, lam)
        return a * pv + c * (1.0 - pv)

    def map(self, t: float | None = None, lam: float = 0.0):
        """Most probable value at time t and its probability (None if nothing seen)."""
        if not self.p:
            return None, self.prob(None, t, lam)
        v = max(self.p, key=self.p.get)
        if self.p[v] < self.r:  # only denials seen: every unseen value is more probable
            return None, self.prob(None, t, lam)
        return v, self.prob(v, t, lam)

    def grade(self, v, t: float, lam: float, gate: float) -> bool | None:
        """Does a report of `v` agree with a confident prior belief?  None if the
        belief is not confident enough to grade the source against."""
        value, p = self.map(t, lam)
        return None if value is None or p < gate else v == value

    def distribution(self, t: float | None = None, lam: float = 0.0, top: int = 5):
        items = sorted(self.p, key=self.p.get, reverse=True)[:top]
        return [(v, self.prob(v, t, lam)) for v in items]
