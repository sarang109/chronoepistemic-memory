"""Filters for values that are not a single category.

`SetFilter`      set-valued relations ("languages spoken"): each element is its
                 own two-state continuous-time chain, filtered exactly.  A wrong
                 report rarely names any particular absent element, so one claim
                 from a source of reliability rho yields confidence rho, as for
                 categorical slots.
`NumericFilter`  numeric relations ("weight", "salary"): a jump-diffusion.  The
                 value drifts as a Brownian motion and now and then jumps to a
                 fresh draw from the prior.  Reports are accurate with
                 probability rho and outliers otherwise.  The exact posterior is
                 a Gaussian mixture, kept to a bounded number of components.

Both follow the `SlotFilter` interface, so the ledger, the justification graph,
erasure and rendering work unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _clamp_rho(rho: float) -> float:
    if not 0.0 <= rho <= 1.0:
        raise ValueError("reliability must be in [0, 1]")
    return min(max(rho, 1e-12), 1.0 - 1e-12)


@dataclass(frozen=True)
class SetLaw:
    """Rates per day at which an absent element appears and a present one leaves."""
    add_rate: float
    remove_rate: float
    prior: float = 0.05  # probability that a never-mentioned element is present


class SetFilter:
    def __init__(self, law: SetLaw):
        self.law = law
        self.p: dict[object, float] = {}
        self.t: float | None = None

    def _move(self, p: float, dt: float) -> float:
        total = self.law.add_rate + self.law.remove_rate
        if total <= 0 or dt <= 0:
            return p
        stationary = self.law.add_rate / total
        return stationary + (p - stationary) * math.exp(-total * dt)

    def advance(self, t: float, lam: float = 0.0) -> None:
        if self.t is not None:
            if t < self.t:
                raise ValueError("observations must arrive in time order; replay the slot instead")
            self.p = {v: self._move(p, t - self.t) for v, p in self.p.items()}
        self.t = t

    def observe(self, t: float, v, rho: float, lam: float = 0.0, negated: bool = False,
                question: str | None = None) -> float:
        rho = _clamp_rho(rho)
        self.advance(t)
        p = self.p.get(v, self.law.prior)
        if negated:   # answer to "is v present?", correct with probability rho
            yes, no = 1 - rho, rho
        elif question == "closed":  # "yes" to that question
            yes, no = rho, 1 - rho
        else:         # a claim of v; false claims of one given element are rare
            yes, no = rho, min(1.0, (1 - rho) * self.law.prior / (1 - self.law.prior))
        lik = yes * p + no * (1 - p)
        self.p[v] = yes * p / lik
        return lik

    def prob(self, v, t: float | None = None, lam: float = 0.0) -> float:
        p = self.p.get(v, self.law.prior)
        return p if t is None or self.t is None else self._move(p, t - self.t)

    def map(self, t: float | None = None, lam: float = 0.0):
        """Most probable set of mentioned elements and the probability that each
        of its membership decisions is right (elements are independent)."""
        members, joint = [], 1.0
        for v in self.p:
            p = self.prob(v, t)
            if p >= 0.5:
                members.append(v)
            joint *= max(p, 1 - p)
        if not self.p:
            return None, 0.0
        return tuple(sorted(members, key=repr)), joint

    def grade(self, v, t: float, lam: float, gate: float) -> bool | None:
        """Does a report of `v` agree with a confident prior belief?  None if unsure."""
        p = self.prob(v, t)
        if v in self.p and (p >= gate or p <= 1 - gate):
            return p >= gate
        return None


@dataclass(frozen=True)
class NumericLaw:
    jump_rate: float                # abrupt changes per day
    diffusion: float                # variance added per day
    noise_sd: float                 # error of an accurate report
    prior_mean: float
    prior_sd: float
    tolerance: float                # |x - v| <= tolerance counts as "v is right"
    components: int = 8


def _pdf(x: float, mean: float, var: float) -> float:
    return math.exp(-((x - mean) ** 2) / (2 * var)) / math.sqrt(2 * math.pi * var)


def _cdf(x: float, mean: float, var: float) -> float:
    return 0.5 * (1 + math.erf((x - mean) / math.sqrt(2 * var)))


class NumericFilter:
    def __init__(self, law: NumericLaw):
        self.law = law
        self.mix: list[tuple[float, float, float]] = [(1.0, law.prior_mean, law.prior_sd ** 2)]
        self.t: float | None = None
        self.p: dict[object, float] = {}

    def _predict(self, dt: float):
        law = self.law
        if dt <= 0:
            return self.mix
        stay = math.exp(-law.jump_rate * dt)
        out = [(w * stay, m, v + law.diffusion * dt) for w, m, v in self.mix]
        if stay < 1:
            out.append((1 - stay, law.prior_mean, law.prior_sd ** 2))
        return out

    def advance(self, t: float, lam: float = 0.0) -> None:
        if self.t is not None:
            if t < self.t:
                raise ValueError("observations must arrive in time order; replay the slot instead")
            self.mix = self._reduce(self._predict(t - self.t))
        self.t = t

    def _reduce(self, mix):
        """Merge the closest pairs (moment matching) until the budget is met."""
        mix = sorted((c for c in mix if c[0] > 1e-9), key=lambda c: c[1])
        while len(mix) > self.law.components:
            def cost(i, items):
                (w1, m1, v1), (w2, m2, v2) = items[i], items[i + 1]
                return w1 * w2 / (w1 + w2) * (m1 - m2) ** 2 / (v1 + v2)

            i = min(range(len(mix) - 1), key=lambda j: cost(j, mix))
            (w1, m1, v1), (w2, m2, v2) = mix[i], mix[i + 1]
            w = w1 + w2
            m = (w1 * m1 + w2 * m2) / w
            v = (w1 * (v1 + (m1 - m) ** 2) + w2 * (v2 + (m2 - m) ** 2)) / w
            mix[i:i + 2] = [(w, m, v)]
        total = sum(c[0] for c in mix)
        return [(w / total, m, v) for w, m, v in mix]

    def observe(self, t: float, v, rho: float, lam: float = 0.0, negated: bool = False,
                question: str | None = None) -> float:
        rho, y, law = _clamp_rho(rho), float(v), self.law
        self.advance(t)
        if negated:  # "it is not about y": down-weight components near y
            tol = law.tolerance
            weighted = []
            for w, m, var in self.mix:
                inside = _cdf(y + tol, m, var) - _cdf(y - tol, m, var)
                weighted.append((w * ((1 - rho) * inside + rho * (1 - inside)), m, var))
            lik = sum(c[0] for c in weighted)
            self.mix = self._reduce([(w / lik, m, var) for w, m, var in weighted])
            return lik
        noise = law.noise_sd ** 2
        outlier = (1 - rho) * _pdf(y, law.prior_mean, law.prior_sd ** 2)
        posterior = []
        for w, m, var in self.mix:
            accurate = rho * _pdf(y, m, var + noise)
            gain = var / (var + noise)
            posterior.append((w * accurate, m + gain * (y - m), var * (1 - gain)))
            posterior.append((w * outlier, m, var))
        lik = sum(c[0] for c in posterior)
        if lik <= 0:
            return 0.0
        self.mix = self._reduce([(w / lik, m, var) for w, m, var in posterior])
        return lik

    def _at(self, t: float | None):
        return self.mix if t is None or self.t is None else self._predict(t - self.t)

    def mean_sd(self, t: float | None = None) -> tuple[float, float]:
        mix = self._at(t)
        mean = sum(w * m for w, m, _ in mix)
        return mean, math.sqrt(sum(w * (v + (m - mean) ** 2) for w, m, v in mix))

    def prob(self, v, t: float | None = None, lam: float = 0.0) -> float:
        y, tol = float(v), self.law.tolerance
        return sum(w * (_cdf(y + tol, m, var) - _cdf(y - tol, m, var)) for w, m, var in self._at(t))

    def map(self, t: float | None = None, lam: float = 0.0):
        """Mean of the most probable component, and P(truth within tolerance of it)."""
        if self.t is None:
            return None, 0.0
        _, mean, _ = max(self._at(t), key=lambda c: c[0] / math.sqrt(c[2]))
        value = round(mean, 6)
        return value, self.prob(value, t)

    def grade(self, v, t: float, lam: float, gate: float) -> bool | None:
        value, p = self.map(t)
        if value is None or p < gate:
            return None
        return abs(float(v) - value) <= self.law.tolerance
