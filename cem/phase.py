"""Age-dependent change: a slot filter whose holding time is phase-type.

The exponential filter says a fact that has held for ten years is as likely to
change tomorrow as one learned today.  A phase-type holding time removes that
assumption while keeping filtering exact for the incumbent value:

  * hyperexponential phases  -> hazard falls with age (some facts are sticky)
  * Erlang phases            -> hazard rises with age (terms, contracts, leases)

State is the mass of (value, phase).  Mass that stays on a value follows
exp(T dt); mass that leaves is redistributed uniformly over the domain with the
initial phase distribution.  With one phase this is exactly the exponential
filter; with several it is exact as the domain grows (error O(1/D), from paths
that leave a value and return).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from .slot_filter import DomainExhausted, check_probability, check_rate, likelihoods

Matrix = list[list[float]]


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def expm(t: Matrix, dt: float) -> Matrix:
    """exp(t*dt) of a small matrix by scaling and squaring."""
    n = len(t)
    norm = max(sum(abs(x) for x in row) for row in t) * dt
    squarings = max(0, math.ceil(math.log2(norm / 0.25))) if norm > 0.25 else 0
    a = [[x * dt / 2 ** squarings for x in row] for row in t]
    result = [[float(i == j) for j in range(n)] for i in range(n)]
    term = [row[:] for row in result]
    for k in range(1, 13):
        term = [[x / k for x in row] for row in _matmul(term, a)]
        result = [[x + y for x, y in zip(r, s)] for r, s in zip(result, term)]
    for _ in range(squarings):
        result = _matmul(result, result)
    return result


class PhaseType:
    """Holding-time law: initial phase distribution `alpha`, sub-generator `T`."""

    def __init__(self, alpha: Sequence[float], T: Matrix):
        n = len(alpha)
        if not n or abs(sum(alpha) - 1.0) > 1e-9 or min(alpha) < 0 or len(T) != n or any(len(r) != n for r in T):
            raise ValueError("alpha must be a distribution matching a square T")
        for i, row in enumerate(T):
            if not all(map(math.isfinite, row)) or row[i] >= 0 or any(x < 0 for j, x in enumerate(row) if j != i) \
                    or sum(row) > 1e-9 * -row[i]:
                raise ValueError("T must be a sub-generator: every phase left at a positive rate, "
                                 "no negative transition rates, no row summing above zero")
        self.alpha = list(alpha)
        self.T = [list(row) for row in T]

    @classmethod
    def exponential(cls, rate: float) -> PhaseType:
        return cls([1.0], [[-rate]])

    @classmethod
    def hyperexponential(cls, weights: Sequence[float], rates: Sequence[float]) -> PhaseType:
        n = len(rates)
        return cls(weights, [[-rates[i] if i == j else 0.0 for j in range(n)] for i in range(n)])

    @classmethod
    def erlang(cls, stages: int, mean: float) -> PhaseType:
        if stages < 1 or not mean > 0:
            raise ValueError("an Erlang law needs at least one stage and a positive mean")
        r = stages / mean
        T = [[-r if i == j else r if j == i + 1 else 0.0 for j in range(stages)] for i in range(stages)]
        return cls([1.0] + [0.0] * (stages - 1), T)

    def survival(self, t: float) -> float:
        """P(a value that has just changed still holds after t)."""
        m = expm(self.T, t)
        return sum(a * sum(row) for a, row in zip(self.alpha, m))

    def stationary(self) -> list[float]:
        """Phase distribution of a value met at a random moment, which is how an
        agent usually meets one: proportional to alpha * (-T)^-1, the expected
        time spent in each phase."""
        n = len(self.alpha)
        a = [[-self.T[j][i] for j in range(n)] + [self.alpha[i]] for i in range(n)]  # solve (-T)' x = alpha
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
            a[col], a[pivot] = a[pivot], a[col]
            for r in range(n):
                if r != col and a[r][col]:
                    factor = a[r][col] / a[col][col]
                    a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
        x = [a[i][n] / a[i][i] for i in range(n)]
        return [v / sum(x) for v in x]

    def remaining_survival(self, t: float) -> float:
        """P(a value met at a random moment still holds after t)."""
        m = expm(self.T, t)
        return sum(a * sum(row) for a, row in zip(self.stationary(), m))


def fit_hyperexponential(durations, phases: int = 3, iterations: int = 300) -> PhaseType:
    """Fit from *remaining* lifetimes (time from hearing a fact to its change,
    with censoring).  For a hyperexponential holding time the remaining lifetime
    is again hyperexponential, with weights proportional to alpha_k / rate_k, so
    EM on the remaining lifetimes recovers the holding-time law."""
    data = [(max(float(t), 1e-9), bool(e)) for t, e in durations]
    events = sum(e for _, e in data)
    if not events:
        raise ValueError("need at least one observed change")
    ordered = sorted(t for t, _ in data)
    quantiles = [ordered[int((k + 0.5) / phases * len(ordered))] for k in range(phases)]
    middle = (phases - 1) / 2
    rates = [3.0 ** (middle - k) / max(q, 1e-9) for k, q in enumerate(quantiles)]  # fast phases first
    weights = [1.0 / phases] * phases
    for _ in range(iterations):
        mass = [0.0] * phases
        ended = [0.0] * phases
        exposure = [0.0] * phases
        for t, e in data:
            logs = [math.log(w) + (math.log(r) if e else 0.0) - r * t if w > 0 else -math.inf
                    for w, r in zip(weights, rates)]
            top = max(logs)
            resp = [math.exp(x - top) for x in logs]
            total = sum(resp)
            for k, x in enumerate(resp):
                share = x / total
                mass[k] += share
                exposure[k] += share * t
                if e:
                    ended[k] += share
        weights = [m / len(data) for m in mass]
        rates = [max(ended[k] / exposure[k], 1e-9) if exposure[k] > 0 else rates[k] for k in range(phases)]
    start = [w * r for w, r in zip(weights, rates)]  # undo the length bias
    return PhaseType.hyperexponential([x / sum(start) for x in start], rates)


class PhaseTypeFilter:
    """Same interface as `SlotFilter`; the `lam` argument is ignored because the
    dynamics carry their own time scale."""

    def __init__(self, domain_size: int, law: PhaseType):
        if not (isinstance(domain_size, int) and domain_size >= 2):
            raise ValueError("domain_size must be an integer >= 2")
        self.D, self.law = domain_size, law
        scale = domain_size / (domain_size - 1)  # matches the exact one-phase transition
        self._T = [[x * scale for x in row] for row in law.T]
        self._m: dict[object, list[float]] = {}
        self._r = [a / domain_size for a in law.stationary()]  # per never-observed value
        self.p: dict[object, float] = {}
        self.r = 1.0 / domain_size
        self.t: float | None = None

    def _predict(self, dt: float):
        step = expm(self._T, dt)

        def stay(row):  # mass that never left the value
            return [sum(row[i] * step[i][j] for i in range(len(row))) for j in range(len(row))]

        kept = {v: stay(m) for v, m in self._m.items()}
        unseen = self.D - len(self._m)
        residual = stay(self._r) if unseen else [0.0] * len(self._r)
        total = sum(map(sum, kept.values())) + unseen * sum(residual)
        refill = [max(0.0, 1.0 - total) * a / self.D for a in self.law.alpha]
        def add(row):
            return [x + y for x, y in zip(row, refill)]

        return {v: add(m) for v, m in kept.items()}, add(residual) if unseen else residual

    def _sync(self) -> None:
        self.p = {v: sum(m) for v, m in self._m.items()}
        self.r = sum(self._r)

    @property
    def full(self) -> bool:
        return len(self._m) >= self.D

    def shock(self, t: float, q: float, lam: float = 0.0) -> None:
        check_probability(q, "the probability of an implied change")
        self.advance(t)
        fresh = [q * a / self.D for a in self.law.alpha]
        self._m = {v: [(1 - q) * x + y for x, y in zip(m, fresh)] for v, m in self._m.items()}
        if not self.full:
            self._r = [(1 - q) * x + y for x, y in zip(self._r, fresh)]
        self._sync()

    def advance(self, t: float, lam: float = 0.0) -> None:
        check_rate(lam)  # unused here, but a bad rate is a bug in the caller either way
        if self.t is None:
            self.t = t
            return
        if t < self.t:
            raise ValueError("observations must arrive in time order; replay the slot instead")
        if t > self.t:
            self._m, self._r = self._predict(t - self.t)
            self._sync()
            self.t = t

    def observe(self, t: float, v, rho: float, lam: float = 0.0, negated: bool = False,
                question: str | None = None) -> float:
        check_probability(rho, "reliability")
        rho = min(max(rho, 1e-12), 1.0 - 1e-12)
        if v not in self._m and self.full:
            raise DomainExhausted(f"all {self.D} values of this domain are taken")
        self.advance(t)
        if v not in self._m:
            self._m[v] = self._r[:]
            if self.full:
                self._r = [0.0] * len(self._r)
        pv = sum(self._m[v])
        hit, miss = likelihoods(rho, self.D, negated, question)
        lik = hit * pv + miss * (1.0 - pv)
        for u, m in self._m.items():
            w = hit if u == v else miss
            self._m[u] = [x * w for x in m]
        self._r = [x * miss for x in self._r]
        z = sum(map(sum, self._m.values())) + (self.D - len(self._m)) * sum(self._r)
        self._m = {u: [x / z for x in m] for u, m in self._m.items()}
        self._r = [x / z for x in self._r]
        self._sync()
        return lik

    def prob(self, v, t: float | None = None, lam: float = 0.0) -> float:
        if v not in self._m and self.full:
            return 0.0
        if t is None or self.t is None or t <= self.t:
            return self.p.get(v, self.r)
        m, r = self._predict(t - self.t)
        return sum(m.get(v, r))

    def map(self, t: float | None = None, lam: float = 0.0):
        if not self.p:
            return None, self.r
        m, r = (self._m, self._r) if t is None or self.t is None or t <= self.t else self._predict(t - self.t)
        v = max(m, key=lambda k: sum(m[k]))  # with several phases the leader can change over time
        if sum(m[v]) < sum(r):
            return None, sum(r)
        return v, sum(m[v])

    def grade(self, v, t: float, lam: float, gate: float) -> bool | None:
        value, p = self.map(t)
        return None if value is None or p < gate else v == value

    def distribution(self, t: float | None = None, lam: float = 0.0, top: int = 5):
        return sorted(((v, self.prob(v, t)) for v in self.p), key=lambda x: -x[1])[:top]
