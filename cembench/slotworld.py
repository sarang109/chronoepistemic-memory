"""A small world of coupled categorical slots, with an exact joint filter.

K slots each hold one of D values.  Each slot jumps to a uniformly chosen other
value at its own rate; a jump of a slot also makes each slot that depends on it
jump with a given probability (a new employer brings a new manager), and those
jumps pass on in turn.  Sources report a slot's value with some reliability and
otherwise name another value.  This is the generative model the memory's
Equation 3 approximates with marginal filters and shocks; here it is simulated
and also filtered exactly over the D**K joint states (`JointHMM`), which is
what a coupled hidden Markov model does and what does not scale.

`episode` draws one run with known truth; `SJRSystem` is the library's memory fed
the same reports.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass, field

from cem import ChronoEpistemicMemory

SOURCES = (0.9, 0.7)  # reliabilities of the two kinds of source


@dataclass(frozen=True)
class World:
    slots: int = 2
    domain: int = 4
    rates: tuple[float, ...] = (1 / 120, 1 / 80)            # own jumps per day, per slot
    links: tuple[tuple[int, int, float], ...] = ((0, 1, 0.8),)  # (parent, child, probability the child follows)
    horizon: float = 300.0
    report_gap: float = 25.0     # mean days between the reports about one slot
    gaps: tuple[float, ...] = () # the same per slot, when they differ (a parent is mentioned more than its dependents)
    queries: int = 20            # times at which every slot is asked about
    late: float = 0.0            # share of reports that arrive after they were said
    late_days: float = 60.0      # mean delay of those

    def __post_init__(self):
        if len(self.rates) != self.slots or (self.gaps and len(self.gaps) != self.slots):
            raise ValueError("one rate, and one reporting gap if given, per slot")
        for parent, child, q in self.links:
            if not (0 <= parent < self.slots and 0 <= child < self.slots and parent != child and 0 <= q <= 1):
                raise ValueError(f"bad link {(parent, child, q)}")

    def children(self, parent: int) -> list[tuple[int, float]]:
        return [(c, q) for p, c, q in self.links if p == parent]


@dataclass
class Report:
    t: float          # day it was said
    slot: int
    value: int
    rho: float        # reliability of its source
    arrives: float    # day it reaches the memory


@dataclass
class Run:
    world: World
    seed: int
    changes: list[list[tuple[float, int]]]   # per slot: (day, value from then on)
    reports: list[Report]
    queries: list[float]
    jumps: int = 0

    def value_at(self, slot: int, t: float) -> int:
        days = [d for d, _ in self.changes[slot]]
        return self.changes[slot][bisect.bisect_right(days, t) - 1][1]


def _jump(rng: random.Random, domain: int, value: int) -> int:
    other = rng.randrange(domain - 1)
    return other + (other >= value)


def episode(world: World, seed: int) -> Run:
    rng = random.Random(f"slotworld/{world.slots}/{world.domain}/{world.links}/{seed}")
    state = [rng.randrange(world.domain) for _ in range(world.slots)]
    changes = [[(0.0, v)] for v in state]
    total = sum(world.rates)
    t, jumps = 0.0, 0

    def move(slot: int, when: float) -> None:
        state[slot] = _jump(rng, world.domain, state[slot])
        changes[slot].append((when, state[slot]))
        for child, q in world.children(slot):
            if rng.random() < q:
                move(child, when)

    while total > 0:
        t += rng.expovariate(total)
        if t >= world.horizon:
            break
        move(rng.choices(range(world.slots), world.rates)[0], t)
        jumps += 1
    run = Run(world, seed, changes, [], [], jumps)
    for slot in range(world.slots):
        gap = world.gaps[slot] if world.gaps else world.report_gap
        day = rng.expovariate(1 / gap)
        while day < world.horizon:
            rho = rng.choice(SOURCES)
            true = run.value_at(slot, day)
            said = true if rng.random() < rho else _jump(rng, world.domain, true)
            delay = rng.expovariate(1 / world.late_days) if rng.random() < world.late else 0.0
            run.reports.append(Report(day, slot, said, rho, day + delay))
            day += rng.expovariate(1 / gap)
    run.reports.sort(key=lambda r: (r.arrives, r.t))
    run.queries = sorted(rng.uniform(world.horizon * 0.1, world.horizon) for _ in range(world.queries))
    return run


# ------------------------------------------------------------------ exact joint filter
class JointHMM:
    """Exact filtering over the D**K joint states of the coupled process.

    One event of the process is "slot i jumps, and its followers follow"; the
    chain of events has no self-loops and total rate sum(rates), so the state
    after dt days is a Poisson mixture of powers of the one-event kernel
    (uniformisation).  Cost per report grows with D**K."""

    def __init__(self, world: World, rates: tuple[float, ...] | None = None,
                 links: tuple[tuple[int, int, float], ...] | None = None):
        rates = world.rates if rates is None else rates
        self.world = World(**{**world.__dict__, "rates": rates, "links": world.links if links is None else links})
        self.K, self.D = world.slots, world.domain
        self.n = self.D ** self.K
        self.total = sum(rates)
        self.kernel = self._kernel()
        self.digits = [self._decode(s) for s in range(self.n)]
        self.reset()
        self.rebuilds = 0

    def _decode(self, s: int) -> tuple[int, ...]:
        out = []
        for _ in range(self.K):
            s, d = divmod(s, self.D)
            out.append(d)
        return tuple(out)

    def _encode(self, digits: tuple[int, ...]) -> int:
        s = 0
        for d in reversed(digits):
            s = s * self.D + d
        return s

    def _follow(self, state: tuple[int, ...], slot: int) -> list[tuple[tuple[int, ...], float]]:
        """Every way the slot's jump and the jumps it brings about can end, with their probabilities."""
        out = []
        for other in range(self.D - 1):
            moved = list(state)
            moved[slot] = other + (other >= state[slot])
            branches = [(tuple(moved), 1.0 / (self.D - 1))]
            for child, q in self.world.children(slot):
                grown = []
                for s, p in branches:
                    grown.append((s, p * (1.0 - q)))
                    grown += [(s2, p * q * p2) for s2, p2 in self._follow(s, child)]
                branches = grown
            out += branches
        return out

    def _kernel(self) -> list[list[tuple[int, float]]]:
        rates = self.world.rates
        total = sum(rates)
        kernel = []
        for s in range(self.n):
            digits = self._decode(s)
            row: dict[int, float] = {}
            for slot, rate in enumerate(rates):
                if rate <= 0:
                    continue
                for after, p in self._follow(digits, slot):
                    j = self._encode(after)
                    row[j] = row.get(j, 0.0) + rate / total * p
            kernel.append(list(row.items()))
        return kernel

    def nonzeros(self) -> int:
        return sum(len(row) for row in self.kernel)

    # ----------------------------------------------------------------- filtering
    def reset(self) -> None:
        self.p = [1.0 / self.n] * self.n
        self.t = 0.0
        self.log_likelihood = 0.0
        self.history: list[tuple[float, int, int, float]] = []

    def _spread(self, vector: list[float], dt: float) -> list[float]:
        """The distribution dt days later."""
        if dt <= 0 or self.total <= 0:
            return vector
        mean = self.total * dt
        weight = math.exp(-mean)
        out = [weight * x for x in vector]
        seen, step = weight, vector
        for k in range(1, 400):
            nxt = [0.0] * self.n
            for s, mass in enumerate(step):
                if mass:
                    for j, p in self.kernel[s]:
                        nxt[j] += mass * p
            step = nxt
            weight *= mean / k
            for s, x in enumerate(step):
                out[s] += weight * x
            seen += weight
            if seen > 1.0 - 1e-10:
                break
        return [x / seen for x in out]  # the tail of the Poisson mixture that was cut off, shared out

    def observe(self, t: float, slot: int, value: int, rho: float) -> float:
        """Condition on a report; returns its predictive probability."""
        if t < self.t:  # said before something already heard: file it and filter again in order of saying
            self.history.append((t, slot, value, rho))
            self.rebuilds += 1
            self._refilter()
            return float("nan")
        self.history.append((t, slot, value, rho))
        return self._condition(t, slot, value, rho)

    def _condition(self, t: float, slot: int, value: int, rho: float) -> float:
        self.p = self._spread(self.p, t - self.t)
        self.t = t
        miss = (1.0 - rho) / (self.D - 1)
        z = 0.0
        for s, digits in enumerate(self.digits):
            self.p[s] *= rho if digits[slot] == value else miss
            z += self.p[s]
        self.p = [x / z for x in self.p]
        self.log_likelihood += math.log(z)
        return z

    def _refilter(self) -> None:
        reports = sorted(self.history)
        rebuilds = self.rebuilds
        self.reset()
        self.rebuilds = rebuilds
        for t, slot, value, rho in reports:
            self.history.append((t, slot, value, rho))
            self._condition(t, slot, value, rho)

    def marginal(self, slot: int, t: float | None = None) -> list[float]:
        vector = self.p if t is None or t <= self.t else self._spread(self.p, t - self.t)
        out = [0.0] * self.D
        for s, mass in enumerate(vector):
            out[self.digits[s][slot]] += mass
        return out

    def state_count(self) -> int:
        return self.n


# ------------------------------------------------------------ the memory, on the same world
class SJRSystem:
    """The library's memory with marginal filters and (optionally) dependency shocks."""

    def __init__(self, world: World, rates: tuple[float, ...] | None = None,
                 links: tuple[tuple[int, int, float], ...] | None = None, **memory):
        rates = world.rates if rates is None else rates
        links = world.links if links is None else links
        implications: dict[str, list] = {}
        for parent, child, q in links:
            implications.setdefault(f"s{parent}", []).append((f"s{child}", q))
        self.world = world
        self.rates = rates
        self.m = ChronoEpistemicMemory(domain_size=world.domain, default_rate=max(sum(rates) / len(rates), 1e-9),
                                       rates={f"s{i}": r for i, r in enumerate(rates)},
                                       implications=implications or None, **memory)
        for rho in SOURCES:
            self.m.reliability.fix(f"src{rho}", rho)
        self.log_likelihood = 0.0

    def predictive(self, report: Report) -> float:
        f = self.m.filters.get(("w", f"s{report.slot}"))
        p = 1.0 / self.world.domain if f is None else f.prob(f"v{report.value}", report.t, self.rates[report.slot])
        return report.rho * p + (1.0 - report.rho) / (self.world.domain - 1) * (1.0 - p)

    def report(self, report: Report, score: bool = False) -> None:
        if score:
            self.log_likelihood += math.log(max(self.predictive(report), 1e-300))
        self.m.observe("w", f"s{report.slot}", f"v{report.value}", f"src{report.rho}", report.t,
                       recorded_at=report.arrives)

    def marginal(self, slot: int, t: float) -> list[float]:
        f = self.m.filters.get(("w", f"s{slot}"))
        if f is None:
            return [1.0 / self.world.domain] * self.world.domain
        p = [f.prob(f"v{v}", t, self.rates[slot]) for v in range(self.world.domain)]
        total = sum(p)
        return [x / total for x in p]


@dataclass
class LatestWins:
    """The newest report to arrive, believed at its source's reliability."""
    world: World
    latest: dict[int, Report] = field(default_factory=dict)

    def report(self, report: Report, score: bool = False) -> None:
        self.latest[report.slot] = report

    def marginal(self, slot: int, t: float) -> list[float]:
        d = self.world.domain
        r = self.latest.get(slot)
        if r is None:
            return [1.0 / d] * d
        return [r.rho if v == r.value else (1.0 - r.rho) / (d - 1) for v in range(d)]
