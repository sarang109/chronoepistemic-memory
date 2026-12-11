"""Justification graphs with a known answer, for testing the inference itself.

An instance is a set of base premises (independent events, or values of one slot
that exclude each other) and derived conclusions, each held by alternative
justifications: premises that are ANDed and a reliability q that the inference
step fires.  The same assumed distribution that `JustificationGraph.joint`
reasons under defines the answer, computed here by enumerating every possible
world with no shortcut (`enumerate_worlds`) or, when there are too many
variables, by sampling worlds (`sample_worlds`).  Nothing in this module reads
the graph code, so agreement with it is a check and not a tautology.

Scenario builders return an `Instance`; `estimators` lists what is compared.
"""
from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from cem.justification import JustificationGraph

Justification = tuple[tuple[str, ...], float]  # premises, probability the step fires


@dataclass
class Instance:
    scenario: str
    base: dict[str, float]                    # premise -> probability
    derived: list[tuple[str, list[Justification]]]   # in dependency order
    target: str
    group: dict[str, str] = field(default_factory=dict)  # premise -> slot, if it shares one
    params: dict = field(default_factory=dict)

    def group_of(self, k: str) -> str:
        return self.group.get(k, k)

    def variables(self) -> int:
        """Binary variables a brute-force enumeration has to cover."""
        slots = {self.group_of(k) for k in self.base}
        return len(slots) + sum(q < 1.0 for _, js in self.derived for _, q in js)


# ---------------------------------------------------------------- the answer
def _holds(instance: Instance, truth: dict[str, bool], fired: dict[tuple[str, int], bool]) -> bool:
    state = dict(truth)
    for name, js in instance.derived:
        state[name] = any(fired.get((name, i), True) and all(state[p] for p in prem)
                          for i, (prem, _) in enumerate(js))
    return state[instance.target]


def _slot_outcomes(instance: Instance) -> list[list[tuple[float, str | None]]]:
    slots: dict[str, list[str]] = {}
    for k in instance.base:
        slots.setdefault(instance.group_of(k), []).append(k)
    outcomes = []
    for members in slots.values():
        rows = [(instance.base[k], k) for k in members]
        if len(members) == 1:  # an event of its own: true or false
            rows.append((1.0 - instance.base[members[0]], None))
        else:
            rows.append((max(0.0, 1.0 - sum(p for p, _ in rows)), None))
        outcomes.append(rows)
    return outcomes


def enumerate_worlds(instance: Instance) -> float:
    """P(target) by summing over every world: one outcome per slot, one per uncertain inference step."""
    outcomes = _slot_outcomes(instance)
    steps = [(name, i, q) for name, js in instance.derived for i, (_, q) in enumerate(js) if q < 1.0]
    total = 0.0
    for chosen in itertools.product(*outcomes):
        weight = math.prod(p for p, _ in chosen)
        if weight == 0.0:
            continue
        truth = dict.fromkeys(instance.base, False)
        for _, k in chosen:
            if k is not None:
                truth[k] = True
        for firing in itertools.product((True, False), repeat=len(steps)):
            w = weight * math.prod(q if f else 1.0 - q for (_, _, q), f in zip(steps, firing))
            if w and _holds(instance, truth, {(n, i): f for (n, i, _), f in zip(steps, firing)}):
                total += w
    return total


def sample_worlds(instance: Instance, samples: int, rng: random.Random) -> float:
    outcomes = _slot_outcomes(instance)
    hits = 0
    for _ in range(samples):
        truth = dict.fromkeys(instance.base, False)
        for rows in outcomes:
            u, acc = rng.random(), 0.0
            for p, k in rows:
                acc += p
                if u < acc:
                    if k is not None:
                        truth[k] = True
                    break
        fired = {(n, i): rng.random() < q for n, js in instance.derived for i, (_, q) in enumerate(js)}
        hits += _holds(instance, truth, fired)
    return hits / samples


def answer(instance: Instance, rng: random.Random, limit: int = 18, samples: int = 200_000) -> tuple[float, str]:
    """The reference probability and how it was obtained."""
    if instance.variables() <= limit:
        return enumerate_worlds(instance), "enumeration"
    return sample_worlds(instance, samples, rng), f"{samples} sampled worlds"


# ---------------------------------------------------------------- estimators
def build(instance: Instance) -> JustificationGraph:
    g = JustificationGraph()
    for k, p in instance.base.items():
        g.add_base(k, p)
    for name, js in instance.derived:
        g.add_derived(name, [(prem, q) for prem, q in js])
    return g


def sjr(instance: Instance, max_worlds: int = 4096) -> tuple[float, bool]:
    result = build(instance).joint([instance.target], instance.base.__getitem__, instance.group_of,
                                   max_worlds=max_worlds)
    return result.probability, result.exact


def independent(instance: Instance) -> float:
    """Every citation scored alone and combined as if independent."""
    return build(instance).evaluate(instance.target, instance.base.__getitem__)


def latest_value(instance: Instance) -> float:
    """Each premise is taken as true or false by its most probable value (a slot
    by its most probable member, if that is likely), then the conclusion is derived
    logically: what a memory does that keeps one current value per fact."""
    truth = dict.fromkeys(instance.base, False)
    slots: dict[str, list[str]] = {}
    for k in instance.base:
        slots.setdefault(instance.group_of(k), []).append(k)
    for members in slots.values():
        best = max(members, key=instance.base.__getitem__)
        truth[best] = instance.base[best] >= 0.5
    state = dict(truth)
    for name, js in instance.derived:
        state[name] = any(q >= 0.5 and all(state[p] for p in prem) for prem, q in js)
    return float(state[instance.target])


def linked_flat(instance: Instance) -> float:
    """Premise links as the decision benchmark's survival baselines keep them: the
    conclusion rests on the premises it cites and holds if any one of them does."""
    leaves = set()
    derived = dict(instance.derived)
    stack, seen = [instance.target], set()
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        if k in derived:
            stack.extend(p for prem, _ in derived[k] for p in prem)
        else:
            leaves.add(k)
    return 1.0 - math.prod(1.0 - instance.base[k] for k in leaves)


def _plain(estimator: Callable[[Instance], float]) -> Callable[[Instance], tuple[float, int]]:
    return lambda i: (estimator(i), -1)  # -1: no claim of being exact


def _joint(max_worlds: int) -> Callable[[Instance], tuple[float, int]]:
    def run(instance: Instance) -> tuple[float, int]:
        probability, exact = sjr(instance, max_worlds)
        return probability, int(exact)
    return run


# name -> instance -> (probability, 1 if the method says it is exact, 0 if approximate, -1 if it does not say)
ESTIMATORS: dict[str, Callable[[Instance], tuple[float, int]]] = {
    "SJR joint inference": _joint(4096),
    "SJR, 4 worlds": _joint(4),
    "independent aggregation": _plain(independent),
    "latest-value invalidation": _plain(latest_value),
    "linked Kaplan-Meier (flat links)": _plain(linked_flat),
}


# ----------------------------------------------------------------- scenarios
def _p(rng: random.Random, low: float = 0.35, high: float = 0.99) -> float:
    return round(rng.uniform(low, high), 3)


def shared(rng: random.Random, routes: int, length: int, common: int, q: float = 1.0) -> Instance:
    """(A and B) or (A and C): `routes` alternatives of `length` premises, `common` of them the same in every route."""
    base = {f"s{i}": _p(rng) for i in range(common)}
    js = []
    for r in range(routes):
        private = {f"r{r}.{j}": _p(rng) for j in range(length - common)}
        base.update(private)
        js.append(((*(f"s{i}" for i in range(common)), *private), q))
    return Instance("shared premises", base, [("d", js)], "d",
                    params={"routes": routes, "route length": length, "overlap": common / length})


def alternatives(rng: random.Random, routes: int, length: int, q: float = 1.0) -> Instance:
    """(A and B) or (C and D): nothing shared, where independent scoring is exact."""
    inst = shared(rng, routes, length, 0, q)
    inst.scenario = "independent alternatives"
    return inst


def nested(rng: random.Random, depth: int, q: float = 0.95) -> Instance:
    """D1 = A and B; E1 = D1 or C; then D2 = E1 and A, E2 = D2 or C2, ...: a premise that comes back at every level."""
    base = {"a": _p(rng)}
    derived: list[tuple[str, list[Justification]]] = []
    previous = None
    for level in range(1, depth + 1):
        base[f"b{level}"], base[f"c{level}"] = _p(rng), _p(rng)
        first = ("a", f"b{level}") if previous is None else (previous, "a")
        derived.append((f"d{level}", [(first, q)]))
        derived.append((f"e{level}", [((f"d{level}",), 1.0), ((f"c{level}",), q)]))
        previous = f"e{level}"
    return Instance("nested conclusions", base, derived, previous, params={"depth": depth})


def exclusive(rng: random.Random, values: int, q: float = 1.0) -> Instance:
    """Two or more values of one slot, each supporting a route, plus a route that needs two of them."""
    cuts = sorted(rng.uniform(0.05, 0.95) for _ in range(values - 1))
    shares = [b - a for a, b in zip([0.0, *cuts], [*cuts, 1.0])]
    base = {f"v{i}": round(share * rng.uniform(0.85, 1.0), 3) for i, share in enumerate(shares)}
    group = dict.fromkeys(base, "slot")
    js: list[Justification] = []
    for i in range(values):
        base[f"x{i}"] = _p(rng)
        js.append(((f"v{i}", f"x{i}"), q))
    js.append((("v0", "v1"), q))  # cannot hold: two values of one slot
    return Instance("mutually exclusive premises", base, [("d", js)], "d", group, {"values": values})


def cascade(rng: random.Random, depth: int, q: float = 0.95, side: bool = False) -> Instance:
    """A -> B -> C -> D: a chain.  With `side`, the head also backs the end of the chain directly."""
    base = {"n0": _p(rng, 0.6, 0.99)}
    derived: list[tuple[str, list[Justification]]] = []
    for i in range(1, depth + 1):
        js: list[Justification] = [((f"n{i - 1}",), q)]
        if side and i == depth and depth > 1:
            base["side"] = _p(rng)
            js.append((("n0", "side"), q))
        derived.append((f"n{i}", js))
    return Instance("cascading dependencies", base, derived, f"n{depth}", params={"depth": depth, "side route": side})


def redundant(rng: random.Random, derivations: int, via_shared: bool, q: float = 0.9) -> Instance:
    """Several derivations of one conclusion.  With `via_shared`, half go through the same intermediate conclusion."""
    base: dict[str, float] = {}
    derived: list[tuple[str, list[Justification]]] = []
    js: list[Justification] = []
    if via_shared:
        base["p"], base["p2"] = _p(rng), _p(rng)
        derived.append(("mid", [(("p", "p2"), q)]))
    for i in range(derivations):
        base[f"u{i}"] = _p(rng)
        if via_shared and i % 2 == 0:
            js.append((("mid", f"u{i}"), q))
        else:
            base[f"w{i}"] = _p(rng)
            js.append(((f"u{i}", f"w{i}"), q))
    derived.append(("d", js))
    return Instance("redundant support", base, derived, "d",
                    params={"derivations": derivations, "through one conclusion": via_shared})


STATIC = {
    "shared premises": lambda rng, k: shared(rng, *k),
    "independent alternatives": lambda rng, k: alternatives(rng, *k),
    "nested conclusions": lambda rng, k: nested(rng, *k),
    "mutually exclusive premises": lambda rng, k: exclusive(rng, *k),
    "cascading dependencies": lambda rng, k: cascade(rng, *k),
    "redundant support": lambda rng, k: redundant(rng, *k),
}
