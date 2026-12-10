"""Ablations and sensitivity studies on the controlled world, plus a measurement
of erasure leakage on the real memory.

Usage:  python3 experiments/ablations.py [--seeds 3] [--entities 80]
Writes: results/ablations.{json,md}
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem import ChronoEpistemicMemory
from cem.phase import PhaseType, PhaseTypeFilter
from cem.slot_filter import SlotFilter
from experiments.pilot_simulation import D, FilterSystem, LearnedTTL, run

SJR = "SJR, learned hazard (proposed)"
METRICS = ("slot_accuracy", "slot_brier", "decision_cost", "derived_brier")


def only(**options):
    return lambda L: [FilterSystem(L, "learned", SJR, **options)]


def mean_over(seeds, name=SJR, **kw):
    runs = [run(2000 + s, **kw) for s in range(seeds)]
    return {m: statistics.mean(r[name][m] for r in runs) for m in METRICS}


def components(seeds, entities):
    full = mean_over(seeds, n_ent=entities, noise="random", make_systems=only())
    no_rel = mean_over(seeds, n_ent=entities, noise="random", make_systems=only(learn_reliability=False))
    return {"full SJR": full, "reliability not learned (prior 0.8 for every source)": no_rel}


def domain_size(seeds, entities):
    return {f"filter D = {d}" + (" (true)" if d == D else ""):
            mean_over(seeds, n_ent=entities, noise="random", make_systems=only(domain=d))
            for d in (10, D, 1000, 100000)}


def key_errors(seeds, entities):
    return {f"{int(100 * e)}% of reports mis-keyed":
            mean_over(seeds, n_ent=entities, noise="random", make_systems=only(), key_error=e)
            for e in (0.0, 0.02, 0.05, 0.10)}


def cost_ratio(seeds, entities):
    """Decision cost against the cost of being wrong (verification costs 1)."""
    def systems(L):
        learned = FilterSystem(L, "learned", SJR)
        return [learned, LearnedTTL(L, learned)]

    out = {}
    for ce in (2.0, 5.0, 10.0, 20.0, 50.0):
        runs = [run(2000 + s, entities, "random", make_systems=systems, cost_error=ce) for s in range(seeds)]
        out[str(int(ce))] = {name: statistics.mean(r[name]["decision_cost"] for r in runs)
                             for name in (SJR, LearnedTTL.name)}
    return out


def age_dependence(slots=4000, seed=7):
    """A world where some values are sticky and others fleeting.  Compare the
    memoryless filter (same mean duration) with the phase-type filter."""
    rng = random.Random(seed)
    weights, rates = [0.6, 0.4], [1 / 10, 1 / 400]
    mean = sum(w / r for w, r in zip(weights, rates))
    law = PhaseType.hyperexponential(weights, rates)
    briers = {"memoryless filter": [], "phase-type filter": []}
    for _ in range(slots):
        times, values, t, v = [0.0], [0], 0.0, 0
        while t < 600:
            t += rng.expovariate(rng.choices(rates, weights)[0])
            v = (v + rng.randrange(1, D)) % D
            times.append(t)
            values.append(v)
        filters = {"memoryless filter": SlotFilter(D), "phase-type filter": PhaseTypeFilter(D, law)}
        now = 0.0
        for _ in range(rng.randint(1, 8)):
            now += rng.expovariate(1 / 30)
            truth = values[bisect.bisect_right(times, now) - 1]
            report = truth if rng.random() < 0.95 else rng.randrange(D)
            for f in filters.values():
                f.observe(now, report, 0.95, 1 / mean)
        query = now + rng.uniform(0, 200)
        truth = values[bisect.bisect_right(times, query) - 1]
        for name, f in filters.items():
            value, p = f.map(query, 1 / mean)
            briers[name].append((p - (value == truth)) ** 2)
    return {name: statistics.mean(xs) for name, xs in briers.items()}


def leakage(trials=400, seed=11):
    """Erase one of the two facts a conclusion was written from and look for it
    in what is still stored, as lineage gets less complete."""
    out = {}
    for completeness in (0.0, 0.25, 0.5, 0.75, 1.0):
        rng = random.Random(seed)
        leaked = 0
        for i in range(trials):
            m = ChronoEpistemicMemory()
            a = m.observe("u", "city", f"city-{i}", "s", 0)
            b = m.observe("u", "condition", f"canary-{i}", "s", 0)
            # the writer read both facts but declares only the first as a premise
            lineage = [o.obs_id for o in (a, b) if rng.random() < completeness]
            m.derive("d", f"advice mentioning canary-{i}", [([("u", "city", f"city-{i}")], lineage, 0.9)])
            m.erase(b.obs_id, 1)
            leaked += any(f"canary-{i}" in str(n.payload) for n in m.graph.nodes.values())
        out[str(completeness)] = leaked / trials
    return out


def table(title, rows):
    lines = [f"\n### {title}\n", "| Setting | Slot acc ↑ | Slot Brier ↓ | Decision cost ↓ | Derived Brier ↓ |",
             "|---|---|---|---|---|"]
    lines += [f"| {k} | " + " | ".join(f"{v[m]:.3f}" for m in METRICS) + " |" for k, v in rows.items()]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--entities", type=int, default=80)
    a = ap.parse_args()
    blob = {"seeds": a.seeds, "entities": a.entities,
            "components": components(a.seeds, a.entities), "domain_size": domain_size(a.seeds, a.entities),
            "key_errors": key_errors(a.seeds, a.entities), "cost_ratio": cost_ratio(a.seeds, a.entities),
            "age_dependence_brier": age_dependence(), "leakage_by_lineage_completeness": leakage()}
    lines = [f"# Ablations ({a.seeds} seeds, {a.entities} entities, synthetic world)"]
    lines += table("Learning source reliability", blob["components"])
    lines += table("Sensitivity to the domain-size parameter D", blob["domain_size"])
    lines += table("Canonicalisation errors", blob["key_errors"])
    lines += ["\n### Decision cost against C_err / C_v\n", "| C_err / C_v | SJR ↓ | Supersession + learned expiry ↓ |",
              "|---|---|---|"]
    lines += [f"| {k} | {v[SJR]:.3f} | {v[LearnedTTL.name]:.3f} |" for k, v in blob["cost_ratio"].items()]
    lines += ["\n### Age-dependent world (sticky and fleeting values)\n", "| Filter | Brier ↓ |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in blob["age_dependence_brier"].items()]
    lines += ["\n### Erasure leakage on the real memory, by lineage completeness\n",
              "| Probability each read report is cited | Erasures leaking the erased content |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in blob["leakage_by_lineage_completeness"].items()]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "ablations.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "ablations.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
