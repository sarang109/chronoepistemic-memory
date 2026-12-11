"""P0.1: does the justification machinery solve inference problems, or only keep links?

  python experiments/justification_graph_benchmark.py              # run and write results/
  python experiments/justification_graph_benchmark.py --summarise  # tables again from the saved rows

Seven kinds of structure, each swept over depth, size, overlap or the number of
alternatives, 100 random instances per setting.  Every instance has a reference
probability (every possible world, or sampled worlds past 18 variables, see
cembench.graphs) under the same assumed distribution the library reasons under.
Five estimators answer from the premise probabilities alone:

  SJR joint inference            JustificationGraph.joint (exact while the worlds fit a budget)
  SJR, 4 worlds                 the same with a budget so small that it falls back to independence whenever support is shared
  independent aggregation        the graph, every citation scored as if independent
  latest-value invalidation      each premise true or false by its most probable value
  linked Kaplan-Meier (flat)     premise links as the decision benchmark's baselines keep them:
                                 the conclusion holds if any cited premise does

The last scenario, delayed evidence, uses the memory itself: a report that
arrives late revises a premise two conclusions share.  There the reference is
the memory fed in the order things were said.

Decisions use the cost rule of cem.policy: act when it is cheapest, else abstain
or (when a check exists) verify.  Error 10, abstain 5, check 1; or no check.
Costs are expectations under the reference, so no sampling noise enters.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem import ChronoEpistemicMemory
from cem.theory import action_cost, best_action
from cembench import graphs, manifest, stats

PER_SETTING = 100
SETTINGS = {"with a check": (10.0, 5.0, 1.0), "no check": (10.0, 5.0, None)}
HEADLINE = "with a check"
GRID = {
    "shared premises": [(r, 3, c) for r in (2, 3, 4) for c in (0, 1, 2, 3)],
    "independent alternatives": [(r, k) for r in (2, 3, 5) for k in (2, 3)],
    "nested conclusions": [(d,) for d in (1, 2, 3, 4)],
    "mutually exclusive premises": [(v,) for v in (2, 3, 4)],
    "cascading dependencies": [(d, 0.95, side) for d in (1, 2, 4, 8, 10) for side in (False, True)],
    "redundant support": [(n, via) for n in (2, 4, 6) for via in (False, True)],
}
MEANING = {"shared premises": "routes, premises per route, premises shared by every route",
           "independent alternatives": "routes, premises per route", "nested conclusions": "levels",
           "mutually exclusive premises": "values of the slot", "cascading dependencies": "depth, q, side route",
           "redundant support": "derivations, half through one conclusion"}
KEYS = ["scenario", "setting", "index", "system", "estimate", "reference", "seconds", "exact", "variables",
        "reference how", "reference seconds"]


# ------------------------------------------------------------------ delayed evidence
def delayed_instance(rng: random.Random) -> dict:
    """Three slots with reports, some of which arrive long after they were said."""
    slots = {}
    for name in ("employer", "project", "team"):
        times = sorted(rng.uniform(0, 180) for _ in range(rng.randint(3, 6)))
        value, rows = f"{name[0]}0", []
        for i, t in enumerate(times):
            if i and rng.random() > 0.55:
                value = f"{name[0]}{i}"
            late = rng.random() < 0.35
            rows.append({"t": t, "value": value, "rho": rng.choice((0.9, 0.7)),
                         "arrives": t + (rng.uniform(30, 150) if late else 0.0)})
        slots[name] = rows
    return {"slots": slots, "query": 200.0}


def _memory(instance: dict, order: str) -> tuple[ChronoEpistemicMemory, dict]:
    """Feed the reports "said" (as they happened), "arrival" (as heard, dated when said) or
    "no revision" (as heard, dated when heard)."""
    m = ChronoEpistemicMemory(domain_size=12, rates={r: 1 / 150 for r in instance["slots"]})
    rows = [(r, i, row) for r, rs in instance["slots"].items() for i, row in enumerate(rs)]
    key = (lambda x: x[2]["t"]) if order == "said" else (lambda x: x[2]["arrives"])
    for relation, i, row in sorted(rows, key=key):
        source = f"{relation}-{i}-{row['rho']}"
        m.reliability.fix(source, row["rho"])
        if order == "no revision":
            m.observe("u", relation, row["value"], source, row["arrives"])
        else:
            m.observe("u", relation, row["value"], source, row["t"],
                      recorded_at=row["t"] if order == "said" else row["arrives"])
    last = {r: max(rs, key=lambda row: row["arrives"])["value"] for r, rs in instance["slots"].items()}
    m.derive("d", "access", [([("u", "employer", last["employer"]), ("u", "project", last["project"])], [], 1.0),
                             ([("u", "employer", last["employer"]), ("u", "team", last["team"])], [], 1.0)])
    return m, last


def delayed_estimates(instance: dict) -> tuple[float, dict[str, tuple[float, float, int]]]:
    """The reference and (estimate, seconds, exact) per system."""
    query = instance["query"]
    said, _ = _memory(instance, "said")
    reference = said.infer(["der:d"], query).probability
    out = {}
    for name, order in (("SJR (replays late reports)", "arrival"), ("no retroactive revision", "no revision")):
        started = time.perf_counter()
        m, _ = _memory(instance, order)
        r = m.infer(["der:d"], query)
        out[name] = (r.probability, time.perf_counter() - started, int(r.exact))
    m, cited = _memory(instance, "arrival")
    started = time.perf_counter()
    out["independent aggregation"] = (m.graph.evaluate("der:d", lambda k: m.prop_conf(k, query)),
                                      time.perf_counter() - started, -1)
    started = time.perf_counter()
    newest = {r: max(rs, key=lambda row: row["arrives"]) for r, rs in instance["slots"].items()}
    holds = {r: newest[r]["value"] == v for r, v in cited.items()}
    out["latest report to arrive"] = (float(holds["employer"] and (holds["project"] or holds["team"])),
                                      time.perf_counter() - started, -1)
    started = time.perf_counter()
    props = [m.prop_conf(pid, query) for pid in m.support(["der:d"])]
    out["linked Kaplan-Meier (flat links)"] = (1.0 - math.prod(1.0 - p for p in props), time.perf_counter() - started, -1)
    return reference, out


# --------------------------------------------------------------------------- run
def run_rows() -> list[list]:
    rows: list[list] = []
    for scenario, settings in GRID.items():
        for params in settings:
            label = ",".join(str(p) for p in params)
            for i in range(PER_SETTING):
                rng = random.Random(f"{scenario}|{label}/{i}")
                instance = graphs.STATIC[scenario](rng, params)
                started = time.perf_counter()
                reference, how = graphs.answer(instance, rng)
                spent = time.perf_counter() - started
                for name, estimator in graphs.ESTIMATORS.items():
                    started = time.perf_counter()
                    value, exact = estimator(instance)
                    seconds = time.perf_counter() - started
                    rows.append([scenario, label, i, name, round(value, 9), round(reference, 9), round(seconds, 7),
                                 exact, instance.variables(), how, round(spent, 7)])
    for i in range(PER_SETTING * 2):
        reference, found = delayed_estimates(delayed_instance(random.Random(f"delayed/{i}")))
        for name, (value, seconds, exact) in found.items():
            rows.append(["delayed evidence", "three slots", i, name, round(value, 9), round(reference, 9),
                         round(seconds, 7), exact, 0, "memory fed in the order said", 0.0])
    return rows


def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(KEYS)
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "index": int(r["index"]), "estimate": float(r["estimate"]), "reference": float(r["reference"]),
                 "seconds": float(r["seconds"]), "exact": int(r["exact"]), "variables": int(r["variables"]),
                 "reference seconds": float(r["reference seconds"])} for r in csv.DictReader(fh)]


# ----------------------------------------------------------------------- summary
def decide(row: dict, costs: tuple) -> dict:
    action = best_action(row["estimate"], *costs)
    best = best_action(row["reference"], *costs)
    cost = action_cost(action, row["reference"], *costs)
    return {"cost": cost, "regret": cost - action_cost(best, row["reference"], *costs),
            "wrong act": (1.0 - row["reference"]) * (action == "act"), "flip": action != best}


def aggregate(rows: list[dict], costs: tuple) -> dict:
    n = len(rows)
    out = {"instances": n,
           "mean absolute error": sum(abs(r["estimate"] - r["reference"]) for r in rows) / n,
           "mean signed error": sum(r["estimate"] - r["reference"] for r in rows) / n,
           "median microseconds": 1e6 * sorted(r["seconds"] for r in rows)[n // 2]}
    decisions = [decide(r, costs) for r in rows]
    for key in ("cost", "regret", "wrong act", "flip"):
        out[key] = sum(d[key] for d in decisions) / n
    return out


def summarise(rows: list[dict], resamples: int = 2000) -> dict:
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    out: dict = {"per setting": PER_SETTING, "scenarios": {}, "sweeps": {}, "reference": {}}
    for scenario in scenarios:
        mine = [r for r in rows if r["scenario"] == scenario]
        systems = list(dict.fromkeys(r["system"] for r in mine))
        first = systems[0]
        out["reference"][scenario] = dict.fromkeys(dict.fromkeys(r["reference how"] for r in mine), 0)
        for r in mine:
            if r["system"] == first:
                out["reference"][scenario][r["reference how"]] += 1
        block = {}
        for setting, costs in SETTINGS.items():
            table = {s: aggregate([r for r in mine if r["system"] == s], costs) for s in systems}
            for s in systems[1:]:
                a = [decide(r, costs)["cost"] for r in mine if r["system"] == first]
                b = [decide(r, costs)["cost"] for r in mine if r["system"] == s]
                keys = [(r["setting"], r["index"]) for r in mine if r["system"] == first]
                table[s]["first minus this"] = stats.paired_bootstrap(a, b, keys, resamples)
            block[setting] = table
        out["scenarios"][scenario] = block
        sweep = {}
        for config in dict.fromkeys(r["setting"] for r in mine):
            cells = {}
            for s in systems:
                found = [r for r in mine if r["setting"] == config and r["system"] == s]
                cells[s] = {"mean absolute error": sum(abs(r["estimate"] - r["reference"]) for r in found) / len(found),
                            "flip": sum(decide(r, SETTINGS[HEADLINE])["flip"] for r in found) / len(found),
                            "mean reference": sum(r["reference"] for r in found) / len(found)}
            sweep[config] = cells
        out["sweeps"][scenario] = sweep
    by_size: dict[int, list] = {}
    for r in rows:
        if r["system"] == "SJR joint inference" and r["reference how"] == "enumeration":
            by_size.setdefault(r["variables"], []).append(r)

    def median(values: list[float]) -> float:
        return 1e6 * sorted(values)[len(values) // 2]

    out["runtime by variables"] = {str(v): {"SJR microseconds": median([x["seconds"] for x in found]),
                                            "enumeration microseconds": median([x["reference seconds"] for x in found]),
                                            "instances": len(found)}
                                   for v, found in sorted(by_size.items())}
    out["fell back to the independence approximation, 4 worlds"] = {
        scenario: sum(r["exact"] == 0 for r in rows if r["scenario"] == scenario and r["system"] == "SJR, 4 worlds")
        for scenario in scenarios}
    return out


def markdown(s: dict) -> str:
    def interval(g: dict) -> str:
        return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"

    lines = ["# P0.1: justification graph benchmark", "",
             f"{s['per setting']} random instances per setting. The reference is every possible world of the assumed "
             "distribution (sampled worlds past 18 variables). SJR is exact by construction wherever its world budget "
             "allows, so its zero error checks the implementation against brute force; what the table measures is what the "
             "other estimators lose, and where they lose nothing (tree-shaped support). Cost is the expected cost under the reference: error 10, "
             "abstain 5, check 1. A wrong act is the chance the conclusion is false when a system acts. A decision "
             "change is a different action from the one the reference probability gives. Intervals are 95% paired "
             "bootstrap over instances.", ""]
    for scenario, block in s["scenarios"].items():
        table = block[HEADLINE]
        first = next(iter(table))
        lines += [f"## {scenario.capitalize()}", "",
                  "| Estimator | Mean abs. error | Mean signed error | Decision changes | Wrong acts | Cost | Regret | "
                  f"Median us | {first} minus this, cost [95% CI] |", "|---" * 9 + "|"]
        for name, r in table.items():
            diff = interval(r["first minus this"]) if "first minus this" in r else "-"
            lines.append(f"| {name} | {r['mean absolute error']:.4f} | {r['mean signed error']:+.4f} | {r['flip']:.1%} | "
                         f"{r['wrong act']:.2%} | {r['cost']:.3f} | {r['regret']:.3f} | {r['median microseconds']:.0f} | "
                         f"{diff} |")
        lines += ["", "Cost without a check: " + ", ".join(f"{n} {v['cost']:.3f}" for n, v in block["no check"].items()),
                  ""]
    for scenario in ("shared premises", "nested conclusions", "cascading dependencies", "redundant support"):
        sweep = s["sweeps"].get(scenario)
        if not sweep:
            continue
        names = list(next(iter(sweep.values())))
        lines += [f"### Mean absolute error by setting: {scenario} ({MEANING[scenario]})", "",
                  "| Setting | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        lines += [f"| {config} | " + " | ".join(f"{cells[n]['mean absolute error']:.4f}" for n in names) + " |"
                  for config, cells in sweep.items()]
        lines.append("")
    lines += ["### Time to a probability, SJR against enumerating every world", "",
              "| Variables | Instances | SJR (us) | Enumeration (us) |", "|---|---|---|---|"]
    lines += [f"| {v} | {x['instances']} | {x['SJR microseconds']:.0f} | {x['enumeration microseconds']:.0f} |"
              for v, x in s["runtime by variables"].items()]
    lines += ["", "Instances for which SJR with a 4-world budget fell back to the independence approximation: "
              + ", ".join(f"{k} {v}" for k, v in s["fell back to the independence approximation, 4 worlds"].items()) + "."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    name = os.path.join(a.out, "justification_graph_benchmark")
    if not a.summarise:
        save(name + ".csv.gz", run_rows())
        manifest.write(name + ".manifest.json", vars(a), seeds={"instances per setting": PER_SETTING})
    summary = summarise(load(name + ".csv.gz"))
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
