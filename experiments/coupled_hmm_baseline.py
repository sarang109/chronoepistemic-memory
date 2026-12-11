"""P0.2: SJR against a coupled hidden Markov model that tracks the joint state.

  python experiments/coupled_hmm_baseline.py              # run, write results/
  python experiments/coupled_hmm_baseline.py --summarise  # tables again from the saved rows

Small coupled worlds (cembench.slotworld): two or three categorical slots that
jump on their own and bring dependent slots with them.  The same reports go to

  coupled HMM                   exact filtering over the D**K joint states (the model that generated the data)
  SJR                           the library's memory: one marginal filter per slot, MAP-triggered shocks
  independent filters           the same without the dependency links
  latest wins                   the newest report to arrive, at its source's reliability

Two conditions that are never mixed:

  oracle parameters   every model is given the true rates and link strengths
  fitted parameters   rates and link strengths are fitted by maximum likelihood
                      on separate training runs, each model by its own likelihood
                      (HMM: forward likelihood; SJR: predictive likelihood of each
                      report), on a grid; source reliabilities are given to all

and a third, fitted parameters with 30% of reports arriving late.  Queries ask
for every slot at random times; the decision rule is cem.policy's (act, verify
at cost 1, or abstain at half an error of 10).  Test seeds are scored once.
Runtime and memory are measured separately, over the number of slots.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import statistics
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.theory import best_action
from cembench import manifest, stats
from cembench.slotworld import JointHMM, LatestWins, Report, SJRSystem, World, episode

# A parent is mentioned often and its dependents rarely, as in the decision benchmark: a dependent
# that has changed with its parent is mostly not heard of, which is when the coupling has anything to say.
WORLDS = {
    "strongly coupled chain of two, 4 values": World(2, 4, (1 / 40, 1 / 400), ((0, 1, 1.0),), gaps=(15.0, 150.0)),
    "chain of two, 4 values": World(2, 4, (1 / 60, 1 / 150), ((0, 1, 0.8),), gaps=(20.0, 100.0)),
    "chain of three, 3 values": World(3, 3, (1 / 60, 1 / 150, 1 / 150), ((0, 1, 0.8), (1, 2, 0.8)),
                                      gaps=(20.0, 80.0, 100.0)),
    "fan-out of three, 3 values": World(3, 3, (1 / 60, 1 / 150, 1 / 150), ((0, 1, 0.8), (0, 2, 0.6)),
                                        gaps=(20.0, 100.0, 100.0)),
}
CONDITIONS = ("oracle parameters", "fitted parameters", "fitted parameters, 30% late")
SYSTEMS = ("coupled HMM", "SJR", "independent filters", "latest wins")
FIT_SEEDS = list(range(1100, 1160))
TEST_SEEDS = list(range(1200, 1320))
RATE_GRID = [1 / 400, 1 / 250, 1 / 160, 1 / 110, 1 / 80, 1 / 55, 1 / 35]
LINK_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
COSTS = {"with a check": (10.0, 5.0, 1.0), "no check": (10.0, 5.0, None)}
SHARE = "share of the HMM gain in {} kept by SJR"
KEYS = ["world", "condition", "seed", "system", "slot", "t", "p_true", "p_map", "correct", "brier", "nll"]


# --------------------------------------------------------------------------- fitting
def _by_said(run) -> list[Report]:
    return sorted((Report(r.t, r.slot, r.value, r.rho, r.t) for r in run.reports), key=lambda r: r.t)


def hmm_score(world: World, runs: list, rates, links) -> float:
    total = 0.0
    for run in runs:
        h = JointHMM(world, tuple(rates), tuple(links))
        for r in _by_said(run):
            h.observe(r.t, r.slot, r.value, r.rho)
        total += h.log_likelihood
    return total


def sjr_score(world: World, runs: list, rates, links, **memory) -> float:
    total = 0.0
    for run in runs:
        s = SJRSystem(world, tuple(rates), tuple(links), **memory)
        for r in _by_said(run):
            s.report(r, score=True)
        total += s.log_likelihood
    return total


def fit(world: World, score, coupled: bool) -> tuple[tuple[float, ...], tuple[tuple[int, int, float], ...]]:
    """Coordinate ascent over rates and link strengths on the training runs."""
    runs = [episode(world, s) for s in FIT_SEEDS]
    rates = [1 / 110] * world.slots
    links = [(p, c, 0.4) for p, c, _ in world.links] if coupled else []
    best = score(world, runs, rates, links)
    for _ in range(2):
        for i in range(world.slots):
            for r in RATE_GRID:
                trial = [*rates[:i], r, *rates[i + 1:]]
                value = score(world, runs, trial, links)
                if value > best:
                    best, rates = value, trial
        for j in range(len(links)):
            for q in LINK_GRID:
                trial_links = [*links[:j], (links[j][0], links[j][1], q), *links[j + 1:]]
                value = score(world, runs, rates, trial_links)
                if value > best:
                    best, links = value, trial_links
    return tuple(rates), tuple(links)


# ------------------------------------------------------------------------ evaluation
def systems_for(world: World, condition: str, params: dict | None) -> dict:
    if condition == "oracle parameters":
        return {"coupled HMM": JointHMM(world), "SJR": SJRSystem(world),
                "independent filters": SJRSystem(world, links=()), "latest wins": LatestWins(world)}
    p = params
    return {"coupled HMM": JointHMM(world, *p["coupled HMM"]), "SJR": SJRSystem(world, *p["SJR"]),
            "independent filters": SJRSystem(world, p["independent filters"][0], ()), "latest wins": LatestWins(world)}


def _feed(system, report: Report) -> None:
    if isinstance(system, JointHMM):
        system.observe(report.t, report.slot, report.value, report.rho)
    else:
        system.report(report)


def _marginal(system, slot: int, t: float) -> list[float]:
    return system.marginal(slot, t)


def decode_parameters(saved: dict) -> dict:
    """Fitted parameters as the JSON summary stores them, back into what `systems_for` takes."""
    return {k: (tuple(v[0]), tuple(tuple(x) for x in v[1])) for k, v in saved.items()}


def run_world(job: tuple) -> dict:
    """One world and condition over `seeds` (default the test seeds), fitting parameters unless `saved` are given."""
    name, condition, *rest = job
    seeds = rest[0] if rest else TEST_SEEDS
    base = WORLDS[name]
    params = decode_parameters(rest[1]) if len(rest) > 1 and rest[1] else None
    if condition != "oracle parameters" and params is None:
        params = {"coupled HMM": fit(base, hmm_score, True), "SJR": fit(base, sjr_score, True),
                  "independent filters": fit(base, sjr_score, False)}
    world = World(**{**base.__dict__, "late": 0.3 if condition.endswith("late") else 0.0})
    rows, seconds = [], {s: [0.0, 0, 0.0, 0] for s in SYSTEMS}
    for seed in seeds:
        run = episode(world, seed)
        systems = systems_for(world, condition, params)
        pending = list(run.reports)
        for t in run.queries:
            while pending and pending[0].arrives <= t:
                r = pending.pop(0)
                for s, system in systems.items():
                    started = time.perf_counter()
                    _feed(system, r)
                    seconds[s][0] += time.perf_counter() - started
                    seconds[s][1] += 1
            for s, system in systems.items():
                for slot in range(world.slots):
                    started = time.perf_counter()
                    p = _marginal(system, slot, t)
                    seconds[s][2] += time.perf_counter() - started
                    seconds[s][3] += 1
                    truth = run.value_at(slot, t)
                    best = max(range(world.domain), key=p.__getitem__)
                    rows.append([name, condition, seed, s, slot, round(t, 3), round(p[truth], 6), round(p[best], 6),
                                 int(best == truth), round(sum((p[v] - (v == truth)) ** 2 for v in range(world.domain)), 6),
                                 round(-math.log(max(p[truth], 1e-12)), 6)])
    return {"rows": rows, "params": params and {k: [list(v[0]), [list(x) for x in v[1]]] for k, v in params.items()},
            "milliseconds per report": {s: 1000 * v[0] / max(v[1], 1) for s, v in seconds.items()},
            "milliseconds per query": {s: 1000 * v[2] / max(v[3], 1) for s, v in seconds.items()}}


# --------------------------------------------------------------------------- scaling
def scaling(domain: int = 3, slots: tuple[int, ...] = (2, 3, 4, 5, 6, 7)) -> dict:
    """Cost of one report and of a query as the number of coupled slots grows (a chain)."""
    out = {}
    for k in slots:
        world = World(k, domain, tuple(1 / 100 for _ in range(k)), tuple((i, i + 1, 0.8) for i in range(k - 1)),
                      report_gap=25.0)
        run = episode(world, 1)
        reports = _by_said(run)[:12]
        row: dict = {"joint states": domain ** k}
        tracemalloc.start()
        started = time.perf_counter()
        h = JointHMM(world)
        row["build seconds"] = time.perf_counter() - started
        row["kernel entries"] = h.nonzeros()
        times = []
        for r in reports:
            started = time.perf_counter()
            h.observe(r.t, r.slot, r.value, r.rho)
            times.append(time.perf_counter() - started)
        started = time.perf_counter()
        h.marginal(0, reports[-1].t + 10)
        row["coupled HMM: milliseconds per report"] = 1000 * statistics.median(times)
        row["coupled HMM: milliseconds per query"] = 1000 * (time.perf_counter() - started)
        row["coupled HMM: peak MB"] = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        tracemalloc.start()
        s = SJRSystem(world)
        times = []
        for r in reports:
            started = time.perf_counter()
            s.report(r)
            times.append(time.perf_counter() - started)
        started = time.perf_counter()
        s.marginal(0, reports[-1].t + 10)
        row["SJR: milliseconds per report"] = 1000 * statistics.median(times)
        row["SJR: milliseconds per query"] = 1000 * (time.perf_counter() - started)
        row["SJR: peak MB"] = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        out[str(k)] = row
    return out


# ---------------------------------------------------------------------------- saving
def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(KEYS)
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "seed": int(r["seed"]), "slot": int(r["slot"]), "correct": int(r["correct"]),
                 **{k: float(r[k]) for k in ("t", "p_true", "p_map", "brier", "nll")}} for r in csv.DictReader(fh)]


def realized_cost(row: dict, setting: str = "with a check") -> tuple[float, str]:
    costs = COSTS[setting]
    action = best_action(row["p_map"], *costs)
    if action == "act":
        return costs[0] * (1 - row["correct"]), action
    return (costs[2] if action == "verify" else costs[1]), action


def summarise(rows: list[dict], meta: dict, resamples: int = 5000) -> dict:
    out = {**meta, "cells": {}, "comparisons": {}}
    for world in WORLDS:
        for condition in CONDITIONS:
            mine = [r for r in rows if r["world"] == world and r["condition"] == condition]
            if not mine:
                continue
            cell = {}
            for s in SYSTEMS:
                found = [r for r in mine if r["system"] == s]
                n = len(found)
                checked = [realized_cost(r) for r in found]
                cell[s] = {"queries": n, "accuracy": sum(r["correct"] for r in found) / n,
                           "Brier": stats.mean([r["brier"] for r in found]), "NLL": stats.mean([r["nll"] for r in found]),
                           "ECE": stats.ece([r["p_map"] for r in found], [r["correct"] for r in found]),
                           "cost with a check": sum(c for c, _ in checked) / n,
                           "cost, no check": sum(realized_cost(r, "no check")[0] for r in found) / n,
                           "wrong acts, no check": sum(realized_cost(r, "no check")[1] == "act" and not r["correct"]
                                                       for r in found) / n,
                           "checks": sum(a == "verify" for _, a in checked) / n}
            sjr = [r for r in mine if r["system"] == "SJR"]
            keys = [r["seed"] for r in sjr]
            for other in ("coupled HMM", "independent filters"):
                theirs = [r for r in mine if r["system"] == other]
                out["comparisons"][f"{world}|{condition}|SJR minus {other}"] = {
                    "Brier": stats.paired_bootstrap([r["brier"] for r in sjr], [r["brier"] for r in theirs], keys, resamples),
                    "NLL": stats.paired_bootstrap([r["nll"] for r in sjr], [r["nll"] for r in theirs], keys, resamples),
                    "cost, no check": stats.paired_bootstrap([realized_cost(r, "no check")[0] for r in sjr],
                                                             [realized_cost(r, "no check")[0] for r in theirs], keys, resamples)}
            for measure in ("Brier", "NLL"):  # how much of what exact coupling adds over no coupling SJR gets
                gain = cell["independent filters"][measure] - cell["coupled HMM"][measure]
                cell[SHARE.format(measure)] = (
                    (cell["independent filters"][measure] - cell["SJR"][measure]) / gain if gain > 0.003 else None)
            out["cells"][f"{world}|{condition}"] = cell
    return out


def markdown(s: dict) -> str:
    def interval(g: dict) -> str:
        return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"

    lines = ["# P0.2: SJR against a coupled hidden Markov model", "",
             f"Test seeds {s['test seeds'][0]}-{s['test seeds'][-1]} ({len(s['test seeds'])} runs per world and "
             f"condition, scored once); fitting seeds {s['fit seeds'][0]}-{s['fit seeds'][-1]}. Brier and NLL are over "
             "the whole distribution of a slot. Cost per query by cem.policy at each system's own confidence: act "
             "(10 if wrong), abstain (5) and, where a check exists, check (1); without a check a system acts from "
             "0.5. Intervals are 95% paired bootstrap over runs. The coupled HMM is the process that generated the "
             "data, so with true parameters it cannot be beaten in expectation; the question is how much of its "
             "advantage the marginal filters keep, and at what cost in computation.", ""]
    for world in WORLDS:
        for condition in CONDITIONS:
            cell = s["cells"].get(f"{world}|{condition}")
            if not cell:
                continue
            lines += [f"## {world}, {condition}", "",
                      "| System | Accuracy | Brier | NLL | ECE | Cost, no check | Cost with a check | Checks |",
                      "|---" * 8 + "|"]
            for name in SYSTEMS:
                r = cell[name]
                lines.append(f"| {name} | {r['accuracy']:.3f} | {r['Brier']:.3f} | {r['NLL']:.3f} | {r['ECE']:.3f} | "
                             f"{r['cost, no check']:.3f} | {r['cost with a check']:.3f} | {r['checks']:.1%} |")
            hmm = s["comparisons"][f"{world}|{condition}|SJR minus coupled HMM"]
            ind = s["comparisons"][f"{world}|{condition}|SJR minus independent filters"]
            kept = [f"{m} {cell[SHARE.format(m)]:.0%}" for m in ("Brier", "NLL") if cell[SHARE.format(m)] is not None]
            lines += ["", f"SJR minus coupled HMM: Brier {interval(hmm['Brier'])}, NLL {interval(hmm['NLL'])}, cost with no "
                      f"check {interval(hmm['cost, no check'])}. SJR minus independent filters: Brier "
                      f"{interval(ind['Brier'])}, NLL {interval(ind['NLL'])}."
                      + (" Share of the HMM's gain over independent filters that SJR keeps: " + ", ".join(kept) + "."
                         if kept else " The HMM's gain over independent filters is too small to take a share of."), ""]
    if "scaling" in s:
        lines += ["## Cost of one report and of a query, over the number of coupled slots (chain, 3 values)", "",
                  "| Slots | Joint states | Kernel entries | HMM ms/report | HMM ms/query | HMM peak MB | SJR ms/report | "
                  "SJR ms/query | SJR peak MB |", "|---" * 9 + "|"]
        for k, r in s["scaling"].items():
            lines.append(f"| {k} | {r['joint states']} | {r['kernel entries']} | {r['coupled HMM: milliseconds per report']:.2f} | "
                         f"{r['coupled HMM: milliseconds per query']:.2f} | {r['coupled HMM: peak MB']:.2f} | "
                         f"{r['SJR: milliseconds per report']:.2f} | {r['SJR: milliseconds per query']:.3f} | "
                         f"{r['SJR: peak MB']:.2f} |")
        lines.append("")
    if "milliseconds per report" in s:
        lines += ["## Time on the small worlds (mean over test runs)", "",
                  "| World, condition | " + " | ".join(f"{n} ms/report" for n in SYSTEMS[:3]) + " |", "|---" * 4 + "|"]
        for key, r in s["milliseconds per report"].items():
            lines.append(f"| {key.replace('|', ', ')} | " + " | ".join(f"{r[n]:.2f}" for n in SYSTEMS[:3]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    name = os.path.join(a.out, "coupled_hmm_baseline")
    if a.summarise:
        with open(name + ".json") as fh:
            old = json.load(fh)
        meta = {k: v for k, v in old.items() if k not in ("cells", "comparisons")}
    else:
        jobs = [(w, c) for w in WORLDS for c in CONDITIONS]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            parts = list(pool.map(run_world, jobs))
        save(name + ".csv.gz", [row for part in parts for row in part["rows"]])
        meta = {"fit seeds": FIT_SEEDS, "test seeds": TEST_SEEDS,
                "worlds": {k: {"rates": list(v.rates), "links": [list(x) for x in v.links], "values": v.domain}
                           for k, v in WORLDS.items()},
                "fitted parameters": {f"{w}|{c}": part["params"] for (w, c), part in zip(jobs, parts) if part["params"]},
                "milliseconds per report": {f"{w}|{c}": part["milliseconds per report"] for (w, c), part in zip(jobs, parts)},
                "scaling": scaling(), "hardware": hardware()}
        manifest.write(name + ".manifest.json", vars(a), seeds={"fit": FIT_SEEDS, "test": TEST_SEEDS})
    summary = summarise(load(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


def hardware() -> dict:
    import platform
    return {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "cores": os.cpu_count()}


if __name__ == "__main__":
    main()
