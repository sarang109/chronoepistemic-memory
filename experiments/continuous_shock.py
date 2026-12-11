"""P1.1: shock a dependent fact by the chance its parent changed, not by whether a value flipped.

  python experiments/continuous_shock.py --split development    # a look at development seeds
  python experiments/continuous_shock.py                        # the test seeds, scored once
  python experiments/continuous_shock.py --summarise            # tables again from the saved rows

Equation 3 casts doubt on a dependent fact (a manager) by the link's strength q when
the most probable value of its parent (an employer) changes.  That discards how
sure the change is: a weak source's word that barely moves the parent triggers
nothing, a strong one's triggers everything.  The alternative shocks by
q * P(the parent jumped since the last word on it | the report), computed exactly from
the parent's filter (SlotFilter.jump_probability); a report that only repeats what is
believed adds almost nothing, a surprise soon after the last word is mostly taken as
an error, and each stretch of time between two reports is counted once.

Three variants on the same data:

  Original SJR     shock_mode="map"
  Continuous SJR   shock_mode="continuous"
  Joint HMM        exact filtering over the joint states (coupled slot worlds only)

on (A) the coupled slot worlds of the HMM comparison, with true and with fitted
rates and links, and (B) the decision benchmark with oracle extraction, as said,
with late reports and with late stays.  Retained as the recommended setting only if
both hold on the test seeds: (A) the Brier score of continuous is lower than
original's with a 95% interval below zero, pooled over the worlds and both
parameter conditions, and (B) its decision cost is lower with the interval below
zero at error cost 10 and one question, pooled over the three arrival conditions.
Otherwise it stays an option and the result is reported as it is.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import decisions as world
from cembench import manifest, planners, stats
from cembench.slotworld import JointHMM, SJRSystem, episode
from experiments import coupled_hmm_baseline as hmm
from experiments import decision_benchmark as e10
from experiments.coupled_hmm_baseline import WORLDS, hmm_score, sjr_score

ORIGINAL, CONTINUOUS, JOINT, PLAIN = "Original SJR", "Continuous SJR", "Joint HMM", "independent filters"
SLOT_SYSTEMS = (ORIGINAL, CONTINUOUS, JOINT, PLAIN)
E10_SYSTEMS = (ORIGINAL, CONTINUOUS, "temporal Bayes, no dependencies")
CONDITIONS = ("oracle parameters", "fitted parameters")
ARRIVALS = ("as-said", "late", "late-stays")


def splits() -> dict:
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        return json.load(fh)["continuous shock"]


# ----------------------------------------------------------------------- slot worlds
def slot_job(job: tuple) -> list[list]:
    name, condition, seeds = job
    base = WORLDS[name]
    if condition == "oracle parameters":
        params = {ORIGINAL: (base.rates, base.links), CONTINUOUS: (base.rates, base.links),
                  JOINT: (base.rates, base.links), PLAIN: (base.rates, ())}
    else:
        params = {ORIGINAL: hmm.fit(base, sjr_score, True),
                  CONTINUOUS: hmm.fit(base, lambda w, r, ra, li: sjr_score(w, r, ra, li, shock_mode="continuous"), True),
                  JOINT: hmm.fit(base, hmm_score, True), PLAIN: hmm.fit(base, sjr_score, False)}
        params[PLAIN] = (params[PLAIN][0], ())
    rows = []
    for seed in seeds:
        run = episode(base, seed)
        systems = {ORIGINAL: SJRSystem(base, *params[ORIGINAL]),
                   CONTINUOUS: SJRSystem(base, *params[CONTINUOUS], shock_mode="continuous"),
                   JOINT: JointHMM(base, *params[JOINT]), PLAIN: SJRSystem(base, *params[PLAIN])}
        sums = {s: [0, 0.0, 0.0, 0, 0.0, 0.0] for s in systems}
        pending = list(run.reports)
        for t in run.queries:
            while pending and pending[0].arrives <= t:
                r = pending.pop(0)
                for system in systems.values():
                    hmm._feed(system, r)
            for s, system in systems.items():
                for slot in range(base.slots):
                    p = system.marginal(slot, t)
                    truth = run.value_at(slot, t)
                    best = max(range(base.domain), key=p.__getitem__)
                    row = {"p_map": p[best], "correct": int(best == truth)}
                    entry = sums[s]
                    entry[0] += 1
                    entry[1] += sum((p[v] - (v == truth)) ** 2 for v in range(base.domain))
                    entry[2] += -math.log(max(p[truth], 1e-12))
                    entry[3] += row["correct"]
                    entry[4] += hmm.realized_cost(row, "no check")[0]
                    entry[5] += hmm.realized_cost(row)[0]
        for s, (n, brier, nll, right, c_no, c_check) in sums.items():
            rows.append(["slot world", name, condition, seed, "-", s, n, round(brier, 6), round(nll, 6), right,
                         round(c_no, 6), round(c_check, 6), "", "", "", ""])
    return rows


# -------------------------------------------------------------------- decision benchmark
def decision_job(job: tuple) -> list[list]:
    process, seed, arrival, users, tuned = job
    episode_ = world.generate(world.Config(process, seed, users, stays=arrival == "late-stays"))
    stream = world.records(episode_, world.oracle_extraction, e10.late_share(arrival))
    know = e10.knowledge_of(tuned)
    fits = world.Fits(stream, know)
    systems = {ORIGINAL: planners.Filtering(know, ORIGINAL), CONTINUOUS: planners.Filtering(know, CONTINUOUS,
                                                                                            shock_mode="continuous"),
               "temporal Bayes, no dependencies": planners.Filtering(know, "temporal Bayes, no dependencies",
                                                                     dependencies=False)}
    rows = []
    for name, system in systems.items():
        totals = world.play(episode_, stream, system, fits, e10.costs_at(e10.HEADLINE[0]), e10.HEADLINE[1],
                            e10.VERIFIER_ERROR, e10.NO_ANSWER)
        row = dict.fromkeys(e10.KEYS, 0.0)
        for kind in totals.values():
            for k in e10.KEYS:
                row[k] += kind[k]
        rows.append(["decision benchmark", arrival, "-", seed, process, name, int(row["decisions"]), "", "", "", "", "",
                     round(row["cost"], 6), round(row["incorrect"], 6), round(row["abstained"], 6),
                     round(row["questions"], 6)])
    return rows


KEYS = ["part", "setting", "condition", "seed", "process", "system", "n", "brier", "nll", "correct", "cost_no_check",
        "cost_check", "cost", "incorrect", "abstained", "questions"]


def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(KEYS)
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    numbers = ("n", "brier", "nll", "correct", "cost_no_check", "cost_check", "cost", "incorrect", "abstained", "questions")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, **{k: float(r[k]) for k in numbers if r[k] != ""}, "seed": int(r["seed"])}
                for r in csv.DictReader(fh)]


def summarise(rows: list[dict], meta: dict, resamples: int = 5000) -> dict:
    out = {**meta, "slot worlds": {}, "decision benchmark": {}}
    slot = [r for r in rows if r["part"] == "slot world"]

    def mean_of(found: list[dict], column: str) -> float:
        return sum(r[column] for r in found) / sum(r["n"] for r in found)

    def paired(a: list[dict], b: list[dict], column: str, clusters: list) -> dict:
        return stats.paired_bootstrap([r[column] / r["n"] for r in a], [r[column] / r["n"] for r in b], clusters, resamples)

    for world_name in WORLDS:
        for condition in CONDITIONS:
            mine = [r for r in slot if r["setting"] == world_name and r["condition"] == condition]
            if not mine:
                continue
            cell = {s: {"Brier": mean_of(found, "brier"), "NLL": mean_of(found, "nll"),
                        "accuracy": mean_of(found, "correct"), "cost, no check": mean_of(found, "cost_no_check")}
                    for s in SLOT_SYSTEMS for found in [[r for r in mine if r["system"] == s]]}
            cont = [r for r in mine if r["system"] == CONTINUOUS]
            for other in (ORIGINAL, JOINT):
                theirs = [r for r in mine if r["system"] == other]
                cell["continuous minus " + other] = {m: paired(cont, theirs, col, [r["seed"] for r in cont])
                                                     for m, col in (("Brier", "brier"), ("NLL", "nll"))}
            out["slot worlds"][f"{world_name}|{condition}"] = cell
    by = {}
    for r in slot:
        by.setdefault(r["system"], {})[(r["setting"], r["condition"], r["seed"])] = r
    if by.get(CONTINUOUS):
        keys = sorted(by[CONTINUOUS])
        out["slot worlds, pooled: continuous minus original"] = {"Brier": paired(
            [by[CONTINUOUS][k] for k in keys], [by[ORIGINAL][k] for k in keys], "brier", keys)}
    dec = {}
    for r in (r for r in rows if r["part"] == "decision benchmark"):
        dec.setdefault((r["setting"], r["system"]), {})[(r["process"], r["seed"])] = r
    for arrival in ARRIVALS:
        if (arrival, CONTINUOUS) not in dec:
            continue
        cell = {}
        for s in E10_SYSTEMS:
            found = list(dec[(arrival, s)].values())
            n = sum(r["n"] for r in found)
            cell[s] = {"cost": sum(r["cost"] for r in found) / n, "wrong acts": sum(r["incorrect"] for r in found) / n,
                       "abstained": sum(r["abstained"] for r in found) / n, "questions": sum(r["questions"] for r in found) / n}
        keys = sorted(dec[(arrival, CONTINUOUS)])
        for other in (ORIGINAL, "temporal Bayes, no dependencies"):
            cell["continuous minus " + other] = stats.paired_bootstrap(
                [dec[(arrival, CONTINUOUS)][k]["cost"] / dec[(arrival, CONTINUOUS)][k]["n"] for k in keys],
                [dec[(arrival, other)][k]["cost"] / dec[(arrival, other)][k]["n"] for k in keys], keys, resamples)
        out["decision benchmark"][arrival] = cell
    pairs = sorted((a, k) for a in ARRIVALS for k in dec.get((a, CONTINUOUS), {}))
    if pairs:
        def per_episode(system: str) -> list[float]:
            return [dec[(a, system)][k]["cost"] / dec[(a, system)][k]["n"] for a, k in pairs]
        out["decision benchmark, pooled: continuous minus original"] = stats.paired_bootstrap(
            per_episode(CONTINUOUS), per_episode(ORIGINAL), pairs, resamples)
    brier = out.get("slot worlds, pooled: continuous minus original", {}).get("Brier")
    cost = out.get("decision benchmark, pooled: continuous minus original")
    if brier and cost:
        out["retained as recommended"] = bool(brier["ci95"][1] < 0 and cost["ci95"][1] < 0)
    return out


def markdown(s: dict) -> str:
    def interval(g: dict, digits: int = 3) -> str:
        return f"{g['difference']:+.{digits}f} [{g['ci95'][0]:+.{digits}f}, {g['ci95'][1]:+.{digits}f}]"

    lines = ["# P1.1: continuous dependency shock", "",
             f"Split: {s['split']}. Slot-world seeds {s['slot seeds'][0]}-{s['slot seeds'][-1]}; decision-benchmark seeds "
             f"{s['decision seeds'][0]}-{s['decision seeds'][-1]} x {len(world.PROCESSES)} change processes x {s['users']} users. "
             "Brier and NLL over the whole distribution of a slot; decision cost at error cost 10, one question. "
             "Intervals are 95% paired bootstrap over runs or episodes.", "", "## Coupled slot worlds", "",
             "| World | Parameters | Variant | Brier | NLL | Accuracy | Cost, no check | Continuous minus it: Brier [95% CI] |",
             "|---|---|---|---|---|---|---|---|"]
    for key, cell in s["slot worlds"].items():
        world_name, condition = key.split("|")
        for variant in SLOT_SYSTEMS:
            r = cell[variant]
            gap = "-" if variant == CONTINUOUS else (interval(cell["continuous minus " + variant]["Brier"])
                                                     if "continuous minus " + variant in cell else "")
            lines.append(f"| {world_name} | {condition} | {variant} | {r['Brier']:.4f} | {r['NLL']:.4f} | {r['accuracy']:.3f} | "
                         f"{r['cost, no check']:.3f} | {gap} |")
    pooled = s["slot worlds, pooled: continuous minus original"].get("Brier")
    if pooled:
        lines += ["", f"Pooled over worlds and parameter conditions, continuous minus original, Brier: {interval(pooled, 4)}.", ""]
    lines += ["## Decision benchmark", "", "| Arrival | Variant | Cost per decision | Wrong acts | Abstained | Questions | "
              "Continuous minus it [95% CI] |", "|---" * 7 + "|"]
    for arrival, cell in s["decision benchmark"].items():
        for variant in E10_SYSTEMS:
            r = cell[variant]
            gap = "-" if variant == CONTINUOUS else interval(cell["continuous minus " + variant])
            lines.append(f"| {arrival} | {variant} | {r['cost']:.3f} | {r['wrong acts']:.1%} | {r['abstained']:.1%} | "
                         f"{r['questions']:.2f} | {gap} |")
    pooled = s.get("decision benchmark, pooled: continuous minus original")
    if pooled:
        lines += ["", f"Pooled over the three arrival conditions, continuous minus original, cost: {interval(pooled)}."]
    if "retained as recommended" in s:
        lines += ["", "Rule fixed before scoring (see the module's docstring): "
                  + ("both conditions hold, so continuous is retained as the recommended setting."
                     if s["retained as recommended"] else
                     "not both conditions hold, so continuous stays an option and is not recommended on this evidence.")]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("development", "test"), default="test")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    frozen = splits()
    dev = a.split == "development"
    slot_seeds = frozen["slot world development seeds"] if dev else frozen["slot world test seeds"]
    decision_seeds = list(range(5)) if dev else frozen["decision benchmark test seeds"]
    name = os.path.join(a.out, "continuous_shock" + ("_dev" if dev else ""))
    meta = {"split": a.split, "slot seeds": slot_seeds, "decision seeds": decision_seeds, "users": a.users}
    if not a.summarise:
        with open(os.path.join(ROOT, "results", "e10_decisions_oracle.json")) as fh:
            tuned = json.load(fh)["tuned on development seeds"]
        slot_jobs = [(w, c, slot_seeds) for w in WORLDS for c in CONDITIONS]
        decision_jobs = [(p, s, arrival, a.users, tuned) for arrival in ARRIVALS for p in world.PROCESSES
                         for s in decision_seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [r for part in pool.map(slot_job, slot_jobs) for r in part]
            rows += [r for part in pool.map(decision_job, decision_jobs, chunksize=4) for r in part]
        save(name + ".csv.gz", rows)
        manifest.write(name + ".manifest.json", vars(a), seeds={"slot": slot_seeds, "decision": decision_seeds})
    summary = summarise(load(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
