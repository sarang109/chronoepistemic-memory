"""P1.4: does what was tuned in one world carry to worlds it never saw?

  python experiments/generalization_analysis.py              # run, write results/
  python experiments/generalization_analysis.py --summarise  # tables again from the saved rows

The decision benchmark (E10) tunes everything on development seeds of one world.  Here
the world's tables change: the dependency structure (none; a chain of three; one parent
with four dependents), the strength of the links, how fast facts change, how reliable
the sources are, and unseen combinations of the last three.  In each variant:

  transferred   SJR given what was tuned on the original world (source reliabilities, the
                conclusion curve), with the variant's dependency *structure* (a schema is
                written down, not learned) at the one average strength the original tuning found
  retuned       the same, tuned on the development seeds 0-4 of the variant itself

each next to the memory without dependency tracking and newest-report-wins, on the same
episodes.  Error cost 10, one question, oracle extraction, 20 new test seeds x 6 change
processes x 10 users per variant (experiments/splits.json, "generalization"), scored once.

Reported per variant: cost per decision, SJR minus no dependency tracking (paired bootstrap
over episodes), and the cost of transfer, SJR transferred minus SJR retuned.  A variant is
counted as one where SJR carries over if transferred SJR is cheaper than the transferred
memory without dependency tracking with the interval below zero.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import decisions as world  # noqa: E402
from cembench import manifest, planners, stats  # noqa: E402
from cembench.variants import world_variant  # noqa: E402
from experiments import decision_benchmark as bench  # noqa: E402

ERROR, BUDGET = 10, 1
VERIFIER_ERROR, NO_ANSWER = bench.VERIFIER_ERROR, bench.NO_ANSWER
KEYS = ("decisions", "incorrect", "completed", "abstained", "questions", "unnecessary", "repaired", "cost")
SJR, PLAIN, NEWEST = "SJR", "temporal Bayes, no dependencies", "latest-wins"
ARMS = ("transferred", "retuned")
SYSTEMS = [(SJR, "transferred"), (PLAIN, "transferred"), (SJR, "retuned"), (PLAIN, "retuned"), (NEWEST, "-")]
BASE_DEPENDS = dict(world.DEPENDS)
CHAIN = {"employer": ("home_city", 0.8), "manager": ("employer", 0.9), "current_project": ("manager", 0.8)}
FAN = {"manager": ("employer", 0.9), "current_project": ("employer", 0.8), "gym": ("employer", 0.7),
       "dietary_preference": ("employer", 0.5)}


def _scaled_relations(factor: float) -> dict:
    return {r: (hold * factor, gap, values) for r, (hold, gap, values) in world.RELATIONS.items()}


def _scaled_depends(depends: dict, factor: float) -> dict:
    return {c: (p, min(1.0, q * factor)) for c, (p, q) in depends.items()}


def _shifted_sources(shift: float) -> dict:
    return {s: (min(0.995, max(0.05, rho + shift)), share) for s, (rho, share) in world.SOURCES.items()}


def variants() -> dict[str, dict]:
    """name -> {group, description, world_variant keywords}.  Built from the tables as they are now."""
    out: dict[str, dict] = {"original world": {"group": "control", "kwargs": {}}}
    out["no dependencies"] = {"group": "structure", "kwargs": {"depends": {}}}
    out["chain of three"] = {"group": "structure", "kwargs": {"depends": CHAIN}}
    out["one parent, four dependents"] = {"group": "structure", "kwargs": {"depends": FAN}}
    out["weaker links (x0.5)"] = {"group": "strength", "kwargs": {"depends": _scaled_depends(BASE_DEPENDS, 0.5)}}
    out["certain links (strength 1)"] = {"group": "strength", "kwargs": {"depends": _scaled_depends(BASE_DEPENDS, 100.0)}}
    out["facts change 4x faster"] = {"group": "dynamics", "kwargs": {"relations": _scaled_relations(0.25)}}
    out["facts change 4x slower"] = {"group": "dynamics", "kwargs": {"relations": _scaled_relations(4.0)}}
    out["sources less reliable (-0.15)"] = {"group": "sources", "kwargs": {"sources": _shifted_sources(-0.15)}}
    out["chain, faster, less reliable"] = {"group": "combined", "kwargs": {
        "depends": CHAIN, "relations": _scaled_relations(0.25), "sources": _shifted_sources(-0.15)}}
    for speed, strength, noise in itertools.product((0.5, 2.0), (0.5, 100.0), (-0.15, 0.0)):
        name = f"unseen combination: change x{1 / speed:g} speed, links {'certain' if strength > 1 else 'x0.5'}, " \
               f"sources {noise:+.2f}"
        out[name] = {"group": "combination", "kwargs": {
            "depends": _scaled_depends(BASE_DEPENDS, strength), "relations": _scaled_relations(speed),
            "sources": _shifted_sources(noise)}}
    return out


def splits() -> dict:
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        return json.load(fh)["generalization"]


def original_tuning() -> dict:
    with open(os.path.join(ROOT, "results", "e10_decisions_oracle.json")) as fh:
        return json.load(fh)["tuned on development seeds"]


def transferred(original: dict) -> dict:
    """The original tuning with the variant's links, each at the average strength found originally."""
    average = sum(q for _, q in original["dependencies"].values()) / len(original["dependencies"])
    return {**original, "dependencies": {c: (p, average) for c, (p, _) in world.DEPENDS.items()}}


def build(system: str, arm: str, tuned: dict):
    know = bench.knowledge_of(tuned)
    if system == SJR:
        return planners.Filtering(know, f"{system} {arm}")
    if system == PLAIN:
        return planners.Filtering(know, f"{system} {arm}", dependencies=False)
    return planners.LatestWins(know)


def variant_rows(job: tuple) -> list[list]:
    name, kwargs, users, dev, seeds, original = job
    out = []
    with world_variant(**kwargs):
        retuned = bench.tune(dev, users, None)
        carried = transferred(original)
        costs = bench.costs_at(ERROR)
        for process in world.PROCESSES:
            for seed in seeds:
                episode = world.generate(world.Config(process, seed, users))
                stream = world.records(episode, world.oracle_extraction, 0.0)
                for system, arm in SYSTEMS:
                    tuned = carried if arm == "transferred" else retuned
                    fits = world.Fits(stream, bench.knowledge_of(tuned))
                    totals = world.play(episode, stream, build(system, arm, tuned), fits, costs, BUDGET,
                                        VERIFIER_ERROR, NO_ANSWER)
                    row = dict.fromkeys(KEYS, 0.0)
                    for kind in totals.values():
                        for k in KEYS:
                            row[k] += kind[k]
                    out.append([name, process, seed, system, arm, *(round(row[k], 6) for k in KEYS)])
    return out


def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["variant", "process", "seed", "system", "arm", *KEYS])
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "seed": int(r["seed"]), **{k: float(r[k]) for k in KEYS}} for r in csv.DictReader(fh)]


def summarise(rows: list[dict], meta: dict, resamples: int = 5000) -> dict:
    cells: dict[tuple, dict] = {}
    for r in rows:
        cells.setdefault((r["variant"], r["system"], r["arm"]), {})[(r["process"], r["seed"])] = r

    def cost(found: dict) -> float:
        return sum(r["cost"] for r in found.values()) / sum(r["decisions"] for r in found.values())

    def gap(a: dict, b: dict) -> dict:
        keys = sorted(a)
        return stats.paired_bootstrap([a[k]["cost"] / a[k]["decisions"] for k in keys],
                                      [b[k]["cost"] / b[k]["decisions"] for k in keys], keys, resamples)

    out = {**meta, "variants": {}}
    for name in meta["variant order"]:
        entry = {"group": meta["groups"][name], "cost": {}, "wrong acts": {}}
        for system, arm in SYSTEMS:
            found = cells[(name, system, arm)]
            label = f"{system}, {arm}" if arm != "-" else system
            entry["cost"][label] = cost(found)
            entry["wrong acts"][label] = sum(r["incorrect"] for r in found.values()) / sum(r["decisions"] for r in found.values())
        c = lambda s, a: cells[(name, s, a)]  # noqa: E731
        entry["SJR minus no dependency tracking, transferred"] = gap(c(SJR, "transferred"), c(PLAIN, "transferred"))
        entry["SJR minus no dependency tracking, retuned"] = gap(c(SJR, "retuned"), c(PLAIN, "retuned"))
        entry["cost of transfer"] = gap(c(SJR, "transferred"), c(SJR, "retuned"))
        entry["SJR minus latest-wins, transferred"] = gap(c(SJR, "transferred"), c(NEWEST, "-"))
        entry["carries over"] = entry["SJR minus no dependency tracking, transferred"]["ci95"][1] < 0
        out["variants"][name] = entry
    out["carry over"] = sum(v["carries over"] for v in out["variants"].values())
    return out


def markdown(s: dict) -> str:
    lines = ["# P1.4: generalization to worlds that were not tuned on", "",
             f"Error cost 10, one question, oracle extraction; {len(s['test seeds'])} test seeds x 6 change processes x "
             f"{s['users']} users per variant. Retuned = tuned on development seeds {s['development seeds']} of the variant itself. "
             "Differences are cost per decision with 95% paired bootstrap intervals over episodes; negative favours SJR.", "",
             "| Variant | Group | Cost: SJR transferred | SJR retuned | no dependency tracking, transferred | latest-wins | "
             "SJR minus no tracking, transferred [95% CI] | same, retuned | Cost of transfer [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, v in s["variants"].items():
        def fmt(g):
            return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"
        lines.append(f"| {name} | {v['group']} | {v['cost'][f'{SJR}, transferred']:.3f} | {v['cost'][f'{SJR}, retuned']:.3f} | "
                     f"{v['cost'][f'{PLAIN}, transferred']:.3f} | {v['cost'][NEWEST]:.3f} | "
                     f"{fmt(v['SJR minus no dependency tracking, transferred'])} | "
                     f"{fmt(v['SJR minus no dependency tracking, retuned'])} | {fmt(v['cost of transfer'])} |")
    lines += ["", f"SJR carries over (transferred SJR cheaper than the transferred memory without dependency tracking, "
              f"interval below zero) in {s['carry over']} of {len(s['variants'])} variants.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="variant names to run (default all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    name = os.path.join(a.out, "generalization_analysis")
    found = variants()
    sp = splits()
    meta = {"development seeds": sp["development seeds"], "test seeds": sp["test seeds"], "users": a.users,
            "variant order": list(found), "groups": {k: v["group"] for k, v in found.items()},
            "changed tables": {k: sorted(v["kwargs"]) for k, v in found.items()}}
    if not a.summarise:
        original = original_tuning()
        jobs = [(k, v["kwargs"], a.users, sp["development seeds"], sp["test seeds"], original)
                for k, v in found.items() if not a.only or k in a.only]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [row for part in pool.map(variant_rows, jobs) for row in part]
        save(name + ".csv.gz", rows)
        manifest.write(name + ".manifest.json", vars(a), seeds={"development": sp["development seeds"], "test": sp["test seeds"]})
    summary = summarise(load(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
