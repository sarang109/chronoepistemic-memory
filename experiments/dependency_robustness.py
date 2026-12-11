"""P0.3: how wrong can the dependency links be before SJR stops helping?

  python experiments/dependency_robustness.py              # run, write results/
  python experiments/dependency_robustness.py --summarise  # tables again from the saved rows

SJR is given the dependency links and their strengths, the source reliabilities
and its learned rates.  Here each is made wrong in turn, in the decision
benchmark's own world (E10, oracle extraction, error cost 10, one question):

  missing links      each subject's true link is not followed with probability 0, 10, 25, 50%
  incorrect links    three false links (employer to gym, home city to manager, home city to
                     project) are followed for each subject with probability 10, 25, 50%
  shock strength     every link strength is off by -50 ... +50%
  reliability        every source's reliability is off by -20 ... +20%
  report delays      the share of reports that arrive late and how late: the benchmark's
                     (25%, 60 days) and settings never used when anything was tuned

The reference is the same memory with no dependency tracking ("temporal Bayes,
no dependencies") and the newest-report-wins rule, both given the same wrong
reliabilities where those change.  Knowledge is the E10 development tuning
(results/e10_decisions_oracle.json); the test seeds are new (experiments/splits.json,
"robustness") and scored once.  The boundary of a factor is the first level at
which SJR is no longer reliably cheaper than no dependency tracking.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.policy import Costs
from cembench import decisions as world
from cembench import manifest, planners, stats
from cembench.variants import draw_link_errors, with_subject_links, world_variant

ERROR, BUDGET = 10, 1
VERIFIER_ERROR, NO_ANSWER = 0.02, 0.05
SJR, CLEAN = "SJR", "SJR, correct knowledge"
NO_LINKS, NEWEST = "temporal Bayes, no dependencies", "latest-wins"
FALSE_LINKS = {("employer", "gym"): 0.8, ("home_city", "manager"): 0.8, ("home_city", "current_project"): 0.8}
KEYS = ("decisions", "incorrect", "completed", "abstained", "questions", "unnecessary", "repaired", "cost")
CONDITIONS = (
    [("clean", "-", {})]
    + [("missing links", f"{int(m * 100)}%", {"missing": m}) for m in (0.1, 0.25, 0.5)]
    + [("incorrect links", f"{int(w * 100)}%", {"wrong": w}) for w in (0.1, 0.25, 0.5)]
    + [("shock strength", f"{e:+d}%", {"strength": e / 100}) for e in (-50, -25, -10, 10, 25, 50)]
    + [("source reliability", f"{e:+d}%", {"reliability": e / 100}) for e in (-20, -10, 10, 20)]
    + [("report delays", f"{int(share * 100)}% late, {int(days)} days", {"late": share, "days": days})
       for share, days in ((0.25, 60.0), (0.5, 60.0), (0.25, 180.0), (0.5, 180.0), (0.75, 120.0))]
)


def splits() -> dict:
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        return json.load(fh)["robustness"]


def tuned_knowledge() -> dict:
    with open(os.path.join(ROOT, "results", "e10_decisions_oracle.json")) as fh:
        return json.load(fh)["tuned on development seeds"]


def knowledge(tuned: dict, strength: float = 0.0, reliability: float = 0.0) -> planners.Knowledge:
    rho = {s: min(0.999, max(0.01, r * (1 + reliability))) for s, r in tuned["reliability"].items()}
    deps = {c: (p, min(1.0, max(0.0, q * (1 + strength)))) for c, (p, q) in tuned["dependencies"].items()}
    return planners.Knowledge(rho, deps, 1 - VERIFIER_ERROR, [tuple(x) for x in tuned["conclusion curve"]])


def systems(tuned: dict, factor: str, setting: dict, users: list[str], seed: str) -> dict[str, planners.Planner]:
    wrong = knowledge(tuned, setting.get("strength", 0.0), setting.get("reliability", 0.0))
    sjr = planners.Filtering(wrong, SJR)
    if "missing" in setting or "wrong" in setting:
        false = FALSE_LINKS if setting.get("wrong") else {}
        off = draw_link_errors(users, wrong.dependencies, false, setting.get("missing", 0.0),
                               setting.get("wrong", 0.0), seed)
        sjr = with_subject_links(sjr, false, off)
    out: dict[str, planners.Planner] = {SJR: sjr}
    if factor == "clean" or setting.get("reliability") or setting.get("late"):  # what these change in the references too
        out[NO_LINKS] = planners.Filtering(wrong, NO_LINKS, dependencies=False)
        out[NEWEST] = planners.LatestWins(wrong)
    if setting.get("late"):
        out[CLEAN] = planners.Filtering(knowledge(tuned), CLEAN)
    return out


def episode_rows(job: tuple) -> list[list]:
    process, seed, users, tuned, factor, level, setting = job
    with world_variant(late_days=setting.get("days")):
        episode = world.generate(world.Config(process, seed, users))
        stream = world.records(episode, world.oracle_extraction, setting.get("late", 0.0))
    fits = world.Fits(stream, knowledge(tuned, setting.get("strength", 0.0), setting.get("reliability", 0.0)))
    found = systems(tuned, factor, setting, [f"u{u}" for u in range(users)], f"{process}/{seed}/{factor}/{level}")
    costs = Costs(error=ERROR, verify=1.0, abstain=ERROR / 2, replan=0.0)
    out = []
    for name, system in found.items():
        totals = world.play(episode, stream, system, fits, costs, BUDGET, VERIFIER_ERROR, NO_ANSWER)
        row = dict.fromkeys(KEYS, 0.0)
        for kind in totals.values():
            for k in KEYS:
                row[k] += kind[k]
        out.append([factor, level, process, seed, name, *(round(row[k], 6) for k in KEYS)])
    return out


def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["factor", "level", "process", "seed", "system", *KEYS])
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "seed": int(r["seed"]), **{k: float(r[k]) for k in KEYS}} for r in csv.DictReader(fh)]


def summarise(rows: list[dict], meta: dict, resamples: int = 5000) -> dict:
    cells: dict[tuple, dict] = {}
    for r in rows:
        cells.setdefault((r["factor"], r["level"], r["system"]), {})[(r["process"], r["seed"])] = r

    def pick(factor: str, level: str, system: str) -> dict:
        return cells.get((factor, level, system)) or cells[("clean", "-", system)]

    def rates(found: dict) -> dict:
        n = sum(r["decisions"] for r in found.values())
        out = {k: sum(r[k] for r in found.values()) / n for k in KEYS[1:]}
        out["decisions"] = int(n)
        return out

    def gap(a: dict, b: dict) -> dict:
        keys = sorted(a)
        per = lambda d: [d[k]["cost"] / d[k]["decisions"] for k in keys]  # noqa: E731
        return stats.paired_bootstrap(per(a), per(b), keys, resamples)

    out = {**meta, "levels": {}, "boundaries": {}}
    for factor, level, _ in CONDITIONS:
        key = f"{factor}|{level}"
        sjr = pick(factor, level, SJR)
        correct = cells.get((factor, level, CLEAN)) or cells[("clean", "-", SJR)]
        block = {"SJR": rates(sjr), "SJR minus SJR with correct knowledge": gap(sjr, correct),
                 "SJR minus no dependency tracking": gap(sjr, pick(factor, level, NO_LINKS)),
                 "SJR minus latest-wins": gap(sjr, pick(factor, level, NEWEST)),
                 "no dependency tracking": rates(pick(factor, level, NO_LINKS)),
                 "latest-wins": rates(pick(factor, level, NEWEST))}
        out["levels"][key] = block
    for factor in dict.fromkeys(f for f, _, _ in CONDITIONS if f != "clean"):
        levels = [lv for f, lv, _ in CONDITIONS if f == factor]
        worse = [lv for lv in levels
                 if out["levels"][f"{factor}|{lv}"]["SJR minus no dependency tracking"]["ci95"][1] >= 0]
        out["boundaries"][factor] = worse[0] if worse else "none within the tested range"
    return out


def markdown(s: dict) -> str:
    def interval(g: dict) -> str:
        return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"

    lines = ["# P0.3: dependency robustness", "",
             f"{len(s['seeds'])} test seeds x {len(world.PROCESSES)} change processes x {s['users']} users, error cost "
             f"{ERROR}, one question, oracle extraction. Cost per decision; intervals are 95% paired bootstrap over "
             "episodes. The links, their strengths, source reliabilities and the delays are made wrong one factor at "
             "a time; \"no dependency tracking\" and latest-wins get the same wrong reliabilities and delays.", "",
             "| Factor | Level | SJR cost | Wrong acts | Abstained | Unneeded checks | Questions | vs correct knowledge "
             "[95% CI] | vs no dependency tracking [95% CI] | vs latest-wins [95% CI] |", "|---" * 10 + "|"]
    for key, b in s["levels"].items():
        factor, level = key.split("|")
        r = b["SJR"]
        lines.append(f"| {factor} | {level} | {r['cost']:.3f} | {r['incorrect']:.1%} | {r['abstained']:.1%} | "
                     f"{r['unnecessary']:.2f} | {r['questions']:.2f} | {interval(b['SJR minus SJR with correct knowledge'])} | "
                     f"{interval(b['SJR minus no dependency tracking'])} | {interval(b['SJR minus latest-wins'])} |")
    lines += ["", "## Where SJR stops being reliably cheaper than no dependency tracking", "",
              "| Factor | First level at which the interval reaches zero |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["boundaries"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    name = os.path.join(a.out, "dependency_robustness")
    seeds = splits()["test seeds"]
    if a.summarise:
        with open(name + ".json") as fh:
            old = json.load(fh)
        meta = {k: v for k, v in old.items() if k not in ("levels", "boundaries")}
    else:
        tuned = tuned_knowledge()
        jobs = [(process, seed, a.users, tuned, factor, level, setting) for factor, level, setting in CONDITIONS
                for process in world.PROCESSES for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [row for part in pool.map(episode_rows, jobs, chunksize=4) for row in part]
        save(name + ".csv.gz", rows)
        meta = {"seeds": seeds, "users": a.users, "knowledge": "tuned on the E10 development seeds",
                "false links": {f"{p} to {c}": q for (p, c), q in FALSE_LINKS.items()}}
        manifest.write(name + ".manifest.json", vars(a), seeds={"scored": seeds})
    summary = summarise(load(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
