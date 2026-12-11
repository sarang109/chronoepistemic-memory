"""P1.5: E11 with the uncertainty of the measured pass rates carried through.

  python experiments/e11_uncertainty.py counts      # replay the histories, keep what each decision ended in (no model)
  python experiments/e11_uncertainty.py summarise   # tables again from the saved counts

The ToolSandbox check prices every decision with pass rates measured from 15
rollouts per case.  Its intervals resample histories but treat those rates as exact.
They are not: a rate of 0.93 from 15 rollouts could well be 0.8.  Here each case
(a scenario in one of the three modes) gets a Beta(1/2 + passes, 1/2 + failures)
posterior, the family's rate is the mean over its scenarios as before, and a draw of
all the rates re-prices the same decisions.  A system's actions do not depend on the
rates, so the replay is done once and counts, per history and kind of decision, how
many ended after a lookup, with the right value given, or with a wrong one.

Three intervals for the same difference in cost per decision, full SJR minus another system:

  histories      the existing interval: resample histories, rates held at their estimates
  pass rates     histories held, rates drawn from their posteriors
  both           a fresh draw of rates and a fresh resample of histories each time

The decisions replayed are the saved confirmation ones (seeds 600-619); nothing here is tuned.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import decisions as world  # noqa: E402
from cembench import manifest, toolsandbox  # noqa: E402
from experiments import decision_benchmark as bench  # noqa: E402
from experiments import e11_toolsandbox as e11  # noqa: E402

COMPARED = ("full SJR", "Kaplan-Meier + premise links", "temporal Bayes, no dependencies", "latest-wins")
HEADLINE = e11.HEADLINE
FIELDS = ("decisions", "questions", "abstained", *toolsandbox.COUNTS)
DRAWS = 4000


def replay(job: tuple) -> list[list]:
    process, seed, users, tuned, table = job
    toolsandbox.install()
    episode = world.generate(world.Config(process, seed, users))
    stream = world.records(episode, world.oracle_extraction)
    fits = world.Fits(stream, bench.knowledge_of(tuned))
    out = []
    for name in COMPARED:
        totals = toolsandbox.play(episode, stream, bench.build(name, tuned, episode), fits, bench.costs_at(HEADLINE[0]),
                                  HEADLINE[1], table)
        for kind, row in sorted(totals.items()):
            out.append([process, seed, name, kind, *(row[k] for k in FIELDS)])
    return out


def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["process", "seed", "system", "kind", *FIELDS])
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "seed": int(r["seed"]), **{k: float(r[k]) for k in FIELDS}} for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------- posteriors
def cases(rollouts: list[dict], lines: dict) -> dict:
    """relation -> mode -> [(passes, rollouts) per scenario]; the three wrong values pooled as in `pass_rates`."""
    seen: dict = {}
    for r in rollouts:
        if lines[r["relation"]] is None:
            continue
        mode = "alt" if r["mode"].startswith("alt") else r["mode"]
        cell = seen.setdefault((r["relation"], mode, r["scenario"]), [0, 0])
        cell[0] += int(e11.passed(r, lines[r["relation"]]))
        cell[1] += 1
    out: dict = {}
    for (relation, mode, _scenario), cell in seen.items():
        out.setdefault(relation, {}).setdefault(mode, []).append(tuple(cell))
    return out


def estimate(per_case: dict) -> dict:
    return {rel: {m: sum(k / n for k, n in cells) / len(cells) for m, cells in modes.items()}
            for rel, modes in per_case.items()}


def draw(per_case: dict, rng: random.Random) -> dict:
    return {rel: {m: sum(rng.betavariate(0.5 + k, 0.5 + n - k) for k, n in cells) / len(cells) for m, cells in modes.items()}
            for rel, modes in per_case.items()}


# --------------------------------------------------------------------------- pricing
def priced(rows: list[dict], table: dict, costs, relations: set, state: str | None) -> dict:
    """(process, seed) -> [cost, decisions, wrong acts, completed] for one system's rows."""
    out: dict = {}
    for r in rows:
        relation, st = r["kind"].split("|")
        if relation not in relations or (state and st != state):
            continue
        rates = table[relation]
        acted = r["n_lookup"] + r["n_truth"] + r["n_alt"]
        completed = r["n_lookup"] * rates["lookup"] + r["n_truth"] * rates["truth"] + r["n_alt"] * rates["alt"]
        cell = out.setdefault((r["process"], r["seed"]), [0.0, 0.0, 0.0, 0.0])
        cell[0] += costs.verify * r["questions"] + costs.abstain * r["abstained"] + costs.error * (acted - completed)
        cell[1] += r["decisions"]
        cell[2] += acted - completed
        cell[3] += completed
    return out


def difference(a: dict, b: dict, keys: list, sample: list | None = None) -> float:
    use = sample if sample is not None else keys
    return sum(a[k][0] / a[k][1] - b[k][0] / b[k][1] for k in use) / len(use)


def interval(values: list[float]) -> dict:
    ordered = sorted(values)
    n = len(ordered)
    below = sum(v <= 0 for v in ordered)
    above = sum(v >= 0 for v in ordered)
    return {"mean": sum(ordered) / n, "ci95": [ordered[int(0.025 * (n - 1))], ordered[round(0.975 * (n - 1))]],
            "share below zero": below / n, "p": min(1.0, 2 * (min(below, above) + 1) / (n + 1))}


def summarise(rows: list[dict], per_case: dict, lines: dict, draws: int = DRAWS) -> dict:
    costs = bench.costs_at(HEADLINE[0])
    point = estimate(per_case)
    usable = set(per_case)
    out: dict = {"draws": draws, "rollouts per case": sorted({n for modes in per_case.values() for cells in modes.values()
                                                             for _, n in cells}),
                 "pass rates": point, "families": sorted(usable), "comparisons": {}, "rates": {}}
    by_system = {s: [r for r in rows if r["system"] == s] for s in COMPARED}
    for state, label in ((None, "judged"), ("stale", "stale"), ("valid", "still valid")):
        keys = sorted({(r["process"], r["seed"]) for r in rows})
        base = {s: priced(by_system[s], point, costs, usable, state) for s in COMPARED}
        rng = random.Random(0)
        tables = [draw(per_case, rng) for _ in range(draws)]
        for other in COMPARED[1:]:
            ks = [k for k in keys if k in base["full SJR"] and k in base[other]]
            history = []
            for _ in range(draws):
                sample = rng.choices(ks, k=len(ks))
                history.append(difference(base["full SJR"], base[other], ks, sample))
            rates_only, both = [], []
            for t in tables:
                a = priced(by_system["full SJR"], t, costs, usable, state)
                b = priced(by_system[other], t, costs, usable, state)
                rates_only.append(difference(a, b, ks))
                both.append(difference(a, b, ks, rng.choices(ks, k=len(ks))))
            out["comparisons"][f"{label}|{other}"] = {
                "point estimate": difference(base["full SJR"], base[other], ks),
                "histories": interval(history), "pass rates": interval(rates_only), "both": interval(both)}
    # the wrong-action and completion rates of the headline comparison, with rates drawn
    for system in ("full SJR", "Kaplan-Meier + premise links"):
        wrong, done = [], []
        rng = random.Random(1)
        for _ in range(draws):
            cells = priced(by_system[system], draw(per_case, rng), costs, usable, None)
            n = sum(c[1] for c in cells.values())
            wrong.append(sum(c[2] for c in cells.values()) / n)
            done.append(sum(c[3] for c in cells.values()) / n)
        pointed = priced(by_system[system], point, costs, usable, None)
        n = sum(c[1] for c in pointed.values())
        out["rates"][system] = {"wrong acts, point": sum(c[2] for c in pointed.values()) / n,
                                "wrong acts": interval(wrong), "completions, point": sum(c[3] for c in pointed.values()) / n,
                                "completions": interval(done)}
    return out


def markdown(s: dict) -> str:
    lines = ["# P1.5: ToolSandbox check with the uncertainty of the pass rates carried through", "",
             f"Each case's pass rate gets a Beta(1/2 + passes, 1/2 + failures) posterior from its {s['rollouts per case']} rollouts; "
             f"{s['draws']} draws of all the rates re-price the same decisions. Difference in cost per decision, full SJR minus "
             "the other system (negative favours SJR); error cost 10, one question. Families: " + ", ".join(s["families"]) + ".", "",
             "| Decisions | Other system | Point estimate | Histories only [95% CI] | Pass rates only [95% CI] | Both [95% CI] | Share of draws favouring SJR |",
             "|---|---|---|---|---|---|---|"]
    for key, c in s["comparisons"].items():
        label, other = key.split("|")
        fmt = lambda i: f"{i['mean']:+.3f} [{i['ci95'][0]:+.3f}, {i['ci95'][1]:+.3f}]"  # noqa: E731
        lines.append(f"| {label} | {other} | {c['point estimate']:+.3f} | {fmt(c['histories'])} | {fmt(c['pass rates'])} | "
                     f"{fmt(c['both'])} | {c['pass rates']['share below zero']:.3f} |")
    lines += ["", "## Wrong acts and completions with the rates drawn (judged families)", "",
              "| System | Wrong acts, point | Wrong acts [95% interval] | Completions, point | Completions [95% interval] |",
              "|---|---|---|---|---|"]
    for system, r in s["rates"].items():
        w, c = r["wrong acts"], r["completions"]
        lines.append(f"| {system} | {r['wrong acts, point']:.3f} | [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}] | "
                     f"{r['completions, point']:.3f} | [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] |")
    lines += ["", "Pass rates used (lookup, truth given, wrong value given):", ""]
    for family, r in s["pass rates"].items():
        lines.append(f"- {family}: {r['lookup']:.3f}, {r['truth']:.3f}, {r['alt']:.3f}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("counts", "summarise"))
    ap.add_argument("--agent", default="gpt-6-luna")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=e11.RESULTS)
    a = ap.parse_args()
    name = os.path.join(a.out, f"e11_uncertainty_{a.agent}")
    table, rollouts, lines = e11.load_table(a.agent)
    if a.step == "counts":
        with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
            frozen = json.load(fh)["toolsandbox"]
        toolsandbox.install()
        tuned = bench.tune(frozen["development seeds"], a.users, None)
        seeds = frozen["confirmation seeds"]
        jobs = [(process, seed, a.users, tuned, table) for process in world.PROCESSES for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [row for part in pool.map(replay, jobs) for row in part]
        save(name + "_counts.csv.gz", rows)
        manifest.write(name + ".manifest.json", vars(a), models={"agent": a.agent},
                       seeds={"development": frozen["development seeds"], "scored": seeds})
    summary = summarise(load(name + "_counts.csv.gz"), cases(rollouts, lines), lines)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
