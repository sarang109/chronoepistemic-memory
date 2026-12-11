"""P0.4: are the probabilities worth acting on?  Calibration, selective prediction and decision regret.

  python experiments/calibration_benchmark.py              # run, write results/
  python experiments/calibration_benchmark.py --summarise  # tables again from the saved rows

The unit is the confidence a system puts on its most probable value for one slot at a
query time, and whether that value is the true one.  Four systems on the coupled slot
worlds of experiments/coupled_hmm_baseline.py (coupled HMM, SJR, independent filters,
latest wins), at the true parameters and at the fitted ones.

Held out throughout.  Fitted parameters are those of the HMM comparison (fitted on
its fitting seeds).  The recalibration, isotonic regression of correctness on
confidence by pool-adjacent-violators, is fitted on 40 recalibration seeds
(splits.json, "calibration"), one map per world, condition and system, and applied
to the 120 test seeds, which are never fitted.  Reported on the test seeds, raw and recalibrated:

  Brier, NLL     of the confidence as a probability of being right
  ECE            ten equal-width bins
  risk-coverage  error rate among the most confident fraction of queries, and its area (lower is better)
  decision       act, check or abstain at the confidence, as in the HMM comparison, with the
                 cost per query and the regret against the best threshold chosen with hindsight
                 on the test rows (what is lost to the thresholds the costs imply)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import manifest, stats
from experiments import coupled_hmm_baseline as hmm

SYSTEMS = hmm.SYSTEMS
CONDITIONS = ("oracle parameters", "fitted parameters")
COVERAGE = (0.1, 0.25, 0.5, 0.75, 1.0)
FLOOR = 1e-3


def calibration_seeds() -> list[int]:
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        return json.load(fh)["calibration"]["recalibration seeds"]


# --------------------------------------------------------------------------- isotonic recalibration
def fit_isotonic(confidence: list[float], correct: list[float]) -> list[tuple[float, float]]:
    """Pool-adjacent-violators: [(largest confidence in the block, fraction right)] increasing.
    Queries with the same confidence are pooled first, so one confidence gets one value."""
    pooled: dict[float, list[float]] = {}
    for c, y in zip(confidence, correct):
        cell = pooled.setdefault(c, [0.0, 0.0])
        cell[0] += y
        cell[1] += 1.0
    blocks: list[list[float]] = []  # [sum of y, count, upper confidence]
    for c in sorted(pooled):
        blocks.append([pooled[c][0], pooled[c][1], c])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            top = blocks.pop()
            blocks[-1] = [blocks[-1][0] + top[0], blocks[-1][1] + top[1], top[2]]
    return [(b[2], b[0] / b[1]) for b in blocks]


def apply_isotonic(curve: list[tuple[float, float]], confidence: float) -> float:
    for upper, value in curve:
        if confidence <= upper:
            return min(1 - FLOOR, max(FLOOR, value))
    return min(1 - FLOOR, max(FLOOR, curve[-1][1]))


# --------------------------------------------------------------------------- metrics
def nll(p: list[float], y: list[float]) -> float:
    return stats.mean([-math.log(max(FLOOR, q) if t else max(FLOOR, 1 - q)) for q, t in zip(p, y)])


def risk_coverage(p: list[float], y: list[float]) -> dict:
    order = sorted(range(len(p)), key=lambda i: -p[i])
    errors, curve, area = 0, {}, 0.0
    marks = {max(1, round(c * len(p))): c for c in COVERAGE}
    for k, i in enumerate(order, 1):
        errors += 1 - y[i]
        area += errors / k
        if k in marks:
            curve[str(marks[k])] = errors / k
    return {"curve": curve, "area": area / len(p)}


def decision(p: list[float], y: list[float], setting: str) -> dict:
    cost = 0.0
    for q, t in zip(p, y):
        cost += hmm.realized_cost({"p_map": q, "correct": t}, setting)[0]
    best = math.inf
    error, abstain, verify = hmm.COSTS[setting]
    for threshold in sorted(set(p)) + [1.01]:
        total = 0.0
        for q, t in zip(p, y):
            total += (error * (1 - t)) if q >= threshold else (abstain if verify is None else min(abstain, verify))
        best = min(best, total)
    return {"cost": cost / len(p), "regret": (cost - best) / len(p)}


def measures(p: list[float], y: list[float]) -> dict:
    return {"brier": stats.brier(p, y), "nll": nll(p, y), "ece": stats.ece(p, y), "accuracy": stats.mean(y),
            "mean confidence": stats.mean(p), "risk-coverage": risk_coverage(p, y),
            "decision, no check": decision(p, y, "no check"), "decision, with a check": decision(p, y, "with a check")}


# --------------------------------------------------------------------------- run
def calibration_job(job: tuple) -> list[list]:
    name, condition, saved = job
    return hmm.run_world((name, condition, calibration_seeds(), saved))["rows"]


def load_fit(path: str) -> list[dict]:
    return hmm.load(path)


def summarise(fit_rows: list[dict], test_rows: list[dict], meta: dict, resamples: int = 5000) -> dict:
    keyed: dict = {}
    for r in fit_rows:
        keyed.setdefault((r["world"], r["condition"], r["system"]), ([], []))
        keyed[(r["world"], r["condition"], r["system"])][0].append(r)
    tests: dict = {}
    for r in test_rows:
        if r["condition"] in CONDITIONS:
            tests.setdefault((r["world"], r["condition"], r["system"]), []).append(r)
    cells, per_seed = {}, {}
    for key, rows in tests.items():
        fit = keyed[key][0]
        curve = fit_isotonic([r["p_map"] for r in fit], [r["correct"] for r in fit])
        raw_p, y = [r["p_map"] for r in rows], [float(r["correct"]) for r in rows]
        recal_p = [apply_isotonic(curve, q) for q in raw_p]
        cells[key] = {"raw": measures(raw_p, y), "recalibrated": measures(recal_p, y), "queries": len(rows),
                      "recalibration queries": len(fit)}
        for variant, probs in (("raw", raw_p), ("recalibrated", recal_p)):
            groups: dict = {}
            for r, q, t in zip(rows, probs, y):
                g = groups.setdefault(r["seed"], [0.0, 0])
                g[0] += (q - t) ** 2
                g[1] += 1
            per_seed[key + (variant,)] = {s: g[0] / g[1] for s, g in groups.items()}
    out = {**meta, "cells": {"|".join(k): v for k, v in cells.items()}, "comparisons": {}}
    worlds = sorted({k[0] for k in cells})
    for condition in CONDITIONS:
        for a, b, variant_a, variant_b, label in (("SJR", "independent filters", "raw", "raw", "SJR minus independent filters, raw"),
                                                   ("SJR", "SJR", "recalibrated", "raw", "SJR recalibrated minus raw"),
                                                   ("SJR", "coupled HMM", "raw", "raw", "SJR minus coupled HMM, raw")):
            xs, ys, cl = [], [], []
            for w in worlds:
                sa, sb = per_seed[(w, condition, a, variant_a)], per_seed[(w, condition, b, variant_b)]
                for s in sa:
                    xs.append(sa[s])
                    ys.append(sb[s])
                    cl.append((w, s))
            out["comparisons"][f"{condition}|{label}"] = stats.paired_bootstrap(xs, ys, cl, resamples)
    return out


def markdown(s: dict) -> str:
    lines = ["# P0.4: calibration benchmark", "",
             f"Confidence in the most probable value of a slot, against whether it is right. Test: slot-world seeds "
             f"{s['test seeds'][0]}-{s['test seeds'][-1]} (never fitted); recalibration (isotonic) fitted on seeds "
             f"{s['recalibration seeds'][0]}-{s['recalibration seeds'][-1]}. Costs: wrong act 10, abstain 5, "
             f"check 1 (\"no check\": no check offered).", ""]
    for condition in CONDITIONS:
        for variant in ("raw", "recalibrated"):
            lines += [f"## {condition}, {variant}", "",
                      "| World | System | Brier | NLL | ECE | Accuracy | Mean conf. | Risk at 25% / 50% coverage | Risk-cov. area | "
                      "Cost, no check (regret) | Cost, with check (regret) |", "|" + "---|" * 11]
            for key, cell in s["cells"].items():
                world, cond, system = key.split("|")
                if cond != condition:
                    continue
                m = cell[variant]
                rc = m["risk-coverage"]
                lines.append(f"| {world} | {system} | {m['brier']:.4f} | {m['nll']:.3f} | {m['ece']:.3f} | {m['accuracy']:.3f} | "
                             f"{m['mean confidence']:.3f} | {rc['curve']['0.25']:.3f} / {rc['curve']['0.5']:.3f} | "
                             f"{rc['area']:.3f} | {m['decision, no check']['cost']:.3f} ({m['decision, no check']['regret']:.3f}) | "
                             f"{m['decision, with a check']['cost']:.3f} ({m['decision, with a check']['regret']:.3f}) |")
            lines.append("")
    lines += ["## Paired differences in binary Brier (pooled over worlds; 95% bootstrap over episodes)", "",
              "| Condition and comparison | Difference [95% CI] | p |", "|---|---|---|"]
    for key, c in s["comparisons"].items():
        lines.append(f"| {key.replace('|', ': ')} | {c['difference']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['p']:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    name = os.path.join(a.out, "calibration_benchmark")
    base = os.path.join(a.out, "coupled_hmm_baseline")
    if not a.summarise:
        with open(base + ".json") as fh:
            saved = json.load(fh)["fitted parameters"]
        jobs = [(w, c, saved.get(f"{w}|{c}")) for w in hmm.WORLDS for c in CONDITIONS]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            parts = list(pool.map(calibration_job, jobs))
        hmm.save(name + ".csv.gz", [row for part in parts for row in part])
        manifest.write(name + ".manifest.json", vars(a), seeds={"recalibration": calibration_seeds(), "test": hmm.TEST_SEEDS})
    meta = {"test seeds": hmm.TEST_SEEDS, "recalibration seeds": calibration_seeds()}
    summary = summarise(hmm.load(name + ".csv.gz"), hmm.load(base + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
