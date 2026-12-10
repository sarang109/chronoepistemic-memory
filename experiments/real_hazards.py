"""Do real facts expire the way the model says?  (§9.3)

For each source of real validity intervals:
  * fit exponential and Weibull duration laws with right censoring;
  * on held-out slots, "confirm" a value at a random moment and predict whether
    it still holds after a delay, comparing evidence-triggered confidences with
    time-aware ones.

Usage:
  python3 experiments/real_hazards.py                      # reproduce from data/real_spells.json.gz
  python3 experiments/real_hazards.py --refresh [--repo PATH ...] [--offline]
Writes: results/real_hazards.{json,md}.  Downloads are cached.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.phase import PhaseTypeFilter, fit_hyperexponential
from cem.survival import fit_exponential, fit_weibull, kaplan_meier, median_survival, survival_at
from datasources import gitrepo, registries, spells, wikidata

TODAY = dt.datetime.now(dt.timezone.utc).timestamp() / 86400.0


def cached(cache: str, name: str, producer, offline: bool):
    path = os.path.join(cache, name + ".json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    if offline:
        return None
    data = producer()
    os.makedirs(cache, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh)
    return data


def save_snapshot(path: str, sources: dict[str, list], retrieved: str) -> None:
    """The exact spells a result was computed from (public facts only)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(json.dumps({"retrieved": retrieved, "sources": sources}, separators=(",", ":")).encode())


def load_snapshot(path: str) -> tuple[str, dict[str, list]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        blob = json.load(fh)
    return blob["retrieved"], {name: [tuple(r) for r in rows] for name, rows in blob["sources"].items()}


def load_sources(a) -> dict[str, list]:
    sources: dict[str, list] = {}
    for label in wikidata.RELATIONS:
        try:
            rows = cached(a.cache, f"wikidata_{label}", lambda label=label: wikidata.fetch(label), a.offline)
        except Exception as error:  # a slow public endpoint should not lose the other sources
            print(f"skipping {label}: {error}", file=sys.stderr)
            continue
        if rows:
            since = (dt.datetime(1950, 1, 1, tzinfo=dt.timezone.utc)).timestamp() / 86400.0
            sources[f"wikidata: {label}"] = spells(wikidata.parse(rows, TODAY, since), TODAY)
    for ecosystem, names, fetch, parse in [("pypi", registries.PYPI, registries.fetch_pypi, registries.parse_pypi),
                                           ("npm", registries.NPM, registries.fetch_npm, registries.parse_npm)]:
        histories = {}
        for name in names:
            try:
                # keep only (day, version) pairs: registry documents are large
                history = cached(a.cache, f"{ecosystem}_{name}", lambda n=name, f=fetch, p=parse: p(f(n)), a.offline)
            except Exception as error:
                print(f"skipping {ecosystem} {name}: {error}", file=sys.stderr)
                continue
            if history:
                histories[name] = [tuple(e) for e in history]
        if histories:
            sources[f"{ecosystem}: latest version"] = spells(histories, TODAY)
    merged_deps, merged_test = [], []
    for repo in a.repo:
        histories, last = gitrepo.histories(repo)
        name = os.path.basename(os.path.abspath(repo))
        found = spells({f"{name}:{k}": v for k, v in histories.items()}, last)
        merged_deps += [s for s in found if ":dependency:" in s[0]]
        merged_test += [s for s in found if s[0].endswith(":test_command")]
    if merged_deps:
        sources["repository: dependency constraint"] = merged_deps
    if len(merged_test) > 10:
        sources["repository: test command"] = merged_test
    return sources


def residuals(rows, rng: random.Random, per_spell: int = 1):
    """Remaining lifetime from a moment chosen at random inside observed time:
    what an agent faces after hearing a fact.  Long spells are heard more often,
    so spells are sampled in proportion to their length."""
    total = sum(r[2] for r in rows)
    picks = rng.choices(rows, weights=[r[2] / total for r in rows], k=len(rows) * per_spell)
    out = []
    for _, _, length, ended in picks:
        at = rng.uniform(0, length)
        out.append((length - at, ended))
    return out


def auroc(scores, labels):
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + 1 + j) / 2
        i = j
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    return (sum(r for r, y in zip(ranks, labels) if y) - positives * (positives + 1) / 2) / (positives * negatives)


def evaluate(rows, seed: int = 0, splits: int = 5):
    """Held-out prediction of "does the confirmed value still hold after delay d?"."""
    slots = sorted({r[0] for r in rows})
    results: dict[str, list[tuple[float, float]]] = {}
    for split in range(splits):
        rng = random.Random(seed + split)
        shuffled = slots[:]
        rng.shuffle(shuffled)
        train_ids = set(shuffled[: int(0.7 * len(shuffled))])
        train = residuals([r for r in rows if r[0] in train_ids], rng, 3)
        test = residuals([r for r in rows if r[0] not in train_ids], rng, 3)
        if sum(e for _, e in train) < 20 or len(test) < 50:
            return None
        exp_res = fit_exponential(train)
        weibull_res = fit_weibull(train)
        naive = fit_exponential([(r[2], r[3]) for r in rows if r[0] in train_ids])
        curve = kaplan_meier(train)
        phase_filter = PhaseTypeFilter(100000, fit_hyperexponential(train, phases=3))
        phase_filter.observe(0.0, "v", 1 - 1e-12)  # the real filter, after one confirmation
        horizon = median_survival(curve)
        horizon = horizon if math.isfinite(horizon) else max(t for t, _ in train)
        queries = []
        for remaining, ended in test:
            delay = math.exp(rng.uniform(math.log(1.0), math.log(max(3 * horizon, 2.0))))
            if delay < remaining:
                queries.append((delay, 1.0))
            elif ended:
                queries.append((delay, 0.0))  # censored before the delay: outcome unknown, dropped
        constant = statistics.mean(survival_at(curve, d) for d, _ in queries)
        predictors = {
            "supersession (confidence 1)": lambda d: 1.0,
            "best single confidence (evidence-triggered)": lambda d, c=constant: c,
            "exponential, rate from whole durations": lambda d, f=naive: math.exp(-d / f.scale),
            "exponential, rate from remaining lifetimes": lambda d, f=exp_res: math.exp(-d / f.scale),
            "Weibull on remaining lifetimes": lambda d, f=weibull_res: f.survival(d),
            "Kaplan-Meier on remaining lifetimes": lambda d, c=curve: survival_at(c, d),
            "SJR phase-type filter, 3 phases": lambda d, f=phase_filter: f.prob("v", d),
        }
        ys = [y for _, y in queries]
        for name, predict in predictors.items():
            ps = [predict(d) for d, _ in queries]
            brier = statistics.mean((p - y) ** 2 for p, y in zip(ps, ys))
            results.setdefault(name, []).append((brier, auroc(ps, ys)))
    return {name: {"brier": statistics.mean(b for b, _ in xs), "auroc": statistics.mean(a for _, a in xs)}
            for name, xs in results.items()}


def describe(rows):
    durations = [(r[2], r[3]) for r in rows]
    exp, wei = fit_exponential(durations), fit_weibull(durations)
    curve = kaplan_meier(durations)
    median = median_survival(curve)
    return {"slots": len({r[0] for r in rows}), "spells": len(rows), "changes": exp.events,
            "km_median_days": median if math.isfinite(median) else None,
            "exponential_half_life_days": exp.half_life, "weibull_shape": wei.shape,
            "weibull_half_life_days": wei.half_life, "aic_gain_of_weibull": exp.aic - wei.aic}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, ".cache"))
    ap.add_argument("--repo", action="append", default=[], help="local git repository with a package.json")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--snapshot", default=os.path.join(ROOT, "data", "real_spells.json.gz"))
    ap.add_argument("--refresh", action="store_true", help="fetch again and overwrite the snapshot")
    a = ap.parse_args()
    if os.path.exists(a.snapshot) and not a.refresh:
        retrieved, sources = load_snapshot(a.snapshot)
    else:
        retrieved, sources = dt.date.today().isoformat(), load_sources(a)
        save_snapshot(a.snapshot, sources, retrieved)
    blob = {"retrieved": retrieved, "sources": {}}
    for name, rows in sources.items():
        if sum(r[3] for r in rows) < 30:
            continue
        blob["sources"][name] = {"fit": describe(rows), "held_out": evaluate(rows)}

    lines = ["# Real-world validity durations", f"\nRetrieved {blob['retrieved']}.\n",
             "## Duration laws (right-censored maximum likelihood)\n",
             "| Source | Slots | Changes | KM median (d) | Exp. half-life (d) | Weibull shape | AIC gain of Weibull |",
             "|---|---|---|---|---|---|---|"]
    for name, s in blob["sources"].items():
        f = s["fit"]
        median = "-" if f["km_median_days"] is None else f"{f['km_median_days']:.0f}"
        lines.append(f"| {name} | {f['slots']} | {f['changes']} | {median} | {f['exponential_half_life_days']:.0f} | "
                     f"{f['weibull_shape']:.2f} | {f['aic_gain_of_weibull']:.0f} |")
    lines += ["\n## Held-out prediction that a confirmed value still holds (Brier ↓ / AUROC ↑)\n"]
    names = [n for n, s in blob["sources"].items() if s["held_out"]]
    if names:
        predictors = list(blob["sources"][names[0]]["held_out"])
        lines += ["| Predictor | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for p in predictors:
            cells = [blob["sources"][n]["held_out"][p] for n in names]
            lines.append(f"| {p} | " + " | ".join(f"{c['brier']:.3f} / {c['auroc']:.3f}" for c in cells) + " |")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "real_hazards.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "real_hazards.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
