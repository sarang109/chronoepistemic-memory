"""Do real facts expire the way the model says?  (§9.3)

For each source of real validity intervals:
  * fit exponential and Weibull duration laws with right censoring;
  * "confirm" a value at a random moment and predict whether it still holds h days
    later, comparing evidence-triggered confidences with time-aware ones.

Scoring is at fixed horizons.  A query counts at horizon h only if its slot was
watched for at least h days after the confirmation, so every counted outcome is
known and no query is kept or dropped because of what happened; the number left
out is reported.  (Dropping only the censored queries whose outcome is unknown,
as an earlier version did, keeps too many changes.)  Two splits: slots held out
from fitting, and time held out (fit on what was known before a day, test after
it).  Two outcomes: the value never changed, and the value is the same h days
later, which also counts a value that changed and came back.

Usage:
  python3 experiments/real_hazards.py                      # reproduce from data/real_spells.json.gz
  python3 experiments/real_hazards.py --refresh [--repo PATH ...] [--offline]
Writes: results/real_hazards.{json,md}.  Downloads are cached.
"""
from __future__ import annotations

import argparse
import bisect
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
from datasources import coded_spells, gitrepo, registries, wikidata

TODAY = dt.datetime.now(dt.timezone.utc).timestamp() / 86400.0
HORIZONS = (1, 7, 30, 90, 365, 1095)
LEAST = 50  # queries needed to score a horizon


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
            sources[f"wikidata: {label}"] = coded_spells(wikidata.parse(rows, TODAY, since), TODAY)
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
            sources[f"{ecosystem}: latest version"] = coded_spells(histories, TODAY)
    merged_deps, merged_test = [], []
    for repo in a.repo:
        histories, last = gitrepo.histories(repo)
        name = os.path.basename(os.path.abspath(repo))
        found = coded_spells({f"{name}:{k}": v for k, v in histories.items()}, last)
        merged_deps += [s for s in found if ":dependency:" in s[0]]
        merged_test += [s for s in found if s[0].endswith(":test_command")]
    if merged_deps:
        sources["repository: dependency constraint"] = merged_deps
    if len(merged_test) > 10:
        sources["repository: test command"] = merged_test
    return sources


def moments(rows, rng: random.Random, n: int, after: float | None = None) -> list[tuple]:
    """Moments of confirmation, uniform over observed slot-time (after day `after`):
    what an agent faces after hearing a fact.  Long runs are heard more often.
    Each is (slot, day, end of the run, ended by a change, value code)."""
    spans = []
    for slot, start, length, ended, code in rows:
        low = start if after is None else max(start, after)
        if start + length > low:
            spans.append((slot, low, start + length, ended, code))
    picks = rng.choices(spans, weights=[end - low for _, low, end, _, _ in spans], k=n)
    return [(slot, rng.uniform(low, end), end, ended, code) for slot, low, end, ended, code in picks]


def residuals(rows, rng: random.Random, per_spell: int = 3) -> list[tuple[float, bool]]:
    """Remaining lifetimes from random moments, right-censored."""
    return [(end - day, ended) for _, day, end, ended, _ in moments(rows, rng, len(rows) * per_spell)]


def timelines(rows) -> dict[str, tuple[list[float], list[int], float]]:
    """slot -> (run starts, run value codes, day observation of the slot ended)."""
    out: dict[str, list] = {}
    for slot, start, length, _, code in sorted(rows):
        line = out.setdefault(slot, [[], [], start])
        line[0].append(start)
        line[1].append(code)
        line[2] = max(line[2], start + length)
    return {slot: tuple(line) for slot, line in out.items()}


def outcome(line, moment, horizon: float) -> tuple[float, float] | None:
    """(never changed, same value) `horizon` days after the moment, or None if the
    slot was not watched that long."""
    _, day, end, ended, code = moment
    starts, codes, until = line
    later = day + horizon
    if later > until:
        return None
    if not ended or later < end:
        return 1.0, 1.0
    return 0.0, float(codes[bisect.bisect_right(starts, later) - 1] == code)


def before(rows, cut: float) -> list[tuple]:
    """The runs as they stood on day `cut`."""
    return [(slot, start, min(length, cut - start), ended and start + length <= cut, code)
            for slot, start, length, ended, code in rows if start < cut]


def split_day(rows, share: float = 0.3) -> float:
    """The day after which `share` of all observed slot-time lies."""
    total = sum(r[2] for r in rows)
    low, high = min(r[1] for r in rows), max(r[1] + r[2] for r in rows)
    for _ in range(60):
        mid = (low + high) / 2
        later = sum(max(0.0, r[1] + r[2] - max(r[1], mid)) for r in rows)
        low, high = (mid, high) if later > share * total else (low, mid)
    return high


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


def laws(rows, rng: random.Random, horizons) -> dict | None:
    """name -> predicted probability that a confirmed value holds after d days."""
    train = residuals(rows, rng)
    if sum(e for _, e in train) < 20:
        return None
    remaining, weibull = fit_exponential(train), fit_weibull(train)
    naive = fit_exponential([(r[2], r[3]) for r in rows])
    curve = kaplan_meier(train)
    phase_filter = PhaseTypeFilter(100000, fit_hyperexponential(train, phases=3))
    phase_filter.observe(0.0, "v", 1 - 1e-12)  # the real filter, after one confirmation
    constant = statistics.mean(survival_at(curve, h) for h in horizons)
    return {
        "supersession (confidence 1)": lambda d: 1.0,
        "best single confidence (evidence-triggered)": lambda d: constant,
        "exponential, rate from whole durations": lambda d: math.exp(-d / naive.scale),
        "exponential, rate from remaining lifetimes": lambda d: math.exp(-d / remaining.scale),
        "Weibull on remaining lifetimes": weibull.survival,
        "Kaplan-Meier on remaining lifetimes": lambda d: survival_at(curve, d),
        "SJR phase-type filter, 3 phases": lambda d: phase_filter.prob("v", d),
    }


def score(train_rows, test, lines, rng: random.Random) -> dict | None:
    """Fit on `train_rows`, score the confirmation moments `test` at each horizon."""
    known = {h: [o for m in test if (o := outcome(lines[m[0]], m, h)) is not None] for h in HORIZONS}
    used = [h for h in HORIZONS if len(known[h]) >= LEAST]
    predictors = laws(train_rows, rng, used) if used else None
    if predictors is None:
        return None
    horizons = {}
    for h in HORIZONS:
        row = {"queries": len(known[h]), "excluded": len(test) - len(known[h])}
        if h in used:
            row["unchanged"] = statistics.mean(never for never, _ in known[h])
            row["came back"] = statistics.mean(same - never for never, same in known[h])
        horizons[str(h)] = row
    out = {}
    for name, predict in predictors.items():
        ps = {h: predict(h) for h in used}
        briers = {h: statistics.mean((ps[h] - never) ** 2 for never, _ in known[h]) for h in used}
        out[name] = {
            "brier": statistics.mean(briers.values()),  # every horizon weighs the same
            "brier, same value": statistics.mean(
                statistics.mean((ps[h] - same) ** 2 for _, same in known[h]) for h in used),
            "auroc": auroc([ps[h] for h in used for _ in known[h]], [never for h in used for never, _ in known[h]]),
            "brier by horizon": {str(h): briers[h] for h in used},
        }
    return {"horizons": horizons, "predictors": out}


def average(results: list[dict]) -> dict:
    def mean(values: list):
        if isinstance(values[0], dict):
            return {k: mean([v[k] for v in values if k in v]) for k in dict.fromkeys(k for v in values for k in v)}
        return statistics.mean(values)

    return mean(results)


def evaluate(rows, seed: int = 0, splits: int = 5) -> dict:
    """{"entity": ..., "chronological": ...}; a split is None if it has too little data."""
    lines = timelines(rows)
    slots = sorted(lines)
    cut = split_day(rows)
    results: dict[str, list] = {"entity": [], "chronological": []}
    for split in range(splits):
        rng = random.Random(seed + split)
        shuffled = slots[:]
        rng.shuffle(shuffled)
        train_ids = set(shuffled[: int(0.7 * len(shuffled))])
        held_out = [r for r in rows if r[0] not in train_ids]
        results["entity"].append(score([r for r in rows if r[0] in train_ids],
                                       moments(held_out, rng, 3 * len(held_out)), lines, rng))
        past = before(rows, cut)
        later = moments(rows, rng, 3 * sum(r[1] + r[2] > cut for r in rows), after=cut)
        results["chronological"].append(score(past, later, lines, rng))
    out = {name: None if any(r is None for r in found) else average(found) for name, found in results.items()}
    if out["chronological"]:
        out["chronological"]["cut"] = dt.date.fromordinal(int(cut) + dt.date(1970, 1, 1).toordinal()).isoformat()
    return out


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
    for split, title in (("entity", "Slots held out"), ("chronological", "Later time held out")):
        names = [n for n, s in blob["sources"].items() if s["held_out"][split]]
        if not names:
            continue
        lines += [f"\n## {title}: did the confirmed value stay unchanged? (Brier ↓ / AUROC ↑)\n",
                  "Brier is averaged over the horizons, AUROC pooled over them.\n",
                  "| Predictor | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for p in blob["sources"][names[0]]["held_out"][split]["predictors"]:
            cells = [blob["sources"][n]["held_out"][split]["predictors"][p] for n in names]
            lines.append(f"| {p} | " + " | ".join(f"{c['brier']:.3f} / {c['auroc']:.3f}" for c in cells) + " |")
        lines += ["\nThe same predictions scored on \"is the value the same\" (Brier):\n",
                  "| Predictor | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for p in blob["sources"][names[0]]["held_out"][split]["predictors"]:
            cells = [blob["sources"][n]["held_out"][split]["predictors"][p] for n in names]
            lines.append(f"| {p} | " + " | ".join(f"{c['brier, same value']:.3f}" for c in cells) + " |")
        lines += [f"\n### Queries per horizon ({title.lower()}, mean over samplings)\n",
                  "| Source | Horizon (d) | Scored | Excluded: not watched long enough | Unchanged | Changed and back |",
                  "|---|---|---|---|---|---|"]
        for n in names:
            for h, row in blob["sources"][n]["held_out"][split]["horizons"].items():
                shares = (f"{row['unchanged']:.1%} | {row['came back']:.1%}" if "unchanged" in row
                          else "not scored | -")
                lines.append(f"| {n} | {h} | {row['queries']:.0f} | {row['excluded']:.0f} | {shares} |")
    cuts = {n: s["held_out"]["chronological"]["cut"] for n, s in blob["sources"].items()
            if s["held_out"]["chronological"]}
    lines.append("\nTime split days: " + "; ".join(f"{n} {d}" for n, d in cuts.items()) + ".")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "real_hazards.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "real_hazards.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
