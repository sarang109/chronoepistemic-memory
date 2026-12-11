"""E1: is a fact still true?  A fitted duration law against a language model.

Both get only the kind of fact and the days since it was confirmed; entity names
are withheld from the model so it cannot recall what actually happened.  Scored
at fixed horizons (see real_hazards: only queries whose slot was watched that
long, so no outcome is unknown), on slots the law was not fitted on and,
separately, on a later period the law was not fitted on.  Needs CEM_LLM_*.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.phase import PhaseTypeFilter, fit_hyperexponential
from cem.survival import fit_exponential, kaplan_meier, median_survival, survival_at
from cembench import manifest, stats
from cembench.metered import parallel
from experiments import modelling, real_hazards

DESCRIPTIONS = {
    "wikidata: head_coach_of_football_club": "who the head coach of one particular football club is",
    "wikidata: chief_executive_of_company": "who the chief executive officer of one particular company is",
    "wikidata: head_of_government_of_city": "who the head of government of one particular city is",
    "pypi: latest version": "which version of one particular popular Python package on PyPI is the latest",
    "npm: latest version": "which version of one particular popular npm package is the latest",
    "repository: dependency constraint": "the version constraint of one particular dependency in the package.json "
                                         "of a popular open-source JavaScript project",
}
SYSTEM = "You estimate probabilities. Reply with a single number between 0 and 1 and nothing else."
STRONG = "gpt-6.1-terra"


def queries(rows, split: str, seed: int, limit: int):
    """(queries, training rows, excluded per horizon) for one split.  A query is
    (slot, days since confirmation, never changed, same value)."""
    rng = random.Random(seed)
    lines = real_hazards.timelines(rows)
    if split == "entity":
        slots = sorted(lines)
        rng.shuffle(slots)
        train_ids = set(slots[: int(0.7 * len(slots))])
        train_rows = [r for r in rows if r[0] in train_ids]
        held_out = [r for r in rows if r[0] not in train_ids]
        test = real_hazards.moments(held_out, rng, 3 * len(held_out))
    else:
        cut = real_hazards.split_day(rows)
        train_rows = real_hazards.before(rows, cut)
        test = real_hazards.moments(rows, rng, 3 * sum(r[1] + r[2] > cut for r in rows), after=cut)
    out, excluded = [], {}
    for h in real_hazards.HORIZONS:
        known = [(m[0], o) for m in test if (o := real_hazards.outcome(lines[m[0]], m, h)) is not None]
        excluded[h] = len(test) - len(known)
        if len(known) >= real_hazards.LEAST:
            out += [(slot, h, *o) for slot, o in rng.sample(known, min(limit, len(known)))]
    return out, train_rows, excluded


def parse(reply: str) -> float | None:
    match = re.search(r"\d*\.?\d+\s*%?", reply)
    if not match:
        return None
    text = match.group(0).strip()
    value = float(text.rstrip("% ")) / (100 if text.endswith("%") else 1)
    return min(max(value, 0.0), 1.0)


def ask(model, source: str, delay: int, half_life: float | None) -> float:
    hint = ("" if half_life is None else
            f"\nFor this type of fact, half of confirmed values have changed after about {half_life:.0f} days.")
    reply = model(SYSTEM, f"An assistant recorded a fact and has heard nothing about it since.\n"
                          f"Type of fact: {DESCRIPTIONS[source]}.\n"
                          f"It was confirmed to be true {delay} days ago.{hint}\n"
                          f"What is the probability that it is still true today?")
    value = parse(reply)
    return 0.5 if value is None else value


SPLITS = {"entity": "slots held out", "chronological": "later time held out"}
OURS = "SJR fitted law"


def run(limit: int = 300, workers: int = 24) -> dict:
    _, sources = real_hazards.load_snapshot(os.path.join(ROOT, "data", "real_spells.json.gz"))
    meter = modelling.meter()
    small = modelling.model("e1", effort="low", shared=meter)
    strong = modelling.model("e1", STRONG, effort="low", shared=meter)
    blob = {"models": {"model": small.client.model, "stronger model": strong.client.model},
            "queries per horizon, at most": limit, "splits": {}}
    predictions = []
    for split in SPLITS:
        tables = blob["splits"][split] = {}
        for source in DESCRIPTIONS:
            items, train_rows, excluded = queries(sources[source], split, seed=0, limit=limit)
            train = real_hazards.residuals(train_rows, random.Random(1))
            curve = kaplan_meier(train)
            half = median_survival(curve)
            half = half if math.isfinite(half) else fit_exponential(train).half_life
            law = PhaseTypeFilter(100000, fit_hyperexponential(train, phases=3))
            law.observe(0.0, "v", 1 - 1e-12)
            horizons = sorted({h for _, h, _, _ in items})
            constant = stats.mean([survival_at(curve, h) for h in horizons])
            # entity names are withheld, so there is one distinct question per horizon
            answers = {name: dict(zip(horizons, parallel(
                lambda h, m=model, hint=hint, s=source: ask(m, s, h, hint), horizons, workers)))
                for name, model, hint in (("model, zero-shot", small, None), ("model, told the half-life", small, half),
                                          ("stronger model, zero-shot", strong, None))}
            arms = {OURS: [law.prob("v", h) for _, h, _, _ in items],
                    "Kaplan-Meier": [survival_at(curve, h) for _, h, _, _ in items],
                    "constant confidence": [constant] * len(items),
                    **{name: [by_horizon[h] for _, h, _, _ in items] for name, by_horizon in answers.items()}}
            tables[source] = {"half_life_days": half, "excluded by horizon": excluded, "horizons": horizons}
            for h in horizons:  # every query of one horizon gets the same predictions
                at = [i for i, q in enumerate(items) if q[1] == h]
                predictions.append({
                    "split": split, "source": source, "days": h,
                    "predicted": {name: round(ps[at[0]], 6) for name, ps in arms.items()},
                    "queries": [[hashlib.sha256(items[i][0].encode()).hexdigest()[:10], int(items[i][2]),
                                 int(items[i][3])] for i in at]})  # [slot, unchanged, same value]
            print(split, source, f"spent ${meter.spent:.3f}", flush=True)

    score(predictions, blob)
    with open(os.path.join(ROOT, "results", "e1_staleness.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "e1_predictions.jsonl"), "w") as fh:
        fh.writelines(json.dumps(p, separators=(",", ":")) + "\n" for p in predictions)
    with open(os.path.join(ROOT, "results", "e1_staleness.md"), "w") as fh:
        fh.write(markdown(blob))
    manifest.write(os.path.join(ROOT, "results", "e1_staleness.manifest.json"), {"limit": limit},
                   models=blob["models"], datasets={"spells": os.path.join(ROOT, "data", "real_spells.json.gz")},
                   prompts={"system": SYSTEM, "questions": DESCRIPTIONS}, seeds={"queries": 0, "residuals": 1},
                   meter=meter)
    return blob


def score(predictions: list[dict], blob: dict) -> None:
    """Fill the tables of every split and source from the saved predictions."""
    for split, tables in blob["splits"].items():
        for source, data in tables.items():
            rows = [r for r in predictions if r["split"] == split and r["source"] == source]
            arms = {name: [r["predicted"][name] for r in rows for _ in r["queries"]] for name in rows[0]["predicted"]}
            queries_ = [q for r in rows for q in r["queries"]]
            clusters = [slot for slot, _, _ in queries_]
            ys = [bool(never) for _, never, _ in queries_]
            table = {name: {"n": len(ps), "brier": stats.brier(ps, ys), "auroc": stats.auroc(ps, ys),
                            "ece": stats.ece(ps, ys),
                            "brier, same value": stats.brier(ps, [bool(same) for _, _, same in queries_])}
                     for name, ps in arms.items()}
            ours = [(p - y) ** 2 for p, y in zip(arms[OURS], ys)]
            for name, ps in arms.items():
                if name != OURS:
                    losses = [(p - y) ** 2 for p, y in zip(ps, ys)]
                    table[name]["brier minus SJR"] = stats.paired_bootstrap(losses, ours, clusters)
            data["arms"] = table
        # one family of comparisons per split
        adjusted = stats.holm({f"{s}|{a}": v["brier minus SJR"]["p"] for s, d in tables.items()
                               for a, v in d["arms"].items() if "brier minus SJR" in v})
        for key, p in adjusted.items():
            source, arm = key.split("|")
            tables[source]["arms"][arm]["brier minus SJR"]["p_holm"] = p


def markdown(blob: dict) -> str:
    lines = ["# E1: is a confirmed fact still true?", "",
             f"Model: `{blob['models']['model']}`; stronger model: `{blob['models']['stronger model']}`. "
             "Entity names withheld, so a model gives one answer per horizon. Queries are scored at fixed horizons "
             f"(at most {blob['queries per horizon, at most']} per horizon) where the slot was watched that long."]
    for split, title in SPLITS.items():
        lines += ["", f"## {title.capitalize()}", "",
                  "| Source | Predictor | n | Brier ↓ | AUROC ↑ | ECE ↓ | Brier minus SJR [95% CI] | Holm p |",
                  "|---|---|---|---|---|---|---|---|"]
        for source, data in blob["splits"][split].items():
            for name, r in data["arms"].items():
                gap = r.get("brier minus SJR")
                ci = f"{gap['difference']:+.3f} [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}]" if gap else "-"
                p = f"{gap['p_holm']:.4f}" if gap else "-"
                lines.append(f"| {source} | {name} | {r['n']} | {r['brier']:.3f} | {r['auroc']:.3f} | "
                             f"{r['ece']:.3f} | {ci} | {p} |")
        lines += ["", "Queries left out because the slot was not watched long enough, by horizon in days: "
                  + "; ".join(f"{source}: " + ", ".join(f"{h} d {n}" for h, n in data["excluded by horizon"].items())
                              for source, data in blob["splits"][split].items()) + "."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
