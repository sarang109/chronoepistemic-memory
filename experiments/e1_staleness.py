"""E1: is a fact still true?  A fitted duration law against a language model.

Both get only the kind of fact and the days since it was confirmed; entity names
are withheld from the model so it cannot recall what actually happened.  Scored
on slots the law was not fitted on.  Needs CEM_LLM_* in the environment.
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
from cembench import stats
from cembench.metered import parallel
from experiments import modelling
from experiments.real_hazards import load_snapshot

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


def queries(rows, seed: int, limit: int):
    """(slot, days since confirmation, still true) on held-out slots, plus the training sample."""
    rng = random.Random(seed)
    slots = sorted({r[0] for r in rows})
    rng.shuffle(slots)
    train_ids = set(slots[: int(0.7 * len(slots))])

    def residuals(chosen):
        # a moment chosen at random in observed time: long spells are met more often
        picks = rng.choices(chosen, weights=[r[2] for r in chosen], k=3 * len(chosen))
        return [(slot, length - rng.uniform(0, length), ended) for slot, _, length, ended in picks]

    train = [(t, e) for _, t, e in residuals([r for r in rows if r[0] in train_ids])]
    test = residuals([r for r in rows if r[0] not in train_ids])
    curve = kaplan_meier(train)
    horizon = median_survival(curve)
    horizon = horizon if math.isfinite(horizon) else max(t for t, _ in train)
    out = []
    for slot, remaining, ended in test:
        delay = max(1, round(math.exp(rng.uniform(0.0, math.log(max(3 * horizon, 2.0))))))
        if delay < remaining:
            out.append((slot, delay, 1.0))
        elif ended:
            out.append((slot, delay, 0.0))
    rng.shuffle(out)
    return out[:limit], train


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


def run(limit: int = 600, strong_limit: int = 600, workers: int = 24) -> dict:
    _, sources = load_snapshot(os.path.join(ROOT, "data", "real_spells.json.gz"))
    meter = modelling.meter()
    small = modelling.model("e1", effort="low", shared=meter)
    strong = modelling.model("e1", STRONG, effort="low", shared=meter)
    blob = {"models": {"model": small.client.model, "stronger model": strong.client.model}, "sources": {}}
    predictions = []
    for source in DESCRIPTIONS:
        items, train = queries(sources[source], seed=0, limit=limit)
        curve = kaplan_meier(train)
        half = median_survival(curve)
        half = half if math.isfinite(half) else fit_exponential(train).half_life
        law = PhaseTypeFilter(100000, fit_hyperexponential(train, phases=3))
        law.observe(0.0, "v", 1 - 1e-12)
        constant = stats.mean([survival_at(curve, d) for _, d, _ in items])
        arms = {
            "SJR fitted law": [law.prob("v", d) for _, d, _ in items],
            "constant confidence": [constant] * len(items),
            "model, zero-shot": parallel(lambda q, s=source: ask(small, s, q[1], None), items, workers),
            "model, told the half-life": parallel(lambda q, s=source, h=half: ask(small, s, q[1], h), items, workers),
            "stronger model, zero-shot": parallel(lambda q, s=source: ask(strong, s, q[1], None),
                                                  items[:strong_limit], workers),
        }
        outcomes = [y for _, _, y in items]
        clusters = [s for s, _, _ in items]
        table = {}
        for name, ps in arms.items():
            ys = outcomes[: len(ps)]
            table[name] = {"n": len(ps), "brier": stats.brier(ps, ys), "auroc": stats.auroc(ps, ys),
                           "ece": stats.ece(ps, ys)}
        for name, ps in arms.items():
            if name == "SJR fitted law":
                continue
            n = len(ps)
            losses = [(p - y) ** 2 for p, y in zip(ps, outcomes[:n])]
            ours = [(p - y) ** 2 for p, y in zip(arms["SJR fitted law"][:n], outcomes[:n])]
            table[name]["brier minus SJR"] = stats.paired_bootstrap(losses, ours, clusters[:n])
        blob["sources"][source] = {"half_life_days": half, "arms": table}
        for i, (slot, delay, y) in enumerate(items):
            predictions.append({"source": source, "slot": hashlib.sha256(slot.encode()).hexdigest()[:10],
                                "days": delay, "still_true": y,
                                **{name: round(ps[i], 4) for name, ps in arms.items() if i < len(ps)}})
        print(source, {k: round(v["brier"], 3) for k, v in table.items()}, f"spent ${meter.spent:.3f}", flush=True)

    adjusted = stats.holm({f"{s}|{a}": v["brier minus SJR"]["p"] for s, d in blob["sources"].items()
                           for a, v in d["arms"].items() if "brier minus SJR" in v})
    for key, p in adjusted.items():
        source, arm = key.split("|")
        blob["sources"][source]["arms"][arm]["brier minus SJR"]["p_holm"] = p
    with open(os.path.join(ROOT, "results", "e1_staleness.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "e1_predictions.jsonl"), "w") as fh:
        fh.writelines(json.dumps(p) + "\n" for p in predictions)
    with open(os.path.join(ROOT, "results", "e1_staleness.md"), "w") as fh:
        fh.write(markdown(blob))
    return blob


def markdown(blob: dict) -> str:
    lines = ["# E1: is a confirmed fact still true?", "",
             f"Model: `{blob['models']['model']}`; stronger model: `{blob['models']['stronger model']}`. "
             "Held-out slots; entity names withheld.", "",
             "| Source | Predictor | n | Brier ↓ | AUROC ↑ | ECE ↓ | Brier minus SJR [95% CI] | Holm p |",
             "|---|---|---|---|---|---|---|---|"]
    for source, data in blob["sources"].items():
        for name, r in data["arms"].items():
            gap = r.get("brier minus SJR")
            ci = f"{gap['difference']:+.3f} [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}]" if gap else "-"
            p = f"{gap['p_holm']:.4f}" if gap else "-"
            lines.append(f"| {source} | {name} | {r['n']} | {r['brier']:.3f} | {r['auroc']:.3f} | {r['ece']:.3f} | "
                         f"{ci} | {p} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
