"""E2: ChronoRevise-Bench with language-model memories as baselines.

  model arbitration   the model picks which report to believe
  model estimator     it also estimates the probability that a value is still true
  informed estimator  and is told the true typical holding times and source accuracies,
                      which SJR has to learn
A question may depend on an earlier reply (the estimator asks about the value the
model chose), so each episode is replayed in rounds: collect the questions not yet
answered, run them in parallel, repeat until none are missing, then score.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import Config, evaluate, generate, manifest, stats
from cembench.generate import RELATIONS, SOURCES
from cembench.metered import parallel
from cembench.systems import SJR, ExpiringMemory, ModelArbitration, SJRAgeDependent, Supersession
from experiments import modelling
from experiments.e1_staleness import parse

NUMBER = "You estimate probabilities. Reply with a single number between 0 and 1 and nothing else."
METRICS = ("T1 Brier", "T2 current accuracy", "T3 derived Brier")


def listing(rows) -> str:
    return "\n".join(f"day {t:.0f} [{source}]: {value}" for t, value, source in rows[-20:])


def knowledge(relations) -> str:
    lines = [f"Half of all {r} values have changed after {RELATIONS[r][0]:.0f} days." for r in relations]
    lines.append("Reports are right with these frequencies: "
                 + ", ".join(f"{s} {SOURCES[s][0]:.0%}" for s in SOURCES) + ".")
    return "\n".join(lines) + "\n"


class ModelEstimator(ModelArbitration):
    name = "model estimator"
    informed = False

    def __init__(self, complete):
        super().__init__(complete)

    def _probability(self, question: str) -> float:
        value = parse(self.complete(NUMBER, question))
        return 0.5 if value is None else value

    def confidence(self, user, relation, value, t):
        rows = self.facts.get((user, relation))
        if not rows:
            return 0.0
        hint = knowledge([relation]) if self.informed else ""
        return self._probability(f"{hint}Dated reports about a person's {relation}:\n{listing(rows)}\n"
                                 f"Today is day {t:.0f}. What is the probability that their {relation} "
                                 f"is {value} today?")

    def current(self, user, relation, t):
        value, _ = super().current(user, relation, t)
        return value, 0.0 if value is None else self.confidence(user, relation, value, t)

    def derived_confidence(self, ident, t):
        if ident not in self.notes:
            return 0.0
        user, alternatives, _ = self.notes[ident]
        hint = knowledge([r for r, _ in alternatives]) if self.informed else ""
        history = "\n".join(f"Reports about {r}:\n{listing(self.facts.get((user, r), []))}" for r, _ in alternatives)
        condition = " or ".join(f"their {r} is {v}" for r, v in alternatives)
        return self._probability(f"{hint}{history}\nToday is day {t:.0f}. A conclusion about this person holds if "
                                 f"{condition}. What is the probability that it holds today?")


class InformedEstimator(ModelEstimator):
    name = "informed model estimator"
    informed = True


class Arbitration(ModelArbitration):
    def derived_confidence(self, ident, t):
        if ident not in self.notes:
            return 0.0
        user, alternatives, _ = self.notes[ident]
        return float(any(self.current(user, r, t)[0] == v for r, v in alternatives))


class Collector:
    """Answers from the cache; records what is missing and gives a placeholder."""

    def __init__(self, model):
        self.model = model
        self.missing: dict[tuple[str, str], None] = {}

    def __call__(self, system: str, user: str) -> str:
        hit = self.model.cached(system, user)
        if hit is None:
            self.missing[(system, user)] = None
            return "0.5"
        return hit


def score(episode, make, model, workers: int):
    while True:
        collector = Collector(model)
        evaluate(episode, make(collector))
        if not collector.missing:
            break
        parallel(lambda prompt: model(*prompt), collector.missing, workers)
    trace: list = []
    result = evaluate(episode, make(model), trace=trace)
    return result, trace


def run(users: int, seeds: int, shapes: list[float], strong_seeds: int, workers: int = 48) -> dict:
    meter = modelling.meter()
    small = modelling.model("e2", effort="low", shared=meter)
    strong = modelling.model("e2", "gpt-6.1-terra", effort="low", shared=meter)
    blob = {"models": {"model": small.client.model, "stronger model": strong.client.model},
            "users": users, "seeds": seeds, "strong_seeds": strong_seeds, "shapes": {}}
    for shape in shapes:
        traces: dict[str, dict[str, dict]] = {}  # arm -> metric -> (seed, user, i) -> loss
        for seed in range(seeds):
            episode = generate(Config(users=users, shape=shape, seed=seed))
            arms = {"supersession": lambda: score_plain(episode, Supersession()),
                    "supersession + learned expiry": lambda: score_plain(episode, ExpiringMemory()),
                    "SJR (learned rates)": lambda: score_plain(episode, SJR()),
                    "SJR (age-dependent law)": lambda s=shape: score_plain(episode, SJRAgeDependent(s)),
                    "model arbitration": lambda: score(episode, Arbitration, small, workers),
                    "model estimator": lambda: score(episode, ModelEstimator, small, workers),
                    "informed model estimator": lambda: score(episode, InformedEstimator, small, workers)}
            if seed < strong_seeds:
                arms["informed estimator, stronger model"] = lambda: score(episode, InformedEstimator, strong, workers)
            for name, make in arms.items():
                _, trace = make()
                counters: dict[str, int] = {}
                for metric, user, loss in trace:
                    i = counters[metric] = counters.get(metric, 0) + 1
                    traces.setdefault(name, {}).setdefault(metric, {})[(seed, user, i)] = loss
            print(f"shape {shape} seed {seed} done; spent ${meter.spent:.3f}", flush=True)
        table = {}
        for name, by_metric in traces.items():
            row = {}
            for metric in METRICS:
                mine = by_metric.get(metric, {})
                row[metric] = stats.mean(list(mine.values()))
                ours = traces["SJR (learned rates)"].get(metric, {})
                keys = sorted(set(mine) & set(ours))
                if name != "SJR (learned rates)" and keys:
                    row[f"{metric} minus SJR"] = stats.paired_bootstrap(
                        [mine[k] for k in keys], [ours[k] for k in keys], [k[:2] for k in keys])
            row["queries"] = len(by_metric.get("T1 Brier", {}))
            table[name] = row
        adjusted = stats.holm({f"{n}|{k}": v["p"] for n, r in table.items() for k, v in r.items()
                               if k.endswith("minus SJR")})
        for key, p in adjusted.items():
            name, metric = key.split("|")
            table[name][metric]["p_holm"] = p
        blob["shapes"][str(shape)] = table
    manifest.write(os.path.join(ROOT, "results", "e2_model_baselines.manifest.json"),
                   {"users": users, "seeds": seeds, "shapes": shapes, "strong_seeds": strong_seeds},
                   models=blob["models"], prompts=manifest.prompts_of(sys.modules[__name__]),
                   seeds=f"0..{seeds - 1}", meter=meter)
    return blob


def score_plain(episode, system):
    trace: list = []
    return evaluate(episode, system, trace=trace), trace


def markdown(blob: dict) -> str:
    lines = ["# E2: ChronoRevise-Bench with model baselines", "",
             f"Model: `{blob['models']['model']}`; stronger model: `{blob['models']['stronger model']}` "
             f"(first {blob['strong_seeds']} seeds only). {blob['users']} users, {blob['seeds']} seeds.", "",
             "Differences are arm minus SJR (learned rates) on the same queries, 95% interval, users resampled.",
             "The stronger model's means cover its seeds only: compare it through the difference columns, not with "
             "other rows' means.", "The simulated world matches SJR's assumptions."]
    for shape, table in blob["shapes"].items():
        lines += [f"\n## Weibull shape {shape}\n",
                  "| Arm | T1 Brier ↓ | difference | T2 accuracy ↑ | difference | T3 Brier ↓ | difference |",
                  "|---|---|---|---|---|---|---|"]
        for name, row in table.items():
            cells = []
            for metric in METRICS:
                gap = row.get(f"{metric} minus SJR")
                cells.append(f"{row[metric]:.3f}")
                cells.append(f"{gap['difference']:+.3f} [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}]" if gap else "-")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shapes", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--strong-seeds", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e2_model_baselines"))
    a = ap.parse_args()
    result = run(a.users, a.seeds, a.shapes, a.strong_seeds)
    with open(a.out + ".json", "w") as fh:
        json.dump(result, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write(markdown(result))
    print(markdown(result))
