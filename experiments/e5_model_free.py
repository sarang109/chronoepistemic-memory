"""E5: questions that need no model.

  H1   do gains grow as sources differ more in reliability?
  H2a  is a half-life learned from the ledger within 25% of the truth?
  H4   can questions about the past still be answered, also after an erasure?
  keys what does filing one fact under two keys cost?
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem import ChronoEpistemicMemory
from cembench import Config, evaluate, generate, stats
from cembench.generate import RELATIONS
from cembench.systems import SJR, Supersession

SPREAD = [0.95, 0.8, 0.6, 0.4, 0.2]


class Uniform(SJR):
    """SJR that never learns who is reliable."""
    def __init__(self):
        super().__init__()
        self.memory.reliability.record = lambda source, agreed: None


def h1(seeds: int, users: int) -> dict:
    out = {}
    for weak in SPREAD:
        sources = {"good": (0.95, 0.5), "weak": (weak, 0.5)}

        def oracle(sources=sources):
            system = SJR()
            for name, (rho, _) in sources.items():
                system.memory.reliability.fix(name, rho)
            return system

        traces: dict[str, dict] = {}
        for seed in range(seeds):
            episode = generate(Config(users=users, shape=1.0, seed=seed, sources=sources))
            for name, make in {"supersession": Supersession, "SJR, reliability not learned": Uniform,
                               "SJR, reliability learned": SJR, "SJR, reliability given": oracle}.items():
                trace: list = []
                evaluate(episode, make(), trace=trace)
                for i, (metric, user, loss) in enumerate(trace):
                    if metric == "T2 current accuracy":
                        traces.setdefault(name, {})[(seed, user, i)] = loss
        row = {name: stats.mean(list(t.values())) for name, t in traces.items()}
        keys = sorted(traces["supersession"])
        for name in ("SJR, reliability learned", "SJR, reliability not learned"):
            row[f"{name} minus supersession"] = stats.paired_bootstrap(
                [traces[name][k] for k in keys], [traces["supersession"][k] for k in keys], [k[:2] for k in keys], 4000)
        out[str(weak)] = row
        print("H1", weak, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    return out


def h2a(seeds: int) -> dict:
    out = {}
    for users in (50, 150, 500):
        errors: dict[str, list[float]] = {}
        for seed in range(seeds):
            system = SJR(refit_at=())
            for e in generate(Config(users=users, shape=1.0, seed=seed)).events:
                if e["type"] == "report":
                    system.observe(e["user"], e["relation"], e["value"], e["source"], e["t"], e["text"])
            system.memory.refit_rates()
            for relation, (median, *_) in RELATIONS.items():
                errors.setdefault(relation, []).append(math.log(2) / system.memory.rate(relation) / median - 1.0)
        out[str(users)] = {r: {"mean relative error": stats.mean(e),
                               "share of runs within 25%": stats.mean([float(abs(x) <= 0.25) for x in e])}
                           for r, e in errors.items()}
        print("H2a", users, {r: round(v["mean relative error"], 2) for r, v in out[str(users)].items()}, flush=True)
    return out


def h4(seeds: int, users: int) -> dict:
    scores: dict[str, list[float]] = {}
    for seed in range(seeds):
        rng = random.Random(seed)
        episode = generate(Config(users=users, shape=0.5, seed=seed, forget_fraction=0.0))
        memory = ChronoEpistemicMemory(domain_size=12)
        reports: dict[tuple, list] = {}
        for e in episode.events:
            if e["type"] == "report":
                memory.observe(e["user"], e["relation"], e["value"], e["source"], e["t"])
                reports.setdefault((e["user"], e["relation"]), []).append((e["t"], e["value"]))
        memory.refit_rates()
        end = episode.config["horizon"]
        queries = []
        for (user, relation), said in sorted(reports.items()):
            if relation == "manager":
                continue
            for _ in range(3):
                at = rng.uniform(said[0][0], end)
                queries.append((user, relation, at))

        def accuracy(answer):
            return [float(answer(u, r, at) == episode.value_at(u, r, at)) for u, r, at in queries]

        def latest(user, relation, at):
            return [v for t, v in reports[(user, relation)] if t <= at][-1]

        def ours(user, relation, at):
            return memory.belief_as_of(user, relation, at, end)[0]

        scores.setdefault("append-only store, latest report by then", []).extend(accuracy(latest))
        scores.setdefault("SJR as-of query", []).extend(accuracy(ours))
        for user in sorted({u for u, _ in reports}):
            memory.forget(user, "manager", t=end)
        scores.setdefault("SJR as-of query after erasing every manager", []).extend(accuracy(ours))
    out = {name: stats.mean(s) for name, s in scores.items()}
    out["queries"] = len(next(iter(scores.values())))
    print("H4", out, flush=True)
    return out


class SplitKeys(SJR):
    """A fraction of reports is filed under a second key for the same fact."""
    def __init__(self, fraction: float, seed: int = 0):
        super().__init__()
        self.fraction, self.rng = fraction, random.Random(seed)

    def observe(self, user, relation, value, source, t, text):
        if self.rng.random() < self.fraction:
            relation = relation + "_alt"
        super().observe(user, relation, value, source, t, text)


def keys(seeds: int, users: int) -> dict:
    out = {}
    for fraction in (0.0, 0.05, 0.1, 0.2, 0.4):
        rows = [evaluate(generate(Config(users=users, shape=0.5, seed=s)), SplitKeys(fraction, s)) for s in range(seeds)]
        out[str(fraction)] = {m: stats.mean([r[m] for r in rows]) for m in ("T1 Brier", "T2 current accuracy")}
        print("keys", fraction, out[str(fraction)], flush=True)
    return out


def markdown(blob: dict) -> str:
    lines = ["# E5: model-free checks", "", "## H1: current-value accuracy as one source gets less reliable",
             "(the other source is right 95% of the time)", ""]
    names = [n for n, v in next(iter(blob["h1"].values())).items() if isinstance(v, float)]
    lines += ["| Weak source right | " + " | ".join(names) + " | learned minus supersession [95% CI] |",
              "|---" * (len(names) + 2) + "|"]
    for weak, row in blob["h1"].items():
        gap = row["SJR, reliability learned minus supersession"]
        lines.append(f"| {float(weak):.0%} | " + " | ".join(f"{row[n]:.3f}" for n in names)
                     + f" | {gap['difference']:+.3f} [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}] |")
    lines += ["", "## H2a: learned half-life, mean relative error (share of runs within 25%)", "",
              "| Slot histories per relation | " + " | ".join(f"{r} ({RELATIONS[r][0]:.0f} d)" for r in RELATIONS)
              + " |", "|---" * (len(RELATIONS) + 1) + "|"]
    for users, row in blob["h2a"].items():
        lines.append(f"| {users} | " + " | ".join(
            f"{row[r]['mean relative error']:+.0%} ({row[r]['share of runs within 25%']:.0%})" for r in RELATIONS) + " |")
    lines += ["", f"## H4: accuracy of questions about the past ({blob['h4']['queries']} queries)", "",
              "Both methods see only reports dated up to the queried time; SJR's change rates and source",
              "reliabilities are estimated from the whole history. No query is about an erased slot.", ""]
    lines += [f"- {name}: {value:.3f}" for name, value in blob["h4"].items() if name != "queries"]
    lines += ["", "## One fact filed under two keys", "", "| Reports mis-filed | T1 Brier ↓ | T2 accuracy ↑ |",
              "|---|---|---|"]
    lines += [f"| {float(f):.0%} | {r['T1 Brier']:.3f} | {r['T2 current accuracy']:.3f} |" for f, r in blob["keys"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    blob = {"h1": h1(seeds=5, users=40), "h2a": h2a(seeds=10), "h4": h4(seeds=5, users=40), "keys": keys(5, 30)}
    with open(os.path.join(ROOT, "results", "e5_model_free.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "e5_model_free.md"), "w") as fh:
        fh.write(markdown(blob))
    print(markdown(blob))


if __name__ == "__main__":
    main()
