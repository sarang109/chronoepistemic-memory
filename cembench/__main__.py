"""python -m cembench run|generate|longmemeval

`run` scores the built-in systems; `generate` writes an episode as JSON for use
by other memory systems.  The model-arbitration baseline runs only with
--model (and CEM_LLM_* set).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

from cem.extraction import ModelExtractor
from cem.llm import ChatClient

from . import longmemeval
from .evaluate import evaluate
from .generate import Config, generate
from .systems import SJR, BinaryCascade, ExpiringMemory, ModelArbitration, SJRAgeDependent, Supersession

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def systems(shape: float, model: bool):
    out = [Supersession, BinaryCascade, ExpiringMemory, SJR, lambda: SJRAgeDependent(shape)]
    if model:
        client = ChatClient.from_env()
        out.append(lambda: ModelArbitration(client))
    return out


def _mean(values: list[float]) -> float:
    present = [v for v in values if v == v]  # a metric is NaN when an episode has no such query
    return statistics.mean(present) if present else float("nan")


def run(users: int, seeds: int, shapes: list[float], model: bool = False) -> dict:
    results = {}
    for shape in shapes:
        table: dict[str, list[dict]] = {}
        for seed in range(seeds):
            episode = generate(Config(users=users, shape=shape, seed=seed))
            for make in systems(shape, model):
                system = make()
                table.setdefault(system.name, []).append(evaluate(episode, system))
        results[str(shape)] = {name: {m: _mean([r[m] for r in rows]) for m in rows[0]} for name, rows in table.items()}
    return results


def markdown(results: dict, users: int, seeds: int) -> str:
    lines = [f"# ChronoRevise-Bench ({seeds} seeds, {users} users each)"]
    for shape, table in results.items():
        metrics = list(next(iter(table.values())))
        kind = "memoryless change" if float(shape) == 1 else "age-dependent change, as in real data"
        lines += [f"\n## Weibull shape {shape} ({kind})\n", "| System | " + " | ".join(metrics) + " |",
                  "|---" * (len(metrics) + 1) + "|"]
        lines += [f"| {name} | " + " | ".join(f"{row[m]:.3f}" for m in metrics) + " |" for name, row in table.items()]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cembench")
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--users", type=int, default=40)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--shape", type=float, default=0.5)
    r = sub.add_parser("run")
    r.add_argument("--users", type=int, default=60)
    r.add_argument("--seeds", type=int, default=5)
    r.add_argument("--shapes", type=float, nargs="+", default=[1.0, 0.5])
    r.add_argument("--model", action="store_true", help="add the model-arbitration baseline (needs an API key)")
    r.add_argument("--out", default=os.path.join(ROOT, "results", "chronorevise"))
    p = sub.add_parser("longmemeval", help="run a LongMemEval file (download it separately)")
    p.add_argument("--data", required=True)
    p.add_argument("--system", choices=longmemeval.SYSTEMS, default="sjr")
    p.add_argument("--budget", type=int, default=8000, help="context size in characters")
    p.add_argument("--limit", type=int)
    p.add_argument("--model", action="store_true", help="answer and judge with a model (needs an API key)")
    p.add_argument("--model-extraction", action="store_true", help="also extract facts with the model")
    p.add_argument("--hypotheses", help="write answers as JSON lines for the benchmark's judge")
    a = ap.parse_args(argv)
    if a.command == "longmemeval":
        client = ChatClient.from_env() if a.model or a.model_extraction else None
        items = longmemeval.load(a.data)[: a.limit]
        extractor = ModelExtractor(client) if a.model_extraction else None
        summary, hypotheses = longmemeval.run(items, a.system, client if a.model else None,
                                              client if a.model else None, a.budget, extractor)
        print(json.dumps(summary, indent=1))
        if a.hypotheses:
            with open(a.hypotheses, "w") as fh:
                fh.writelines(json.dumps(h) + "\n" for h in hypotheses)
        return 0
    if a.command == "generate":
        episode = generate(Config(users=a.users, seed=a.seed, shape=a.shape))
        with open(a.out, "w") as fh:
            json.dump({"config": episode.config, "events": episode.events, "truth": episode.truth}, fh)
        print(f"wrote {len(episode.events)} events to {a.out}")
        return 0
    results = run(a.users, a.seeds, a.shapes, a.model)
    with open(a.out + ".json", "w") as fh:
        json.dump(results, fh, indent=1)
    text = markdown(results, a.users, a.seeds)
    with open(a.out + ".md", "w") as fh:
        fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
