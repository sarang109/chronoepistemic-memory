"""P1.3: does choosing what to verify by the value of information beat simpler rules?

  python experiments/verification_policy_benchmark.py              # run, write results/
  python experiments/verification_policy_benchmark.py --summarise  # tables again from the saved rows

Every policy decides over the same beliefs: the same memory (full SJR), the same
episodes, the same verifier.  A policy says which question to ask, if any, before
the decision is made; the decision itself is cem.policy's at the memory's
probabilities.  Policies:

  no verification           act, replan or abstain on what is believed
  random                    a random eligible question while one could pay (below)
  lowest confidence         the premise the memory is least sure of
  entropy                   the question with the largest expected drop in the entropy of its premise
  greedy VOI                the library's rule: the question whose answer saves most, one step ahead
  exhaustive VOI            the best sequence of questions within the budget, by expectimax over every answer

Random, lowest-confidence and entropy ask only while the decision's expected loss
exceeds the price of a question (otherwise no answer could pay), then up to the
budget; they differ from the VOI rules in which question they pick and when
they stop, not in being given a looser rule.  Costs are a question 1, a wrong act
the error cost, an abstention half of it.  Test seeds are new and scored once.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.policy import Costs, terminal
from cembench import decisions as world
from cembench import manifest, stats
from experiments import decision_benchmark as e10

POLICIES = ("no verification", "random", "lowest confidence", "entropy", "greedy VOI", "exhaustive VOI")
ERROR_COSTS = (5, 10, 20)
BUDGETS = (1, 3)
KEYS = ("decisions", "incorrect", "completed", "abstained", "questions", "unnecessary", "repaired", "cost", "seconds")
VERIFIER_ERROR, NO_ANSWER = e10.VERIFIER_ERROR, e10.NO_ANSWER


def splits() -> dict:
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        return json.load(fh)["verification policies"]


def entropy(p: float) -> float:
    return 0.0 if p <= 0.0 or p >= 1.0 else -p * math.log(p) - (1 - p) * math.log(1 - p)


def eligible(items: list, asked: set) -> list[int]:
    return [i for i, item in enumerate(items) if (item.relation, item.value if item.fixed else None) not in asked]


def _worth_asking(system, items, t, costs) -> bool:
    return terminal(world.validity_of(system, items, t), None, costs).loss > costs.verify


def after_answers(system, task, user, t, item, no_answer: float):
    """(probability, the memory after that answer) for every answer, silence included."""
    yield no_answer, system
    for answer, mass in world.answers_to(system, item, t):
        if mass > 1e-9:
            after = system.fork(item)
            after.verified(item, answer, t)
            yield (1 - no_answer) * mass, after


def information_gain(system, task, user, t, items, i, no_answer) -> float:
    before = entropy(items[i].p)
    expected = 0.0
    for mass, after in after_answers(system, task, user, t, items[i], no_answer):
        expected += mass * entropy(world.plan(after, task, user, t)[i].p)
    return before - expected


def expected_loss(system, task, user, t, costs: Costs, asked: frozenset, no_answer: float, depth: int):
    """(least expected loss, first question) over every way of asking up to `depth` more questions."""
    items = world.plan(system, task, user, t)
    stop = terminal(world.validity_of(system, items, t), None, costs).loss
    if depth == 0 or stop <= costs.verify:
        return stop, None
    best, first = stop, None
    for i in eligible(items, set(asked)):
        key = (items[i].relation, items[i].value if items[i].fixed else None)
        total = costs.verify
        for mass, after in after_answers(system, task, user, t, items[i], no_answer):
            total += mass * expected_loss(after, task, user, t, costs, asked | {key}, no_answer, depth - 1)[0]
        if total < best - 1e-12:
            best, first = total, i
    return best, first


def make_policies(key: dict, library_choose):
    rng_for = lambda user, t: random.Random(f"{key['episode']}/{user}/{t}")  # noqa: E731

    def none(*_a, **_k):
        return None

    def gate(system, task, user, t, items, costs, asked):
        if not _worth_asking(system, items, t, costs):
            return []
        return eligible(items, asked)

    def random_policy(system, task, user, t, items, costs, asked, no_answer):
        pool = gate(system, task, user, t, items, costs, asked)
        return rng_for(user, t).choice(pool) if pool else None

    def lowest(system, task, user, t, items, costs, asked, no_answer):
        pool = gate(system, task, user, t, items, costs, asked)
        return min(pool, key=lambda i: items[i].p) if pool else None

    def entropy_policy(system, task, user, t, items, costs, asked, no_answer):
        pool = gate(system, task, user, t, items, costs, asked)
        return max(pool, key=lambda i: information_gain(system, task, user, t, items, i, no_answer)) if pool else None

    def exhaustive(system, task, user, t, items, costs, asked, no_answer):
        frozen = frozenset(asked)
        return expected_loss(system, task, user, t, costs, frozen, no_answer, key["budget"] - len(asked))[1]

    return {"no verification": none, "random": random_policy, "lowest confidence": lowest, "entropy": entropy_policy,
            "greedy VOI": library_choose, "exhaustive VOI": exhaustive}


def episode_rows(job: tuple) -> list[list]:
    process, seed, users, tuned = job
    episode = world.generate(world.Config(process, seed, users))
    stream = world.records(episode, world.oracle_extraction, 0.0)
    fits = world.Fits(stream, e10.knowledge_of(tuned))
    out = []
    original = world.choose
    try:
        for error in ERROR_COSTS:
            for budget in BUDGETS:
                for name in POLICIES:
                    policies = make_policies({"episode": f"{process}/{seed}", "budget": budget}, original)
                    world.choose = policies[name]
                    system = e10.build(e10.OURS, tuned, episode)
                    totals = world.play(episode, stream, system, fits, e10.costs_at(error), budget if name != "no verification"
                                        else 0, VERIFIER_ERROR, NO_ANSWER)
                    row = dict.fromkeys(KEYS, 0.0)
                    for kind in totals.values():
                        for k in KEYS:
                            row[k] += kind[k]
                    out.append([process, seed, name, error, budget, *(round(row[k], 6) for k in KEYS)])
    finally:
        world.choose = original
    return out


def save(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["process", "seed", "policy", "error_cost", "budget", *KEYS])
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "seed": int(r["seed"]), "error_cost": int(r["error_cost"]), "budget": int(r["budget"]),
                 **{k: float(r[k]) for k in KEYS}} for r in csv.DictReader(fh)]


def summarise(rows: list[dict], meta: dict, resamples: int = 5000) -> dict:
    cells: dict[tuple, dict] = {}
    for r in rows:
        cells.setdefault((r["error_cost"], r["budget"], r["policy"]), {})[(r["process"], r["seed"])] = r
    out = {**meta, "settings": {}}
    pvalues = {}
    for error in sorted({r["error_cost"] for r in rows}):
        for budget in sorted({r["budget"] for r in rows}):
            table = {}
            for policy in POLICIES:
                found = cells[(error, budget, policy)]
                n = sum(r["decisions"] for r in found.values())
                table[policy] = {**{k: sum(r[k] for r in found.values()) / n for k in KEYS[1:-1]},
                                 "milliseconds": 1000 * sum(r["seconds"] for r in found.values()) / n}
            greedy = cells[(error, budget, "greedy VOI")]
            for policy in POLICIES:
                if policy == "greedy VOI":
                    continue
                other = cells[(error, budget, policy)]
                keys = sorted(greedy)
                gap = stats.paired_bootstrap([greedy[k]["cost"] / greedy[k]["decisions"] for k in keys],
                                             [other[k]["cost"] / other[k]["decisions"] for k in keys], keys, resamples)
                table[policy]["greedy VOI minus this"] = gap
                pvalues[f"{error},{budget}|{policy}"] = gap["p"]
            out["settings"][f"{error},{budget}"] = table
    for key, p in stats.holm(pvalues).items():
        setting, policy = key.split("|")
        out["settings"][setting][policy]["greedy VOI minus this"]["p_holm"] = p
    return out


def markdown(s: dict) -> str:
    def interval(g: dict) -> str:
        return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"

    lines = ["# P1.3: which question to verify", "",
             f"{len(s['seeds'])} test seeds x {len(world.PROCESSES)} change processes x {s['users']} users; every policy "
             "reads the same beliefs (full SJR) and the same verifier. Cost: 1 per question, the error cost per wrong "
             "act, half of it per abstention. Intervals are 95% paired bootstrap over episodes; Holm over all "
             "comparisons.", ""]
    for key, table in s["settings"].items():
        error, budget = key.split(",")
        lines += [f"## Error cost {error}, up to {budget} question{'s' if budget != '1' else ''}", "",
                  "| Policy | Cost per decision | Wrong acts | Abstained | Questions | Unneeded checks | ms/decision | "
                  "Greedy VOI minus this [95% CI] | Holm p |", "|---" * 9 + "|"]
        for policy, r in table.items():
            g = r.get("greedy VOI minus this")
            lines.append(f"| {policy} | {r['cost']:.3f} | {r['incorrect']:.1%} | {r['abstained']:.1%} | {r['questions']:.2f} | "
                         f"{r['unnecessary']:.2f} | {r['milliseconds']:.2f} | {interval(g) if g else '-'} | "
                         f"{g['p_holm']:.4f} |" if g else
                         f"| {policy} | {r['cost']:.3f} | {r['incorrect']:.1%} | {r['abstained']:.1%} | {r['questions']:.2f} | "
                         f"{r['unnecessary']:.2f} | {r['milliseconds']:.2f} | - | - |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    name = os.path.join(a.out, "verification_policy_benchmark")
    seeds = splits()["test seeds"]
    if a.summarise:
        with open(name + ".json") as fh:
            old = json.load(fh)
        meta = {k: v for k, v in old.items() if k != "settings"}
    else:
        with open(os.path.join(ROOT, "results", "e10_decisions_oracle.json")) as fh:
            tuned = json.load(fh)["tuned on development seeds"]
        jobs = [(process, seed, a.users, tuned) for process in world.PROCESSES for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [row for part in pool.map(episode_rows, jobs, chunksize=2) for row in part]
        save(name + ".csv.gz", rows)
        meta = {"seeds": seeds, "users": a.users, "system": e10.OURS}
        manifest.write(name + ".manifest.json", vars(a), seeds={"scored": seeds})
    summary = summarise(load(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
