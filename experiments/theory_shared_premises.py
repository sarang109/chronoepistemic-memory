"""Shared premises and decisions: a numerical check of the closed forms in cem.theory.

  python experiments/theory_shared_premises.py

Four checks, all on a fixed random stream (seed 0), no model calls:

1. the identity P^ - P = a(1-a)bc for (a and b) or (a and c), and the bound
   s(1-s)e_2(r) for any number of routes, against the library's exact
   possible-worlds inference and its independent evaluation;
2. how often scoring the routes as independent changes the decision (act,
   verify, abstain) when a, b and c are drawn uniformly, and what that costs;
3. the same as the overlap between routes grows (premises shared by all of them);
4. the regret never exceeds the error cost times the overestimate.
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.justification import JustificationGraph
from cem.theory import (
    act_threshold,
    best_action,
    independent_route_probability,
    plug_in_regret,
    route_overestimate,
    route_overestimate_bound,
    shared_premise_regret,
    shared_route_probability,
    worst_shared_support,
)

N = 200_000
COSTS = {  # error, abstain, verify (None: no check exists)
    "abstain at half an error, no check": (10.0, 5.0, None),
    "abstain at half an error, check at 1": (10.0, 5.0, 1.0),
    "abstain at a fifth of an error, no check": (10.0, 2.0, None),
    "error 50, abstain 25, check at 1": (50.0, 25.0, 1.0),
}


def library_agreement(rng: random.Random, instances: int = 300) -> dict:
    """The closed forms against JustificationGraph on random routes with shared and private premises."""
    worst_exact = worst_independent = worst_bound = 0.0
    for _ in range(instances):
        shared = [rng.uniform(0.05, 0.99) for _ in range(rng.randint(1, 2))]
        routes = [[rng.uniform(0.05, 0.99) for _ in range(rng.randint(1, 2))] for _ in range(rng.randint(2, 5))]
        graph = JustificationGraph()
        conf = {}
        for i, p in enumerate(shared):
            graph.add_base(f"s{i}", p)
            conf[f"s{i}"] = p
        justifications = []
        for k, route in enumerate(routes):
            for j, p in enumerate(route):
                graph.add_base(f"r{k}.{j}", p)
                conf[f"r{k}.{j}"] = p
            justifications.append(([*(f"s{i}" for i in range(len(shared))), *(f"r{k}.{j}" for j in range(len(route)))], 1.0))
        graph.add_derived("d", justifications)
        s = 1.0
        for p in shared:
            s *= p
        r = [1.0] * len(routes)
        for k, route in enumerate(routes):
            for p in route:
                r[k] *= p
        exact = graph.joint(["d"], conf.__getitem__, exact_required=True).probability
        independent = graph.evaluate("d", conf.__getitem__)
        worst_exact = max(worst_exact, abs(exact - shared_route_probability(s, r)))
        worst_independent = max(worst_independent, abs(independent - independent_route_probability(s, r)))
        gap = route_overestimate(s, r)
        if gap < -1e-12 or gap > route_overestimate_bound(s, r) + 1e-12:
            worst_bound = max(worst_bound, abs(gap))
    return {"instances": instances, "largest difference from the library's exact inference": worst_exact,
            "largest difference from the library's independent evaluation": worst_independent,
            "instances outside 0 <= gap <= bound": int(worst_bound > 0)}


def random_triples(rng: random.Random, costs: tuple) -> dict:
    """a, b, c uniform: how often the decision changes and what it costs."""
    error, abstain, verify = costs
    flips = acted_wrongly = 0
    regret_sum = regret_max = 0.0
    over_sum = 0.0
    bound_ok = True
    for _ in range(N):
        a, b, c = rng.random(), rng.random(), rng.random()
        exact = shared_route_probability(a, [b, c])
        independent = independent_route_probability(a, [b, c])
        over_sum += independent - exact
        if best_action(exact, *costs) != best_action(independent, *costs):
            flips += 1
            acted_wrongly += best_action(independent, *costs) == "act"
        regret = shared_premise_regret(a, [b, c], *costs)
        regret_sum += regret
        regret_max = max(regret_max, regret)
        bound_ok &= regret <= error * (independent - exact) + 1e-12
        assert abs(independent - exact - a * (1 - a) * b * c) < 1e-12
    return {"act threshold": act_threshold(error, abstain, verify), "mean overestimate": over_sum / N,
            "decisions that change": flips / N, "of which independent scoring acts": acted_wrongly / max(flips, 1),
            "mean regret": regret_sum / N, "largest regret": regret_max,
            "regret never above error cost * overestimate": bound_ok}


def overlap(rng: random.Random, costs: tuple, premises: int = 4, routes: int = 3, n: int = 20_000) -> list[dict]:
    """Routes of four premises each; `shared` of them are the same premises in every route."""
    out = []
    for shared in range(premises + 1):
        flips, regret, over, exact_sum = 0, 0.0, 0.0, 0.0
        for _ in range(n):
            s = 1.0
            for _ in range(shared):
                s *= rng.uniform(0.6, 1.0)
            r = []
            for _ in range(routes):
                p = 1.0
                for _ in range(premises - shared):
                    p *= rng.uniform(0.6, 1.0)
                r.append(p)
            exact = shared_route_probability(s, r)
            independent = independent_route_probability(s, r)
            over += independent - exact
            exact_sum += exact
            flips += best_action(exact, *costs) != best_action(independent, *costs)
            regret += plug_in_regret(exact, independent, *costs)
        out.append({"shared premises of 4": shared, "overlap": shared / premises, "mean exact probability": exact_sum / n,
                    "mean overestimate": over / n, "decisions that change": flips / n, "mean regret": regret / n})
    return out


def main() -> None:
    rng = random.Random(0)
    result = {"library agreement": library_agreement(rng),
              "worst case for two routes (b=c=0.9)": dict(zip(("shared probability", "overestimate"),
                                                              worst_shared_support([0.9, 0.9]))),
              "example (a=0.45, b=c=0.9)": {
                  "exact": shared_route_probability(0.45, [0.9, 0.9]),
                  "independent": independent_route_probability(0.45, [0.9, 0.9]),
                  "action with exact": best_action(shared_route_probability(0.45, [0.9, 0.9]), 10.0, 5.0),
                  "action with independent": best_action(independent_route_probability(0.45, [0.9, 0.9]), 10.0, 5.0),
                  "regret": shared_premise_regret(0.45, [0.9, 0.9], 10.0, 5.0)},
              "uniform a, b, c": {name: random_triples(rng, costs) for name, costs in COSTS.items()},
              "overlap, three routes of four premises": {name: overlap(rng, costs) for name, costs in list(COSTS.items())[:2]}}
    out = os.path.join(ROOT, "results", "theory_shared_premises")
    with open(out + ".json", "w") as fh:
        json.dump(result, fh, indent=1)
    with open(out + ".md", "w") as fh:
        fh.write(markdown(result))
    print(markdown(result))


def markdown(r: dict) -> str:
    lib = r["library agreement"]
    exact_gap = lib["largest difference from the library's exact inference"]
    independent_gap = lib["largest difference from the library's independent evaluation"]
    ex = r["example (a=0.45, b=c=0.9)"]
    lines = ["# Shared premises: when independent route scoring changes the decision", "",
             "A conclusion holds through (A and B) or (A and C). Scoring the two routes as independent gives "
             "ab + ac - a^2 bc; the truth is a(b + c - bc); the difference is a(1 - a)bc, never negative. "
             "With k routes sharing premises of probability s the excess is at most s(1 - s) e_2(r).", "",
             f"Library check, {lib['instances']} random graphs: the closed forms differ from the exact possible-worlds "
             f"inference by at most {exact_gap:.1e} and from the independent evaluation by at most "
             f"{independent_gap:.1e}; {lib['instances outside 0 <= gap <= bound']} instances fell outside "
             "0 <= excess <= bound.", "",
             f"Example a = 0.45, b = c = 0.9: exact {ex['exact']:.4f}, independent {ex['independent']:.4f}; "
             f"the exact value abstains, the independent one acts; regret {ex['regret']:.3f} (error cost 10, abstain 5).",
             "", "## a, b, c uniform on [0, 1]", "",
             "| Costs | Act from | Mean excess | Decision changes | Independent acts | Mean regret | Largest regret |",
             "|---|---|---|---|---|---|---|"]
    for name, row in r["uniform a, b, c"].items():
        lines.append(f"| {name} | {row['act threshold']:.2f} | {row['mean overestimate']:.3f} | "
                     f"{row['decisions that change']:.1%} | {row['of which independent scoring acts']:.0%} | "
                     f"{row['mean regret']:.3f} | {row['largest regret']:.2f} |")
    for name, rows in r["overlap, three routes of four premises"].items():
        lines += ["", f"## Overlap between three routes of four premises each ({name})", "",
                  "| Premises shared by every route | Mean exact probability | Mean excess | Decision changes | Mean regret |",
                  "|---|---|---|---|---|"]
        lines += [f"| {x['shared premises of 4']} | {x['mean exact probability']:.3f} | {x['mean overestimate']:.3f} | "
                  f"{x['decisions that change']:.1%} | {x['mean regret']:.3f} |" for x in rows]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
