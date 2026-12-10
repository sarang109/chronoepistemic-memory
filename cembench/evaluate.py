"""Replay an episode into a system and score each track."""
from __future__ import annotations

import statistics

from .generate import Episode


def _auroc(scores: list[float], labels: list[float]) -> float:
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def evaluate(episode: Episode, system, extractor=None, trace: list | None = None) -> dict[str, float]:
    """With an `extractor`, facts are read from the utterance text instead of the
    structured fields, which adds extraction errors to the measurement.  `trace`
    receives one (metric, user, loss) row per query, for paired statistics."""
    last_said: dict[tuple[str, str], str] = {}
    keys = ("valid_p", "valid_y", "current", "obsolete", "derived", "leak_sole", "leak_shared")
    scores: dict[str, list] = {k: [] for k in keys}
    for e in episode.events:
        t, kind = e["t"], e["type"]
        if kind == "report":
            relation, value = e["relation"], e["value"]
            if extractor is not None:
                found = extractor.extract(e["text"])
                if not found:
                    continue
                relation, value = found[0].relation, found[0].value
            system.observe(e["user"], relation, value, e["source"], t, e["text"])
            last_said[(e["user"], relation)] = value
        elif kind == "derive":
            statement = e.get("statement", f"{e['user']} has access")
            system.derive(e["id"], e["user"], e["alternatives"], statement, t)
        elif kind == "forget":
            system.forget(e["user"], e["relation"], t)
            last_said.pop((e["user"], e["relation"]), None)
        elif kind == "q_valid":
            value = last_said.get((e["user"], e["relation"]))
            if value is None:
                continue
            truth = float(episode.value_at(e["user"], e["relation"], t) == value)
            p = system.confidence(e["user"], e["relation"], value, t)
            scores["valid_p"].append(p)
            scores["valid_y"].append(truth)
            if trace is not None:
                trace.append(("T1 Brier", e["user"], (p - truth) ** 2))
        elif kind == "q_current":
            if (e["user"], e["relation"]) not in last_said:
                continue
            value, p = system.current(e["user"], e["relation"], t)
            correct = value == episode.value_at(e["user"], e["relation"], t)
            scores["current"].append(float(correct))
            scores["obsolete"].append(float(not correct and p >= 0.5))
            if trace is not None:
                trace.append(("T2 current accuracy", e["user"], float(correct)))
        elif kind == "q_derived":
            truth = float(any(episode.value_at(e["user"], r, t) == v for r, v in e["alternatives"]))
            p = system.derived_confidence(e["id"], t)
            scores["derived"].append((p, truth))
            if trace is not None:
                trace.append(("T3 derived Brier", e["user"], (p - truth) ** 2))
        elif kind == "q_leak":
            key = "leak_shared" if e["shared"] else "leak_sole"
            scores[key].append(float(e["canary"] in system.stored_text()))

    mean = lambda xs: statistics.mean(xs) if xs else float("nan")  # noqa: E731
    p, y = scores["valid_p"], scores["valid_y"]
    return {
        "T1 Brier": mean([(a - b) ** 2 for a, b in zip(p, y)]),
        "T1 AUROC": _auroc(p, y),
        "T1 stale asserted": mean([float(a >= 0.5 and not b) for a, b in zip(p, y)]),
        "T2 current accuracy": mean(scores["current"]),
        "T2 confidently wrong": mean(scores["obsolete"]),
        "T3 derived Brier": mean([(a - b) ** 2 for a, b in scores["derived"]]),
        "T3 collateral damage": mean([float(a < 0.5) for a, b in scores["derived"] if b]),
        "T4 leakage, sole support": mean(scores["leak_sole"]),
        "T4 leakage, shared support": mean(scores["leak_shared"]),
    }
