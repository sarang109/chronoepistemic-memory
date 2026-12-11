"""Rebuild summary tables from the per-item outputs saved with them.

  python experiments/summarise.py                # check every table against its rows
  python experiments/summarise.py --write        # write them again
  python experiments/summarise.py --only e4 e8   # a part
  python experiments/summarise.py --repeats results/e8_stale_tokens.jsonl results/e8_stale_tokens_sample1.jsonl
  python experiments/summarise.py --spend        # model spending by stage, from the local ledger

Not covered, because their tables are not made from rows saved here: E2 and E5,
BEMULA (E6, whose score needs the benchmark's own code), the real-data hazards,
the pilot, the ablations and ChronoRevise-Bench.  The last five are deterministic:
run their scripts again.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections.abc import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import stats
from cembench.metered import stage_of
from experiments import decision_benchmark, e1_staleness, e3_forgetting, e11_toolsandbox, modelling
from experiments import e4_longmemeval as e4
from experiments import e7_memora as e7
from experiments import e8_stale as e8

RESULTS = os.path.join(ROOT, "results")


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def settings(blob: dict) -> dict:
    """Everything in a saved summary that does not come from the rows."""
    return {k: v for k, v in blob.items() if k not in ("arms", "comparisons")}


def tables(results: str = RESULTS) -> dict[str, Callable[[], tuple[dict, str]]]:
    """table name -> a function returning (summary, markdown) rebuilt from the rows."""
    found: dict[str, Callable] = {}

    def add(pattern: str, build: Callable) -> None:
        for path in sorted(glob.glob(os.path.join(results, pattern))):
            name = os.path.basename(path).split(".")[0]
            found[name] = lambda name=name, path=path: build(read_rows(path), read_json(
                os.path.join(results, name + ".json")))

    def with_markdown(module, summary: dict) -> tuple[dict, str]:
        return summary, module.markdown(summary)

    add("e4_*.jsonl", lambda rows, saved: with_markdown(e4, e4.summarise(rows, settings(saved))))
    add("e7_memora_*.jsonl", lambda rows, saved: with_markdown(
        e7, e7.summarise(rows, settings(saved), "justification filter")))
    add("e9_memora_revised_*.jsonl", lambda rows, saved: with_markdown(
        e7, e7.summarise(rows, settings(saved), "labelled store")))
    add("e8_stale*.jsonl", lambda rows, saved: with_markdown(e8, e8.summarise(rows, settings(saved))))

    def forgetting():
        return with_markdown(e3_forgetting, e3_forgetting.summarise(
            read_rows(os.path.join(results, "e3_rows.jsonl")),
            read_json(os.path.join(results, "e3_forgetting.json"))["models"]))

    def staleness():
        blob = read_json(os.path.join(results, "e1_staleness.json"))
        e1_staleness.score(read_rows(os.path.join(results, "e1_predictions.jsonl")), blob)
        return with_markdown(e1_staleness, blob)

    if os.path.exists(os.path.join(results, "e3_rows.jsonl")):
        found["e3_forgetting"] = forgetting
    if os.path.exists(os.path.join(results, "e1_predictions.jsonl")):
        found["e1_staleness"] = staleness
    for path in sorted(glob.glob(os.path.join(results, "e10_*.csv.gz"))):
        name = os.path.basename(path).split(".")[0]

        def decisions(name=name, path=path):
            saved = read_json(os.path.join(results, name + ".json"))
            meta = {k: v for k, v in saved.items() if k not in ("settings", "by process", "by kind")}
            return with_markdown(decision_benchmark, decision_benchmark.summarise(
                decision_benchmark.load_rows(path), meta))
        found[name] = decisions
    for path in sorted(glob.glob(os.path.join(results, "e11_decisions_*.csv.gz"))):
        name = os.path.basename(path).split(".")[0]

        def toolsandbox(name=name, path=path):
            saved = read_json(os.path.join(results, name + ".json"))
            meta = {k: v for k, v in saved.items() if k in e11_toolsandbox.META}
            return with_markdown(e11_toolsandbox, e11_toolsandbox.summarise(e11_toolsandbox.load_decisions(path), meta))
        found[name] = toolsandbox
    found.update(local_tables(results))
    return dict(sorted(found.items()))


def local_tables(results: str) -> dict[str, Callable[[], tuple[dict, str]]]:
    """The experiments that need no model: each rebuilds its summary from its saved rows."""
    from experiments import (
        calibration_benchmark,
        continuous_shock,
        coupled_hmm_baseline,
        dependency_robustness,
        e11_uncertainty,
        generalization_analysis,
        justification_graph_benchmark,
        verification_policy_benchmark,
    )
    found: dict[str, Callable] = {}

    def has(name: str) -> bool:
        return os.path.exists(os.path.join(results, name + ".csv.gz")) and os.path.exists(os.path.join(results, name + ".json"))

    def saved(name: str) -> dict:
        return read_json(os.path.join(results, name + ".json"))

    def rows_of(module, name: str) -> list[dict]:
        return module.load(os.path.join(results, name + ".csv.gz"))

    def done(module, summary: dict) -> tuple[dict, str]:
        return summary, module.markdown(summary)

    if has("justification_graph_benchmark"):
        found["justification_graph_benchmark"] = lambda: done(justification_graph_benchmark, justification_graph_benchmark.summarise(
            rows_of(justification_graph_benchmark, "justification_graph_benchmark")))
    if has("coupled_hmm_baseline"):
        found["coupled_hmm_baseline"] = lambda: done(coupled_hmm_baseline, coupled_hmm_baseline.summarise(
            rows_of(coupled_hmm_baseline, "coupled_hmm_baseline"),
            {k: v for k, v in saved("coupled_hmm_baseline").items() if k not in ("cells", "comparisons")}))
    if has("verification_policy_benchmark"):
        found["verification_policy_benchmark"] = lambda: done(verification_policy_benchmark, verification_policy_benchmark.summarise(
            rows_of(verification_policy_benchmark, "verification_policy_benchmark"),
            {k: v for k, v in saved("verification_policy_benchmark").items() if k != "settings"}))
    for name in ("continuous_shock", "continuous_shock_dev"):
        if has(name):
            found[name] = lambda name=name: done(continuous_shock, continuous_shock.summarise(
                rows_of(continuous_shock, name),
                {k: saved(name)[k] for k in ("split", "slot seeds", "decision seeds", "users")}))
    if has("calibration_benchmark") and has("coupled_hmm_baseline"):
        found["calibration_benchmark"] = lambda: done(calibration_benchmark, calibration_benchmark.summarise(
            rows_of(calibration_benchmark, "calibration_benchmark"), rows_of(coupled_hmm_baseline, "coupled_hmm_baseline"),
            {k: saved("calibration_benchmark")[k] for k in ("test seeds", "recalibration seeds")}))
    if has("dependency_robustness"):
        found["dependency_robustness"] = lambda: done(dependency_robustness, dependency_robustness.summarise(
            rows_of(dependency_robustness, "dependency_robustness"),
            {k: v for k, v in saved("dependency_robustness").items() if k not in ("levels", "boundaries")}))
    if has("generalization_analysis"):
        found["generalization_analysis"] = lambda: done(generalization_analysis, generalization_analysis.summarise(
            rows_of(generalization_analysis, "generalization_analysis"),
            {k: v for k, v in saved("generalization_analysis").items() if k not in ("variants", "carry over")}))
    counts = os.path.join(results, "e11_uncertainty_gpt-6-luna_counts.csv.gz")
    if os.path.exists(counts) and os.path.exists(os.path.join(results, "e11_rollouts_gpt-6-luna.jsonl")):
        def uncertainty():
            _, rollouts, lines = e11_toolsandbox.load_table("gpt-6-luna")
            return done(e11_uncertainty, e11_uncertainty.summarise(
                e11_uncertainty.load(counts), e11_uncertainty.cases(rollouts, lines), lines))
        found["e11_uncertainty_gpt-6-luna"] = uncertainty
    return found


def repeats(paths: list[str]) -> str:
    """Several runs of one experiment: how much each arm moves between runs, and the
    paired differences of the items' means over runs."""
    def score(r: dict) -> float:
        if "correct" in r:
            return float(r["correct"])
        return r["fama"] if "fama" in r else statistics.mean(float(r[d]) for d in e8.DIMS)

    def item(r: dict) -> tuple:
        return (str(r.get("persona", "")), str(r.get("question_id", r.get("uid"))))

    runs = [{(r["arm"], item(r)): score(r) for r in read_rows(path)} for path in paths]
    shared = sorted(set.intersection(*(set(run) for run in runs)))
    if not shared:
        raise ValueError("the runs share no (arm, item)")
    arms = list(dict.fromkeys(arm for arm, _ in shared))
    mean = {key: statistics.mean(run[key] for run in runs) for key in shared}
    lines = [f"# {len(runs)} runs, {len(shared)} (arm, item) pairs in all of them", "",
             "| Arm | mean | lowest run | highest run |", "|---|---|---|---|"]
    for arm in arms:
        per_run = [statistics.mean(run[k] for k in shared if k[0] == arm) for run in runs]
        lines.append(f"| {arm} | {statistics.mean(per_run):.3f} | {min(per_run):.3f} | {max(per_run):.3f} |")
    lines += ["", "| Difference of item means | n | [95% CI] | Holm p |", "|---|---|---|---|"]
    gaps = {}
    for i, first in enumerate(arms):
        for second in arms[i + 1:]:
            items = sorted({k for a, k in shared if a == first} & {k for a, k in shared if a == second})
            if items:  # items of one persona are resampled together
                gaps[f"{first} - {second}"] = {"n": len(items), **stats.paired_bootstrap(
                    [mean[(first, k)] for k in items], [mean[(second, k)] for k in items],
                    [k[0] or k[1] for k in items])}
    for key, p in stats.holm({k: v["p"] for k, v in gaps.items()}).items():
        gap = gaps[key]
        lines.append(f"| {key} | {gap['n']} | {gap['difference']:+.3f} [{gap['ci95'][0]:+.3f}, "
                     f"{gap['ci95'][1]:+.3f}] | {p:.4f} |")
    return "\n".join(lines) + "\n"


def spending(ledger: str = modelling.LEDGER) -> str:
    totals: dict[tuple, list] = {}
    for row in read_rows(ledger):
        experiment = row["tag"].split()[0]
        entry = totals.setdefault((experiment, stage_of(row["tag"]), row["model"]), [0, 0, 0, 0.0])
        for i, value in enumerate((1, row["prompt_tokens"], row["completion_tokens"], row["usd"])):
            entry[i] += value
    lines = ["# Model spending by experiment and stage", "",
             "Calls actually paid for (cached replies are free), at the prices in experiments/prices.json. "
             "\"other\" covers single-stage experiments, probes and the E3 attacker.", "",
             "| Experiment | Stage | Model | Calls | Prompt tokens | Completion tokens | USD |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {e} | {s} | {m} | {c} | {p} | {o} | {usd:.3f} |" for (e, s, m), (c, p, o, usd) in
              sorted(totals.items())]
    by_stage: dict[str, float] = {}
    for (_, stage, _), entry in totals.items():
        by_stage[stage] = by_stage.get(stage, 0.0) + entry[3]
    lines += ["", "| Stage | USD |", "|---|---|"]
    lines += [f"| {stage} | {usd:.2f} |" for stage, usd in sorted(by_stage.items())]
    lines += [f"| all | {sum(by_stage.values()):.2f} |"]
    return "\n".join(lines) + "\n"


def check(names: list[str] | None = None, write: bool = False, results: str = RESULTS) -> list[str]:
    """Names of the tables that differ from what their rows give."""
    differ = []
    for name, build in tables(results).items():
        if names and not any(name.startswith(n) for n in names):
            continue
        summary, text = build()
        path = os.path.join(results, name + ".md")
        with open(path, encoding="utf-8") as fh:
            same = fh.read() == text
        print(f"{name}: {'matches' if same else 'DIFFERS'}", flush=True)
        if not same:
            differ.append(name)
        if write:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            with open(os.path.join(results, name + ".json"), "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=1)
    return differ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--repeats", nargs="+")
    ap.add_argument("--spend", action="store_true")
    a = ap.parse_args()
    if a.repeats:
        print(repeats(a.repeats))
    elif a.spend:
        text = spending()
        with open(os.path.join(RESULTS, "spend_by_stage.md"), "w", encoding="utf-8") as fh:
            fh.write(text)
        print(text)
    elif check(a.only, a.write) and not a.write:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
