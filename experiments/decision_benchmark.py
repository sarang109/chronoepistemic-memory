"""E10: does it make better decisions?  Matched memories, one verification rule.

  python experiments/decision_benchmark.py                          # oracle extraction
  python experiments/decision_benchmark.py --extraction rules       # the library's pattern extractor
  python experiments/decision_benchmark.py --extraction model       # needs CEM_LLM_*; cached and capped
  python experiments/decision_benchmark.py --summarise              # tables again from the saved rows

What is tuned (source reliabilities, dependency strengths, how long conclusions
hold, the doubt-flag confidences, the expiry ages, and how each survival baseline
combines reports and is recalibrated) is tuned on the development seeds only; the
confirmation seeds of experiments/splits.json are scored once.  Rows are totals
per (process, seed, system, error cost, budget, kind of decision); an episode
(one process and seed) is the unit that comparisons are paired and resampled on.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.extraction import PROMPT
from cem.policy import Costs
from cem.survival import kaplan_meier
from cembench import decisions as world
from cembench import manifest, planners, stats

ERROR_COSTS = (2, 5, 10, 20, 50)
BUDGETS = (0, 1, 3)          # questions allowed per decision
HEADLINE = (10, 1)
VERIFIER_ERROR, NO_ANSWER = 0.02, 0.05
EXPIRY_AGES = (15, 30, 60, 120, 240, 480, 960)
OURS = "full SJR"
LINKED = "Kaplan-Meier + premise links"  # with doubt flags: survival estimates plus plain dependency tracking
SURVIVAL = ("exponential survival", "Weibull survival", "Kaplan-Meier survival", "Kaplan-Meier + doubt flags",
            LINKED)
KINDS = ("single", "pair", "conclusion", "history")
ARRIVALS = ("as-said", "late", "late-stays")
KEYS = ("decisions", "incorrect", "completed", "abstained", "questions", "unnecessary", "repaired", "cost", "seconds")
SYSTEMS = ("latest-wins", "latest-wins + doubt flags", "tuned expiry", *SURVIVAL, "temporal Bayes, no dependencies",
           "dependencies, no decay", OURS, "SJR, true parameters", "oracle truth")


def splits() -> dict:
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        return json.load(fh)["decision benchmark"]


def late_share(arrival: str) -> float:
    return world.LATE_SHARE if arrival == "late" else 0.0


def reader(table: dict | None):
    """An extraction from a precomputed table of sentences; None reads the truth of what was said."""
    return world.oracle_extraction if table is None else lambda event: table[event["text"]]


def sentence_table(mode: str, seeds: list[int], users: int, meter=None, model_name: str | None = None,
                   sample: int = 0, stays: bool = False) -> tuple[dict | None, dict]:
    if mode == "oracle":
        return None, {}
    texts = sorted({e["text"] for process in world.PROCESSES for seed in seeds
                    for e in world.generate(world.Config(process, seed, users, stays=stays)).events if "text" in e})
    meta: dict = {"distinct sentences": len(texts)}
    extractor = None
    if mode == "model":
        from cem.extraction import ModelExtractor
        from cembench.metered import parallel
        from experiments import modelling
        model = modelling.model("e10 extract", model_name, effort="low", shared=meter, sample=sample)
        extractor = ModelExtractor(model)
        meta["model"] = model.client.model
    read = world.extraction_with(extractor)
    found = (parallel(lambda text: read({"text": text}), texts, 24) if mode == "model"
             else [read({"text": text}) for text in texts])
    table = dict(zip(texts, found))
    meta["sentences read"] = sum(v is not None for v in found)
    return table, meta


def conclusion_curve(episodes: list, streams: list) -> list[tuple[float, float]]:
    """How long a stored conclusion keeps one of its premises true."""
    durations = []
    for episode, stream in zip(episodes, streams):
        for e in stream:
            if e["type"] == "conclude" and e["premises"]:
                def holds(day, e=e, episode=episode):
                    return any(episode.value_at(e["user"], r, day) == v for r, v in e["premises"])
                changes = sorted(d for r, _ in e["premises"] for d in episode.truth[(e["user"], r)][0] if d > e["t"])
                end = e["t"] if not holds(e["t"]) else next((d for d in changes if not holds(d)), None)
                durations.append((max((episode.config.horizon if end is None else end) - e["t"], 0.5), end is not None))
    return kaplan_meier(durations)


def costs_at(error: float) -> Costs:
    return Costs(error=error, verify=1.0, abstain=error / 2, replan=0.0)


def slot_scores(system, episode, stream: list, fits) -> list[tuple[float, bool]]:
    """(probability, right) for every value the system would have used, asking nothing."""
    out, next_fit = [], fits.every
    for e in stream:
        while e["at"] >= next_fit:
            system.refit(fits.at(next_fit), next_fit)
            next_fit += fits.every
        if e["type"] == "report":
            system.report(e["user"], e["relation"], e["value"], e["source"], e["t"], e["at"])
        elif e["type"] == "decision":
            for relation in e["task"].get("relations", []):
                item = system.slot(e["user"], relation, e["t"])
                if item.value is not None:
                    out.append((item.p, item.value == episode.value_at(e["user"], relation, e["t"])))
    return out


def tune_survival(episodes: list, streams: list, tuned: dict, doubts: tuple[str, ...] = ("net",)) -> dict:
    """For each survival baseline, the way to combine reports (with its recalibration)
    and, if it has flags, to raise them, that costs least on development data at
    the headline setting."""
    error, budget = HEADLINE
    fits = [world.Fits(stream, knowledge_of(tuned)) for stream in streams]
    fusion, calibration, compared, doubt = {}, {}, {}, {}
    for name in SURVIVAL:
        found = {}
        flagged = name.endswith("flags") or name == LINKED
        for rule, raised in [(r, d) for r in planners.Survival.FUSIONS for d in (doubts if flagged else ("net",))]:
            trial = {**tuned, "fusion": {name: rule}, "calibration": {name: []}, "doubt": {name: raised}}
            points = planners.isotonic([pair for episode, stream, f in zip(episodes, streams, fits)
                                        for pair in slot_scores(build(name, trial, episode), episode, stream, f)])
            trial["calibration"] = {name: points}
            totals = [row for episode, stream, f in zip(episodes, streams, fits)
                      for row in world.play(episode, stream, build(name, trial, episode), f, costs_at(error), budget,
                                            VERIFIER_ERROR, NO_ANSWER).values()]
            key = rule if raised == "net" else f"{rule}, any change"
            found[key] = (sum(r["cost"] for r in totals) / sum(r["decisions"] for r in totals), points, rule, raised)
        compared[name] = {key: cost for key, (cost, *_) in found.items()}
        _, calibration[name], fusion[name], doubt[name] = found[min(compared[name], key=compared[name].get)]
    return {"fusion": fusion, "calibration": calibration, "doubt": doubt, "development cost by fusion": compared}


def tune(seeds: list[int], users: int, table: dict | None, arrival: str = "as-said") -> dict:
    """Everything tuned, from the development seeds."""
    said: dict[str, list] = {}
    follows: dict[str, list] = {}
    episodes = [world.generate(world.Config(process, seed, users, stays=arrival == "late-stays"))
                for process in world.PROCESSES for seed in seeds]
    streams = [world.records(episode, reader(table), late_share(arrival)) for episode in episodes]
    for episode, stream in zip(episodes, streams):
        for e in stream:
            if e["type"] == "report":
                said.setdefault(e["source"], []).append(
                    e["value"] == episode.value_at(e["user"], e["relation"], e["t"]))
        for (user, relation), (times, _) in episode.truth.items():
            if relation in world.DEPENDS:
                changed = set(times)
                follows.setdefault(relation, []).extend(
                    t in changed for t in episode.truth[(user, world.DEPENDS[relation][0])][0][1:])
    reliability = {source: stats.mean(rows) for source, rows in said.items()}
    dependencies = {child: (parent, stats.mean(follows[child])) for child, (parent, _) in world.DEPENDS.items()}
    curve = conclusion_curve(episodes, streams)
    knowledge = planners.Knowledge(reliability, dependencies, 1 - VERIFIER_ERROR, curve)

    flags: dict[bool, list] = {False: [], True: []}
    ages: dict[str, list] = {}
    for episode, stream in zip(episodes, streams):
        store = planners.DoubtFlags(knowledge, 1.0, 0.0)
        concluded: dict[str, tuple[float, list]] = {}
        for e in stream:
            if e["type"] == "report":
                store.report(e["user"], e["relation"], e["value"], e["source"], e["t"])
            elif e["type"] == "conclude":
                concluded[e["ident"]] = (e["t"], e["premises"])
            elif e["type"] == "decision":
                task, user, t = e["task"], e["user"], e["t"]
                for relation in task.get("relations", []):
                    rows = store.slots.get((user, relation))
                    if rows:
                        right = rows[-1][1] == episode.value_at(user, relation, t)
                        flags[store.doubtful(user, relation)].append(right)
                        ages.setdefault(relation, []).append((t - rows[-1][0], right))
                day, premises = concluded.get(task.get("ident", ""), (0.0, []))
                if premises:
                    holds = any(episode.value_at(user, r, t) == v for r, v in premises)
                    ages.setdefault("conclusion", []).append((t - day, holds))

    expiry = {}
    for relation, rows in ages.items():
        def fitted(limit, rows=rows):
            fresh = [right for age, right in rows if age < limit]
            stale = [right for age, right in rows if age >= limit]
            p = stats.mean(fresh) if fresh else stats.mean(stale)
            q = stats.mean(stale) if stale else p
            return sum((right - (p if age < limit else q)) ** 2 for age, right in rows), (limit, p, q)
        expiry[relation] = min(map(fitted, EXPIRY_AGES))[1]
    for relation in [*world.RELATIONS, "conclusion"]:
        expiry.setdefault(relation, (EXPIRY_AGES[-1], 0.5, 0.5))
    tuned = {"reliability": reliability, "dependencies": dependencies, "conclusion curve": curve,
             "flag confidence": {"plain": stats.mean(flags[False]), "flagged": stats.mean(flags[True] or flags[False])},
             "expiry": expiry}
    doubts = ("net",) if arrival == "as-said" else planners.Survival.DOUBTS
    return {**tuned, **tune_survival(episodes, streams, tuned, doubts)}


def knowledge_of(tuned: dict) -> planners.Knowledge:
    return planners.Knowledge(tuned["reliability"], {k: tuple(v) for k, v in tuned["dependencies"].items()},
                              1 - VERIFIER_ERROR, [tuple(point) for point in tuned["conclusion curve"]])


def build(name: str, tuned: dict, episode) -> planners.Planner:
    know = knowledge_of(tuned)
    if name == "latest-wins":
        return planners.LatestWins(know)
    if name == "latest-wins + doubt flags":
        return planners.DoubtFlags(know, tuned["flag confidence"]["plain"], tuned["flag confidence"]["flagged"])
    if name == "tuned expiry":
        return planners.TunedExpiry(know, tuned["expiry"])
    if name in SURVIVAL:
        family = {"exponential": "exponential", "Weibull": "weibull", "Kaplan-Meier": "kaplan-meier"}[name.split()[0]]
        return planners.Survival(know, family, flags=name.endswith("flags") or name == LINKED,
                                 fusion=tuned["fusion"][name], links=name == LINKED,
                                 doubt=tuned.get("doubt", {}).get(name, "net"),
                                 calibration=[tuple(point) for point in tuned["calibration"][name]])
    if name == "temporal Bayes, no dependencies":
        return planners.Filtering(know, name, dependencies=False)
    if name == "dependencies, no decay":
        return planners.Filtering(know, name, decay="none")
    if name == OURS:
        return planners.Filtering(know, name)
    if name == "SJR, true parameters":
        true = planners.Knowledge({s: rho for s, (rho, _) in world.SOURCES.items()}, dict(world.DEPENDS),
                                  1 - VERIFIER_ERROR, know.conclusion)
        return planners.Filtering(true, name, decay={r: 1 / mean for r, (mean, _, _) in world.RELATIONS.items()})
    return planners.Oracle(know, episode)


def episode_rows(job: tuple) -> list[list]:
    """Every system at every setting on one episode."""
    process, seed, users, table, tuned, arrival = job
    episode = world.generate(world.Config(process, seed, users, stays=arrival == "late-stays"))
    stream = world.records(episode, reader(table), late_share(arrival))
    fits = world.Fits(stream, knowledge_of(tuned))
    out = []
    for name in SYSTEMS:
        for error in ERROR_COSTS:
            for budget in BUDGETS:
                totals = world.play(episode, stream, build(name, tuned, episode), fits, costs_at(error), budget,
                                    VERIFIER_ERROR, NO_ANSWER)
                out += [[process, seed, name, error, budget, kind] + [round(row[k], 6) for k in KEYS]
                        for kind, row in sorted(totals.items())]
    return out


def save_rows(path: str, rows: list[list]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["process", "seed", "system", "error_cost", "budget", "kind", *KEYS])
    writer.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


def load_rows(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**row, "seed": int(row["seed"]), "error_cost": int(row["error_cost"]), "budget": int(row["budget"]),
                 **{k: float(row[k]) for k in KEYS}} for row in csv.DictReader(fh)]


def summarise(rows: list[dict], meta: dict, resamples: int = 10000) -> dict:
    cells: dict[tuple, list] = {}
    for r in rows:
        cells.setdefault((r["error_cost"], r["budget"], r["system"]), []).append(r)
    systems = [s for s in SYSTEMS if any(r["system"] == s for r in rows)]
    settings = sorted({(r["error_cost"], r["budget"]) for r in rows})

    def rates(found: list[dict]) -> dict:
        total = sum(r["decisions"] for r in found)
        out = {k: sum(r[k] for r in found) / total for k in KEYS[1:-1]}
        out["milliseconds"] = 1000 * sum(r["seconds"] for r in found) / total
        out["decisions"] = int(total)
        return out

    def gap(error: int, budget: int, other: str, process: str | None = None, kind: str | None = None) -> dict:
        def per_episode(system):
            total: dict[tuple, list] = {}
            for r in cells[(error, budget, system)]:
                if process in (None, r["process"]) and kind in (None, r["kind"]):
                    spent = total.setdefault((r["process"], r["seed"]), [0.0, 0.0])
                    spent[0] += r["cost"]
                    spent[1] += r["decisions"]
            return {episode: cost / decisions for episode, (cost, decisions) in total.items()}
        ours, theirs = per_episode(OURS), per_episode(other)
        keys = sorted(ours)
        return stats.paired_bootstrap([ours[k] for k in keys], [theirs[k] for k in keys], keys, resamples)

    out = {**meta, "settings": {}, "by process": {}, "by kind": {}}
    for error, budget in settings:
        table = {s: rates(cells[(error, budget, s)]) for s in systems}
        for s in systems:
            if s not in (OURS, "oracle truth"):
                table[s]["SJR minus this"] = gap(error, budget, s)
        out["settings"][f"{error},{budget}"] = table
    comparisons = {f"{key}|{s}": v["SJR minus this"]["p"] for key, table in out["settings"].items()
                   for s, v in table.items() if "SJR minus this" in v}
    for key, p in stats.holm(comparisons).items():
        setting, system = key.split("|")
        out["settings"][setting][system]["SJR minus this"]["p_holm"] = p
    if HEADLINE in settings:
        for process in world.PROCESSES:
            found = {s: [r for r in cells[(*HEADLINE, s)] if r["process"] == process] for s in systems}
            if any(found[OURS]):
                out["by process"][process] = {
                    s: {"cost": rates(found[s])["cost"], **({"SJR minus this": gap(*HEADLINE, s, process)}
                                                            if s not in (OURS, "oracle truth") else {})}
                    for s in systems}
        for kind in (*KINDS, world.AFTER_STAY):
            found = {s: [r for r in cells[(*HEADLINE, s)] if r["kind"] == kind] for s in systems}
            if any(found[OURS]):
                out["by kind"][kind] = {
                    s: {"cost": rates(found[s])["cost"], "decisions": rates(found[s])["decisions"],
                        **({"SJR minus this": gap(*HEADLINE, s, kind=kind)}
                           if s not in (OURS, "oracle truth") else {})}
                    for s in systems}
    return out


def markdown(s: dict) -> str:
    def interval(g: dict) -> str:
        return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"

    error, budget = HEADLINE
    head = s["settings"][f"{error},{budget}"]
    read = s.get("sentences read")
    lines = [f"# E10: decision benchmark, {s['extraction']} extraction", "",
             f"{len(s['seeds'])} {s['split']} seeds x {len(world.PROCESSES)} change processes x {s['users']} users, "
             f"{head[OURS]['decisions']} decisions per system and setting. Verifier wrong {VERIFIER_ERROR:.0%}, "
             f"silent {NO_ANSWER:.0%}. Cost: 1 per question, the error cost per wrong action, half of it per "
             "abstention. Intervals are 95% paired bootstrap, resampling episodes; Holm over every comparison."
             + (f" Extraction read {read} of {s['distinct sentences']} distinct sentences" if read else "")
             + (f" with `{s['model']}`." if "model" in s else "." if read else ""), "",
             f"## Error cost {error}, one question per decision", "",
             "| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Questions | Unneeded checks | "
             "Values repaired | ms | SJR minus this [95% CI] | Holm p |", "|---" * 11 + "|"]
    for name, r in head.items():
        g = r.get("SJR minus this")
        lines.append(f"| {name} | {r['cost']:.3f} | {r['incorrect']:.1%} | {r['completed']:.1%} | "
                     f"{r['abstained']:.1%} | {r['questions']:.2f} | {r['unnecessary']:.2f} | {r['repaired']:.2f} | "
                     f"{r['milliseconds']:.2f} | {interval(g) if g else '-'} | {g['p_holm']:.4f} |" if g else
                     f"| {name} | {r['cost']:.3f} | {r['incorrect']:.1%} | {r['completed']:.1%} | "
                     f"{r['abstained']:.1%} | {r['questions']:.2f} | {r['unnecessary']:.2f} | {r['repaired']:.2f} | "
                     f"{r['milliseconds']:.2f} | - | - |")
    keys = list(s["settings"])
    columns = " | ".join(f"E={k.split(',')[0]}, {k.split(',')[1]}q" for k in keys)
    lines += ["", "## Cost per decision at every error cost and question budget", "",
              f"| System | {columns} |", "|---" * (len(keys) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(f"{s['settings'][k][name]['cost']:.2f}" for k in keys) + " |" for name in head]
    for other in ("Kaplan-Meier survival", "Kaplan-Meier + doubt flags", LINKED):
        lines += ["", f"## Full SJR minus {other}, cost per decision (negative favours SJR)", "",
                  "| Error cost | Budget | Difference [95% CI] | Holm p |", "|---|---|---|---|"]
        lines += [f"| {k.split(',')[0]} | {k.split(',')[1]} | {interval(s['settings'][k][other]['SJR minus this'])} | "
                  f"{s['settings'][k][other]['SJR minus this']['p_holm']:.4f} |" for k in keys]
    if s["by kind"]:
        kinds = list(s["by kind"])
        titles = [f"{k} (n={s['by kind'][k][OURS]['decisions']})" for k in kinds]
        lines += ["", f"## Cost per decision by what the decision rests on (error cost {error}, one question)", "",
                  "| System | " + " | ".join(titles) + " |", "|---" * (len(kinds) + 1) + "|"]
        lines += [f"| {name} | " + " | ".join(f"{s['by kind'][k][name]['cost']:.2f}" for k in kinds) + " |"
                  for name in head]
        lines += ["", "| Full SJR minus | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
        lines += [f"| {name} | " + " | ".join(interval(s["by kind"][k][name]["SJR minus this"]) for k in kinds)
                  + " |" for name in head if "SJR minus this" in head[name]]
    if s["by process"]:
        processes = list(s["by process"])
        lines += ["", f"## Cost per decision by change process (error cost {error}, one question)", "",
                  "| System | " + " | ".join(processes) + " |", "|---" * (len(processes) + 1) + "|"]
        lines += [f"| {name} | " + " | ".join(f"{s['by process'][p][name]['cost']:.2f}" for p in processes) + " |"
                  for name in head]
        lines += ["", "| Full SJR minus | " + " | ".join(processes) + " |", "|---" * (len(processes) + 1) + "|"]
        lines += [f"| {name} | " + " | ".join(interval(s["by process"][p][name]["SJR minus this"]) for p in processes)
                  + " |" for name in head if "SJR minus this" in head[name]]
    return "\n".join(lines) + "\n"


def run(a) -> None:
    frozen = splits()
    held_out = {"as-said": "confirmation seeds", "late": "late arrival confirmation seeds",
                "late-stays": "late stay confirmation seeds"}[a.arrival]
    seeds = frozen[held_out if a.split == "confirmation" else "development seeds"]
    extra = "".join(["" if a.arrival == "as-said" else "_" + a.arrival.replace("-", "_"),
                     f"_{a.model.replace(':', '-')}" if a.model else "", f"_sample{a.sample}" if a.sample else ""])
    name = os.path.join(a.out, f"e10_decisions_{a.extraction}" + ("" if a.split == "confirmation" else "_dev") + extra)
    if a.summarise:
        with open(name + ".json") as fh:
            old = json.load(fh)
        meta = {k: v for k, v in old.items() if k not in ("settings", "by process", "by kind")}
    else:
        dev = frozen["development seeds"]
        meter = None
        if a.extraction == "model":
            from experiments import modelling
            meter = modelling.meter()
        table, extraction = sentence_table(a.extraction, sorted({*dev, *seeds}), a.users, meter, a.model, a.sample,
                                           a.arrival == "late-stays")
        tuned = tune(dev, a.users, table, a.arrival)
        jobs = [(process, seed, a.users, table, tuned, a.arrival) for process in world.PROCESSES for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [row for part in pool.map(episode_rows, jobs) for row in part]
        save_rows(name + ".csv.gz", rows)
        meta = {"extraction": a.extraction, "arrival": a.arrival, "late share": late_share(a.arrival),
                "mean delay in days": world.LATE_DAYS if late_share(a.arrival) else 0.0,
                "split": a.split, "seeds": seeds, "users": a.users, **extraction,
                "tuned on development seeds": tuned}
        manifest.write(name + ".manifest.json", vars(a), models={"extractor": extraction.get("model")},
                       prompts={"extract": PROMPT} if a.extraction == "model" else {},
                       seeds={"development": dev, "scored": seeds, "sample": a.sample}, meter=meter)
    summary = summarise(load_rows(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction", choices=("oracle", "rules", "model"), default="oracle")
    ap.add_argument("--split", choices=("development", "confirmation"), default="confirmation")
    ap.add_argument("--arrival", choices=ARRIVALS, default="as-said",
                    help="late: a share of reports arrives afterwards; late-stays: temporary changes heard of late")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--summarise", action="store_true", help="rebuild the tables from the saved rows")
    ap.add_argument("--model", help='extractor for --extraction model ("name" or "family:name")')
    ap.add_argument("--sample", type=int, default=0, help="number of a repeated model extraction")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    if a.users < 1:
        ap.error("--users must be positive")
    run(a)


if __name__ == "__main__":
    main()
