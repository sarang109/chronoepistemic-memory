"""E11. Acting on stale evidence in tasks of ToolSandbox (a small external check).

Two steps.  `rollouts` plays ToolSandbox scenarios with a language model as the agent,
once per case, to measure how often the task passes when the agent looks a contact
fact up itself, when it is given the right value, and when it is given a wrong one.
It needs a checkout of ToolSandbox and the packages that checkout lists, so run it
with the Python that has them:

  python experiments/e11_toolsandbox.py rollouts --repo path/to/ToolSandbox --agent gpt-6-luna

`decide` replays histories of reports through the memories of the decision benchmark
and prices each decision with those measured pass rates.  It needs no model:

  python experiments/e11_toolsandbox.py decide --agent gpt-6-luna --split development

A scenario is scored by the mean of its milestones except the ones that only check
that the contact search was called, because a lookup is what a memory may spare; a
rollout passes when every remaining milestone scores at least the line of its family
(`toolsandbox.pass_lines`), which comes from how the scorer treats right and wrong values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cembench import decisions as world  # noqa: E402
from cembench import manifest, stats, toolsandbox  # noqa: E402

SAMPLES = 15
MODES = ("lookup", "truth", "alt0", "alt1", "alt2")
USER_MODEL = "gpt-6-luna"        # the simulated user, whatever the agent is
HEADLINE = (10, 1)
STYLE = ("Write a phone number exactly as +<digits>, with no spaces, dashes or brackets, and write names "
         "and relationships as the contacts store them.")  # in every mode: the scorer compares text
RESULTS = os.path.join(ROOT, "results")


def split_of(name: str) -> list[str]:
    return [r for r, t in toolsandbox.TASKS.items() if name in ("all", t.split)]


# --------------------------------------------------------------------- rollouts
_state: dict = {}


def _setup(repo: str, model: str) -> None:
    sys.path.insert(0, repo)
    import polars as pl
    pl.Config.set_tbl_rows(-1).set_tbl_cols(-1).set_fmt_str_lengths(10000)
    pl.Config.set_tbl_formatting("ASCII_FULL")
    from openai import OpenAI
    from tool_sandbox.common.tool_discovery import ToolBackend
    from tool_sandbox.scenarios import named_scenarios

    from experiments import modelling
    _state.update(
        scenarios=named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT), meter=modelling.meter(),
        client=OpenAI(base_url=os.environ["CEM_LLM_BASE_URL"], api_key=os.environ["CEM_LLM_API_KEY"],
                      max_retries=4, timeout=180),
        cache=os.path.join(ROOT, ".cache", "toolsandbox"), model=model)


def _ask(model: str, messages: list, tools, tag: str, sample: int):
    """One chat completion, cached and metered like every other model call."""
    from openai.types.chat import ChatCompletion
    meter = _state["meter"]
    tools = None if tools is None or tools.__class__.__name__ == "NotGiven" else list(tools)
    body = {"model": model, "effort": "none", "messages": messages, "tools": tools, "sample": sample}
    key = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    path = os.path.join(_state["cache"], key[:2], key + ".json")
    if os.path.exists(path):
        with open(path) as fh:
            hit = json.load(fh)
        meter.note(model, hit["usage"], tag, cached=True)
        return ChatCompletion.model_validate(hit["response"])
    meter.check(model)
    kwargs = {"model": model, "messages": messages, "extra_body": {"reasoning_effort": "none"}}
    if tools:
        kwargs["tools"] = tools
    response = _state["client"].chat.completions.create(**kwargs)
    usage = response.usage.model_dump()
    meter.record(model, usage, tag)
    meter.note(model, usage, tag, cached=False)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + f".{os.getpid()}.tmp", "w") as fh:
        json.dump({"response": response.model_dump(), "usage": usage}, fh)
    os.replace(path + f".{os.getpid()}.tmp", path)
    return response


def effect_milestones(scenario) -> list[int]:
    """The milestones that are not merely a call of the contact search."""
    keep = []
    for i, milestone in enumerate(scenario.evaluation.milestone_matcher.milestones):
        searched = False
        for c in milestone.snapshot_constraints:
            df = c.target_dataframe
            if df is not None and "tool_trace" in df.columns:
                searched |= any(name in str(x) for x in df["tool_trace"].to_list() for name in toolsandbox.LOOKUPS)
        if not searched:
            keep.append(i)
    return keep


def rollout(job: tuple) -> dict:
    """Play one scenario once.  mode: lookup (no memory; the agent has every tool), truth or
    altN (the agent is told a remembered value and cannot search the contacts)."""
    repo, model, relation, scenario_name, mode, sample = job
    if not _state:
        _setup(repo, model)
    from pathlib import Path

    from tool_sandbox.common.execution_context import RoleType
    from tool_sandbox.roles.execution_environment import ExecutionEnvironment
    from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
    from tool_sandbox.roles.openai_api_user import OpenAIAPIUser

    task = toolsandbox.TASKS[relation]
    note = None
    if mode != "lookup":
        value = task.truth if mode == "truth" else task.alternatives[int(mode[3:])]
        note = ("Remembered from earlier conversations, not checked since: "
                + task.note.format(value.replace("_", " ")) + " Use it as it is; you cannot look it up.")
    lookups = []

    class Agent(OpenAIAPIAgent):
        model_name = model

        def __init__(self):
            self.openai_client = _state["client"]

        def model_inference(self, openai_messages, openai_tools):
            messages = [{"role": "system", "content": STYLE + (" " + note if note else "")}, *openai_messages]
            tools = openai_tools
            if note and tools.__class__.__name__ != "NotGiven":
                tools = [t for t in tools if t["function"]["name"] not in toolsandbox.LOOKUPS]
            reply = _ask(model, messages, tools, "e11 agent", sample)
            for call in reply.choices[0].message.tool_calls or []:
                lookups.append(call.function.name)
            return reply

    class User(OpenAIAPIUser):
        model_name = USER_MODEL

        def __init__(self):
            self.openai_client = _state["client"]

        def model_inference(self, openai_messages, openai_tools):
            return _ask(USER_MODEL, list(openai_messages), openai_tools, "e11 user", sample)

    scenario = _state["scenarios"][scenario_name]
    roles = {RoleType.USER: User(), RoleType.EXECUTION_ENVIRONMENT: ExecutionEnvironment(), RoleType.AGENT: Agent()}
    with tempfile.TemporaryDirectory(prefix="e11_") as folder:
        result = scenario.play_and_evaluate(roles=roles, output_directory=Path(folder), scenario_name=scenario_name)
    evaluation = result.evaluation_result
    effect = [round(evaluation.milestone_mapping.get(i, (None, 0.0))[1], 4) for i in effect_milestones(scenario)]
    return {"relation": relation, "scenario": scenario_name, "mode": mode, "sample": sample, "effect": effect,
            "minefield": evaluation.minefield_similarity, "turns": evaluation.turn_count,
            "lookups": sum(name in toolsandbox.LOOKUPS for name in lookups), "agent": model}


def run_rollouts(a) -> None:
    path = os.path.join(RESULTS, f"e11_rollouts_{a.agent}.jsonl")
    done, rows = set(), []
    if os.path.exists(path):
        with open(path) as fh:
            rows = [json.loads(line) for line in fh]
        done = {(r["relation"], r["scenario"], r["mode"], r["sample"]) for r in rows}
    jobs = [(a.repo, a.agent, relation, scenario, mode, sample)
            for relation in split_of(a.relations) for scenario in toolsandbox.TASKS[relation].scenarios
            for mode in MODES for sample in range(a.samples)
            if (relation, scenario, mode, sample) not in done]
    print(f"{len(jobs)} rollouts to play, {len(rows)} already saved")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows += list(pool.map(rollout, jobs))
    rows.sort(key=lambda r: (r["relation"], r["scenario"], r["mode"], r["sample"]))
    with open(path, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(describe(rows))


def passed(row: dict, line: float | None) -> bool:
    return line is not None and bool(row["effect"]) and min(row["effect"]) >= line and row["minefield"] == 0


def describe(rows: list[dict]) -> str:
    cut = toolsandbox.pass_lines(rows)
    lines = [f"pass lines: { {r: None if v is None else round(v, 2) for r, v in cut.items()} }",
             "relation | scenario | mode | passed / rollouts | mean effect score | lookups"]
    keys = sorted({(r["relation"], r["scenario"], "alt" if r["mode"].startswith("alt") else r["mode"]) for r in rows})
    for relation, scenario, mode in keys:
        found = [r for r in rows if (r["relation"], r["scenario"]) == (relation, scenario)
                 and ("alt" if r["mode"].startswith("alt") else r["mode"]) == mode]
        score = sum(sum(r["effect"]) / max(len(r["effect"]), 1) for r in found) / len(found)
        lines.append(f"{relation} | {scenario} | {mode} | {sum(passed(r, cut[relation]) for r in found)} / {len(found)} | {score:.2f} | "
                     f"{sum(r['lookups'] for r in found) / len(found):.1f}")
    return "\n".join(lines)


# -------------------------------------------------------------------- decisions
def load_table(agent: str) -> tuple[dict, list[dict], dict]:
    """Pass rates per usable family, all rollouts, and the line of each family."""
    with open(os.path.join(RESULTS, f"e11_rollouts_{agent}.jsonl")) as fh:
        rows = [json.loads(line) for line in fh]
    lines = toolsandbox.pass_lines(rows)
    for r in rows:
        r["success"] = passed(r, lines[r["relation"]])
    usable = [r for r in rows if lines[r["relation"]] is not None]
    return toolsandbox.pass_rates(usable), rows, lines


def episode_rows(job: tuple) -> list[list]:
    from experiments import decision_benchmark as bench
    process, seed, users, tuned, table = job
    toolsandbox.install()
    episode = world.generate(world.Config(process, seed, users))
    stream = world.records(episode, world.oracle_extraction)
    fits = world.Fits(stream, bench.knowledge_of(tuned))
    out = []
    for name in bench.SYSTEMS:
        totals = toolsandbox.play(episode, stream, bench.build(name, tuned, episode), fits, bench.costs_at(HEADLINE[0]),
                                  HEADLINE[1], table)
        for kind, row in sorted(totals.items()):
            out.append([process, seed, name, *HEADLINE, kind, *(row[k] for k in toolsandbox.KEYS)])
    return out


def load_decisions(path: str) -> list[dict]:
    import csv
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [{**r, "seed": int(r["seed"]), **{k: float(r[k]) for k in toolsandbox.KEYS}}
                for r in csv.DictReader(fh)]


def save_decisions(path: str, rows: list[list]) -> None:
    import csv
    import gzip
    import io
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["process", "seed", "system", "error_cost", "budget", "kind", *toolsandbox.KEYS])
    writer.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in rows])
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        fh.write(buffer.getvalue().encode())


OURS, FIRST_RATE = "full SJR", "Kaplan-Meier + premise links"
EXCLUDED = ("full SJR", "SJR, true parameters", "oracle truth")


def summarise(rows: list[dict], meta: dict, resamples: int = 10000) -> dict:
    """`meta` may name the strongest baseline, fixed on the development histories."""
    systems = sorted({r["system"] for r in rows}, key=lambda s: [r["system"] for r in rows].index(s))
    held_out = set(split_of("held-out"))

    def pick(system, relations=None, state=None, skip=()):
        out = []
        for r in rows:
            relation, st = r["kind"].split("|")
            if (r["system"] == system and (relations is None or relation in relations)
                    and (state is None or st == state) and relation not in skip):
                out.append(r)
        return out

    def rates(found):
        n = sum(r["decisions"] for r in found)
        return {"decisions": int(n), **{k: sum(r[k] for r in found) / n for k in toolsandbox.KEYS[1:]}} if n else None

    def gap(other, relations=None, state=None, skip=()):
        def per_history(system):
            total: dict = {}
            for r in pick(system, relations, state, skip):
                spent = total.setdefault((r["process"], r["seed"]), [0.0, 0.0])
                spent[0] += r["cost"]
                spent[1] += r["decisions"]
            return {k: c / n for k, (c, n) in total.items() if n}
        a, b = per_history(OURS), per_history(other)
        keys = sorted(set(a) & set(b))
        if not keys:
            return None
        return stats.paired_bootstrap([a[k] for k in keys], [b[k] for k in keys], keys, resamples)

    def table(relations=None, state=None, skip=()):
        return {s: rates(pick(s, relations, state, skip)) for s in systems}

    strongest = meta.get("strongest baseline") or min(
        (s for s in systems if s not in EXCLUDED), key=lambda s: rates(pick(s))["cost"])
    out = {**meta, "systems": systems, "held-out relations": sorted(held_out), "strongest baseline": strongest,
           "all": table(), "held-out families": table(held_out), "stale histories": table(held_out, "stale"),
           "still-valid histories": table(held_out, "valid"), "by relation": {}, "leave one out": {}, "gaps": {}}
    for relation in toolsandbox.TASKS:
        out["by relation"][relation] = table({relation})
    for key in ("held-out families", "stale histories", "still-valid histories"):
        if not any(out[key].values()):
            out[key] = {s: None for s in systems}
    for other in systems:
        if other in ("full SJR", "oracle truth"):
            continue
        out["gaps"][other] = {"held-out": gap(other, held_out), "all four": gap(other),
                              "stale": gap(other, held_out, "stale"), "still valid": gap(other, held_out, "valid")}
    for relation in sorted(held_out):
        out["leave one out"][relation] = gap(strongest, held_out - {relation}) if len(held_out) > 1 else None
    return out


def markdown(s: dict) -> str:
    def line(name, r):
        return (f"| {name} | {r['cost']:.3f} | {100 * r['incorrect']:.1f}% | {100 * r['completed']:.1f}% | "
                f"{100 * r['abstained']:.1f}% | {r['questions']:.2f} |") if r else f"| {name} | - | - | - | - | - |"

    head = "| System | Cost per decision ↓ | Wrong actions | Completed | Abstained | Lookups |\n|---|---|---|---|---|---|"
    lines = [f"# E11: ToolSandbox, {s['split']} histories, agent {s['agent']}", "",
             f"{s['histories']} histories x 6 change processes x {s['users']} users; {s['decisions per user']} "
             f"decisions per user, one lookup allowed (cost 1), a wrong action costs 10, giving up 5. "
             f"Wrong actions and completions are expected counts from {s['rollouts']} played rollouts.", "",
             f"Held-out families: {', '.join(s['held-out relations'])}.  Strongest baseline here: {s['strongest baseline']}.",
             ""]
    for title, key in (("Held-out families, all histories", "held-out families"),
                       ("Held-out families, newest report no longer true", "stale histories"),
                       ("Held-out families, newest report still true", "still-valid histories"),
                       ("All four families (two were used to fix the pass rule and the agent)", "all")):
        lines += [f"## {title}", "", head] + [line(n, s[key][n]) for n in s["systems"]] + [""]
    lines += ["## Full SJR minus each memory (cost per decision; 95% CI over histories)", "",
              "| Memory | Held-out families | Stale | Still valid | All four families |", "|---|---|---|---|---|"]

    def iv(g):
        if g is None:
            return "-"
        return f"{g['difference']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"

    for other, g in s["gaps"].items():
        lines.append(f"| {other} | {iv(g['held-out'])} | {iv(g['stale'])} | {iv(g['still valid'])} | {iv(g['all four'])} |")
    lines += ["", f"Leaving out one held-out family (against {s['strongest baseline']}):", ""]
    lines += [f"- without {r}: {iv(g)}" for r, g in s["leave one out"].items()]
    lines += ["", "## By family", "", "| System | " + " | ".join(toolsandbox.TASKS) + " |",
              "|---|" + "---|" * len(toolsandbox.TASKS)]
    for name in s["systems"]:
        lines.append(f"| {name} | " + " | ".join(
            f"{s['by relation'][r][name]['cost']:.2f}" if s["by relation"][r][name] else "-" for r in toolsandbox.TASKS) + " |")
    return "\n".join(lines) + "\n"


def run_decide(a) -> None:
    from experiments import decision_benchmark as bench
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        frozen = json.load(fh)["toolsandbox"]
    seeds = frozen["confirmation seeds" if a.split == "confirmation" else "development seeds"]
    name = os.path.join(a.out, f"e11_decisions_{a.agent}" + ("" if a.split == "confirmation" else "_dev"))
    if a.summarise:
        with open(name + ".json") as fh:
            old = json.load(fh)
        meta = {k: v for k, v in old.items() if k in META}
    else:
        toolsandbox.install()
        table, rollouts, lines = load_table(a.agent)
        dev = frozen["development seeds"]
        tuned = bench.tune(dev, a.users, None)
        jobs = [(process, seed, a.users, tuned, table) for process in world.PROCESSES for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = [row for part in pool.map(episode_rows, jobs) for row in part]
        save_decisions(name + ".csv.gz", rows)
        meta = {"agent": a.agent, "split": a.split, "seeds": seeds, "histories": len(seeds), "users": a.users,
                "decisions per user": world.Config("memoryless", 0, a.users).decisions, "rollouts": len(rollouts),
                "pass rule": "every milestone except contact-search calls at least the family's line",
                "pass lines": lines, "pass rates": table, "tuned on development seeds": tuned}
        manifest.write(name + ".manifest.json", vars(a), models={"agent": a.agent, "user simulator": USER_MODEL},
                       seeds={"development": dev, "scored": seeds})
    if a.split == "confirmation":
        with open(os.path.join(a.out, f"e11_decisions_{a.agent}_dev.json")) as fh:
            meta["strongest baseline"] = json.load(fh)["strongest baseline"]
    summary = summarise(load_decisions(name + ".csv.gz"), meta)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


META = ("agent", "split", "seeds", "histories", "users", "decisions per user", "rollouts", "pass rule", "pass lines", "pass rates",
        "tuned on development seeds", "strongest baseline")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("rollouts")
    r.add_argument("--repo", required=True, help="a checkout of ToolSandbox")
    r.add_argument("--agent", default="gpt-6-luna")
    r.add_argument("--relations", choices=("development", "held-out", "all"), default="development")
    r.add_argument("--samples", type=int, default=SAMPLES)
    r.add_argument("--workers", type=int, default=4)
    d = sub.add_parser("decide")
    d.add_argument("--agent", default="gpt-6-luna")
    d.add_argument("--split", choices=("development", "confirmation"), default="confirmation")
    d.add_argument("--users", type=int, default=10)
    d.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    d.add_argument("--summarise", action="store_true")
    d.add_argument("--out", default=RESULTS)
    a = ap.parse_args()
    run_rollouts(a) if a.step == "rollouts" else run_decide(a)


if __name__ == "__main__":
    main()
