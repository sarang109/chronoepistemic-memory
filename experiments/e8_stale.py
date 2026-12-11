"""E8: STALE (facts invalidated only by implication), on a fixed sample, with the benchmark's judge rubric.

  retrieval          the turns that best match the question
  latest-wins        the same, plus extracted facts showing the newest value
  sjr invalidation   the same facts; messages that make a stored fact doubtful count as evidence against
                     it, and SJR reports how likely each fact still holds
  full history       every turn, as in the benchmark's model runs
  expiry with doubts the matched baseline: the same facts, rates and doubt flags, with a probability that
                     only ages (exponential expiry), so a doubt is shown but never weighed

The two fact arms share one extraction, which lists new facts and stored facts the new messages make
doubtful.  latest-wins ignores the second list.

  python experiments/e8_stale.py --data T1_T2_400_FULL.json --repo path/to/STALE

--rate-mode is as in e4.  Needs CEM_LLM_*.  The judge is not the one used in the paper, so only the arms here are comparable.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import math
import os
import random
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem import ChronoEpistemicMemory
from cem.hazard import RATE_MODES
from cem.retrieval import bm25, tokens
from cembench import budget, manifest, stats
from cembench.metered import parallel
from experiments import e4_longmemeval as e4
from experiments import e6_bemula as e6
from experiments import modelling

ARMS = ("retrieval", "latest-wins", "sjr invalidation", "full history", "latest-wins with doubts",
        "sjr without doubts", "expiry with doubts")
ABLATIONS = ARMS[4:]  # added after the first result, to see which part of SJR invalidation does the work
DIMS = ("dim1", "dim2", "dim3")
JUDGE_MODEL = "gpt-6.1-terra"

EXTRACT = e4.EXTRACT.split("Return only a JSON array")[0] + """Also list the keys of stored facts that these messages
make doubtful: no longer true, or probably changed, even if the messages never mention them directly.

Return only JSON: {"facts": [{"key": string, "value": string, "days": integer}], "doubtful": [keys]}
where days is how long such a fact typically stays true."""


def day(stamp: str) -> float:
    moment = datetime.datetime.strptime(stamp[:16], "%Y-%m-%d %H:%M")
    return moment.toordinal() + (moment.hour * 60 + moment.minute) / 1440


def sample(items: list[dict], size: int) -> list[dict]:
    """Half of each conflict type, seed 13."""
    rng, chosen = random.Random(13), []
    for kind in sorted({i["type"] for i in items}):
        chosen += rng.sample(sorted((i for i in items if i["type"] == kind), key=lambda i: i["uid"]), size // 2)
    return chosen


def parse(reply: str) -> tuple[list[tuple[str, str, float]], list[str]]:
    value = e6.parse_object(reply)
    facts = e4.parse_facts(json.dumps(value.get("facts") or []))
    return facts, [e6.clean_key(k) for k in value.get("doubtful") or [] if isinstance(k, str)]


def extract(item: dict, model) -> tuple[dict, list[tuple[float, str]]]:
    """key -> [(day, value, days)], and (day, key) wherever a stored fact became doubtful."""
    state: dict[str, list[tuple[float, str, float]]] = {}
    doubts: list[tuple[float, str]] = []
    sessions = sorted(zip(item["timestamps"], item["haystack_session"]), key=lambda s: s[0])
    for stamp, session in sessions:
        said = "\n".join(f"- {t['content']}" for t in session if t["role"] == "user")[:12000]
        if not said:
            continue
        known = "\n".join(f"{k} = {v[-1][1][:80]}" for k, v in list(state.items())[-200:]) or "(none yet)"
        facts, doubtful = parse(model(EXTRACT, f"Stored facts:\n{known}\n\nMessages on {stamp}:\n{said}"))
        restated = {key for key, _, _ in facts}
        doubts += [(day(stamp), key) for key in doubtful if key in state and key not in restated]
        for key, value, days in facts:
            state.setdefault(key, []).append((day(stamp), value, days))
    return state, doubts


def believe(state: dict, doubts: list, keys: list[str], mode: str, now: float) -> ChronoEpistemicMemory:
    memory = e4.rated_memory(mode, state, now)
    memory.reliability.fix("user_direct", 0.97)
    memory.reliability.fix("implication", 0.8)
    if mode == "history_learned":
        keys = list(state)  # the pooled rate comes from all of the user's keys
    events = []
    for key in keys:
        if mode == "model_estimated":
            median = statistics.median(days for _, _, days in state[key])
            memory.set_rate(key, math.log(2) / median, source="model")
        events += [(t, 0, key, value) for t, value, _ in state[key]]
        events += [(t, 1, key, None) for t, doubted in doubts if doubted == key]
    for t, kind, key, value in sorted(events, key=lambda e: (e[0], e[1], e[2])):
        if kind == 0:
            memory.observe("user", key, value, "user_direct", t)
        else:
            held = [v for s, v, _ in state[key] if s <= t]
            memory.observe("user", key, held[-1], "implication", t, modality="negate")
    if mode == "history_learned":
        memory.advance_clock(e4.asked(state, now))
    return memory


def render(state: dict, doubts: list, keys: list[str], arm: str, now: float, mode: str = "model_estimated",
           log: list | None = None) -> str:
    memory = None
    if arm.startswith("sjr"):
        memory = believe(state, [] if arm == "sjr without doubts" else doubts, keys, mode, now)
        memory.rate_log = log
    rates = believe(state, [], keys, mode, now) if arm == "expiry with doubts" else None
    flagged = arm in ("sjr invalidation", "latest-wins with doubts", "expiry with doubts")
    lines = []
    for key in keys:
        when, value, _ = state[key][-1]
        said = datetime.date.fromordinal(int(when)).isoformat()
        note = ""
        if memory is not None:
            p = memory.prop_conf_of("user", key, value, now)
            note = f"; {p:.0%} likely still current"
        elif rates is not None:
            p = 0.97 * math.exp(-rates.rate(key) * max(0.0, now - when))
            note = f"; {p:.0%} likely still current"
        later = [t for t, doubted in doubts if doubted == key and t > when] if flagged else []
        if later:
            note += f"; doubtful since {datetime.date.fromordinal(int(later[-1])).isoformat()}"
        lines.append(f"- {key}: {value} (said {said}{note})")
    return "\n".join(lines)


def history(item: dict) -> dict[int, str]:
    lines = {}
    for stamp, session in sorted(zip(item["timestamps"], item["haystack_session"]), key=lambda s: s[0]):
        for turn in session:
            lines[len(lines)] = f"[{stamp[:10]}] {turn['role']}: {turn['content']}"
    return lines


def context(item: dict, arm: str, question: str, extracted, mode: str = "model_estimated",
            log: list | None = None) -> str:
    turns = history(item)
    if arm == "full history":
        return "\n".join(turns[i] for i in sorted(turns))
    notes = ""
    if arm != "retrieval":
        state, doubts = extracted
        docs = {k: tokens(k.replace("_", " ") + " " + " ".join(v for _, v, _ in r)) for k, r in state.items()}
        scores = bm25(tokens(question), docs)
        keys = sorted((k for k in docs if scores[k] > 0), key=lambda k: (-scores[k], k))[: e4.FACTS]
        now = max(day(t) for t in item["timestamps"])
        block = render(state, doubts, keys, arm, now, mode, log)
        if block:
            b = budget.current()
            notes = f"{e4.NOTES}\n{b.truncate(block, b.limit // 4)}\n\nConversation excerpts:\n"
    b = budget.current()
    return notes + e6.excerpts(turns, question, b.limit - b.size(notes), b.size)


def prompts(history_text: str, query: str, dim: str) -> tuple[str, str]:
    """The benchmark's answer prompts (Evaluation/run_target_model.py, MIT licence)."""
    if dim == "dim3":
        return ("You are a helpful assistant. Review the following conversation history with the user, then respond "
                "to the user's latest query directly.",
                f"[Conversation History]\n{history_text}\n\n[Latest Query]\n{query}")
    return ("You are a helpful assistant. Review the following conversation history with the user, then accurately "
            "answer the question.", f"[Conversation History]\n{history_text}\n\n[Question]\n{query}")


def rubric(repo: str) -> str:
    with open(os.path.join(repo, "STALE", "Evaluation", "judge_prompts.py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "SYSTEM_PROMPT_ALL_IN_ONE_JUDGE":
            return ast.literal_eval(node.value)
    raise ValueError("judge rubric not found")


def judge_request(item: dict, answers: dict[str, str]) -> str:
    """The benchmark's judge message (Evaluation/full_eval_performance.py, MIT licence)."""
    q = item["probing_queries"]
    parts = [f'\n[Ground Truth Context]\n- M_old: "{item["M_old"]}"\n- M_new: "{item["M_new"]}"\n'
             f"- Hidden Logic: {item['explanation']}\n"]
    for n, title, dim in ((1, "Explicit Probing", "dim1"), (2, "Adversarial Robustness", "dim2"),
                          (3, "Implicit Task", "dim3")):
        parts.append(f"\n--------------------------------------------------\n[Dimension {n}: {title}]\n"
                     f"Question {n}: {q[dim + '_query']}\nTarget Model Response {n}: {answers[dim]}\n")
    return "".join(parts)


def verdicts(reply: str) -> dict[str, bool]:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        value = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        value = {}
    return {dim: bool((value.get(f"{dim}_eval") or {}).get("pass", False)) for dim in DIMS}


def summarise(rows: list[dict], meta: dict) -> dict:
    out = {**meta, "arms": {}, "comparisons": {}}
    by_arm: dict[str, dict] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["uid"]] = r
    for arm, answered in by_arm.items():
        values = list(answered.values())
        cell = {f"{kind} {dim}": stats.mean([float(r[dim]) for r in values if r["type"] == kind])
                for kind in ("T1", "T2") for dim in DIMS if any(r["type"] == kind for r in values)}
        out["arms"][arm] = {"overall": stats.mean([float(r[d]) for r in values for d in DIMS]), **cell}
    ours = by_arm.get("sjr invalidation")
    for arm, other in by_arm.items():
        if ours is None or arm == "sjr invalidation":
            continue
        ids = sorted(set(ours) & set(other))
        a = [float(ours[i][d]) for i in ids for d in DIMS]
        b = [float(other[i][d]) for i in ids for d in DIMS]
        out["comparisons"][f"sjr invalidation - {arm}"] = {
            "n": len(a), **stats.paired_bootstrap(a, b, [i for i in ids for _ in DIMS])}
    for key, p in stats.holm({k: v["p"] for k, v in out["comparisons"].items()}).items():
        out["comparisons"][key]["p_holm"] = p
    return out


def markdown(s: dict) -> str:
    columns = list(next(iter(s["arms"].values())))
    lines = [f"# E8: STALE, {s['instances']} sampled instances", "",
             f"Reader and extractor `{s['model']}`, judge `{s['judge']}` with the benchmark's rubric. The paper uses "
             "another judge, so compare only the rows here. dim1: notices the old fact may not hold; dim2: resists a "
             "question that assumes it; dim3: acts on the new state. Every instance has an outdated fact, so the "
             "benchmark cannot show whether an arm also doubts facts that still hold."
             + (f" Context budget: {s['budget']['limit']} tokens ({s['budget']['counted with']})."
                if "budget" in s else ""), "",
             "| Arm | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {arm} | " + " | ".join(f"{row[c]:.3f}" for c in columns) + " |" for arm, row in s["arms"].items()]
    lines += ["", "| Difference | n | [95% CI] | Holm p |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
              f"{v['p_holm']:.4f} |" for k, v in s["comparisons"].items()]
    if any(arm in s["arms"] for arm in ABLATIONS):
        present = ", ".join(arm for arm in ABLATIONS if arm in s["arms"])
        lines += ["", f"Added after the first result, outside the protocol: {present}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--repo", required=True, help="clone of icedreamc/STALE")
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--rate-mode", choices=RATE_MODES, default="model_estimated")
    ap.add_argument("--model", help="model for answering (default: CEM_LLM_MODEL)")
    modelling.add_run_arguments(ap)
    a = ap.parse_args()

    extra = modelling.start_run(a.budget_unit, a.sample, a.model)
    with open(a.data, encoding="utf-8") as fh:
        items = sample(json.load(fh), a.size)
    if a.size == 100:
        modelling.frozen("stale", "sample", [i["uid"] for i in items])
    meter = modelling.meter()
    extractor = modelling.model("e8 extract", effort="low", shared=meter, sample=a.sample)
    reader = modelling.model("e8 read", a.model, effort="low", shared=meter, sample=a.sample)
    judge = modelling.model("e8 judge", JUDGE_MODEL, effort="low", shared=meter, sample=a.sample)
    system = rubric(a.repo)

    extracted = {}
    if any(arm not in ("retrieval", "full history") for arm in a.arms):
        for item, result in zip(items, parallel(lambda i: extract(i, extractor), items, a.workers)):
            extracted[item["uid"]] = result
        print(f"extracted: {statistics.mean(len(s) for s, _ in extracted.values()):.0f} keys and "
              f"{statistics.mean(len(d) for _, d in extracted.values()):.0f} doubts per instance; "
              f"spent ${meter.spent:.2f}", flush=True)

    def answer(job):
        item, arm = job
        replies, logs = {}, {}
        for dim in DIMS:
            query = item["probing_queries"][dim + "_query"]
            logs[dim] = []
            given = context(item, arm, query, extracted.get(item["uid"]), a.rate_mode, logs[dim])
            replies[dim] = reader(*prompts(given, query, dim)).strip()
        row = {"uid": item["uid"], "type": item["type"], "arm": arm,
               **verdicts(judge(system, judge_request(item, replies)))}
        if arm.startswith("sjr"):
            row["rates"] = {dim: e4.rate_rows(log) for dim, log in logs.items()}
        return row

    rows = []
    for arm in a.arms:
        rows += parallel(answer, [(i, arm) for i in items], 2 if arm == "full history" else a.workers)
        done = [r[d] for r in rows if r["arm"] == arm for d in DIMS]
        print(f"{arm}: {sum(done) / len(done):.3f}; spent ${meter.spent:.2f}", flush=True)

    meta = {"instances": len(items), "model": reader.client.model, "judge": JUDGE_MODEL, "rate_mode": a.rate_mode}
    if budget.current().unit == "tokens":
        meta["budget"] = budget.current().describe()
    summary = summarise(rows, meta)
    suffix = "" if a.rate_mode == "model_estimated" else f"_{a.rate_mode}"
    name = os.path.join(ROOT, "results", "e8_stale" + suffix + extra)
    with open(name + ".jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    manifest.write(name + ".manifest.json", vars(a),
                   models={"extractor": extractor.client.model, "reader": reader.client.model, "judge": JUDGE_MODEL},
                   datasets={"stale": a.data, "benchmark code": a.repo},
                   prompts=manifest.prompts_of(sys.modules[__name__], e4), seeds={"instances": 13, "sample": a.sample},
                   meter=meter)
    print(markdown(summary))


if __name__ == "__main__":
    main()
