"""Decisions on facts that ToolSandbox tasks need, with outcomes taken from played tasks.

ToolSandbox (Lu et al., Apple, 2024) supplies the tasks, the tools and the scoring.
Four of its tasks need one fact about a contact that a memory could hold: a phone
number, the name of the boss, the relationship of a number.  Here each such fact
is a slot in the decision benchmark's world (`cembench.decisions`), with the
world's histories of dated, unreliable reports, and the decision to act on the
remembered value, look it up, or give up is made by the same memories and the same
rule as there.  What differs is what happens next: instead of a simulated right or
wrong, the outcome of acting on a value, or of looking it up first, is the measured
share of ToolSandbox rollouts that pass, played by a language model.

The histories are ours.  ToolSandbox has no histories; a task is the same whether
the remembered value is stale or not.  So this checks what the agent and the task
do with a right or a wrong remembered value, and nothing about whether real
histories look like these.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from cem.policy import Costs, terminal

from . import decisions as world

HOMER, FREDRIK = "+10000000000", "+12453344098"


@dataclass(frozen=True)
class Task:
    family: str
    scenarios: tuple[str, ...]  # ToolSandbox scenarios that need the fact
    truth: str  # the value in the sandbox's contact book
    alternatives: tuple[str, ...]  # wrong values the agent is given in rollouts
    note: str  # how a remembered value is put to the agent; {} is the value


# Chosen before any rollout: the scenarios of ToolSandbox that run without an outside key,
# have one contact fact that a search of the contacts would give, and whose scoring
# checks what the agent did with it.
TASKS = {
    "homer_phone": Task("phone number by name", ("search_phone_number_with_name",), HOMER,
                        ("+14155550101", "+14155550102", "+16505550103"),
                        "Homer S's phone number is {}."),
    "homer_relationship": Task("relationship by number", ("search_relationship_with_phone_number",), "boss",
                               ("friend", "colleague", "mentor"),
                               f"{HOMER} is the user's {{}}."),
    "boss": Task("name by relationship", ("search_name_with_relationship",), "Homer_S",
                 ("Tomas_Haake", "John_Petrucci", "Marge_B"), "The user's boss is {}."),
    "fredrik_phone": Task("message to a contact",
                          ("send_message_with_contact_content_cellular_off",
                           "send_message_with_contact_content_cellular_off_alt"), FREDRIK,
                          ("+14155550201", "+14155550202", "+16505550203"),
                          "Fredrik Thordendal's phone number is {}."),
}
LOOKUPS = ("search_contacts",)  # what a verification lookup is, in the agent's tools

# relation: (mean days a value holds, mean days between mentions, values)
RELATIONS = {
    "employer": world.RELATIONS["employer"],
    "boss": (350.0, 30.0, "Homer_S Tomas_Haake John_Petrucci Fredrik_Thordendal Marge_B Ned_F Moe_S Lenny_L"),
    "homer_phone": (700.0, 50.0, f"{HOMER} +14155550101 +14155550102 +16505550103 +12125550104 +13105550105"),
    "fredrik_phone": (700.0, 50.0, f"{FREDRIK} +14155550201 +14155550202 +16505550203 +12125550204 +13105550205"),
    "homer_relationship": (600.0, 60.0, "boss friend colleague mentor client neighbor"),
}
DEPENDS = {"boss": ("employer", 0.9)}  # a new employer brings a new boss; the contacts' numbers depend on nothing
ANNOUNCED = {"employer": 0.7}
PHRASES = {
    "employer": world.PHRASES["employer"],
    "boss": ("My boss is {}.", "I report to {}.", "{} signs off my leave."),
    "homer_phone": ("Homer S's number is {}.", "You can reach Homer on {}.", "Homer's cell: {}."),
    "fredrik_phone": ("Fredrik's number is {}.", "You can reach Fredrik on {}.", "Fredrik's cell: {}."),
    "homer_relationship": ("Homer is my {}.", "Homer S is my {}.", "These days Homer is my {}."),
    "purchase": world.PHRASES["purchase"],
}
DECIDED = tuple(r for r in TASKS)
_original = {"generate": world.generate, "premises": world.CONCLUSION_PREMISES}
_saved: dict | None = None


def install() -> None:
    """Make `cembench.decisions` generate this world.  Done once, in the process that
    runs the experiment; the published decision benchmark is unaffected."""
    global _saved
    if _saved is None:
        _saved = {name: dict(getattr(world, name)) for name in ("RELATIONS", "DEPENDS", "ANNOUNCED", "PHRASES")}
    for name, new in (("RELATIONS", RELATIONS), ("DEPENDS", DEPENDS), ("ANNOUNCED", ANNOUNCED),
                      ("PHRASES", PHRASES)):
        table = getattr(world, name)
        table.clear()
        table.update(new)
    world.CONCLUSION_PREMISES = ("employer",)
    world.generate = generate


def uninstall() -> None:
    global _saved
    if _saved is None:
        return
    for name, old in _saved.items():
        table = getattr(world, name)
        table.clear()
        table.update(old)
    world.CONCLUSION_PREMISES = _original["premises"]
    world.generate = _original["generate"]
    _saved = None


def generate(config: world.Config) -> world.Episode:
    """The decision benchmark's world with its decisions replaced by one fact each,
    drawn evenly over the slots that ToolSandbox tasks need."""
    episode = _original["generate"](config)
    rng = random.Random(f"toolsandbox/{config.process}/{config.seed}")
    events = [e for e in episode.events if e["type"] != "decision"]
    for user in sorted({e["user"] for e in events}):
        for _ in range(config.decisions):
            t = rng.uniform(config.warmup, config.horizon)
            task = {"kind": "single", "relations": [rng.choice(DECIDED)]}
            events.append({"t": t, "type": "decision", "user": user, "task": task})
    order = {"report": 0, "purchase": 1, "conclude": 2, "decision": 3}
    events.sort(key=lambda e: (e["t"], order[e["type"]]))
    episode.events = events
    return episode


# ------------------------------------------------------------------- outcomes
def pass_rates(rollouts: list[dict]) -> dict[str, dict[str, float]]:
    """relation -> {"lookup": share of rollouts that pass when the agent looks the fact
    up itself, "truth": when it is given the right value, "alt": when it is given a
    wrong one}.  Averaged over a task's scenarios, and over the wrong values."""
    seen: dict[tuple[str, str, str], list[float]] = {}
    for r in rollouts:
        mode = "alt" if r["mode"].startswith("alt") else r["mode"]
        seen.setdefault((r["relation"], r["scenario"], mode), []).append(float(r["success"]))
    out: dict[str, dict[str, float]] = {}
    for relation in {k[0] for k in seen}:
        out[relation] = {}
        for mode in ("lookup", "truth", "alt"):
            per_scenario = [sum(v) / len(v) for (rel, _, m), v in seen.items() if rel == relation and m == mode]
            if not per_scenario:
                raise ValueError(f"no rollouts of {relation!r} in mode {mode!r}")
            out[relation][mode] = sum(per_scenario) / len(per_scenario)
    return out


def pass_lines(rollouts: list[dict], gap: float = 0.05) -> dict[str, float | None]:
    """The score a rollout must reach to pass, per family.  ToolSandbox scores text by
    similarity, so one cut-off does not suit every task: a wrong name can score 0.84 and
    a right message 0.9.  The line is halfway between the lower quartile of the scores of
    right values (looked up, or given right) and the highest score of a wrong value.
    None when the scorer cannot tell them apart (the quartile is not `gap` above the
    highest wrong score); such a family says nothing about a wrong action and is left out.
    Uses no memory results, only how the scorer treats right and wrong values."""
    out: dict[str, float | None] = {}
    for relation in sorted({r["relation"] for r in rollouts}):
        mine = [r for r in rollouts if r["relation"] == relation]
        right = sorted(min(r["effect"]) for r in mine if r["mode"] in ("lookup", "truth"))
        wrong = [min(r["effect"]) for r in mine if r["mode"].startswith("alt")]
        low, high = right[len(right) // 4], max(wrong)
        out[relation] = (low + high) / 2 if low > high + gap else None
    return out


KEYS = ("decisions", "incorrect", "completed", "abstained", "questions", "cost")
# how many decisions ended in each kind of outcome, before any pass rate prices it (not in the saved tables)
COUNTS = ("n_lookup", "n_truth", "n_alt")


def play(episode: world.Episode, stream: list[dict], system, fits: world.Fits, costs: Costs, budget: int,
         table: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Replay one episode through one system.  Totals per (relation, whether the newest
    report said something no longer true).  A lookup answers exactly, since it is a
    tool call on the contact book; the outcome of what follows is the pass rate in
    `table`, so wrong actions and completions are expected counts."""
    totals: dict[str, dict[str, float]] = {}
    newest: dict[tuple[str, str], tuple[float, str]] = {}
    next_fit = fits.every
    for e in stream:
        t, now = e["t"], e["at"]
        while now >= next_fit:
            system.refit(fits.at(next_fit), next_fit)
            next_fit += fits.every
        if e["type"] == "report":
            slot = (e["user"], e["relation"])
            if slot not in newest or t >= newest[slot][0]:
                newest[slot] = (t, e["value"])
            system.report(e["user"], e["relation"], e["value"], e["source"], t, now)
        elif e["type"] == "decision":
            task, user = e["task"], e["user"]
            relation = task["relations"][0]
            if relation not in table:  # a family whose tasks have not been played
                continue
            true_value = episode.value_at(user, relation, t)
            state = "valid" if newest.get((user, relation), (0.0, None))[1] == true_value else "stale"
            asked: set = set()
            while True:
                items = world.plan(system, task, user, t)
                if len(asked) >= budget:
                    break
                i = world.choose(system, task, user, t, items, costs, asked, 0.0)
                if i is None:
                    break
                item = items[i]
                asked.add((item.relation, item.value if item.fixed else None))
                system.verified(item, world.verifier(episode, item, [], t, 0.0, 0.0), t)
            action = terminal(system.validity(items, t), None, costs).action
            if items[0].value is None:
                action = "abstain"
            row = totals.setdefault(f"{relation}|{state}", dict.fromkeys(KEYS + COUNTS, 0.0))
            row["decisions"] += 1
            row["questions"] += len(asked)
            row["cost"] += costs.verify * len(asked)
            if action == "abstain":
                row["abstained"] += 1
                row["cost"] += costs.abstain
                continue
            rates = table[relation]
            right = items[0].value == true_value
            mode = "lookup" if asked and right else "truth" if right else "alt"
            row["n_" + mode] += 1
            passes = rates[mode]
            row["completed"] += passes
            row["incorrect"] += 1 - passes
            row["cost"] += costs.error * (1 - passes)
    return totals

