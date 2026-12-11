"""Decisions that can be checked: remember, then act, ask or abstain.

A user's life is simulated with a known truth at every moment: facts that rarely
change, facts that are updated and announced, facts that change silently because
another one did (a new employer brings a new manager), purchases, which add up
rather than replace each other, and reports from sources that are sometimes
wrong.  Decisions rest on one fact, on two, on a stored conclusion with two
alternative premises, or on a past purchase.  A system acts on the values it
believes, asks about one (within a budget), or abstains.

Facts change according to one of several processes, most of which are not the
constant-rate process the slot filter assumes.  Every system is judged by the
same rule (`cem.policy`): ask when the expected loss after the answer, plus the
cost of asking, is below the loss of deciding now.

A memory normally hears of things on the day they are said.  With `late`, a
share of reports and purchases arrives afterwards, still dated the day it was
said, so a change can be heard of after later news about it or about the facts
that depend on it.  Random delays rarely hide a change altogether, since a later
report gives it away.  With `stays`, a user also spends a few weeks at another
employer and another city and comes back; the facts that depend on these tend to
change both times, and everything said about the stay arrives only after the return.

The verifier is the one `cem.verifier` describes, over the same domain size the
systems assume.  A system prices a question by giving a copy of itself each
answer it might get, as likely as its own belief makes that answer.
"""
from __future__ import annotations

import bisect
import math
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from cem.extraction import RuleExtractor
from cem.hazard import fit_rates
from cem.ontology import normalise_relation
from cem.policy import Costs, Outcome, terminal, value_of_asking
from cem.verifier import ask_closed, ask_open, closed_answers, open_answers

from .planners import DEFAULT_RATE, DOMAIN, Item, Knowledge, Planner, survival_laws

PROCESSES = ("memoryless", "weibull", "periodic", "bursty", "reverting", "regime shift")
FAMILIES = ("exponential", "weibull", "kaplan-meier")

# relation: (mean days a value holds, mean days between mentions, values)
RELATIONS = {
    "home_city": (500.0, 40.0, "Oslo Austin Lima Pune Kyoto Porto Accra Quito Tartu Perth Busan Leeds"),
    "employer": (500.0, 40.0, "Acme Globex Initech Umbrella Hooli Vandelay Stark Wayne Tyrell Wonka"),
    "manager": (350.0, 30.0, "Dana Ines Wei Omar Priya Lars Noor Mateo Yuki Zara"),
    "current_project": (120.0, 20.0, "Atlas Borealis Comet Delta Ember Flux Gamma Helix Ion Juno"),
    "gym": (400.0, 45.0, "Ironworks Summit Pulse Apex Harbor Meridian Cobalt Northside"),
    "dietary_preference": (2500.0, 60.0, "vegetarian vegan pescatarian omnivore keto halal kosher paleo"),
}
# child: (parent, probability that a change of the parent changes the child)
DEPENDS = {"manager": ("employer", 0.9), "current_project": ("employer", 0.8), "gym": ("home_city", 0.7)}
ANNOUNCED = {"home_city": 0.7, "employer": 0.7}  # probability a change is mentioned within days
# source: (probability a report is true, share of mentions)
SOURCES = {"user_direct": (0.96, 0.55), "directory_tool": (0.99, 0.1), "colleague": (0.6, 0.2),
           "inferred": (0.75, 0.15)}
ITEMS = "bike kayak tent drone camera piano scooter projector".split()
PHRASES = {  # the last phrasing of each is one a pattern extractor is unlikely to know
    "home_city": ("I live in {}.", "I moved to {}.", "These days {} is where I call home."),
    "employer": ("I work at {}.", "I joined {}.", "My paychecks come from {} now."),
    "manager": ("My manager is {}.", "I report to {}.", "{} is the one who signs off my leave."),
    "current_project": ("I'm working on {}.", "My current project is {}.", "Most of my week goes into {}."),
    "gym": ("My gym is {}.", "I train at {}.", "You will find me lifting at {}."),
    "dietary_preference": ("I am {}.", "I eat {}.", "Keep it {} for me."),
    "purchase": ("I bought a {}.", "I just purchased a {}.", "Treated myself to a {}."),
}
CONCLUSION_PREMISES = ("employer", "current_project")  # a stored conclusion holds while either does
CLOSED = ("purchase", "conclusion")  # claims a check can only answer with yes or no
LATE_SHARE, LATE_DAYS = 0.25, 60.0     # the late-arrival condition: share delayed, mean delay
STAY_DAYS = (15.0, 45.0)               # how long a temporary change lasts
HEARD_AFTER = (5.0, 30.0)              # days after the return at which news of the stay arrives
AFTER_STAY = "after a late stay"       # decisions on a dependent fact not heard of since a stay


@dataclass
class Config:
    process: str = "memoryless"
    seed: int = 0
    users: int = 10
    horizon: float = 720.0
    warmup: float = 240.0
    decisions: int = 12  # per user
    stays: bool = False  # temporary changes that are heard of late


@dataclass
class Episode:
    config: Config
    events: list[dict] = field(default_factory=list)
    truth: dict[tuple[str, str], tuple[list[float], list[str]]] = field(default_factory=dict)
    purchases: dict[tuple[str, str], float] = field(default_factory=dict)  # (user, item) -> day bought
    stays: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)  # (user, relation) -> days

    def value_at(self, user: str, relation: str, t: float) -> str:
        times, values = self.truth[(user, relation)]
        return values[bisect.bisect_right(times, t) - 1]

    def owns(self, user: str, item: str, t: float) -> bool:
        return self.purchases.get((user, item), math.inf) <= t


def holding_time(rng: random.Random, process: str, mean: float, now: float) -> float:
    if process == "weibull":    # shape 1/2: changes cluster soon after a change, as real data does
        days = rng.weibullvariate(mean / 2, 0.5)
    elif process == "periodic":
        days = mean * rng.uniform(0.9, 1.1)
    elif process == "bursty":
        days = rng.expovariate(10 / mean) if rng.random() < 0.3 else rng.expovariate(0.7 / (0.97 * mean))
    elif process == "regime shift":  # everything starts changing four times as fast half way through
        days = rng.expovariate((1 if now < 360 else 4) / mean)
    else:
        days = rng.expovariate(1 / mean)
    return max(days, 0.5)


def _timeline(rng: random.Random, config: Config, relation: str, forced: list[float]):
    """Change days and values of one slot; `forced` are changes its parent causes."""
    mean, _, pool = RELATIONS[relation]
    values = pool.split()
    own, t = [], (rng.uniform(0, mean) if config.process == "periodic" else holding_time(rng, config.process, mean, 0))
    while t < config.horizon:
        own.append(t)
        t += holding_time(rng, config.process, mean, t)
    times, held = [0.0], [rng.choice(values)]
    for t in sorted(own + forced):
        usual = held[0]
        if config.process == "reverting" and held[-1] != usual and rng.random() < 0.7:
            value = usual
        else:
            value = rng.choice([v for v in values if v != held[-1]])
        times.append(t)
        held.append(value)
    return times, held


def _add_stay(rng: random.Random, config: Config, relation: str, timeline: tuple) -> tuple[float, float] | None:
    """Insert a temporary change into a timeline, where nothing else changes."""
    times, held = timeline
    for _ in range(50):
        start = rng.uniform(config.warmup * 0.5, config.horizon - 90)
        end = start + rng.uniform(*STAY_DAYS)
        if any(start <= t <= end for t in times):
            continue
        i = bisect.bisect_right(times, start)
        elsewhere = rng.choice([v for v in RELATIONS[relation][2].split() if v != held[i - 1]])
        times[i:i], held[i:i] = [start, end], [elsewhere, held[i - 1]]
        return start, end
    return None


def depth(relation: str) -> int:
    """How many links lead from `relation` up to a fact that depends on nothing."""
    steps = 0
    while relation in DEPENDS:
        relation, steps = DEPENDS[relation][0], steps + 1
        if steps > len(DEPENDS):
            raise ValueError("dependencies form a cycle")
    return steps


def generate(config: Config) -> Episode:
    rng = random.Random(f"{config.process}/{config.seed}")
    away = random.Random(f"stays/{config.process}/{config.seed}")
    parents = sorted({parent for parent, _ in DEPENDS.values()})
    episode = Episode(config)
    names = list(SOURCES)
    shares = [SOURCES[s][1] for s in names]
    for u in range(config.users):
        user = f"u{u}"
        for relation in sorted(RELATIONS, key=depth):  # parents first, down to the deepest dependent
            forced = []
            if relation in DEPENDS:
                parent, q = DEPENDS[relation]
                forced = [t for t in episode.truth[(user, parent)][0][1:] if rng.random() < q]
            episode.truth[(user, relation)] = _timeline(rng, config, relation, forced)
            if config.stays and relation in parents:
                stay = _add_stay(away, config, relation, episode.truth[(user, relation)])
                if stay:
                    episode.stays[(user, relation)] = stay

        def report(t: float, relation: str, source: str, user: str = user):
            true = episode.value_at(user, relation, t)
            pool = RELATIONS[relation][2].split()
            said = true if rng.random() < SOURCES[source][0] else rng.choice([v for v in pool if v != true])
            episode.events.append({"t": t, "type": "report", "user": user, "relation": relation, "value": said,
                                   "source": source, "text": rng.choice(PHRASES[relation]).format(said)})

        for relation, (_, gap, _) in RELATIONS.items():
            t = rng.uniform(0, gap)
            while t < config.horizon:
                report(t, relation, rng.choices(names, shares)[0])
                t += rng.expovariate(1 / gap)
            for change in episode.truth[(user, relation)][0][1:]:
                after = change + rng.uniform(0, 5)
                if rng.random() < ANNOUNCED.get(relation, 0.0) and after < config.horizon:
                    report(after, relation, "user_direct")

        for relation in parents:
            if (user, relation) in episode.stays:  # said during the stay and after it, whatever else was
                start, end = episode.stays[(user, relation)]
                report(start + away.uniform(0, 5), relation, "user_direct")
                report(end + away.uniform(0, 5), relation, "user_direct")
                heard = end + away.uniform(*HEARD_AFTER)
                for e in episode.events:
                    if e["user"] == user and e.get("relation") == relation and start <= e["t"] < end:
                        e["arrives"] = heard

        said_bought: list[tuple[float, str]] = []

        def claim(t: float, item: str, source: str, user: str = user, heard: list = said_bought):
            heard.append((t, item))
            episode.events.append({"t": t, "type": "purchase", "user": user, "item": item, "source": source,
                                   "text": rng.choice(PHRASES["purchase"]).format(item)})

        for item in rng.sample(ITEMS, rng.randint(2, 4)):
            day = rng.uniform(0, config.horizon * 0.9)
            episode.purchases[(user, item)] = day
            claim(day + 0.01, item, rng.choices(names, shares)[0])
        if rng.random() < 0.5:  # hearsay about something never bought
            never = rng.choice([i for i in ITEMS if (user, i) not in episode.purchases])
            claim(rng.uniform(0, config.horizon * 0.9), never, "colleague")

        concluded = rng.uniform(config.warmup * 0.5, config.warmup)
        episode.events.append({"t": concluded, "type": "conclude", "user": user, "ident": f"access-{user}"})
        for _ in range(config.decisions):
            t = rng.uniform(config.warmup, config.horizon)
            kind = rng.choices(("single", "pair", "conclusion", "history"), (0.5, 0.25, 0.15, 0.1))[0]
            task = {"kind": kind}
            if kind == "single":
                task["relations"] = [rng.choice(list(RELATIONS))]
            elif kind == "pair":
                task["relations"] = list(rng.choice([("manager", "current_project"), ("home_city", "gym")]))
            elif kind == "conclusion":
                task["ident"] = f"access-{user}"
            else:
                known = sorted(item for day, item in said_bought if day < t)
                if known:
                    task["item"] = rng.choice(known)
                else:
                    task = {"kind": "single", "relations": [rng.choice(list(RELATIONS))]}
            episode.events.append({"t": t, "type": "decision", "user": user, "task": task})
    order = {"report": 0, "purchase": 1, "conclude": 2, "decision": 3}
    episode.events.sort(key=lambda e: (e["t"], order[e["type"]]))
    return episode


# ------------------------------------------------------------------ extraction
def oracle_extraction(event: dict) -> tuple[str, str] | None:
    return ("purchase", event["item"]) if event["type"] == "purchase" else (event["relation"], event["value"])


def extraction_with(extractor=None) -> Callable[[dict], tuple[str, str] | None]:
    """Read (relation, value) from the sentence.  What is not recognised, or not a
    value of the world, is lost: that is the error being measured."""
    extractor = extractor or RuleExtractor()
    values = {r.lower(): {v.lower(): v for v in pool.split()} for r, (_, _, pool) in RELATIONS.items()}
    values["purchase"] = {i: i for i in ITEMS}
    cache: dict[str, tuple[str, str] | None] = {}

    def read(event: dict):
        text = event["text"]
        if text not in cache:
            cache[text] = None
            for c in extractor.extract(text):
                relation = normalise_relation(c.relation) or c.relation
                relation = relation.removeprefix("custom:")
                said = re.sub(r"^(a|an|the) ", "", str(c.value).strip().lower())
                value = values.get(relation, {}).get(said)
                if value and c.modality in ("assert", "reported_by_other"):
                    cache[text] = (relation, value)
                    break
        return cache[text]

    return read


def records(episode: Episode, extraction, late: float = 0.0) -> list[dict]:
    """The episode as a memory receives it, in order of arrival: "at" is the day
    a record arrives and "t" the day it was said.  `late` is the share of reports
    and purchases that arrive afterwards."""
    rng = random.Random(f"late/{episode.config.process}/{episode.config.seed}")
    arriving = []
    for e in episode.events:
        delayed = e["type"] in ("report", "purchase") and rng.random() < late
        arriving.append((e.get("arrives", e["t"]) + (rng.expovariate(1 / LATE_DAYS) if delayed else 0.0), e))
    out = []
    latest: dict[tuple[str, str], tuple[float, str]] = {}
    for at, e in sorted(arriving, key=lambda pair: pair[0]):  # stable: ties keep the order they were said in
        if e["type"] in ("report", "purchase"):
            found = extraction(e)
            if found is None:
                continue
            relation, value = found
            if relation == "purchase":
                out.append({"t": e["t"], "at": at, "type": "purchase", "user": e["user"], "item": value,
                            "source": e["source"]})
                continue
            if e["t"] >= latest.get((e["user"], relation), (0.0, ""))[0]:
                latest[(e["user"], relation)] = (e["t"], value)
            out.append({"t": e["t"], "at": at, "type": "report", "user": e["user"], "relation": relation,
                        "value": value, "source": e["source"]})
        elif e["type"] == "conclude":
            premises = [(r, latest[(e["user"], r)][1]) for r in CONCLUSION_PREMISES if (e["user"], r) in latest]
            out.append({**e, "at": at, "premises": premises})
        else:
            out.append({**e, "at": at})
    return out


class Fits:
    """Duration estimates on a fixed schedule, each from the reports before it.
    Computed once per episode and shared by every system that learns."""

    def __init__(self, stream: list[dict], knowledge: Knowledge, every: float = 60.0):
        self.stream, self.know, self.every = stream, knowledge, every
        self._at: dict[float, dict] = {}

    def at(self, day: float) -> dict:
        if day not in self._at:
            slots: dict[tuple[str, str], list] = {}
            heard = [e for e in self.stream if e["type"] == "report" and e["at"] < day]
            for e in sorted(heard, key=lambda e: e["t"]):
                slots.setdefault((e["user"], e["relation"]), []).append((e["t"], e["value"], e["source"]))
            sequences: dict[str, list] = {}
            for (_, relation), rows in slots.items():
                sequences.setdefault(relation, []).append(
                    [(t, v, self.know.reliability[s], False) for t, v, s in rows])
            pooled, estimates = fit_rates(sequences, DOMAIN, DEFAULT_RATE)
            self._at[day] = {"rates": {r: e.rate for r, e in estimates.items()}, "pooled rate": pooled.rate,
                             **{family: survival_laws(slots, family) for family in FAMILIES}}
        return self._at[day]


# --------------------------------------------------------------------- deciding
def plan(system: Planner, task: dict, user: str, t: float) -> list:
    if task["kind"] == "history":
        return [system.bought(user, task["item"], t)]
    if task["kind"] == "conclusion":
        return system.concluded(task["ident"], user, t)
    return [system.slot(user, relation, t) for relation in task["relations"]]


def truth_of(episode: Episode, item, premises: list, t: float) -> bool:
    if item.relation == "purchase":
        return episode.owns(item.user, item.value, t)
    if item.relation == "conclusion":
        return any(episode.value_at(item.user, r, t) == v for r, v in premises)
    return episode.value_at(item.user, item.relation, t) == item.value


def correct(episode: Episode, task: dict, items: list, premises: list, user: str, t: float) -> bool:
    if task["kind"] == "conclusion":
        return any(episode.value_at(user, r, t) == v for r, v in premises)
    return all(truth_of(episode, item, premises, t) for item in items)


def domain_of(relation: str) -> list[str]:
    """Every value the verifier can have in mind: the world's, filled up to the
    domain size the systems are told with values that are never true."""
    values = RELATIONS[relation][2].split()
    return values + [f"unlisted-{i}" for i in range(DOMAIN - len(values))]


def deny_share(item: Item) -> float:
    """A premise of a conclusion is asked as yes or no; the value to act on is not."""
    return 1.0 if item.fixed else 0.0


def verifier(episode: Episode, item: Item, premises: list, t: float, error: float, no_answer: float):
    """The same question gets the same answer whichever system asks it."""
    rng = random.Random(f"{episode.config.process}/{episode.config.seed}/{item.user}/{item.relation}/"
                        f"{item.value if item.fixed else ''}/{t}")
    if rng.random() < no_answer:
        return None
    if item.relation in CLOSED:
        return ask_closed(truth_of(episode, item, premises, t), 1.0 - error, rng)
    return ask_open(episode.value_at(item.user, item.relation, t), item.value, domain_of(item.relation), 1.0 - error,
                    deny_share(item), rng)


def answers_to(system: Planner, item: Item, t: float) -> list[tuple[object, float]]:
    """The answers a check can get, as likely as the system's own belief makes them."""
    rho = system.know.verifier
    if item.relation in CLOSED:
        return closed_answers(item.p, rho)
    prob, values = system.values_of(item, t)
    return open_answers(prob, item.value, values, DOMAIN, rho, deny_share(item))


def validity_of(system: Planner, items: list, t: float) -> float:
    """P(the plan is right); a plan with a value missing cannot be."""
    return system.validity(items, t) if all(item.value is not None for item in items) else 0.0


def choose(system: Planner, task: dict, user: str, t: float, items: list, costs: Costs, asked: set, no_answer: float):
    """Index of the item worth asking about, or None."""
    validity = validity_of(system, items, t)
    loss = terminal(validity, None, costs).loss
    best, best_net = None, 1e-12
    if loss <= costs.verify:  # no answer can save more than the loss there is
        return best
    for i, item in enumerate(items):
        if (item.relation, item.value if item.fixed else None) in asked:
            continue
        outcomes = [Outcome("no answer", no_answer, validity, None)]
        for answer, mass in answers_to(system, item, t):
            if mass <= 0:
                continue
            after = system.fork(item)
            after.verified(item, answer, t)
            outcomes.append(Outcome("answer", (1 - no_answer) * mass,
                                    validity_of(after, plan(after, task, user, t), t), None))
        net = value_of_asking(loss, outcomes, costs, costs.verify)
        if net > best_net:
            best, best_net = i, net
    return best


def after_a_stay(episode: Episode, task: dict, user: str, t: float, heard: dict) -> bool:
    """Does the decision use a dependent fact that has not been mentioned since
    its parent's temporary change, now that news of the change has arrived?
    `heard` maps a slot to the latest day said among the reports that have."""
    for relation in task.get("relations", []):
        parent = DEPENDS.get(relation, ("",))[0]
        stay = episode.stays.get((user, parent))
        if stay and heard.get((user, parent, "stay")) and heard.get((user, relation), math.inf) < stay[1] <= t:
            return True
    return False


def play(episode: Episode, stream: list[dict], system: Planner, fits: Fits, costs: Costs, budget: int,
         error: float, no_answer: float) -> dict[str, dict[str, float]]:
    """Replay one episode through one system; totals per kind of decision."""
    totals: dict[str, dict[str, float]] = {}
    premises: dict[str, list] = {}
    next_fit = fits.every
    heard: dict = {}
    for e in stream:
        t, now = e["t"], e["at"]
        while now >= next_fit:
            system.refit(fits.at(next_fit), next_fit)
            next_fit += fits.every
        if e["type"] == "report":
            slot = (e["user"], e["relation"])
            heard[slot] = max(t, heard.get(slot, t))
            stay = episode.stays.get(slot)
            if stay and stay[0] <= t < stay[1]:
                heard[(*slot, "stay")] = True
            system.report(e["user"], e["relation"], e["value"], e["source"], t, now)
        elif e["type"] == "purchase":
            system.purchase(e["user"], e["item"], e["source"], t, now)
        elif e["type"] == "conclude":
            premises[e["ident"]] = e["premises"]
            if e["premises"]:
                system.conclude(e["ident"], e["user"], e["premises"], t)
        else:
            task, user = e["task"], e["user"]
            held = premises.get(task.get("ident", ""), [])
            if task["kind"] == "conclusion" and not held:
                continue
            kind = AFTER_STAY if after_a_stay(episode, task, user, t, heard) else task["kind"]
            row = totals.setdefault(kind, dict.fromkeys(
                ("decisions", "incorrect", "completed", "abstained", "questions", "unnecessary", "repaired",
                 "cost", "seconds"), 0.0))
            asked: set = set()
            first = None
            started = time.perf_counter()
            while True:
                items = plan(system, task, user, t)
                first = first or [item.value for item in items]
                if len(asked) >= budget:
                    break
                i = choose(system, task, user, t, items, costs, asked, no_answer)
                if i is None:
                    break
                item = items[i]
                asked.add((item.relation, item.value if item.fixed else None))
                row["unnecessary"] += truth_of(episode, item, held, t) if item.value is not None else 0
                answer = verifier(episode, item, held, t, error, no_answer)
                if answer is not None:
                    system.verified(item, answer, t)
            row["seconds"] += time.perf_counter() - started
            now = terminal(system.validity(items, t), None, costs)
            action = now.action if all(item.value is not None for item in items) else "abstain"
            right = action == "act" and correct(episode, task, items, held, user, t)
            row["decisions"] += 1
            row["completed"] += right
            row["incorrect"] += action == "act" and not right
            row["abstained"] += action == "abstain"
            row["questions"] += len(asked)
            row["repaired"] += sum(a is not None and a != item.value for a, item in zip(first, items))
            row["cost"] += (costs.verify * len(asked) + costs.error * (action == "act" and not right)
                            + costs.abstain * (action == "abstain"))
    return totals
