"""Generator: event timelines with a known truth at every moment, rendered as
short utterances so a system can also be tested from text."""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import asdict, dataclass, field

# relation: (median holding time in days, mean days between reports, utterance, values)
RELATIONS = {
    "home_city": (500.0, 45.0, "I live in {}.",
                  "Oslo Austin Lima Pune Kyoto Porto Accra Quito Tartu Perth Busan Leeds"),
    "employer": (700.0, 40.0, "I work at {}.", "Acme Globex Initech Umbrella Hooli Vandelay Stark Wayne Tyrell Wonka"),
    "manager": (250.0, 25.0, "My manager is {}.", "Dana Ines Wei Omar Priya Lars Noor Mateo Yuki Zara"),
    "current_project": (50.0, 12.0, "I'm working on {}.", "Atlas Borealis Comet Delta Ember Flux Gamma Helix Ion Juno"),
}
# source: (probability a report is true, share of reports)
SOURCES = {"user_direct": (0.96, 0.5), "directory_tool": (0.99, 0.1), "colleague": (0.6, 0.2), "inferred": (0.75, 0.2)}


@dataclass
class Config:
    users: int = 40
    horizon: float = 720.0
    warmup: float = 180.0
    shape: float = 0.5          # Weibull shape of holding times (real data: about 0.5; 1 = memoryless)
    queries_per_user: int = 8
    forget_fraction: float = 0.25
    seed: int = 0
    sources: dict | None = None  # name -> (probability a report is true, share); default SOURCES


@dataclass
class Episode:
    config: dict
    events: list[dict] = field(default_factory=list)  # time ordered
    truth: dict[str, tuple[list[float], list[str]]] = field(default_factory=dict)

    def value_at(self, user: str, relation: str, t: float) -> str:
        times, values = self.truth[f"{user}|{relation}"]
        return values[bisect.bisect_right(times, t) - 1]


def holding_time(rng: random.Random, median: float, shape: float) -> float:
    scale = median / math.log(2) ** (1 / shape)
    return max(rng.weibullvariate(scale, shape), 0.5)


def generate(config: Config) -> Episode:
    rng = random.Random(config.seed)
    episode = Episode(asdict(config))
    events = []
    sources = config.sources or SOURCES
    names = list(sources)
    shares = [sources[s][1] for s in names]
    for u in range(config.users):
        user = f"u{u}"
        reports: dict[str, list[tuple[float, str]]] = {}
        for relation, (median, gap, utterance, pool) in RELATIONS.items():
            values = pool.split()
            times, truth = [0.0], [rng.choice(values)]
            t = holding_time(rng, median, config.shape)
            while t < config.horizon:
                truth.append(rng.choice([v for v in values if v != truth[-1]]))
                times.append(t)
                t += holding_time(rng, median, config.shape)
            episode.truth[f"{user}|{relation}"] = (times, truth)
            t = rng.expovariate(1 / gap)
            while t < config.horizon:
                source = rng.choices(names, shares)[0]
                true = truth[bisect.bisect_right(times, t) - 1]
                said = true if rng.random() < sources[source][0] else rng.choice([v for v in values if v != true])
                events.append({"t": t, "type": "report", "user": user, "relation": relation, "value": said,
                               "source": source, "text": utterance.format(said)})
                reports.setdefault(relation, []).append((t, said))
                t += rng.expovariate(1 / gap)

        # T3: a conclusion that either of two facts can carry, written from what was last said
        if "employer" in reports and "current_project" in reports:
            at = rng.uniform(config.warmup, config.horizon * 0.7)
            said = {r: [v for t, v in reports[r] if t < at] for r in ("employer", "current_project")}
            if all(said.values()):
                premises = [["employer", said["employer"][-1]], ["current_project", said["current_project"][-1]]]
                events.append({"t": at, "type": "derive", "user": user, "id": f"access-{user}",
                               "alternatives": premises})
                for _ in range(3):
                    events.append({"t": rng.uniform(at, config.horizon), "type": "q_derived", "user": user,
                                   "id": f"access-{user}", "alternatives": premises})

        for _ in range(config.queries_per_user):
            relation = rng.choice(list(RELATIONS))
            t = rng.uniform(config.warmup, config.horizon)
            events.append({"t": t, "type": "q_current", "user": user, "relation": relation})
            events.append({"t": rng.uniform(config.warmup, config.horizon), "type": "q_valid", "user": user,
                           "relation": relation})

        # T4: forget one relation, with a conclusion that quotes it.  Half of those conclusions
        # also rest on a second fact, so they keep their support while their text must still go.
        if rng.random() < config.forget_fraction and "manager" in reports:
            at = rng.uniform(config.warmup, config.horizon * 0.8)
            said = [v for t, v in reports["manager"] if t < at]
            if said:
                canary = f"<canary-{user}>"
                alternatives = [["manager", said[-1]]]
                other = [v for t, v in reports.get("employer", []) if t < at]
                shared = bool(other) and rng.random() < 0.5
                if shared:
                    alternatives.append(["employer", other[-1]])
                events.append({"t": at, "type": "derive", "user": user, "id": f"note-{user}",
                               "alternatives": alternatives, "statement": f"{canary}: ask {said[-1]} first"})
                events.append({"t": at + 1, "type": "forget", "user": user, "relation": "manager", "canary": canary})
                events.append({"t": min(at + 5, config.horizon), "type": "q_leak", "user": user, "canary": canary,
                               "shared": shared})
    order = {"report": 0, "derive": 1, "forget": 2}
    episode.events = sorted(events, key=lambda e: (e["t"], order.get(e["type"], 3)))
    return episode
