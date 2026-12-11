"""The matched memory systems of the decision benchmark.

Every system gets the same extracted records and answers the same three calls:
what values it would act on, how likely they are to be right, and what to do
with an answer to a check.  `cembench.decisions` applies one verification rule
to all of them, pricing each answer by what the system itself does with it, so
they differ only in how they estimate validity and whether they follow
dependencies between facts.  All are given the same source reliabilities and the
same dependency strengths, measured on development data.
"""
from __future__ import annotations

import bisect
import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cem import ChronoEpistemicMemory
from cem.memory import VERIFIED_SOURCE, prop_id
from cem.reconsider import record_answer
from cem.survival import fit_exponential, fit_weibull, kaplan_meier, survival_at

DOMAIN = 12
DEFAULT_RATE = 1 / 180
VERIFIED = VERIFIED_SOURCE
TRUSTED = 0.9  # a source this reliable changes a value on its own under "guarded"


@dataclass
class Item:
    """One thing a decision rests on."""
    user: str
    relation: str          # a slot relation, "purchase", or "conclusion"
    value: object          # what the system would act on (None: it knows nothing)
    p: float               # its probability that this is right
    fixed: bool = False    # the value is part of the claim: a denial is not repaired by another value
    ident: str = ""        # of the conclusion


@dataclass
class Knowledge:
    """What every system is told besides the records."""
    reliability: dict[str, float]                  # source -> probability a report is true
    dependencies: dict[str, tuple[str, float]]     # relation -> (parent, probability it changes with it)
    verifier: float                                # probability an answer to a check is right
    conclusion: Sequence[tuple[float, float]] = ()  # survival curve of how long a stored conclusion holds


class Planner:
    name = "base"

    def __init__(self, knowledge: Knowledge):
        self.know = knowledge
        self.rho = {**knowledge.reliability, VERIFIED: knowledge.verifier}

    # records: `t` is the day something was said, `heard` the day it arrives if later
    def report(self, user: str, relation: str, value: str, source: str, t: float, heard: float | None = None) -> None:
        ...

    def purchase(self, user: str, item: str, source: str, t: float, heard: float | None = None) -> None: ...

    def conclude(self, ident: str, user: str, premises: Sequence[tuple[str, str]], t: float) -> None:
        """A conclusion that holds if any one of the (relation, value) premises does."""

    def refit(self, fits: dict, t: float) -> None:
        """New duration estimates from the reports so far (scheduled)."""

    # decisions
    def slot(self, user: str, relation: str, t: float) -> Item:
        raise NotImplementedError

    def bought(self, user: str, item: str, t: float) -> Item:
        raise NotImplementedError

    def concluded(self, ident: str, user: str, t: float) -> list[Item]:
        raise NotImplementedError

    def validity(self, items: Sequence[Item], t: float) -> float:
        """P(the plan is right)."""
        return math.prod(item.p for item in items)

    def values_of(self, item: Item, t: float) -> tuple[Callable[[object], float], Sequence]:
        """The system's belief about what a slot holds, as P(value), and the
        values it can tell apart.  A system with one value and one probability
        spreads the rest evenly over the domain."""
        def prob(value) -> float:
            if item.value is None:
                return 1.0 / DOMAIN
            return item.p if value == item.value else (1.0 - item.p) / (DOMAIN - 1)

        return prob, ()

    def fork(self, item: Item) -> Planner:
        """A copy that can take an answer about `item` without this one changing."""
        return copy.copy(self)

    def verified(self, item: Item, answer, t: float) -> None:
        """`answer`: True, False, or the value the verifier named instead."""
        raise NotImplementedError


def untracked_conclusion(knowledge: Knowledge, note: tuple[float, bool | None], t: float) -> float:
    """A conclusion kept without its premises: it ages as conclusions did on
    development data, from the day it was drawn or last confirmed."""
    day, checked = note
    start = 1.0 if checked is None else abs((not checked) - knowledge.verifier)
    return start * survival_at(knowledge.conclusion, t - day)


class Reports(Planner):
    """A plain store: reports per slot, purchases, and conclusions kept as written."""

    def __init__(self, knowledge: Knowledge):
        super().__init__(knowledge)
        self.slots: dict[tuple[str, str], list[tuple[float, str, str]]] = {}
        self.items: dict[tuple[str, str], list[tuple[float, str, bool]]] = {}  # (day, source, happened)
        self.notes: dict[str, tuple[float, bool | None]] = {}                 # (day, checked answer)

    def report(self, user, relation, value, source, t, heard=None):  # kept in the order things were said
        bisect.insort(self.slots.setdefault((user, relation), []), (t, value, source), key=lambda row: row[0])

    def purchase(self, user, item, source, t, heard=None):
        bisect.insort(self.items.setdefault((user, item), []), (t, source, True), key=lambda row: row[0])

    def conclude(self, ident, user, premises, t):
        self.notes[ident] = (t, None)

    def event_probability(self, user: str, item: str) -> float:
        """The latest check decides; otherwise independent sources add up."""
        records = self.items.get((user, item), [])
        checks = [happened for _, source, happened in records if source == VERIFIED]
        if checks:
            return self.rho[VERIFIED] if checks[-1] else 1.0 - self.rho[VERIFIED]
        return 1.0 - math.prod(1.0 - self.rho[source] for _, source, _ in records) if records else 0.0

    def note_probability(self, ident: str, t: float) -> float:
        raise NotImplementedError

    def values_of(self, item, t):
        prob, _ = super().values_of(item, t)
        return prob, list(dict.fromkeys(value for _, value, _ in self.slots.get((item.user, item.relation), ())))

    def fork(self, item):
        twin = super().fork(item)
        twin.slots, twin.items, twin.notes = dict(self.slots), dict(self.items), dict(self.notes)
        for table, key in ((twin.slots, (item.user, item.relation)), (twin.items, (item.user, item.value))):
            if key in table:
                table[key] = list(table[key])
        return twin

    def bought(self, user, item, t):
        return Item(user, "purchase", item, self.event_probability(user, item), fixed=True)

    def concluded(self, ident, user, t):
        return [Item(user, "conclusion", True, self.note_probability(ident, t), fixed=True, ident=ident)]

    def verified(self, item, answer, t):
        if item.relation == "purchase":
            self.items.setdefault((item.user, item.value), []).append((t, VERIFIED, answer is True))
        elif item.relation == "conclusion":
            self.notes[item.ident] = (t, answer is True)
        elif answer is not False:
            self.report(item.user, item.relation, item.value if answer is True else answer, VERIFIED, t)


class LatestWins(Reports):
    """The newest report, trusted completely."""
    name = "latest-wins"

    def event_probability(self, user, item):
        records = self.items.get((user, item))
        return float(records[-1][2]) if records else 0.0

    def note_probability(self, ident, t):
        day, checked = self.notes.get(ident, (0.0, False))
        return 1.0 if checked is None else float(checked)

    def slot(self, user, relation, t):
        rows = self.slots.get((user, relation))
        return Item(user, relation, rows[-1][1], 1.0) if rows else Item(user, relation, None, 0.0)


class DoubtFlags(LatestWins):
    """Latest-wins that flags a fact when the fact it depends on has changed since.
    The two confidences are measured on development data."""
    name = "latest-wins + doubt flags"

    def __init__(self, knowledge: Knowledge, plain: float, flagged: float):
        super().__init__(knowledge)
        self.plain, self.flagged = plain, flagged

    def doubtful(self, user: str, relation: str) -> bool:
        parent = self.know.dependencies.get(relation)
        rows = self.slots.get((user, relation))
        if parent is None or not rows:
            return False
        said = self.slots.get((user, parent[0]), [])
        return any(day > rows[-1][0] and value != said[i - 1][1] for i, (day, value, _) in enumerate(said) if i)

    def slot(self, user, relation, t):
        item = super().slot(user, relation, t)
        if item.value is not None:
            checked = self.slots[(user, relation)][-1][2] == VERIFIED
            item.p = self.rho[VERIFIED] if checked and not self.doubtful(user, relation) else (
                self.flagged if self.doubtful(user, relation) else self.plain)
        return item

    def note_probability(self, ident, t):
        day, checked = self.notes.get(ident, (0.0, False))
        return self.plain if checked is None else abs((not checked) - self.rho[VERIFIED])

    def event_probability(self, user, item):
        return Reports.event_probability(self, user, item)


class TunedExpiry(Reports):
    """A fact is trusted at one level until it reaches its relation's expiry age and
    at a lower one after; ages and levels are tuned on development data."""
    name = "tuned expiry"

    def __init__(self, knowledge: Knowledge, expiry: dict[str, tuple[float, float, float]]):
        super().__init__(knowledge)
        self.expiry = expiry  # relation -> (age in days, probability before, probability after)

    def slot(self, user, relation, t):
        rows = self.slots.get((user, relation))
        if not rows:
            return Item(user, relation, None, 0.0)
        day, value, source = rows[-1]
        age, fresh, stale = self.expiry[relation]
        p = fresh if t - day < age else stale
        return Item(user, relation, value, max(p, self.rho[VERIFIED] if source == VERIFIED and t == day else 0.0))

    def note_probability(self, ident, t):
        day, checked = self.notes.get(ident, (0.0, False))
        if checked is not None:
            return abs((not checked) - self.rho[VERIFIED])
        age, fresh, stale = self.expiry["conclusion"]
        return fresh if t - day < age else stale


def spells_from_reports(slots: dict) -> dict[str, list[tuple[float, bool]]]:
    """relation -> durations as a plain store can read them off its reports: a run
    of one value lasts until the first report of the next; the last run is
    censored at its last report.  A single report that disagrees with both of its
    neighbours is taken for noise."""
    out: dict[str, list[tuple[float, bool]]] = {}
    for (_, relation), rows in slots.items():
        kept = [row for i, row in enumerate(rows)
                if not (0 < i < len(rows) - 1 and rows[i - 1][1] == rows[i + 1][1] != row[1])]
        start = 0
        for i in range(1, len(kept) + 1):
            if i == len(kept):
                length, ended = kept[-1][0] - kept[start][0], False
            elif kept[i][1] != kept[start][1]:
                length, ended, start = kept[i][0] - kept[start][0], True, i
            else:
                continue
            if length > 0:
                out.setdefault(relation, []).append((length, ended))
    return out


def with_exponential_tail(curve: list[tuple[float, float]], scale: float) -> Callable[[float], float]:
    """A Kaplan-Meier curve is silent beyond its last observed change, where it can
    sit at or near zero; continue it exponentially from its last positive step."""
    known = [(time, s) for time, s in curve if s > 0.0]
    last, level = known[-1] if known else (0.0, 1.0)

    def law(age: float) -> float:
        return survival_at(known, age) if age <= last else level * math.exp(-(age - last) / scale)

    return law


def isotonic(pairs: Sequence[tuple[float, bool]]) -> list[tuple[float, float]]:
    """Monotone recalibration by pooling adjacent violators: (score, accuracy) points."""
    blocks: list[list[float]] = []  # [sum of scores, number right, count]
    for score, right in sorted(pairs):
        blocks.append([score, float(right), 1])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            last = blocks.pop()
            blocks[-1] = [a + b for a, b in zip(blocks[-1], last)]
    return [(score / n, (right + 0.5) / (n + 1)) for score, right, n in blocks]


def recalibrated(points: Sequence[tuple[float, float]], score: float) -> float:
    """Linear interpolation between the points, flat beyond the ends."""
    if not points:
        return score
    i = bisect.bisect_right(points, (score, math.inf))
    if i == 0 or i == len(points):
        return points[min(i, len(points) - 1)][1]
    (x0, y0), (x1, y1) = points[i - 1], points[i]
    return y0 if x1 <= x0 else y0 + (y1 - y0) * (score - x0) / (x1 - x0)


def survival_laws(slots: dict, family: str) -> dict:
    """relation -> S(age).  A relation without an observed change gets the pooled law."""
    spells = spells_from_reports(slots)

    def law(durations):
        if sum(ended for _, ended in durations) < 3:
            return None
        if family == "exponential":
            scale = fit_exponential(durations).scale
            return lambda a: math.exp(-a / scale)
        if family == "weibull":
            return fit_weibull(durations).survival
        return with_exponential_tail(kaplan_meier(durations), fit_exponential(durations).scale)

    pooled = law([d for durations in spells.values() for d in durations]) or (lambda a: math.exp(-a * DEFAULT_RATE))
    laws = {relation: law(durations) or pooled for relation, durations in spells.items()}
    laws["*"] = pooled
    return laws


class Survival(Reports):
    """Standard survival estimation over the reports.  A report still stands with
    the chance that a fact is still true at its age, given how long it had already
    held, and counts for less after newer reports that disagree.  Three ways to
    combine reports; development data picks one:

      newest   score each value by the reliability of its last run of reports
      vote     reliability-weighted vote over the last eight reports, as a posterior over the domain
      guarded  a weak source changes the value only once a second report agrees

    links: also keep each conclusion's premises and judge it from the current
    estimates of them, treated as independent (a plain form of dependency tracking).

    doubt (with flags): "net" doubts a fact if its parent's value now differs from
    the one at the fact's last report; "any" if it has differed at any report since,
    which also sees a change that was later reversed.
    """
    FUSIONS = ("newest", "vote", "guarded")
    DOUBTS = ("net", "any")

    def __init__(self, knowledge: Knowledge, family: str, flags: bool = False, fusion: str = "guarded",
                 calibration: Sequence[tuple[float, float]] = (), links: bool = False, doubt: str = "net"):
        super().__init__(knowledge)
        if fusion not in self.FUSIONS or doubt not in self.DOUBTS:
            raise ValueError(f"fusion must be one of {self.FUSIONS} and doubt one of {self.DOUBTS}")
        self.doubt = doubt
        self.family, self.flags, self.fusion, self.calibration = family, flags, fusion, calibration
        self.links = links
        self.premises: dict[str, list[tuple[str, str]]] = {}
        self.denied: dict[tuple[str, str, str], float] = {}  # (user, relation, value) -> day of the denial
        self.laws = {"*": lambda a: math.exp(-a * DEFAULT_RATE)}
        self.name = {"exponential": "exponential", "weibull": "Weibull", "kaplan-meier": "Kaplan-Meier"}[family]
        self.name += " + doubt flags" if flags else " survival"
        if links:
            self.name = self.name.replace(" survival", "") + " + premise links"

    def refit(self, fits, t):
        self.laws = fits[self.family]

    def surviving(self, relation: str, held: float, age: float) -> float:
        law = self.laws.get(relation, self.laws["*"])
        before = law(held)
        return min(1.0, law(held + age) / before) if before > 1e-9 else 0.0

    def _newest(self, relation: str, rows: list, t: float) -> tuple[str, float]:
        scored: dict[str, float] = {}
        discount = 1.0
        for i in range(len(rows) - 1, -1, -1):
            day, value, source = rows[i]
            if value not in scored:
                first = i
                while first and rows[first - 1][1] == value:
                    first -= 1
                agreeing = 1.0 - math.prod(1.0 - self.rho[s] for _, v, s in rows[first:i + 1][-3:] if v == value)
                scored[value] = agreeing * self.surviving(relation, day - rows[first][0], t - day) * discount
                discount *= 1.0 - self.rho[source]
            if discount < 1e-3:
                break
        return max(scored.items(), key=lambda kv: kv[1])

    def _vote(self, relation: str, rows: list, t: float) -> tuple[str, float]:
        since, start = [], 0
        for i, (day, value, _) in enumerate(rows):
            if value != rows[start][1]:
                start = i
            since.append(day - rows[start][0])
        weight: dict[str, float] = {}
        doubt: list[tuple[str, float]] = []  # newer reports: (value, chance each is wrong)
        for i in range(len(rows) - 1, -1, -1):
            day, value, source = rows[i]
            rho = min(self.rho[source], 0.999)
            stands = math.prod(wrong for other, wrong in doubt if other != value)
            weight[value] = weight.get(value, 0.0) + (
                math.log(rho * (DOMAIN - 1) / (1.0 - rho)) * self.surviving(relation, since[i], t - day) * stands)
            doubt.append((value, 1.0 - rho))
            if len(doubt) >= 8:
                break
        value = max(weight, key=weight.get)
        total = sum(math.exp(w) for w in weight.values()) + max(0, DOMAIN - len(weight))
        return value, math.exp(weight[value]) / total

    def _guarded(self, relation: str, rows: list, t: float) -> tuple[str, float]:
        value, first, support, doubt, pending = rows[0][1], rows[0][0], [], [], None
        for day, said, source in rows:
            rho = self.rho[source]
            if said != value and (rho >= TRUSTED or pending == said):
                value, first, support, doubt = said, day, [], []
            if said == value:
                support.append((day, rho))
                doubt, pending = [], None
            else:
                doubt.append(1.0 - rho)
                pending = said
        last = support[-1][0]
        agreeing = 1.0 - math.prod(1.0 - rho for _, rho in support[-3:])
        return value, agreeing * self.surviving(relation, last - first, t - last) * math.prod(doubt)

    def _pick(self, relation: str, rows: list, t: float) -> tuple[str, float]:
        return getattr(self, "_" + self.fusion)(relation, rows, t)

    def slot(self, user, relation, t):
        rows = self.slots.get((user, relation))
        if not rows:
            return Item(user, relation, None, 0.0)
        value, p = self._pick(relation, rows, t)
        if self.flags and (parent := self.know.dependencies.get(relation)):
            said = self.slots.get((user, parent[0]), [])
            then = [row for row in said if row[0] <= rows[-1][0]]
            if then and len(said) > len(then):
                before = self._pick(parent[0], then, rows[-1][0])[0]
                now_value, now_p = self._pick(parent[0], said, t)
                moved = now_p if now_value != before else 0.0
                if self.doubt == "any":
                    for i in range(len(then), len(said)):
                        if said[i][1] != before:
                            held_value, held_p = self._pick(parent[0], said[:i + 1], said[i][0])
                            moved = max(moved, held_p if held_value != before else 0.0)
                p *= 1.0 - parent[1] * moved
        return Item(user, relation, value, recalibrated(self.calibration, p))

    def note_probability(self, ident, t):
        return untracked_conclusion(self.know, self.notes.get(ident, (0.0, False)), t)

    def conclude(self, ident, user, premises, t):
        super().conclude(ident, user, premises, t)
        self.premises[ident] = list(premises)

    def _premise(self, user: str, relation: str, value: str, t: float) -> float:
        rows = self.slots.get((user, relation), [])
        denied = self.denied.get((user, relation, value))
        if denied is not None and not any(day > denied and v == value for day, v, _ in rows):
            return 1.0 - self.rho[VERIFIED]
        item = self.slot(user, relation, t)
        return item.p if item.value == value else (1.0 - item.p) / (DOMAIN - 1)

    def concluded(self, ident, user, t):
        if not (self.links and self.premises.get(ident)):
            return super().concluded(ident, user, t)
        return [Item(user, relation, value, self._premise(user, relation, value, t), fixed=True, ident=ident)
                for relation, value in self.premises[ident]]

    def validity(self, items, t):
        if not (self.links and items and items[0].ident and items[0].relation != "conclusion"):
            return super().validity(items, t)
        return 1.0 - math.prod(1.0 - item.p for item in items)

    def fork(self, item):
        twin = super().fork(item)
        twin.denied = dict(self.denied)
        return twin

    def verified(self, item, answer, t):
        if item.ident and item.relation != "conclusion":  # a premise, confirmed or denied
            if answer is True:
                self.report(item.user, item.relation, item.value, VERIFIED, t)
                self.denied.pop((item.user, item.relation, item.value), None)
            else:
                self.denied[(item.user, item.relation, item.value)] = t
        else:
            super().verified(item, answer, t)


class Filtering(Planner):
    """The library's slot filter, with or without dependency tracking and decay.

    decay: "learned" (rates fitted on schedule from the reports so far), "none",
    or a dict of fixed rates.  "none" learns the same rates, which still let a new
    report replace an old value, but confidence does not age after the last
    evidence about a slot.  dependencies: follow implications between facts and
    keep conclusions in the justification graph."""

    def __init__(self, knowledge: Knowledge, name: str, decay: str | dict = "learned", dependencies: bool = True,
                 shock_mode: str = "map"):
        super().__init__(knowledge)
        self.name, self.decay, self.tracking = name, decay, dependencies
        implications: dict[str, list] = {}
        if dependencies:
            for child, (parent, q) in knowledge.dependencies.items():
                implications.setdefault(parent, []).append((child, q))
        rates = dict(decay) if isinstance(decay, dict) else {}
        self.memory = ChronoEpistemicMemory(domain_size=DOMAIN, default_rate=DEFAULT_RATE, rates=rates,
                                            implications=implications, shock_mode=shock_mode)
        for source, rho in self.rho.items():
            self.memory.reliability.fix(source, rho)
        self.notes: dict[str, tuple[float, bool | None]] = {}  # conclusions, when not tracked

    def _when(self, user: str, relation: str, t: float) -> float:
        """The time to read a slot at: now, or its last evidence when nothing ages."""
        f = self.memory.filters.get((user, relation))
        return t if self.decay != "none" or f is None else min(t, f.t)

    def report(self, user, relation, value, source, t, heard=None):
        self.memory.observe(user, relation, value, source, t, recorded_at=heard)

    def purchase(self, user, item, source, t, heard=None):
        self.memory.observe(user, "purchase", item, source, t, recorded_at=heard, kind="event")

    def refit(self, fits, t):
        if self.decay in ("learned", "none"):
            self.memory.rates = dict(fits["rates"])
            self.memory.default_rate = fits["pooled rate"]
            self.memory.replay()

    def conclude(self, ident, user, premises, t):
        if not self.tracking:  # a note with no memory of what it rests on
            self.notes[ident] = (t, None)
            return
        justifications = []
        for relation, value in premises:
            lineage = [o.obs_id for o in self.memory.history(user, relation) if o.value == value]
            if lineage:
                justifications.append(([(user, relation, value)], lineage, 1.0))
        if justifications:
            self.memory.derive(ident, "conclusion", justifications)

    def slot(self, user, relation, t):
        value, p = self.memory.belief(user, relation, self._when(user, relation, t))
        return Item(user, relation, value, p)

    def bought(self, user, item, t):
        return Item(user, "purchase", item, self.memory.prop_conf_of(user, "purchase", item, t), fixed=True)

    def concluded(self, ident, user, t):
        if not self.tracking:
            p = untracked_conclusion(self.know, self.notes.get(ident, (0.0, False)), t)
            return [Item(user, "conclusion", True, p, fixed=True, ident=ident)]
        premises = self.memory.support([f"der:{ident}"])
        return [Item(s, r, v, self.memory.prop_conf_of(s, r, v, self._when(s, r, t)), fixed=True, ident=ident)
                for _, (s, r, v) in sorted(premises.items())]

    def validity(self, items, t):
        if not (self.tracking and items and items[0].ident and items[0].relation != "conclusion"):
            return super().validity(items, t)
        override = {prop_id(item.user, item.relation, item.value): item.p for item in items}
        return self.memory.infer([f"der:{items[0].ident}"], t, override=override).probability

    def values_of(self, item, t):
        f = self.memory.filters.get((item.user, item.relation))
        if f is None:
            return (lambda value: 1.0 / DOMAIN), ()
        at, rate = self._when(item.user, item.relation, t), self.memory.rate(item.relation)
        return (lambda value: f.prob(value, at, rate)), tuple(f.p)

    def fork(self, item):
        twin = super().fork(item)
        twin.notes = dict(self.notes)
        if item.relation != "conclusion":
            twin.memory = self.memory.hypothetical((item.user, item.relation))
        return twin

    def verified(self, item, answer, t):
        if item.relation == "conclusion":
            self.notes[item.ident] = (t, answer is True)
        else:  # the library's own update, at the reliability fixed for verification
            record_answer(self.memory, (item.user, item.relation), item.value, answer, t, 1.0)


class Oracle(Planner):
    """Knows the truth: the bound no memory can beat, for diagnosis."""
    name = "oracle truth"

    def __init__(self, knowledge: Knowledge, episode):
        super().__init__(knowledge)
        self.episode, self.premises = episode, {}

    def conclude(self, ident, user, premises, t):
        self.premises[ident] = list(premises)

    def slot(self, user, relation, t):
        return Item(user, relation, self.episode.value_at(user, relation, t), 1.0)

    def bought(self, user, item, t):
        return Item(user, "purchase", item, float(self.episode.owns(user, item, t)), fixed=True)

    def concluded(self, ident, user, t):
        holds = any(self.episode.value_at(user, r, t) == v for r, v in self.premises.get(ident, []))
        return [Item(user, "conclusion", True, float(holds), fixed=True, ident=ident)]

    def fork(self, item):
        return self  # no answer changes what it knows

    def verified(self, item, answer, t): ...
