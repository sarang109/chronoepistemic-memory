"""ChronoEpistemic Memory: the integrated store an agent talks to.

    remember  -> observe()            append to ledger, filter the slot
    derive    -> derive()             cite premises (cite-or-don't-write)
    recall    -> belief()/derived()   time-indexed, calibrated
    forget    -> erase()              governed, lineage-cascading
    reconsider-> to_verify()          value-of-information triggered re-checks
    explain   -> render_context()     epistemic status rendered for the LLM

The ledger is the only source of truth.  Slot filters and source-reliability
estimates are a deterministic function of (live ledger, configuration), which is
what makes erasure exact: the state after erasing a report equals the state of a
memory that never received it (Theorem 9).
"""
from __future__ import annotations

import json
import math
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from .hazard import fit_rate, half_life
from .justification import InexactInference, InexactWarning, Inference, JustificationGraph
from .ledger import Ledger, Observation, Slot
from .phase import PhaseType, PhaseTypeFilter
from .policy import reverification_horizon, should_verify
from .reliability import DerivationReliability, SourceReliability
from .slot_filter import DomainExhausted, SlotFilter, check_rate
from .structured import NumericFilter, NumericLaw, SetFilter, SetLaw

Premise = tuple[str, str, object]  # (subject, relation, value)
Justification = tuple[Sequence[object], Sequence[str], "float | None"]  # (premises, lineage_ids, q)
Rematerialiser = Callable[[str, list[str]], "str | None"]  # (derived_id, surviving premises) -> text

EVIDENTIAL = ("assert", "negate", "reported_by_other", "inferred")  # modalities that condition a slot
VERIFIED_SOURCE = "verification"  # answers to explicit checks; pinned, not learned


def freeze(value):
    """JSON-style values as hashable objects (lists -> tuples, dicts -> sorted pairs)."""
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, freeze(v)) for k, v in value.items()))
    if isinstance(value, set):
        return tuple(sorted(map(freeze, value), key=repr))
    return value


class KindConflict(ValueError):
    """A slot holds either states or events; mixing them would let one replace the other."""


@dataclass(frozen=True)
class Event:
    event_id: str
    value: object
    probability: float  # that it happened as described
    status: str         # "occurred" | "uncertain" | "retracted"
    t_event: float      # when it happened
    t_recorded: float   # when the agent last learned something about it
    records: int


@dataclass
class StateSpan:
    """One stretch during which reports gave a slot one value.  `valid_*` is about
    the world; `recorded_at` is when the agent first learned of it."""
    value: object
    valid_from: float
    valid_until: float | None
    recorded_at: float
    status: str = "current"  # "current" | "superseded" | "retracted"


def prop_id(subject: str, relation: str, value) -> str:
    return "prop:" + json.dumps([subject, relation, value], default=repr, ensure_ascii=False)


@dataclass
class ErasureReceipt:
    obs_ids: list[str]
    t: float
    reason: str
    erased: list[str] = field(default_factory=list)    # graph node ids removed
    withheld: list[str] = field(default_factory=list)  # derived ids awaiting re-materialisation

    def __contains__(self, node_id: str) -> bool:
        return node_id in self.erased


class Journal:
    """Persistence hooks.  The default keeps everything in process memory."""

    def stale(self) -> bool:
        """Whether another writer has changed what this memory was loaded from."""
        return False

    def observed(self, o: Observation) -> None: ...

    def erasing(self, observations: list[Observation], t: float, reason: str) -> None:
        """Called before any in-memory change, with the ledger already tombstoned."""

    def changed(self, memory: ChronoEpistemicMemory) -> None:
        """Derivations or learned parameters changed."""


class ChronoEpistemicMemory:
    def __init__(self, domain_size: int = 1000, default_rate: float = 1 / 180,
                 rates: dict[str, float] | None = None, hi: float = 0.6, lo: float = 0.4,
                 ledger: Ledger | None = None, rematerialiser: Rematerialiser | None = None,
                 dynamics: dict[str, PhaseType | SetLaw | NumericLaw] | None = None,
                 rate_priors: dict[str, tuple[float, float]] | None = None,
                 implications: dict[str, Sequence[tuple[str, float]]] | None = None,
                 echo_window: float = 0.0):
        self.D = domain_size
        self.default_rate = check_rate(default_rate)
        self.prior_rates: dict[str, float] = {r: check_rate(x) for r, x in (rates or {}).items()}
        self.rates: dict[str, float] = dict(self.prior_rates)  # effective = priors overlaid with fits
        self.fitted: set[str] = set()
        self.dynamics = dict(dynamics or {})  # relations that are age-dependent, set-valued or numeric
        self.rate_priors: dict[str, tuple[float, float]] = dict(rate_priors or {})  # (rate, log-sd)
        if any(not (rate > 0 and sd > 0) for rate, sd in self.rate_priors.values()):
            raise ValueError("a rate prior needs a positive rate and a positive spread")
        self.ledger = ledger if ledger is not None else Ledger()
        self.reliability = SourceReliability()
        self.reliability.fix(VERIFIED_SOURCE, 0.995)
        self.derivation = DerivationReliability()
        self.rules: dict[str, str] = {}  # derived id -> kind of inference that produced it
        self.filters: dict[Slot, SlotFilter] = {}
        self.graph = JustificationGraph(hi=hi, lo=lo)
        self.rematerialiser = rematerialiser
        self.erase_listeners: list[Callable[[ErasureReceipt], None]] = []  # purge indexes, caches, ...
        self._props: dict[str, Premise] = {}
        self.implications = dict(implications or {})  # relation -> [(dependent relation, q)]
        self.echo_window = echo_window  # days before a source repeating itself counts fully again
        # per slot: (valid time, recorded time, observation or None, shock probability)
        self._applied: dict[Slot, list[tuple[float, float, Observation | None, float]]] = defaultdict(list)
        self._said: dict[tuple, float] = {}  # (slot, source, value, modality) -> last valid time
        self._events: dict[Slot, list[Observation]] = {}  # event records, in the order learned
        self._now = 0.0
        self.journal = Journal()
        for o in self.ledger:
            self._anchor(o)
        self._replay()

    # ------------------------------------------------------------ helpers
    @property
    def now(self) -> float:
        return self._now

    def rate(self, relation: str) -> float:
        return self.rates.get(relation, self.default_rate)

    def new_filter(self, relation: str):
        law = self.dynamics.get(relation)
        if law is None:
            return SlotFilter(self.D)
        if isinstance(law, SetLaw):
            return SetFilter(law)
        if isinstance(law, NumericLaw):
            return NumericFilter(law)
        return PhaseTypeFilter(self.D, law)

    def half_life(self, relation: str) -> float:
        law = self.dynamics.get(relation)
        if law is None:
            return half_life(self.rate(relation))
        if isinstance(law, SetLaw):
            return half_life(law.remove_rate)
        if isinstance(law, NumericLaw):
            return half_life(law.jump_rate)
        lo, hi = 0.0, 1.0
        while law.survival(hi) > 0.5:
            hi *= 2
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if law.survival(mid) > 0.5 else (lo, mid)
        return hi

    def _anchor(self, o: Observation) -> None:
        self._now = max(self._now, o.t_recorded)
        if not o.erased:
            self.graph.add_base(f"obs:{o.obs_id}", 1.0, payload=o.obs_id)  # lineage anchor

    def effective_rho(self, o: Observation, weight: float = 1.0) -> float:
        """Source reliability discounted towards chance by extraction confidence
        and, for repetitions, by the echo weight."""
        chance = 1.0 / self.D
        return chance + (self.reliability.rho(o.source) - chance) * o.confidence * weight

    def echo_weight(self, o: Observation, said: dict[tuple, float]) -> float:
        """A source repeating itself is not independent evidence: the repeat
        regains weight linearly over `echo_window` days.  Updates `said`."""
        if self.echo_window <= 0:
            return 1.0
        key = (o.slot, o.source, o.value, o.modality)
        previous = said.get(key)
        said[key] = o.t_event
        return 1.0 if previous is None else min(1.0, abs(o.t_event - previous) / self.echo_window)

    def _rebuild(self, slot: Slot) -> None:
        f = self.new_filter(slot[1])
        said: dict[tuple, float] = {}
        for t, _, o, q in sorted(self._applied[slot], key=lambda x: (x[0], x[1])):
            if o is None:
                f.shock(t, q, self.rate(slot[1]))
            else:
                self._condition(f, o, self.echo_weight(o, said))
        self._said.update(said)
        if self._applied[slot]:
            self.filters[slot] = f
        else:
            self.filters.pop(slot, None)

    def _condition(self, f: SlotFilter, o: Observation, weight: float = 1.0) -> None:
        rho = self.effective_rho(o, weight)
        if weight <= 0:
            f.advance(o.t_event, self.rate(o.relation))
            return
        f.observe(o.t_event, o.value, rho, self.rate(o.relation), negated=o.modality == "negate")

    def _apply(self, o: Observation) -> None:
        """Fold one recorded observation into the derived state."""
        if o.modality == "quarantined" and not o.erased:
            f = self.filters.get(o.slot)
            if f is not None and (f.t is None or o.t_event >= f.t):
                self._grade(f, o)  # build the source's track record without trusting it
            return
        if o.erased or o.modality not in EVIDENTIAL or o.kind == "plan":
            return  # plans and hypotheticals are provenance only
        slot = o.slot
        if o.kind == "event":
            self._events.setdefault(slot, []).append(o)  # never conditions a state, grades or implies
            return
        self._applied[slot].append((o.t_event, o.t_recorded, o, 0.0))
        f = self.filters.get(slot)
        if f is None:
            f = self.filters[slot] = self.new_filter(o.relation)
        if f.t is not None and o.t_event < f.t:
            self._rebuild(slot)  # late report: replay the slot in event-time order
            return
        before = f.map(o.t_event, self.rate(o.relation))[0]
        weight = self.echo_weight(o, self._said)
        if weight >= 1.0:  # echoes do not add to a source's track record either
            self._grade(f, o)
        self._condition(f, o, weight)
        if o.relation in self.implications and before is not None \
                and f.map(o.t_event, self.rate(o.relation))[0] != before:
            self._imply(o)

    def _grade(self, f, o: Observation) -> None:
        agreed = f.grade(o.value, o.t_event, self.rate(o.relation), self.reliability.gate)
        if agreed is not None:
            self.reliability.record(o.source, agreed != (o.modality == "negate"))

    def _imply(self, trigger: Observation) -> None:
        """Implicit invalidation: the trigger's value changed, so dependent slots
        of the same subject have probably changed too."""
        for relation, q in self.implications[trigger.relation]:
            slot = (trigger.subject, relation)
            f = self.filters.get(slot)
            if f is None or not hasattr(f, "shock"):
                continue
            self._applied[slot].append((trigger.t_event, trigger.t_recorded, None, q))
            if f.t is not None and trigger.t_event < f.t:
                self._rebuild(slot)
            else:
                f.shock(trigger.t_event, q, self.rate(relation))

    def _replay(self) -> None:
        self.reliability.reset()
        self.filters.clear()
        self._applied.clear()
        self._said.clear()
        self._events.clear()
        for o in self.ledger:
            self._apply(o)

    def last_evidence(self, subject: str, relation: str) -> float | None:
        """Valid time of the newest report that conditioned the slot (implied
        shocks move the filter's clock but are not evidence about the slot)."""
        times = [t for t, _, o, _ in self._applied.get((subject, relation), ()) if o is not None]
        return max(times, default=None)

    # ----------------------------------------------------------- remember
    def observe(self, subject: str, relation: str, value, source: str, t: float,
                modality: str = "assert", text: str | None = None,
                recorded_at: float | None = None, confidence: float = 1.0,
                kind: str | None = None, event_id: str | None = None, correction: bool = False) -> Observation:
        """`t` is valid time; `recorded_at` is when the agent learned it (default:
        the latest time seen, so late reports stay bitemporally correct).

        `kind` is "state" (default), "event" or "plan".  An event keeps its own
        identity: a new one is created unless `event_id` is given or the same
        value at the same time is restated."""
        recorded = max(t, self._now) if recorded_at is None else recorded_at
        if kind == "plan" or modality == "plan":
            kind, modality = "plan", "plan"
        kind = kind or "state"
        slot, value = (subject, relation), freeze(value)
        if kind != "event" and (event_id is not None or correction):
            raise ValueError("only event records have an event id or correct one")
        if modality in EVIDENTIAL:  # refuse before anything is written
            if slot in (self.filters if kind == "event" else self._events):
                raise KindConflict(f"{subject}.{relation} holds {'states' if kind == 'event' else 'events'}; "
                                   f"it cannot also take {kind} records")
            if kind == "state":
                self._check_domain(slot, value)
        if kind == "event":
            known = self._events.get(slot, [])
            if correction and not any(o.event_id == event_id for o in known):
                raise KeyError(f"no event {event_id!r} of {subject}.{relation} to correct")
            if event_id is None:
                event_id = next((o.event_id for o in known if o.value == value and o.t_event == t), None)
            said = {o.value for o in known if o.event_id == event_id} if event_id is not None else set()
            if modality in EVIDENTIAL and value not in said and len(said) >= self.D:
                raise DomainExhausted(f"one event of {subject}.{relation} already has {self.D} different values")
        o = self.ledger.append(subject, relation, value, source, t, recorded, modality, text,
                               confidence=confidence, kind=kind, event_id=event_id, correction=correction)
        if kind == "event" and o.event_id is None:
            o.event_id = f"event:{o.obs_id}"
        try:
            self.journal.observed(o)
        except Exception:
            self.ledger.discard(o.obs_id)
            raise
        self._anchor(o)
        self._apply(o)
        return o

    def correct_event(self, subject: str, relation: str, event_id: str, value, source: str,
                      t: float | None = None) -> Observation:
        """"It was $40, not $50": the earlier records stay as history, and what
        happened (and when) is now taken from this one."""
        when = self._event_time(subject, relation, event_id)
        return self.observe(subject, relation, value, source, when, recorded_at=max(self._now, t or self._now),
                            kind="event", event_id=event_id, correction=True)

    def retract_event(self, subject: str, relation: str, event_id: str, source: str,
                      t: float | None = None) -> Observation:
        """"That never happened": a revision, not an erasure."""
        when = self._event_time(subject, relation, event_id)
        value = self._summarise([o for o in self._events[(subject, relation)] if o.event_id == event_id]).value
        return self.observe(subject, relation, value, source, when, modality="negate",
                            recorded_at=max(self._now, t or self._now), kind="event", event_id=event_id,
                            correction=True)

    def _event_time(self, subject: str, relation: str, event_id: str) -> float:
        for o in reversed(self._events.get((subject, relation), [])):
            if o.event_id == event_id:
                return o.t_event
        raise KeyError(f"no event {event_id!r} of {subject}.{relation}")

    def _summarise(self, records: list[Observation]) -> Event:
        """One occurrence from its records.  A correction replaces what came
        before it; later reports about it are weighed by source reliability."""
        start = max((i for i, o in enumerate(records) if o.correction), default=0)
        used = records[start:]
        f = SlotFilter(self.D)
        for i, o in enumerate(used):
            f.observe(float(i), o.value, self.effective_rho(o), 0.0, negated=o.modality == "negate")
        said = [o.value for o in reversed(used) if o.modality != "negate"]
        value = max(said, key=f.prob) if said else used[-1].value  # best supported; ties go to the latest
        p = f.prob(value)
        status = "occurred" if p >= self.graph.hi else "retracted" if p <= self.graph.lo else "uncertain"
        return Event(used[0].event_id, value, p, status, used[-1].t_event,
                     max(o.t_recorded for o in records), len(records))

    def event_slots(self) -> list[Slot]:
        return list(self._events)

    def events(self, subject: str, relation: str, t: float | None = None) -> list[Event]:
        """Every occurrence recorded for a slot that had happened by time t."""
        grouped: dict[str, list[Observation]] = {}
        for o in self._events.get((subject, relation), []):
            grouped.setdefault(o.event_id, []).append(o)
        t = self._now if t is None else t
        out = [self._summarise(records) for records in grouped.values()]
        return sorted((e for e in out if e.t_event <= t), key=lambda e: (e.t_event, e.event_id))

    def state_history(self, subject: str, relation: str) -> list[StateSpan]:
        """The reported values of a slot over valid time.  Supersession closes a
        span; it never removes one.  This is the record, not the belief: reports
        are taken as given, without weighing their sources."""
        spans: list[StateSpan] = []
        current = None
        for o in self.history(subject, relation):
            if o.kind != "state" or o.modality not in EVIDENTIAL:
                continue
            if o.modality == "negate":
                if current is not None and current.value == o.value:
                    current.valid_until, current.status, current = o.t_event, "retracted", None
            elif current is None or current.value != o.value:
                if current is not None:
                    current.valid_until, current.status = o.t_event, "superseded"
                current = StateSpan(o.value, o.t_event, None, o.t_recorded)
                spans.append(current)
        return spans

    def _check_domain(self, slot: Slot, value) -> None:
        f = self.filters.get(slot)
        if isinstance(f, (SlotFilter, PhaseTypeFilter)) and f.full and value not in f.p:
            raise DomainExhausted(f"{slot[0]}.{slot[1]} already holds {self.D} different values; "
                                  "raise domain_size, or record occurrences as events")

    def set_reliability(self, source: str, rho: float) -> None:
        """Retroactive re-scoring, e.g. after a source is found to be poisoned."""
        self.reliability.fix(source, rho)
        self._replay()
        self.journal.changed(self)

    def replay(self) -> None:
        """Recompute all derived state from the ledger (after a configuration change)."""
        self._replay()

    # -------------------------------------------------------------- derive
    def derive(self, did: str, statement: str, justifications: Sequence[Justification],
               rule: str = "default") -> None:
        """justifications: [(premises, lineage_ids, q)].  A premise is a slot
        proposition (subject, relation, value) or the id of another derived
        belief ("der:x"); lineage lists what the deriving model actually read.
        A derivation that cites nothing, or cites something unknown, is refused.
        With q=None the reliability learned for `rule` is used."""
        if not justifications:
            raise ValueError("cite-or-don't-write: a derived belief must cite its support")
        js, new_props = [], {}
        for premises, lineage, q in justifications:
            if not premises and not lineage:
                raise ValueError("cite-or-don't-write: a derived belief must cite its support")
            q = self.derivation.q(rule) if q is None else q
            if not 0 < q <= 1:
                raise ValueError("inference reliability q must be in (0, 1]")
            ids = []
            for premise in premises:
                if isinstance(premise, str):
                    ids.append(premise)
                    continue
                s, r, v = premise[0], premise[1], freeze(premise[2])
                pid = prop_id(s, r, v)
                if pid not in self.graph.nodes:
                    if not self.ledger.supports((s, r), v):
                        raise KeyError(f"premise {s}.{r}={v!r} has no observation: cite-or-don't-write")
                    new_props[pid] = (s, r, v)
                ids.append(pid)
            ids += [x if str(x).startswith(("obs:", "der:")) else f"obs:{x}" for x in lineage]
            js.append((ids, q))
        missing = {i for ids, _ in js for i in ids if i not in self.graph.nodes and i not in new_props}
        if missing:
            raise KeyError(f"unknown premises {sorted(missing)}: cite-or-don't-write")
        if f"der:{did}" in self.graph.nodes:
            raise KeyError(f"duplicate derived belief {did}")
        for pid, prop in new_props.items():
            self.graph.add_base(pid, 0.0)
            self._props[pid] = prop
        self.graph.add_derived(f"der:{did}", js, payload=statement)
        self.rules[did] = rule
        self.journal.changed(self)

    def feedback(self, did: str, valid: bool, t: float | None = None) -> None:
        """Record whether a derived belief turned out to be right."""
        node = self.graph.nodes[f"der:{did}"]
        if len(node.justifications) != 1:
            return  # the outcome cannot be attributed to one inference step
        premises = [p for p in node.justifications[0][0] if not p.startswith("obs:")]
        t = self._now if t is None else t
        confidence = self.graph.joint(premises, lambda k: self.prop_conf(k, t), self._exclusive_group)
        if not confidence.exact:
            return  # learning from an approximate premise confidence would bias q
        self.derivation.record(self.rules.get(did, "default"), did, confidence.probability, valid)
        self.journal.changed(self)

    def rematerialise(self, did: str, statement: str) -> None:
        """Replace the content of a withheld derived belief with text produced
        from its surviving justifications only."""
        node = self.graph.nodes[f"der:{did}"]
        node.payload, node.withheld = statement, False
        self.journal.changed(self)

    def statement(self, did: str) -> str | None:
        node = self.graph.nodes.get(f"der:{did}")
        return None if node is None or node.withheld else node.payload

    def premises(self, did: str) -> list[str]:
        """Human-readable premises of the surviving justifications of a derived belief."""
        out: list[str] = []
        for prem, _ in self.graph.nodes[f"der:{did}"].justifications:
            for p in sorted(prem):
                if p in self._props:
                    s, r, v = self._props[p]
                    out.append(f"{s}.{r} = {v!r}")
                elif p.startswith("der:") and not self.graph.nodes[p].withheld:
                    out.append(str(self.graph.nodes[p].payload))
        return list(dict.fromkeys(out))

    # -------------------------------------------------------------- recall
    def belief(self, subject: str, relation: str, t: float | None = None):
        f = self.filters.get((subject, relation))
        if f is None:
            return None, 0.0
        return f.map(self._now if t is None else t, self.rate(relation))

    def belief_as_of(self, subject: str, relation: str, valid_at: float, known_at: float):
        """Bitemporal query: what would we have said about time `valid_at`,
        using only reports recorded by `known_at`?"""
        f = self.new_filter(relation)
        for o in self.ledger.slot_history((subject, relation), as_of=known_at):
            if o.kind == "state" and o.modality in EVIDENTIAL and o.t_event <= valid_at:
                self._condition(f, o)
        return (None, 0.0) if f.t is None else f.map(valid_at, self.rate(relation))

    def prop_conf(self, pid: str, t: float) -> float:
        if pid.startswith("obs:"):
            return 1.0
        return self.prop_conf_of(*self._props[pid], t)

    def prop_conf_of(self, subject: str, relation: str, value, t: float | None = None) -> float:
        """P(slot = value) at time t; for an event slot, P(such an event happened by t)."""
        t = self._now if t is None else t
        value = freeze(value)
        records = self._events.get((subject, relation))
        if records is not None:
            about = {o.event_id for o in records if o.value == value}
            miss = 1.0
            for event in self.events(subject, relation, t):
                if event.event_id in about and event.value == value:
                    miss *= 1.0 - event.probability
            return 1.0 - miss
        f = self.filters.get((subject, relation))
        return 0.0 if f is None else f.prob(value, t, self.rate(relation))

    def _exclusive_group(self, pid: str, props: dict[str, Premise] | None = None) -> str:
        """Values of one categorical slot exclude each other; set members,
        numeric ranges and separate events do not."""
        prop = (self._props if props is None else props).get(pid)
        if prop is not None and (prop[0], prop[1]) not in self._events \
                and not isinstance(self.dynamics.get(prop[1]), (SetLaw, NumericLaw)):
            return f"slot:{prop[0]}|{prop[1]}"
        return pid

    def node_id(self, belief) -> str | None:
        """Graph id of a derived id ("badge" or "der:badge") or of a premise tuple."""
        if isinstance(belief, str):
            nid = belief if belief.startswith(("der:", "prop:")) else f"der:{belief}"
        else:
            nid = prop_id(belief[0], belief[1], freeze(belief[2]))
        return nid if nid in self.graph.nodes else None

    def infer(self, beliefs: Sequence[object], t: float | None = None, assume: Sequence[str] = (),
              exact_required: bool = False, override: dict[str, float] | None = None,
              max_worlds: int = 4096) -> Inference:
        """Joint probability that every belief holds at time t, with shared and
        mutually exclusive support handled, and whether that number is exact.
        `assume` lists proposition ids to take as true; `override` replaces the
        probability of some propositions (used to price a verification)."""
        t = self._now if t is None else t
        props = dict(self._props)
        ids = []
        for b in beliefs:
            nid = self.node_id(b)
            if nid is None:
                if isinstance(b, str):
                    return Inference(0.0, True, "unknown belief", max_worlds=max_worlds)
                nid = prop_id(b[0], b[1], freeze(b[2]))  # a proposition no derivation has cited
                props[nid] = (b[0], b[1], freeze(b[2]))
            ids.append(nid)
        assumed = set(assume)
        taken = {self._exclusive_group(p, props) for p in assumed}
        given = override or {}

        def group(k: str) -> str:
            return self._exclusive_group(k, props)

        def conf(k: str) -> float:
            if k in assumed:
                return 1.0
            if group(k) in taken:
                return 0.0
            if k in given:
                return given[k]
            if k in props:
                return self.prop_conf_of(*props[k], t)
            return self.prop_conf(k, t)

        result = self.graph.joint(ids, conf, group, max_worlds, exact_required)
        if result.exact and self._overlapping_ranges(ids, props):
            result = Inference(result.probability, False, "numeric ranges treated as independent", result.worlds,
                               max_worlds, result.shared_variables, result.impossible_justifications)
            if exact_required:
                raise InexactInference(result)
        return result

    def _overlapping_ranges(self, ids: Sequence[str], props: dict[str, Premise]) -> bool:
        """Two different values of one numeric slot are neither exclusive nor independent."""
        seen: dict[tuple[str, str], str] = {}
        stack, visited = list(ids), set()
        while stack:
            k = stack.pop()
            if k in visited:
                continue
            visited.add(k)
            if k in props and isinstance(self.dynamics.get(props[k][1]), NumericLaw):
                if seen.setdefault(props[k][:2], k) != k:
                    return True
            if k in self.graph.nodes:
                stack.extend(p for prem, _ in self.graph.nodes[k].justifications for p in prem)
        return False

    def validity(self, beliefs: Sequence[object], t: float | None = None,
                 assume: Sequence[str] = (), exact_required: bool = False) -> float:
        """`infer` as a plain number; warns if that number is an approximation."""
        result = self.infer(beliefs, t, assume, exact_required)
        if not result.exact:
            warnings.warn(f"approximate probability ({result.method})", InexactWarning, stacklevel=2)
        return result.probability

    def support(self, beliefs: Sequence[object]) -> dict[str, Premise]:
        """Every slot proposition that the beliefs rest on."""
        out, stack = {}, [n for n in (self.node_id(b) for b in beliefs) if n]
        while stack:
            k = stack.pop()
            if k in self._props:
                out[k] = self._props[k]
            for prem, _ in self.graph.nodes[k].justifications:
                stack.extend(prem)
        return out

    def derived(self, did: str, t: float | None = None) -> float:
        return self.validity([f"der:{did}"], t)

    def history(self, subject: str, relation: str, as_of: float | None = None) -> list[Observation]:
        return self.ledger.slot_history((subject, relation), as_of)

    # -------------------------------------------------------------- forget
    def erase(self, obs_id: str, t: float, reason: str = "user_request") -> ErasureReceipt:
        return self._erase([obs_id], t, reason)

    def forget(self, subject: str, relation: str | None = None, value=None, *, t: float | None = None,
               reason: str = "user_request", event_id: str | None = None) -> ErasureReceipt:
        """Privacy erasure by selector: "forget my diagnosis" means every record
        of the slot (or of one value, one event, or a whole subject), not a single
        one.  To say that something changed or never happened, record that instead
        (`observe`, `correct_event`, `retract_event`): history is then kept."""
        value = freeze(value)
        ids = [o.obs_id for o in self.ledger
               if not o.erased and o.subject == subject
               and (relation is None or o.relation == relation) and (value is None or o.value == value)
               and (event_id is None or o.event_id == event_id)]
        return self._erase(ids, self._now if t is None else t, reason)

    def _erase(self, obs_ids: list[str], t: float, reason: str) -> ErasureReceipt:
        live = [i for i in obs_ids if not self.ledger.get(i).erased]
        receipt = ErasureReceipt(live, t, reason)
        if not live:
            return receipt
        targets = []
        for obs_id in live:
            o = self.ledger.get(obs_id)
            targets.append((obs_id, o.slot, o.value))
            self.ledger.erase(obs_id, t, reason)
        self.journal.erasing([self.ledger.get(i) for i in live], t, reason)  # destroy content first
        for obs_id, slot, value in targets:
            receipt.erased += self.graph.erase(f"obs:{obs_id}")
            # If no other live report mentions the value, the proposition itself
            # is erased content: remove it and everything that rests only on it.
            pid = prop_id(slot[0], slot[1], value)
            if pid in self._props and not self.ledger.supports(slot, value):
                receipt.erased += self.graph.erase(pid)
        for gone in receipt.erased:
            self._props.pop(gone, None)
            if gone.startswith("der:"):
                self.derivation.forget(gone[len("der:"):])
                self.rules.pop(gone[len("der:"):], None)
        if self.fitted:
            self.refit_rates(self.fitted)  # fitted rates must not remember the erased report
        else:
            self._replay()
        self._rematerialise_withheld()
        receipt.withheld = [k for k, n in self.graph.nodes.items() if n.withheld]
        self.journal.changed(self)
        for listener in self.erase_listeners:
            listener(receipt)
        return receipt

    def _rematerialise_withheld(self) -> None:
        if self.rematerialiser is None:
            return
        for nid, n in sorted(self.graph.nodes.items(), key=lambda kv: kv[1].rank):
            if n.withheld:
                did = nid[len("der:"):]
                text = self.rematerialiser(did, self.premises(did))
                if text is not None:
                    self.rematerialise(did, text)

    # ---------------------------------------------------------- reconsider
    def sequences(self) -> dict[str, list[list[tuple[float, object, float]]]]:
        """Per relation, the report sequences used to fit change rates."""
        by_rel = defaultdict(list)
        for slot in self.ledger.slots():
            said: dict[tuple, float] = {}
            seq = []
            for o in self.ledger.slot_history(slot):
                if o.kind == "state" and o.modality in EVIDENTIAL:
                    weight = self.echo_weight(o, said)
                    if weight > 0:
                        seq.append((o.t_event, o.value, self.effective_rho(o, weight), o.modality == "negate"))
            if seq:
                by_rel[slot[1]].append(seq)
        return by_rel

    def refit_rates(self, relations: Iterable[str] | None = None) -> dict[str, float]:
        wanted = None if relations is None else set(relations)
        # Fit from reliabilities estimated under the prior rates, so the result
        # depends only on the live ledger and the configuration.
        self.rates, self.fitted = dict(self.prior_rates), set()
        self._replay()
        by_rel = self.sequences()
        for rel in sorted(by_rel if wanted is None else wanted & by_rel.keys()):
            if rel in self.dynamics:
                continue  # an explicit age-dependent law is configuration, not refitted here
            self.rates[rel] = fit_rate(by_rel[rel], self.D, prior=self.rate_priors.get(rel))
            self.fitted.add(rel)
        self._replay()
        self.journal.changed(self)
        return dict(self.rates)

    def to_verify(self, t: float, cost_error: float, cost_verify: float) -> list[tuple[Slot, object, float]]:
        out = []
        for slot, f in self.filters.items():
            v, p = f.map(t, self.rate(slot[1]))
            if v is not None and should_verify(p, cost_error, cost_verify):
                out.append((slot, v, p))
        return sorted(out, key=lambda x: x[2])

    def horizon(self, relation: str, cost_error: float, cost_verify: float, p0: float = 0.99) -> float:
        return reverification_horizon(p0, self.rate(relation), cost_error, cost_verify)

    # ------------------------------------------------------------- explain
    def status(self, p: float) -> str:
        if p >= self.graph.hi:
            return "current"
        return "uncertain: re-verify before relying" if p > self.graph.lo else "probably outdated"

    def render_context(self, t: float | None = None, min_conf: float = 0.05) -> str:
        """Epistemic rendering for the LLM prompt: value + confidence + age +
        status, so the model can hedge or ask instead of asserting stale facts."""
        t = self._now if t is None else t
        lines = []
        for (s, r), f in sorted(self.filters.items()):
            v, p = f.map(t, self.rate(r))
            if v is None or p < min_conf or not math.isfinite(p):
                continue
            last = self.last_evidence(s, r)
            age = t - last if last is not None else 0.0
            lines.append(f"- {s}.{r} = {v!r}  [p={p:.2f}; last evidence {age:.0f}d ago; "
                         f"half-life {self.half_life(r):.0f}d; {self.status(p)}]")
        for s, r in sorted(self._events):
            for e in self.events(s, r, t):
                if e.status != "retracted" and e.probability >= min_conf:
                    lines.append(f"- (event) {s}.{r} = {e.value!r}  [p={e.probability:.2f}; day {e.t_event:g}]")
        for nid, n in self.graph.nodes.items():
            if nid.startswith("der:") and not n.withheld:
                c = self.infer([nid], t)
                if c.probability >= min_conf:
                    mark = "" if c.exact else "; approximate"
                    lines.append(f"- (derived) {n.payload}  [p={c.probability:.2f}{mark}]")
        return "\n".join(lines)
