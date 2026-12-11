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

import copy
import json
import math
import warnings
from bisect import insort
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field

from .hazard import RATE_MODES, RateEstimate, RefitSchedule, evidence, fit_rate, fit_rates, half_life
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


SHOCK_MODES = ("map", "continuous")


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
                 echo_window: float = 0.0, rate_mode: str | None = None,
                 refit_schedule: RefitSchedule | None = None, shock_mode: str = "map"):
        """`rate_mode` says where change rates come from (see hazard.RATE_MODES).
        Left unset, rates are configured and `refit_rates` fits the whole ledger
        when called.  `shock_mode` says how a change of a fact casts doubt on the facts
        that depend on it: "map" (the default) by the full strength of the link when
        the most probable value changes, "continuous" by the strength times the
        probability that the value changed since the last word on it."""
        if shock_mode not in SHOCK_MODES:
            raise ValueError(f"shock_mode must be one of {SHOCK_MODES}")
        self.shock_mode = shock_mode
        if rate_mode is not None and rate_mode not in RATE_MODES:
            raise ValueError(f"rate_mode must be one of {RATE_MODES}")
        if refit_schedule is not None and rate_mode != "history_learned":
            raise ValueError("a refit schedule applies to history_learned rates only")
        self.D = domain_size
        self.default_rate = check_rate(default_rate)
        self.prior_rates: dict[str, float] = {r: check_rate(x) for r, x in (rates or {}).items()}
        self.rates: dict[str, float] = dict(self.prior_rates)  # effective = priors overlaid with fits
        self.fitted: set[str] = set()
        self.dynamics = dict(dynamics or {})  # relations that are age-dependent, set-valued or numeric
        self.rate_priors: dict[str, tuple[float, float]] = dict(rate_priors or {})  # (rate, log-sd)
        if any(not (rate > 0 and sd > 0) for rate, sd in self.rate_priors.values()):
            raise ValueError("a rate prior needs a positive rate and a positive spread")
        self.rate_mode = rate_mode
        self.refit_schedule = (refit_schedule or RefitSchedule()) if rate_mode == "history_learned" else None
        self.estimates: dict[str, RateEstimate] = {}  # evidence behind each fitted rate
        self._pooled: RateEstimate | None = None      # history_learned: the rate of unseen relations
        # relation -> [(day set, or None if configuration; rate; source)]
        self._settings: dict[str, list[tuple[float | None, float, str]]] = {
            r: [(None, x, "configured")] for r, x in self.prior_rates.items()}
        self._recorded: list[float] = []   # recording days of the state reports, ascending
        self._fit_size = 0                 # how many of them the current history-learned fit used
        self._snapshots: dict[float, ChronoEpistemicMemory] = {}
        self.rate_log: list[dict] | None = None  # set to [] to log the rate behind every prediction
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
        # (subject, relations tied by implication rules) -> their state reports, in the order learned
        self._linked: dict[tuple[str, frozenset[str]], list[Observation]] = {}
        self._events: dict[Slot, list[Observation]] = {}  # event records, in the order learned
        self._now = 0.0
        self.journal = Journal()
        for o in self.ledger:
            self._anchor(o)
        self.replay()

    # ------------------------------------------------------------ helpers
    @property
    def now(self) -> float:
        return self._now

    def rate(self, relation: str) -> float:
        known = self.rates.get(relation)
        if known is not None:
            return known
        return self.default_rate if self._pooled is None else self._pooled.rate

    def rate_info(self, relation: str) -> RateEstimate:
        """The rate used for a relation, where it came from and what supports it."""
        if relation in self.estimates:
            return self.estimates[relation]
        if relation in self.rates:
            settings = self._settings.get(relation)
            source = "fitted" if relation in self.fitted else settings[-1][2] if settings else "configured"
            return RateEstimate(relation, self.rates[relation], source)
        if self._pooled is not None:
            return RateEstimate(relation, self._pooled.rate, "pooled", prior=self._pooled.rate,
                                through=self._pooled.through)
        return RateEstimate(relation, self.default_rate, "default")

    def set_rate(self, relation: str, rate: float, source: str = "configured", at: float | None = None) -> None:
        """Give a relation its rate: configured, or a model's estimate (`source="model"`).
        `at` is the day the estimate became available; earlier replays do not see it."""
        if source not in ("configured", "model"):
            raise ValueError('source must be "configured" or "model"')
        if self.rate_mode == "history_learned":
            raise ValueError("history_learned rates are fitted; pass priors as rates= or rate_priors=")
        if self.rate_mode == "fixed" and source != "configured":
            raise ValueError("rate_mode is fixed: only configured rates are accepted")
        self.prior_rates[relation] = self.rates[relation] = check_rate(rate)
        self.fitted.discard(relation)
        self.estimates.pop(relation, None)
        self._settings.setdefault(relation, []).append((at, rate, source))
        self._snapshots.clear()
        if any(slot[1] == relation for slot in self.filters):
            self._replay()
            self.journal.changed(self)

    def _log_rate(self, subject: str, relation: str, t: float) -> None:
        if self.rate_log is not None and relation not in self.dynamics:
            self.rate_log.append({"subject": subject, "t": t, **asdict(self.rate_info(relation))})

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
        f.observe(o.t_event, o.value, rho, self.rate(o.relation), negated=o.modality == "negate",
                  question=self._question(f, o))

    @staticmethod
    def _question(f, o: Observation) -> str | None:
        """An answer to a check is not a volunteered report: how it is read depends on the kind of filter."""
        if o.source != VERIFIED_SOURCE:
            return None
        return "open" if isinstance(f, (SlotFilter, PhaseTypeFilter)) else "closed"

    def _apply(self, o: Observation) -> None:
        """Fold one recorded observation into the derived state."""
        self._snapshots.clear()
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
        insort(self._recorded, o.t_recorded)
        f = self.filters.get(slot)
        if f is None:
            f = self.filters[slot] = self.new_filter(o.relation)
        late = f.t is not None and o.t_event < f.t
        family = self._family(o.relation)
        if family is not None:
            history = self._linked.setdefault((o.subject, family), [])
            history.append(o)
            # behind this slot, or behind one its changes bear on or that bears on it
            if any((g := self.filters.get((o.subject, r))) is not None and g.t is not None and o.t_event < g.t
                   for r in family):
                if not late and self.echo_weight(o, dict(self._said)) >= 1.0:
                    self._grade(f, o)
                self._replay_linked(history)
                return
        self._applied[slot].append((o.t_event, o.t_recorded, o, 0.0))
        if late:
            self._rebuild(slot)  # late report: replay the slot in event-time order
            return
        weight = self.echo_weight(o, self._said)
        if weight >= 1.0:  # echoes do not add to a source's track record either
            self._grade(f, o)
        self._take(o, weight, self.filters, self._applied)

    def _grade(self, f, o: Observation) -> None:
        agreed = f.grade(o.value, o.t_event, self.rate(o.relation), self.reliability.gate)
        if agreed is not None:
            self.reliability.record(o.source, agreed != (o.modality == "negate"))

    def _take(self, o: Observation, weight: float, filters: dict, applied: dict) -> None:
        """Condition the report's slot on it and, if that changes the believed
        value, cast doubt on the slots the change bears on.  `o` must not be
        older than anything these filters have seen."""
        f, rate = filters[o.slot], self.rate(o.relation)
        before = f.map(o.t_event, rate)[0]
        moved = None
        if self.shock_mode == "continuous" and o.relation in self.implications and hasattr(f, "jump_probability"):
            moved = 0.0 if weight <= 0 else f.jump_probability(
                o.t_event, o.value, self.effective_rho(o, weight), rate, negated=o.modality == "negate",
                question=self._question(f, o))
        self._condition(f, o, weight)
        if o.relation not in self.implications:
            return
        if moved is not None:
            if moved > 0.0:
                self._imply(o, filters, applied, moved)
        elif before is not None and f.map(o.t_event, rate)[0] != before:
            self._imply(o, filters, applied)

    def _imply(self, trigger: Observation, filters: dict, applied: dict, scale: float = 1.0) -> None:
        """Implicit invalidation: the trigger's value changed, so dependent slots
        of the same subject have probably changed too.  `scale` is the probability
        that it did change, where that is not taken as certain."""
        for relation, q in self.implications[trigger.relation]:
            slot = (trigger.subject, relation)
            f = filters.get(slot)
            if f is None or not hasattr(f, "shock"):
                continue
            applied[slot].append((trigger.t_event, trigger.t_recorded, None, q * scale))
            f.shock(trigger.t_event, q * scale, self.rate(relation))

    def _family(self, relation: str) -> frozenset[str] | None:
        """The relations that implication rules tie to this one, directly or
        through others; None if no rule mentions it."""
        found, stack, tied = {relation}, [relation], False
        while stack:
            here = stack.pop()
            for parent, children in self.implications.items():
                names = [child for child, _ in children]
                others = names if parent == here else [parent] if here in names else []
                tied |= bool(others)
                stack += [r for r in others if r not in found]
                found.update(others)
        return frozenset(found) if tied else None

    def _replay_linked(self, history: list[Observation]) -> None:
        """Replay, in event-time order, one subject's slots that implication rules
        tie together.  A late report can change when a value changed, and so
        which doubts that raised elsewhere: they are all drawn again from the
        history, never added to the ones drawn before."""
        filters, applied, said = {}, {}, {}
        for o in sorted(history, key=lambda o: (o.t_event, o.t_recorded)):
            if o.slot not in filters:
                filters[o.slot], applied[o.slot] = self.new_filter(o.relation), []
            applied[o.slot].append((o.t_event, o.t_recorded, o, 0.0))
            self._take(o, self.echo_weight(o, said), filters, applied)
        self.filters.update(filters)
        self._applied.update(applied)
        self._said.update(said)

    def _replay(self) -> None:
        self.reliability.reset()
        self.filters.clear()
        self._applied.clear()
        self._said.clear()
        self._linked.clear()
        self._events.clear()
        self._recorded.clear()
        self._snapshots.clear()
        for o in self.ledger:
            self._apply(o)

    def _memory_of(self, records: Iterable[Observation], **config) -> ChronoEpistemicMemory:
        """A memory with this configuration that has received only these records."""
        ledger = Ledger()
        for o in records:
            ledger.restore(copy.copy(o), None)
        memory = ChronoEpistemicMemory(
            self.D, self.default_rate, hi=self.graph.hi, lo=self.graph.lo, ledger=ledger, dynamics=self.dynamics,
            rate_priors=self.rate_priors, implications=self.implications, echo_window=self.echo_window,
            **{"shock_mode": self.shock_mode, **config})
        memory.reliability.fixed.update(self.reliability.fixed)
        memory.replay()
        return memory

    def hypothetical(self, slot: Slot) -> ChronoEpistemicMemory:
        """A throwaway copy to which records about `slot` can be added without
        touching this memory, so that an answer can be priced with the very
        update that would follow it.  What observing the slot cannot change is
        shared with this memory."""
        if self.refit_schedule is not None:  # any record can trigger a refit, which rewrites everything
            return copy.deepcopy(self, {id(self.journal): Journal(), id(self.rematerialiser): self.rematerialiser,
                                        id(self.erase_listeners): []})
        twin = copy.copy(self)
        twin.journal, twin.rate_log, twin._snapshots, twin._recorded = Journal(), None, {}, []
        twin.ledger, twin.graph = self.ledger.fork(slot), self.graph.fork()
        twin.reliability, twin._said = self.reliability.fork(), dict(self._said)
        twin.filters, twin._events = dict(self.filters), dict(self._events)
        twin._applied, twin._linked = defaultdict(list, self._applied), dict(self._linked)
        family = self._family(slot[1])
        if (slot[0], family) in twin._linked:
            twin._linked[slot[0], family] = list(twin._linked[slot[0], family])
        for s in (slot, *((slot[0], relation) for relation, _ in self.implications.get(slot[1], ()))):
            if s in twin.filters:
                twin.filters[s] = copy.deepcopy(twin.filters[s])
            if s in twin._applied:
                twin._applied[s] = list(twin._applied[s])
        if slot in twin._events:
            twin._events[slot] = list(twin._events[slot])
        return twin

    def _refit_if_due(self) -> bool:
        """Bring history-learned rates up to the latest refit boundary.  The fit
        runs on a memory holding only the reports before it, so neither rates nor
        source reliabilities see anything later."""
        if self.refit_schedule is None:
            return False
        usable = self.refit_schedule.usable(self._recorded, self._now)
        if usable == self._fit_size:
            return False
        self._fit_size = usable
        live = [o for o in self.ledger if not o.erased]
        reports = sorted((o for o in live if o.kind == "state" and o.modality in EVIDENTIAL),
                         key=lambda o: o.t_recorded)[:usable]
        self.estimates, self._pooled = {}, None
        if reports:
            through, chosen = reports[-1].t_recorded, {o.obs_id for o in reports}
            seen = [o for o in live if o.obs_id in chosen or (o.modality == "quarantined" and o.t_recorded <= through)]
            scratch = self._memory_of(seen, rates=self.prior_rates)
            sequences = {r: s for r, s in scratch.sequences().items() if r not in self.dynamics}
            self._pooled, self.estimates = fit_rates(sequences, self.D, self.default_rate, self.prior_rates,
                                                     self.rate_priors, through=through)
        self.rates = {**self.prior_rates, **{r: e.rate for r, e in self.estimates.items()}}
        self.fitted = set(self.estimates)
        self._replay()
        return True

    def advance_clock(self, t: float) -> None:
        """Let time pass without a report, so that scheduled refits happen."""
        self._now = max(self._now, t)
        self._snapshots.clear()
        self._refit_if_due()

    def as_known_at(self, known_at: float) -> ChronoEpistemicMemory:
        """This memory as it stood at day `known_at`: only records learned by then,
        and only rates and source reliabilities estimated from them.  Reports added
        since cannot change what it predicts.  Slot and event beliefs only:
        derivations are not time-stamped, and erased records stay erased."""
        if known_at not in self._snapshots:
            settings = {r: [s for s in all_ if s[0] is None or s[0] <= known_at] for r, all_ in self._settings.items()}
            then = self._memory_of(
                (o for o in self.ledger if not o.erased and o.t_recorded <= known_at),
                rates={r: s[-1][1] for r, s in settings.items() if s}, rate_mode=self.rate_mode,
                refit_schedule=self.refit_schedule)
            then._settings = {r: s for r, s in settings.items() if s}
            then.advance_clock(known_at)
            if self.rate_mode is None and self.fitted:
                then.refit_rates(self.fitted)
            self._snapshots[known_at] = then
        return self._snapshots[known_at]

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
        if self._fit_size and o.t_recorded <= self._recorded[self._fit_size - 1]:
            self._fit_size = -1  # a back-dated record entered the part already fitted
        self._refit_if_due()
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

    def _weigh(self, records: list[Observation]) -> tuple[list[Observation], SlotFilter]:
        """The records of one occurrence that count, and what they say its value is."""
        start = max((i for i, o in enumerate(records) if o.correction), default=0)
        used = records[start:]
        f = SlotFilter(self.D)
        for i, o in enumerate(used):
            f.observe(float(i), o.value, self.effective_rho(o), 0.0, negated=o.modality == "negate",
                      question="closed" if o.source == VERIFIED_SOURCE else None)
        return used, f

    def event_about(self, subject: str, relation: str, value, t: float) -> tuple[str, float, float] | None:
        """The occurrence a check of `value` is about: of those some report gave
        that value, the one most likely to have had it.  Returns its id, its day
        and that probability, or None if no occurrence was ever given the value."""
        grouped: dict[str, list[Observation]] = {}
        for o in self._events.get((subject, relation), []):
            grouped.setdefault(o.event_id, []).append(o)
        best = None
        for event_id, records in grouped.items():
            if all(o.value != value for o in records):
                continue
            used, f = self._weigh(records)
            if used[-1].t_event <= t and (best is None or f.prob(value) > best[2]):
                best = (event_id, used[-1].t_event, f.prob(value))
        return best

    def _summarise(self, records: list[Observation]) -> Event:
        """One occurrence from its records.  A correction replaces what came
        before it; later reports about it are weighed by source reliability."""
        used, f = self._weigh(records)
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
        self.replay()
        self.journal.changed(self)

    def replay(self) -> None:
        """Recompute all derived state from the ledger (after a configuration change)."""
        self._replay()
        self._fit_size = -1 if self.refit_schedule else 0
        self._refit_if_due()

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
        t = self._now if t is None else t
        self._log_rate(subject, relation, t)
        return f.map(t, self.rate(relation))

    def belief_as_of(self, subject: str, relation: str, valid_at: float, known_at: float):
        """Bitemporal query: what would we have said about time `valid_at`,
        using only reports recorded by `known_at`?"""
        then, slot = self.as_known_at(known_at), (subject, relation)
        f, said = then.new_filter(relation), {}
        for t, _, o, q in sorted(then._applied.get(slot, ()), key=lambda x: (x[0], x[1])):
            if t > valid_at:
                break
            if o is None:
                f.shock(t, q, then.rate(relation))
            else:
                then._condition(f, o, then.echo_weight(o, said))
        if f.t is None:
            return None, 0.0
        if self.rate_log is not None and relation not in self.dynamics:
            self.rate_log.append({"subject": subject, "t": valid_at, **asdict(then.rate_info(relation))})
        return f.map(valid_at, then.rate(relation))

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
        if f is None:
            return 0.0
        self._log_rate(subject, relation, t)
        return f.prob(value, t, self.rate(relation))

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
              max_worlds: int = 4096, substitute: dict[str, Premise] | None = None) -> Inference:
        """Joint probability that every belief holds at time t, with shared and
        mutually exclusive support handled, and whether that number is exact.
        `assume` lists proposition ids to take as true; `override` replaces the
        probability of some propositions.  `substitute` maps a proposition id to
        another (subject, relation, value) that every belief citing it is to rest
        on instead: the same conclusions drawn again from other values."""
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
        rename = {}
        for old, (s, r, v) in (substitute or {}).items():
            rename[old] = new = prop_id(s, r, freeze(v))
            props[new] = (s, r, freeze(v))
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

        result = self.graph.joint(ids, conf, group, max_worlds, exact_required, rename)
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
        if self.fitted and self.refit_schedule is None:
            self.refit_rates(self.fitted)  # fitted rates must not remember the erased report
        else:
            self.replay()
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
        """Fit rates from the whole live ledger, now.  Only when no `rate_mode` is set."""
        if self.rate_mode is not None:
            raise ValueError(f"rate_mode is {self.rate_mode}: " + (
                "rates follow the refit schedule" if self.refit_schedule else "rates are not fitted from history"))
        wanted = None if relations is None else set(relations)
        # Fit from reliabilities estimated under the prior rates, so the result
        # depends only on the live ledger and the configuration.
        self.rates, self.fitted, self.estimates = dict(self.prior_rates), set(), {}
        self._replay()
        by_rel = self.sequences()
        for rel in sorted(by_rel if wanted is None else wanted & by_rel.keys()):
            if rel in self.dynamics:
                continue  # an explicit age-dependent law is configuration, not refitted here
            prior = self.rate_priors.get(rel)
            self.rates[rel] = fit_rate(by_rel[rel], self.D, prior=prior)
            self.fitted.add(rel)
            self.estimates[rel] = RateEstimate(rel, self.rates[rel], "fitted", *evidence(by_rel[rel]),
                                               prior[0] if prior else None, self._recorded[-1])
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
