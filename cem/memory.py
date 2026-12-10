"""ChronoEpistemic Memory: the integrated store an agent talks to.

    remember  -> observe()            append to ledger, filter the slot
    derive    -> derive()             cite premises (cite-or-don't-write)
    recall    -> belief()/derived()   time-indexed, calibrated
    forget    -> erase()              governed, lineage-cascading
    reconsider-> to_verify()          value-of-information triggered re-checks
    explain   -> render_context()     epistemic status rendered for the LLM

The class is storage-agnostic: swap the dicts for Postgres/SQLite tables (schema
in BLUEPRINT.md section 8.2) without touching the maths.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from .hazard import fit_rate, half_life
from .justification import JustificationGraph
from .ledger import Ledger, Observation, Slot
from .policy import reverification_horizon, should_verify
from .reliability import SourceReliability
from .slot_filter import SlotFilter

Premise = tuple[str, str, object]  # (subject, relation, value)


def prop_id(subject: str, relation: str, value) -> str:
    return f"prop:{subject}|{relation}={value}"


class ChronoEpistemicMemory:
    def __init__(self, domain_size: int = 1000, default_rate: float = 1 / 180,
                 rates: dict[str, float] | None = None, hi: float = 0.6, lo: float = 0.4):
        self.D = domain_size
        self.default_rate = default_rate
        self.rates: dict[str, float] = dict(rates or {})
        self.ledger = Ledger()
        self.reliability = SourceReliability()
        self.filters: dict[Slot, SlotFilter] = {}
        self.graph = JustificationGraph(hi=hi, lo=lo)
        self._props: dict[str, Premise] = {}
        self._now = 0.0

    # ------------------------------------------------------------ helpers
    def rate(self, relation: str) -> float:
        return self.rates.get(relation, self.default_rate)

    def _rebuild(self, slot: Slot) -> SlotFilter:
        f = SlotFilter(self.D)
        for o in self.ledger.slot_history(slot):
            if o.modality in ("assert", "reported_by_other", "inferred"):
                f.observe(o.t_event, o.value, self.reliability.rho(o.source), self.rate(slot[1]))
        self.filters[slot] = f
        return f

    # ----------------------------------------------------------- remember
    def observe(self, subject: str, relation: str, value, source: str, t: float,
                modality: str = "assert", text: str | None = None) -> Observation:
        o = self.ledger.append(subject, relation, value, source, t, modality=modality, text=text)
        self._now = max(self._now, t)
        self.graph.add_base(f"obs:{o.obs_id}", 1.0, payload=o.obs_id)  # lineage anchor
        if modality in ("plan", "hypothetical", "negate"):
            return o  # stored for provenance; does not assert the slot's current value
        slot = o.slot
        f = self.filters.get(slot)
        if f is None or (f.t is not None and t < f.t):
            f = self._rebuild(slot)  # late/out-of-order report: replay (bitemporal correctness)
        else:
            v, pv = f.map(t, self.rate(relation))
            self.reliability.score(source, value, v, pv)
            f.observe(t, value, self.reliability.rho(source), self.rate(relation))
        return o

    # -------------------------------------------------------------- derive
    def derive(self, did: str, statement: str,
               justifications: Sequence[tuple[Sequence[Premise], Sequence[str], float]]) -> None:
        """justifications: [(premises, lineage_obs_ids, q)].  Premises are slot
        propositions; lineage lists the observations the deriving model actually
        read.  A derivation that cites nothing is refused."""
        js = []
        for premises, lineage, q in justifications:
            if not premises and not lineage:
                raise ValueError("cite-or-don't-write: a derived belief must cite its support")
            ids = []
            for s, r, v in premises:
                pid = prop_id(s, r, v)
                if pid not in self.graph.nodes:
                    self.graph.add_base(pid, 0.0)
                    self._props[pid] = (s, r, v)
                ids.append(pid)
            ids += [f"obs:{oid}" if not str(oid).startswith(("obs:", "der:")) else str(oid) for oid in lineage]
            js.append((ids, q))
        self.graph.add_derived(f"der:{did}", js, payload=statement)

    # -------------------------------------------------------------- recall
    def belief(self, subject: str, relation: str, t: float | None = None):
        f = self.filters.get((subject, relation))
        if f is None:
            return None, 0.0
        return f.map(self._now if t is None else t, self.rate(relation))

    def prop_conf(self, pid: str, t: float) -> float:
        if pid.startswith("obs:"):
            return 1.0
        s, r, v = self._props[pid]
        f = self.filters.get((s, r))
        return 0.0 if f is None else f.prob(v, t, self.rate(r))

    def derived(self, did: str, t: float | None = None) -> float:
        t = self._now if t is None else t
        return self.graph.evaluate(f"der:{did}", lambda k: self.prop_conf(k, t))

    def history(self, subject: str, relation: str, as_of: float | None = None) -> list[Observation]:
        return self.ledger.slot_history((subject, relation), as_of)

    # -------------------------------------------------------------- forget
    def erase(self, obs_id: str, t: float, reason: str = "user_request") -> list[str]:
        o = self.ledger.get(obs_id)
        slot = o.slot
        self.ledger.erase(obs_id, t, reason)
        gone = self.graph.erase(f"obs:{obs_id}")
        self._rebuild(slot)
        return gone

    # ---------------------------------------------------------- reconsider
    def refit_rates(self, relations: Iterable[str] | None = None) -> dict[str, float]:
        by_rel = defaultdict(list)
        for slot in self.ledger.slots():
            seq = [(o.t_event, o.value, self.reliability.rho(o.source))
                   for o in self.ledger.slot_history(slot) if o.modality in ("assert", "reported_by_other", "inferred")]
            if seq:
                by_rel[slot[1]].append(seq)
        for rel in (relations or by_rel.keys()):
            self.rates[rel] = fit_rate(by_rel[rel], self.D)
        for slot in list(self.filters):
            self._rebuild(slot)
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
    def render_context(self, t: float | None = None, min_conf: float = 0.05) -> str:
        """Epistemic rendering for the LLM prompt: value + confidence + age +
        status, so the model can hedge or ask instead of asserting stale facts."""
        t = self._now if t is None else t
        lines = []
        for (s, r), f in sorted(self.filters.items()):
            v, p = f.map(t, self.rate(r))
            if v is None or p < min_conf:
                continue
            age = t - f.t if f.t is not None else 0.0
            if p >= self.graph.hi:
                status = "current"
            elif p > self.graph.lo:
                status = "uncertain: re-verify before relying"
            else:
                status = "probably outdated"
            lines.append(f"- {s}.{r} = {v!r}  [p={p:.2f}; last evidence {age:.0f}d ago; "
                         f"half-life {half_life(self.rate(r)):.0f}d; {status}]")
        for nid, n in self.graph.nodes.items():
            if nid.startswith("der:"):
                c = self.graph.evaluate(nid, lambda k: self.prop_conf(k, t))
                if c >= min_conf:
                    lines.append(f"- (derived) {n.payload}  [p={c:.2f}]")
        return "\n".join(lines)
