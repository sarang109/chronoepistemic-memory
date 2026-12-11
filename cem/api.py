"""The agent-facing operations, as plain JSON-able calls.

The HTTP service, the stdio tool server and the command line all go through this
class, so they behave identically.  Times are days since the Unix epoch.
"""
from __future__ import annotations

import datetime as dt
import functools
import time

from .ingest import Pipeline, agent_memory
from .memory import VERIFIED_SOURCE, ChronoEpistemicMemory, freeze
from .ontology import aliases, kind_of, normalise_relation
from .reconsider import before_act, rank_questions
from .retrieval import Retriever
from .store import Store, open_memory


def now_days() -> float:
    return time.time() / 86400.0


def to_days(value) -> float | None:
    """Accept days-since-epoch numbers or ISO dates/times."""
    if value is None or isinstance(value, (int, float)):
        return value
    parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp() / 86400.0


def open_agent_memory(store: Store, tenant: str, **config) -> ChronoEpistemicMemory:
    return open_memory(store, tenant, factory=agent_memory, **config)


def _fresh(operation):
    """Never serve or build on a copy that another writer has outdated."""
    @functools.wraps(operation)
    def wrapped(self, *args, **kwargs):
        self.refresh()
        return operation(self, *args, **kwargs)
    return wrapped


class MemoryTools:
    def __init__(self, memory: ChronoEpistemicMemory | None = None, extractor=None, clock=now_days, reload=None):
        """`reload` returns a fresh memory when another writer has changed the stored one."""
        self.extractor, self.clock, self.reload = extractor, clock, reload
        self._bind(memory if memory is not None else agent_memory())

    @classmethod
    def for_store(cls, store: Store, tenant: str, **kwargs) -> MemoryTools:
        return cls(open_agent_memory(store, tenant), reload=lambda: open_agent_memory(store, tenant), **kwargs)

    def _bind(self, memory: ChronoEpistemicMemory) -> None:
        self.memory = memory
        self.pipeline = Pipeline(memory, extractor=self.extractor)
        self.retriever = Retriever(memory, aliases=aliases())

    def refresh(self) -> None:
        if self.reload is not None and self.memory.journal.stale():
            self._bind(self.reload())

    def _t(self, t) -> float:
        t = to_days(t)
        return self.clock() if t is None else t

    def _relation(self, relation: str) -> str:
        known = normalise_relation(relation)
        if known is None:
            raise ValueError(f"unknown relation {relation!r}; use a core relation or custom:<snake_case>")
        return known

    @staticmethod
    def _observation(o) -> dict:
        return {"obs_id": o.obs_id, "subject": o.subject, "relation": o.relation, "value": o.value,
                "source": o.source, "modality": o.modality, "t": o.t_event, "kind": o.kind,
                "event_id": o.event_id}

    @_fresh
    def observe(self, subject: str, relation: str, value, source: str, modality: str = "assert", t=None,
                kind: str | None = None, event_id: str | None = None) -> dict:
        relation = self._relation(relation)
        o = self.memory.observe(subject, relation, self.pipeline.resolver.resolve(value)
                                if isinstance(value, str) else value, source, self._t(t), modality=modality,
                                kind=kind if kind == "plan" else kind_of(relation) or kind, event_id=event_id)
        return self._observation(o)

    @_fresh
    def ingest(self, text: str, source: str, t=None) -> dict:
        written = self.pipeline.ingest(text, source, self._t(t))
        return {"observations": [self._observation(o) for o in written]}

    @_fresh
    def recall(self, query: str, as_of=None, include_history: bool | None = None, k: int = 8) -> dict:
        items = self.retriever.recall(query, t=self._t(as_of), k=k, historical=include_history)
        return {"context": self.retriever.render(items),
                "items": [{"id": i.key, "text": i.text, "validity": i.validity, "status": i.status,
                           "age_days": i.age_days, "half_life_days": i.half_life_days, "tier": i.tier,
                           "history": [{"t": t, "value": v, "denied": n} for t, v, n in i.history]}
                          for i in items]}

    @_fresh
    def why(self, item_id: str, t=None) -> dict:
        t, m = self._t(t), self.memory
        if item_id.startswith("slot:"):
            subject, relation = item_id[5:].split("|", 1)
            f = m.filters.get((subject, relation))
            return {"id": item_id,
                    "distribution": [] if f is None else
                    [{"value": v, "confidence": p} for v, p in f.distribution(t, m.rate(relation))
                     ] if hasattr(f, "distribution") else [{"value": m.belief(subject, relation, t)[0],
                                                             "confidence": m.belief(subject, relation, t)[1]}],
                    "evidence": [{**self._observation(o), "source_reliability": m.reliability.rho(o.source)}
                                 for o in m.history(subject, relation)]}
        nid = m.node_id(item_id)
        if nid is None:
            raise KeyError(f"unknown item {item_id}")
        return self._explain(nid, t, depth=0)

    def _explain(self, nid: str, t: float, depth: int) -> dict:
        m = self.memory
        if nid.startswith("obs:"):
            return {"id": nid}
        if nid in m._props:
            s, r, v = m._props[nid]
            return {"slot": f"{s}.{r}", "value": v, "confidence": m.prop_conf_of(s, r, v, t)}
        node = m.graph.nodes[nid]
        result = m.infer([nid], t)
        out = {"id": nid, "statement": None if node.withheld else node.payload,
               "confidence": result.probability, "exact": result.exact, "withheld": node.withheld}
        if depth < 6:
            out["justifications"] = [{"q": q, "premises": [self._explain(p, t, depth + 1) for p in sorted(prem)]}
                                     for prem, q in node.justifications]
        return out

    @_fresh
    def derive(self, derived_id: str, statement: str, justifications: list[dict]) -> dict:
        parsed = []
        for j in justifications:
            premises = []
            for p in j.get("premises", []):
                if "derived" in p:
                    premises.append(f"der:{p['derived']}")
                else:
                    premises.append((p["subject"], self._relation(p["relation"]), freeze(p["value"])))
            parsed.append((premises, j.get("lineage", []), j.get("q")))
        self.memory.derive(derived_id, statement, parsed)
        result = self.memory.infer([f"der:{derived_id}"], self.clock())
        return {"derived_id": derived_id, "confidence": result.probability, "exact": result.exact}

    @_fresh
    def forget(self, subject: str, relation: str | None = None, value=None,
               legal_basis: str = "user_request") -> dict:
        relation = None if relation is None else self._relation(relation)
        receipt = self.memory.forget(subject, relation, value, t=self.clock(), reason=legal_basis)
        return {"erased_observations": receipt.obs_ids,
                "erased_nodes": [n for n in receipt.erased if not n.startswith("prop:")],  # ids embed values
                "withheld": receipt.withheld, "legal_basis": receipt.reason}

    @_fresh
    def verify_needed(self, beliefs: list, cost_error: float = 10.0, cost_verify: float = 1.0, t=None) -> dict:
        t = self._t(t)
        resolved = [b if isinstance(b, str) else (b["subject"], self._relation(b["relation"]), freeze(b["value"]))
                    for b in beliefs]
        decision = before_act(self.memory, resolved, cost_error, cost_verify, t=t)
        needed = decision.action == "verify"
        questions = []
        if needed:  # the one worth asking now, then the other premises that could matter
            first = decision.asked[0]
            questions = [first] + [q for q in rank_questions(self.memory, resolved, cost_verify, t)
                                   if (q.slot, q.value) != (first.slot, first.value)]
        return {"validity": decision.validity, "verify": needed, "action": decision.action,
                "exact": decision.exact, "method": decision.method,
                "replan": [{"subject": s, "relation": r, "value": v} for s, r, v in decision.replan or []],
                "questions": [{"subject": q.slot[0], "relation": q.slot[1], "value": q.value,
                               "confidence": q.confidence, "gain": q.gain} for q in questions]}

    @_fresh
    def confirm(self, subject: str, relation: str, value, confirmed: bool = True, t=None) -> dict:
        return self.observe(subject, relation, value, VERIFIED_SOURCE, "assert" if confirmed else "negate", t)
