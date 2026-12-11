"""Validity-aware recall: relevance x validity^alpha x utility^beta.

Truth and usefulness are separate axes.  Validity comes from the slot filters
and the justification graph; utility is ACT-R base-level activation over past
uses.  Low utility moves an item to a cold tier (archive); it never changes what
is believed and never deletes.  Superseded values are returned only for
historical questions.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .memory import ChronoEpistemicMemory, ErasureReceipt

HOT, WARM, COLD = "hot", "warm", "cold"

STOPWORDS = frozenset("""a an and are am at be been before did do does for from had has have i in is it its me my
of on or our that the their them then there they this to was we were what when where which who why with you your
how can could should would will""".split())

HISTORICAL = re.compile(
    r"\b(used to|previously|formerly|before|earlier|back then|back in|in (19|20)\d\d|last (week|month|year)|"
    r"did (i|we|you|they|he|she)|was (i|my|our|the)|history of|ever)\b", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")) if w not in STOPWORDS]


class Utility:
    """Base-level activation A = ln sum_j (t - t_j + 1)^(-decay)."""

    def __init__(self, decay: float = 0.5, hot: float = -1.0, cold: float = -3.0):
        self.decay, self.hot, self.cold = decay, hot, cold
        self.uses: dict[str, list[float]] = {}

    def touch(self, key: str, t: float) -> None:
        self.uses.setdefault(key, []).append(t)

    def activation(self, key: str, t: float, extra: Sequence[float] = ()) -> float:
        total = sum((t - u + 1.0) ** -self.decay for u in (*self.uses.get(key, ()), *extra) if u <= t)
        return math.log(total) if total > 0 else -math.inf

    def tier(self, activation: float) -> str:
        return HOT if activation >= self.hot else COLD if activation < self.cold else WARM

    def forget(self, key: str) -> None:
        self.uses.pop(key, None)


@dataclass
class Item:
    key: str              # "slot:subject|relation" or "der:id"
    text: str
    relevance: float
    validity: float
    activation: float
    tier: str
    score: float
    status: str
    age_days: float | None = None
    half_life_days: float | None = None
    history: list[tuple[float, object, bool]] = field(default_factory=list)  # (t, value, denied)


def bm25(query: Sequence[str], docs: Mapping[str, Sequence[str]], k1: float = 1.2, b: float = 0.75) -> dict[str, float]:
    if not docs:
        return {}
    avg = sum(len(d) for d in docs.values()) / len(docs) or 1.0
    df: dict[str, int] = {}
    for d in docs.values():
        for term in set(d):
            df[term] = df.get(term, 0) + 1
    out = {}
    for key, d in docs.items():
        score = 0.0
        for term in set(query):
            tf = d.count(term)
            if tf:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
        out[key] = score
    return out


class Retriever:
    def __init__(self, memory: ChronoEpistemicMemory, alpha: float = 1.0, beta: float = 0.3,
                 aliases: Mapping[str, Sequence[str]] | None = None,
                 similarity: Callable[[str, str], float] | None = None):
        """`aliases` adds words per relation ("home_city": ["live", "address"]);
        `similarity` (for example embedding cosine) replaces the built-in BM25."""
        self.memory, self.alpha, self.beta = memory, alpha, beta
        self.aliases = dict(aliases or {})
        self.similarity = similarity
        self.utility = Utility()
        memory.erase_listeners.append(self._purge)

    def _purge(self, receipt: ErasureReceipt) -> None:
        for node in receipt.erased:
            if node.startswith("der:"):
                self.utility.forget(node)
        events = {o.event_id for o in self.memory.ledger if not o.erased}
        for key in list(self.utility.uses):
            if key.startswith("slot:") and tuple(key[5:].split("|", 1)) not in self.memory.filters:
                self.utility.forget(key)
            elif key.startswith("event:") and key[6:].split("|", 2)[2] not in events:
                self.utility.forget(key)

    def _candidates(self, t: float):
        m = self.memory
        for slot, f in m.filters.items():
            s, r = slot
            value, p = f.map(t, m.rate(r))
            if value is None:
                continue
            extra = " ".join(self.aliases.get(r, ()))
            history = [(o.t_event, o.value, o.modality == "negate") for o in m.history(s, r) if o.t_event <= t]
            past = " ".join(str(v) for _, v, _ in history)
            last = history[-1][0] if history else f.t
            yield (f"slot:{s}|{r}", f"{s}.{r} = {value!r}", f"{s} {r} {extra} {value}", past, p,
                   [h[0] for h in history], t - last, m.half_life(r), history)
        for s, r in sorted(m.event_slots()):
            extra = " ".join(self.aliases.get(r, ()))
            for e in m.events(s, r, t):
                if e.status != "retracted":
                    yield (f"event:{s}|{r}|{e.event_id}", f"(event) {s}.{r} = {e.value!r} on day {e.t_event:g}",
                           f"{s} {r} {extra} {e.value}", "", e.probability, [e.t_event], t - e.t_event, None, [])
        for nid, node in m.graph.nodes.items():
            if nid.startswith("der:") and not node.withheld:
                result = m.infer([nid], t)
                text = f"(derived) {node.payload}" + ("" if result.exact else " (approximate)")
                yield (nid, text, str(node.payload), "", result.probability, [], None, None, [])

    def recall(self, query: str, t: float | None = None, k: int = 8, include_cold: bool = False,
               historical: bool | None = None, min_validity: float = 0.05, touch: bool = True) -> list[Item]:
        t = self.memory.now if t is None else t
        historical = bool(HISTORICAL.search(query)) if historical is None else historical
        rows = list(self._candidates(t))
        if self.similarity:
            relevance = {row[0]: max(0.0, self.similarity(query, f"{row[2]} {row[3] if historical else ''}"))
                         for row in rows}
        else:
            docs = {row[0]: tokens(f"{row[2]} {row[3] if historical else ''}") for row in rows}
            relevance = bm25(tokens(query), docs)
        top = max(relevance.values(), default=0.0)
        items = []
        for key, text, _, _, p, seen, age, hl, history in rows:
            rel = relevance[key] / top if top > 0 else 1.0  # no lexical match at all: rank by status
            if rel <= 0 or (p < min_validity and not historical):
                continue
            activation = self.utility.activation(key, t, seen)
            tier = self.utility.tier(activation)
            useful = 1.0 / (1.0 + math.exp(-activation)) if math.isfinite(activation) else 0.5
            truth = 1.0 if historical else p
            score = rel * truth ** self.alpha * useful ** self.beta
            items.append(Item(key, text, rel, p, activation, tier, score, self.memory.status(p), age, hl,
                              history if historical else []))
        items.sort(key=lambda i: (-i.score, i.key))
        if not include_cold and not historical:
            warm = [i for i in items if i.tier != COLD or not math.isfinite(i.activation)]
            items = warm or items
        items = items[:k]
        if touch:
            for i in items:
                self.utility.touch(i.key, t)
        return items

    def render(self, items: Sequence[Item]) -> str:
        lines = []
        for i in items:
            detail = [f"p={i.validity:.2f}"]
            if i.age_days is not None:
                detail.append(f"last evidence {i.age_days:.0f}d ago")
            if i.half_life_days is not None:
                detail.append(f"half-life {i.half_life_days:.0f}d")
            detail.append(i.status)
            lines.append(f"- {i.text}  [{'; '.join(detail)}]")
            if i.history:
                past = ", ".join(f"day {t:g}: {'not ' if neg else ''}{v!r}" for t, v, neg in i.history)
                lines.append(f"  history: {past}")
        return "\n".join(lines)
