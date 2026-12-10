"""Algorithm 1: extract, canonicalise, admit, observe."""
from __future__ import annotations

from . import ontology
from .canonicalize import Resolver
from .extraction import Candidate, RuleExtractor
from .ledger import Observation
from .memory import ChronoEpistemicMemory


def agent_memory(**kwargs) -> ChronoEpistemicMemory:
    """A memory configured with the core ontology's priors and implication rules."""
    kwargs.setdefault("rates", ontology.default_rates())
    kwargs.setdefault("implications", ontology.default_implications())
    return ChronoEpistemicMemory(**kwargs)


class Pipeline:
    def __init__(self, memory: ChronoEpistemicMemory, extractor=None, resolver: Resolver | None = None,
                 min_confidence: float = 0.3):
        self.memory = memory
        self.extractor = extractor or RuleExtractor()
        self.resolver = resolver or Resolver()
        self.min_confidence = min_confidence
        for o in memory.ledger:  # keep names stable across restarts
            if not o.erased and isinstance(o.value, str):
                self.resolver.add_alias(o.value, o.value)
        self.rejected: list[tuple[Candidate, str]] = []

    def admit(self, c: Candidate, source: str) -> str | None:
        """Why a candidate may not be stored, or None if it may."""
        if not source:
            return "no source to attribute it to"
        if ontology.normalise_relation(c.relation) is None:
            return "unknown relation"
        if c.confidence < self.min_confidence:
            return "extraction confidence too low"
        return None

    def ingest(self, text: str, source: str, t: float) -> list[Observation]:
        written = []
        for c in self.extractor.extract(text):
            reason = self.admit(c, source)
            if reason:
                self.rejected.append((c, reason))
                continue
            relation = ontology.normalise_relation(c.relation)
            written.append(self.memory.observe(
                c.subject, relation, self.resolver.resolve(c.value), source, t,
                modality=c.modality, text=c.source_span or None, confidence=c.confidence))
        return written
