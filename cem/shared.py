"""Memory shared by several agents.

Two defences.  *Admission*: a write to a shared slot by an agent without a good
enough track record is quarantined; it still grades the agent, so trust can be
earned, but it does not move the belief.  *Echo discounting* (`echo_window` on
the memory): one agent repeating itself cannot manufacture evidence.
"""
from __future__ import annotations

from collections.abc import Iterable

from .ledger import Observation
from .memory import ChronoEpistemicMemory


class SharedMemory:
    def __init__(self, memory: ChronoEpistemicMemory, shared_subjects: Iterable[str] = (),
                 rho_min: float = 0.75, min_history: int = 5, echo_window: float = 1.0):
        self.memory = memory
        self.shared = set(shared_subjects)
        self.rho_min, self.min_history = rho_min, min_history
        if memory.echo_window < echo_window:
            memory.echo_window = echo_window
            memory.replay()

    def trusted(self, agent: str) -> bool:
        r = self.memory.reliability
        source = f"agent:{agent}"
        if source in r.fixed:
            return r.fixed[source] >= self.rho_min
        return r.total.get(source, 0) >= self.min_history and r.rho(source) >= self.rho_min

    def write(self, agent: str, subject: str, relation: str, value, t: float,
              modality: str = "assert", **kwargs) -> Observation:
        if subject in self.shared and modality in ("assert", "negate", "inferred") and not self.trusted(agent):
            modality = "quarantined"
        return self.memory.observe(subject, relation, value, f"agent:{agent}", t, modality=modality, **kwargs)

    def quarantine(self) -> list[Observation]:
        return [o for o in self.memory.ledger if o.modality == "quarantined" and not o.erased]
