"""Append-only, bitemporal epistemic ledger.

Nothing is ever overwritten.  Truth-maintenance (supersession, retraction) is a
*view* computed over the ledger, so historical questions ("where did I live in
2024?") stay answerable.  The only destructive operation is governed erasure,
which replaces content with a tombstone (no value, no text) and is propagated
to derived beliefs by the justification graph.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

Slot = Tuple[str, str]  # (subject, relation)

MODALITIES = ("assert", "negate", "plan", "hypothetical", "reported_by_other", "inferred")


@dataclass
class Observation:
    obs_id: str
    subject: str
    relation: str
    value: object
    source: str
    t_event: float          # when the fact was true / stated (valid time)
    t_recorded: float       # when the agent learned it (transaction time)
    modality: str = "assert"
    text: Optional[str] = None
    erased: bool = False

    @property
    def slot(self) -> Slot:
        return (self.subject, self.relation)


@dataclass
class Tombstone:
    obs_id: str
    t_erased: float
    reason: str
    digest: str  # salted hash for audit; reveals nothing about content


class Ledger:
    def __init__(self, salt: str = "cem"):
        self._obs: Dict[str, Observation] = {}
        self._by_slot: Dict[Slot, List[str]] = {}
        self.tombstones: Dict[str, Tombstone] = {}
        self._ids = itertools.count(1)
        self._salt = salt

    def append(self, subject: str, relation: str, value, source: str, t_event: float,
               t_recorded: Optional[float] = None, modality: str = "assert",
               text: Optional[str] = None, obs_id: Optional[str] = None) -> Observation:
        if modality not in MODALITIES:
            raise ValueError(f"unknown modality {modality}")
        oid = obs_id or f"o{next(self._ids)}"
        o = Observation(oid, subject, relation, value, source, t_event,
                        t_event if t_recorded is None else t_recorded, modality, text)
        self._obs[oid] = o
        self._by_slot.setdefault(o.slot, []).append(oid)
        return o

    def get(self, oid: str) -> Observation:
        return self._obs[oid]

    def slot_history(self, slot: Slot, as_of: Optional[float] = None) -> List[Observation]:
        """Live observations of a slot ordered by event time; `as_of` gives the
        ledger as it was known at transaction time `as_of` (bitemporal query)."""
        out = [self._obs[i] for i in self._by_slot.get(slot, []) if not self._obs[i].erased]
        if as_of is not None:
            out = [o for o in out if o.t_recorded <= as_of]
        return sorted(out, key=lambda o: (o.t_event, o.t_recorded))

    def slots(self) -> Iterator[Slot]:
        return iter(self._by_slot)

    def erase(self, oid: str, t: float, reason: str = "user_request") -> Observation:
        o = self._obs[oid]
        digest = hashlib.sha256(f"{self._salt}|{oid}|{o.value}".encode()).hexdigest()[:16]
        o.value, o.text, o.erased = None, None, True
        self.tombstones[oid] = Tombstone(oid, t, reason, digest)
        return o
