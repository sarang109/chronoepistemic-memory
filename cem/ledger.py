"""Append-only, bitemporal epistemic ledger.

Nothing is ever overwritten.  Truth-maintenance (supersession, retraction) is a
*view* computed over the ledger, so historical questions ("where did I live in
2024?") stay answerable.  The only destructive operation is governed erasure,
which replaces content with a tombstone (no value, no text) and is propagated
to derived beliefs by the justification graph.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import math
import secrets
from collections import ChainMap
from collections.abc import Iterator
from dataclasses import dataclass

Slot = tuple[str, str]  # (subject, relation)

MODALITIES = ("assert", "negate", "plan", "hypothetical", "reported_by_other", "inferred",
              "quarantined")  # quarantined: grades its source but does not condition the slot
# state: one current value that a later one replaces.  event: something that happened, with its own
# identity; another occurrence does not replace it.  plan: an intention; conditions nothing.
KINDS = ("state", "event", "plan")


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
    text: str | None = None
    erased: bool = False
    confidence: float = 1.0  # how sure the extractor is that the source said this
    kind: str = "state"
    event_id: str | None = None  # which occurrence an event record is about
    correction: bool = False     # revises the earlier records of that occurrence; they stay as history

    @property
    def slot(self) -> Slot:
        return (self.subject, self.relation)


@dataclass
class Tombstone:
    obs_id: str
    t_erased: float
    reason: str
    digest: str  # keyed MAC for audit; useless for guessing the content without the ledger key


class Ledger:
    """`key` protects tombstone digests.  A fixed, public salt would let anyone
    recover a low-entropy value (a diagnosis, a city) by trying candidates, so a
    random per-ledger key is drawn unless the caller supplies one."""

    def __init__(self, key: bytes | None = None):
        self._obs: dict[str, Observation] = {}       # insertion order = transaction order
        self._by_slot: dict[Slot, list[str]] = {}
        self.tombstones: dict[str, Tombstone] = {}
        self.key = key or secrets.token_bytes(32)
        self._next = 1

    def append(self, subject: str, relation: str, value, source: str, t_event: float,
               t_recorded: float | None = None, modality: str = "assert",
               text: str | None = None, obs_id: str | None = None, confidence: float = 1.0,
               kind: str = "state", event_id: str | None = None, correction: bool = False) -> Observation:
        if modality not in MODALITIES:
            raise ValueError(f"unknown modality {modality}")
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind}")
        t_recorded = t_event if t_recorded is None else t_recorded
        if not 0.0 < confidence <= 1.0:
            raise ValueError("extraction confidence must be in (0, 1]")
        if not (math.isfinite(t_event) and math.isfinite(t_recorded)):
            raise ValueError("observation times must be finite")
        if obs_id is None:
            while f"o{self._next}" in self._obs:
                self._next += 1
            obs_id = f"o{self._next}"
        elif obs_id in self._obs:
            raise KeyError(f"duplicate observation id {obs_id}")
        o = Observation(obs_id, subject, relation, value, source, t_event, t_recorded, modality, text,
                        confidence=confidence, kind=kind, event_id=event_id, correction=correction)
        self._obs[obs_id] = o
        self._by_slot.setdefault(o.slot, []).append(obs_id)
        return o

    def fork(self, slot: Slot) -> Ledger:
        """A view that takes new records about `slot` without this ledger seeing them."""
        twin = copy.copy(self)
        twin._obs = ChainMap({}, self._obs)
        twin._by_slot = ChainMap({slot: list(self._by_slot.get(slot, ()))}, self._by_slot)
        return twin

    def get(self, oid: str) -> Observation:
        return self._obs[oid]

    def __len__(self) -> int:
        return len(self._obs)

    def __iter__(self) -> Iterator[Observation]:
        """Every observation, erased or not, in the order it was recorded."""
        return iter(self._obs.values())

    def slot_history(self, slot: Slot, as_of: float | None = None) -> list[Observation]:
        """Live observations of a slot ordered by event time; `as_of` gives the
        ledger as it was known at transaction time `as_of` (bitemporal query)."""
        out = [self._obs[i] for i in self._by_slot.get(slot, []) if not self._obs[i].erased]
        if as_of is not None:
            out = [o for o in out if o.t_recorded <= as_of]
        return sorted(out, key=lambda o: (o.t_event, o.t_recorded))

    def slots(self) -> Iterator[Slot]:
        return iter(self._by_slot)

    def discard(self, oid: str) -> None:
        """Roll back an append that could not be persisted (not a form of erasure)."""
        o = self._obs.pop(oid)
        self._by_slot[o.slot].remove(oid)

    def restore(self, o: Observation, tombstone: Tombstone | None = None) -> None:
        """Re-insert a persisted record in its original transaction order."""
        self._obs[o.obs_id] = o
        self._by_slot.setdefault(o.slot, []).append(o.obs_id)
        if tombstone:
            self.tombstones[o.obs_id] = tombstone

    def supports(self, slot: Slot, value) -> bool:
        """Does any live observation of the slot still mention `value`?"""
        return any(o.value == value for o in self.slot_history(slot))

    def digest(self, oid: str, value) -> str:
        return hmac.new(self.key, f"{oid}|{value!r}".encode(), hashlib.sha256).hexdigest()

    def erase(self, oid: str, t: float, reason: str = "user_request") -> Observation:
        o = self._obs[oid]
        if o.erased:
            return o
        self.tombstones[oid] = Tombstone(oid, t, reason, self.digest(oid, o.value))
        o.value, o.text, o.event_id, o.erased = None, None, None, True  # a caller's event id may name content
        return o
