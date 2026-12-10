"""Shadow-mode comparison: SJR computes beliefs beside the memory in use, only
the incumbent's answer is acted on, and audited outcomes decide between them.

The log holds no raw values or user ids, only keyed hashes, and a user's rows
can be deleted.  Silence is not a free win: each arm's rate of *correct*
assertions is reported next to its stale-assertion rate.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .memory import ChronoEpistemicMemory


@dataclass
class Record:
    record_id: int
    user: str                 # keyed hash
    relation: str
    t: float
    incumbent: str | None     # keyed hash of the value it would assert
    shadow: str | None
    shadow_p: float
    truth: str | None = None  # keyed hash, set by an audit or a user correction


class ShadowLog:
    def __init__(self, memory: ChronoEpistemicMemory, key: bytes | None = None, assert_at: float = 0.5):
        """Keep `key` secret and stable: it is needed to label rows later."""
        self.memory, self.key, self.assert_at = memory, key or os.urandom(32), assert_at
        self.records: dict[int, Record] = {}
        self._next = 0

    def _hash(self, value: object) -> str | None:
        if value is None:
            return None
        normalised = " ".join(str(value).split()).casefold()
        return hmac.new(self.key, normalised.encode(), hashlib.sha256).hexdigest()[:24]

    def compare(self, user: str, subject: str, relation: str, incumbent_value: object, t: float) -> int:
        """Call wherever the incumbent is about to use a value.  Returns a row id."""
        value, p = self.memory.belief(subject, relation, t)
        self._next += 1
        self.records[self._next] = Record(self._next, self._hash(user), relation, t, self._hash(incumbent_value),
                                          self._hash(value), p)
        return self._next

    def label(self, record_id: int, truth: object) -> None:
        """What was actually true at the time of the row."""
        self.records[record_id].truth = self._hash(truth)

    def forget(self, user: str) -> int:
        hashed = self._hash(user)
        doomed = [i for i, r in self.records.items() if r.user == hashed]
        for i in doomed:
            del self.records[i]
        return len(doomed)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(asdict(r)) + "\n" for r in self.records.values())

    def load(self, path: str) -> None:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                record = Record(**json.loads(line))
                self.records[record.record_id] = record
        self._next = max(self.records, default=0)

    # ------------------------------------------------------------- analysis
    def _arms(self, r: Record) -> dict[str, str | None]:
        return {"incumbent": r.incumbent, "shadow": r.shadow if r.shadow_p >= self.assert_at else None}

    def report(self, resamples: int = 2000, seed: int = 0) -> dict:
        rows = [r for r in self.records.values() if r.truth is not None]
        if not rows:
            return {"labelled": 0}
        by_user: dict[str, list[Record]] = {}
        for r in rows:
            by_user.setdefault(r.user, []).append(r)

        def stale(r: Record, arm: str) -> bool:
            asserted = self._arms(r)[arm]
            return asserted is not None and asserted != r.truth

        def correct(r: Record, arm: str) -> bool:
            return self._arms(r)[arm] == r.truth

        out = {"labelled": len(rows), "users": len(by_user),
               "withheld by shadow": sum(self._arms(r)["shadow"] is None for r in rows) / len(rows)}
        for name, metric in (("stale assertion rate", stale), ("correct assertion rate", correct)):
            rates = {arm: sum(metric(r, arm) for r in rows) / len(rows) for arm in ("incumbent", "shadow")}
            out[name] = {**rates, "difference": rates["shadow"] - rates["incumbent"],
                         "ci95": cluster_bootstrap(by_user, metric, resamples, seed)}
        return out


def cluster_bootstrap(by_user: dict[str, list[Record]], metric: Callable[[Record, str], bool],
                      resamples: int, seed: int) -> tuple[float, float]:
    """Percentile interval for the paired difference (shadow - incumbent),
    resampling whole users because one user's rows are not independent."""
    totals = [(sum(metric(r, "shadow") - metric(r, "incumbent") for r in rows), len(rows))
              for _, rows in sorted(by_user.items())]
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = rng.choices(totals, k=len(totals))
        draws.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return draws[int(0.025 * (resamples - 1))], draws[int(round(0.975 * (resamples - 1)))]
