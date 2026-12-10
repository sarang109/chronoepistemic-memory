"""Durable storage on SQLite or PostgreSQL.

Only the ledger, the derivations and a little metadata are stored: slot beliefs
and reliability estimates are recomputed from the ledger on load.

Erasure is physical, not only logical.  Content is overwritten in the same call:
SQLite runs with `secure_delete`, and PostgreSQL tables are vacuumed so dead row
versions are not left behind (WAL archives and backups need their own expiry).

Loading fails closed: a derivation whose support is missing (for example because
a crash interrupted an erasure) is dropped or withheld, never silently shown.
"""
from __future__ import annotations

import json
import sqlite3

from .ledger import Ledger, Observation, Tombstone
from .memory import ChronoEpistemicMemory, Journal, freeze, prop_id

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS observation (
        tenant_id TEXT NOT NULL, seq INTEGER NOT NULL, obs_id TEXT NOT NULL,
        subject_id TEXT NOT NULL, relation TEXT NOT NULL, value_json TEXT, text_span TEXT,
        source TEXT NOT NULL, modality TEXT NOT NULL, confidence DOUBLE PRECISION NOT NULL,
        t_event DOUBLE PRECISION NOT NULL, t_recorded DOUBLE PRECISION NOT NULL,
        erased INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (tenant_id, obs_id))""",
    "CREATE INDEX IF NOT EXISTS observation_slot ON observation (tenant_id, subject_id, relation, t_event)",
    """CREATE TABLE IF NOT EXISTS tombstone (
        tenant_id TEXT NOT NULL, obs_id TEXT NOT NULL, t_erased DOUBLE PRECISION NOT NULL,
        legal_basis TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY (tenant_id, obs_id))""",
    """CREATE TABLE IF NOT EXISTS derived (
        tenant_id TEXT NOT NULL, der_id TEXT NOT NULL, position INTEGER NOT NULL, statement TEXT,
        withheld INTEGER NOT NULL, rule TEXT NOT NULL, justifications TEXT NOT NULL,
        PRIMARY KEY (tenant_id, der_id))""",
    """CREATE TABLE IF NOT EXISTS meta (
        tenant_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (tenant_id, key))""",
]


class Store:
    def __init__(self, connection, placeholder: str, postgres: bool = False):
        self.db, self.ph, self.postgres = connection, placeholder, postgres
        for statement in SCHEMA:
            self._run(statement)
        self.db.commit()

    @classmethod
    def sqlite(cls, path: str) -> Store:
        db = sqlite3.connect(path, check_same_thread=False)
        db.execute("PRAGMA secure_delete = ON")
        return cls(db, "?")

    @classmethod
    def postgresql(cls, dsn: str) -> Store:
        import psycopg  # optional dependency: pip install ".[postgres]"
        return cls(psycopg.connect(dsn), "%s", postgres=True)

    @classmethod
    def connect(cls, url: str) -> Store:
        return cls.postgresql(url) if url.startswith(("postgres://", "postgresql://")) else cls.sqlite(url)

    def close(self) -> None:
        self.db.close()

    def _run(self, sql: str, params: tuple = ()):
        cursor = self.db.cursor()
        cursor.execute(sql.replace("?", self.ph), params)
        return cursor

    def _transaction(self, statements) -> None:
        try:
            for sql, params in statements:
                self._run(sql, params)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def _purge(self) -> None:
        """Remove dead copies of overwritten rows."""
        if not self.postgres:
            self._run("PRAGMA wal_checkpoint(TRUNCATE)")
            self.db.commit()
            return
        self.db.commit()
        self.db.autocommit = True
        try:
            for table in ("observation", "derived", "meta"):
                self._run(f"VACUUM {table}")
        finally:
            self.db.autocommit = False

    # ------------------------------------------------------------ writing
    def add_observation(self, tenant: str, seq: int, o: Observation) -> None:
        self._transaction([(
            "INSERT INTO observation VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (tenant, seq, o.obs_id, o.subject, o.relation, json.dumps(o.value), o.text, o.source, o.modality,
             o.confidence, o.t_event, o.t_recorded, 0))])

    def erase_observations(self, tenant: str, tombstones: list[Tombstone]) -> None:
        statements = []
        for t in tombstones:
            statements.append(("UPDATE observation SET value_json = NULL, text_span = NULL, erased = 1 "
                               "WHERE tenant_id = ? AND obs_id = ?", (tenant, t.obs_id)))
            statements.append(("INSERT INTO tombstone VALUES (?, ?, ?, ?, ?)",
                               (tenant, t.obs_id, t.t_erased, t.reason, t.digest)))
        self._transaction(statements)
        self._purge()

    def save_state(self, tenant: str, upserts: list[tuple], deletes: list[str], meta: dict[str, str],
                   purge: bool = False) -> None:
        """Write changed derivations and metadata.  `purge` when text was removed."""
        statements = [("DELETE FROM derived WHERE tenant_id = ? AND der_id = ?", (tenant, did))
                      for did in [*deletes, *(row[0] for row in upserts)]]
        statements += [("INSERT INTO derived VALUES (?, ?, ?, ?, ?, ?, ?)", (tenant, *row)) for row in upserts]
        for key, value in meta.items():
            statements.append(("DELETE FROM meta WHERE tenant_id = ? AND key = ?", (tenant, key)))
            statements.append(("INSERT INTO meta VALUES (?, ?, ?)", (tenant, key, value)))
        if statements:
            self._transaction(statements)
        if purge:
            self._purge()

    # ------------------------------------------------------------ reading
    def meta(self, tenant: str) -> dict[str, str]:
        return dict(self._run("SELECT key, value FROM meta WHERE tenant_id = ?", (tenant,)).fetchall())

    def observations(self, tenant: str):
        tombstones = {row[0]: Tombstone(*row) for row in self._run(
            "SELECT obs_id, t_erased, legal_basis, digest FROM tombstone WHERE tenant_id = ?", (tenant,)).fetchall()}
        rows = self._run(
            "SELECT obs_id, subject_id, relation, value_json, source, t_event, t_recorded, modality, text_span, "
            "erased, confidence FROM observation WHERE tenant_id = ? ORDER BY seq", (tenant,)).fetchall()
        for oid, subject, relation, value, source, t_event, t_recorded, modality, text, erased, confidence in rows:
            yield (Observation(oid, subject, relation, None if value is None else freeze(json.loads(value)), source,
                               t_event, t_recorded, modality, text, bool(erased), confidence),
                   tombstones.get(oid))

    def derived_rows(self, tenant: str) -> list[tuple]:
        return self._run("SELECT der_id, position, statement, withheld, rule, justifications FROM derived "
                         "WHERE tenant_id = ? ORDER BY position", (tenant,)).fetchall()


class _StoreJournal(Journal):
    def __init__(self, store: Store, tenant: str, seq: int):
        self.store, self.tenant, self.seq = store, tenant, seq
        self.rows: dict[str, tuple] = {}  # what the database holds, by derived id
        self.meta: dict[str, str] = {}

    def observed(self, o: Observation) -> None:
        self.store.add_observation(self.tenant, self.seq, o)
        self.seq += 1

    def erasing(self, observations, t: float, reason: str) -> None:
        tombstones = [Tombstone(o.obs_id, t, reason, self.digests[o.obs_id]) for o in observations]
        self.store.erase_observations(self.tenant, tombstones)

    def bind(self, memory: ChronoEpistemicMemory) -> None:
        self.digests = _Digests(memory)

    def load(self) -> None:
        for did, position, statement, hidden, rule, raw in self.store.derived_rows(self.tenant):
            self.rows[did] = (did, position, statement, hidden, rule, raw)
        self.meta = self.store.meta(self.tenant)

    def changed(self, memory: ChronoEpistemicMemory) -> None:
        position = max((row[1] for row in self.rows.values()), default=-1)
        current = {}
        for did, statement, hidden, rule, raw in _derived_rows(memory):
            if did in self.rows:
                at = self.rows[did][1]
            else:
                position += 1
                at = position
            current[did] = (did, at, statement, hidden, rule, raw)
        upserts = [row for did, row in current.items() if self.rows.get(did) != row]
        deletes = [did for did in self.rows if did not in current]
        removed_text = any(self.rows[did][2] is not None for did in deletes) or any(
            row[0] in self.rows and self.rows[row[0]][2] not in (None, row[2]) for row in upserts)
        meta = {k: v for k, v in _meta(memory).items() if self.meta.get(k) != v}
        self.store.save_state(self.tenant, upserts, deletes, meta, purge=removed_text)
        self.rows = current
        self.meta.update(meta)


class _Digests:
    def __init__(self, memory: ChronoEpistemicMemory):
        self.memory = memory

    def __getitem__(self, obs_id: str) -> str:
        return self.memory.ledger.tombstones[obs_id].digest


def _derived_rows(memory: ChronoEpistemicMemory) -> list[tuple]:
    rows = []
    nodes = sorted((n for k, n in memory.graph.nodes.items() if k.startswith("der:")), key=lambda n: n.rank)
    for node in nodes:
        did = node.nid[len("der:"):]
        justifications = []
        for premises, q in node.justifications:
            props = [list(memory._props[p]) for p in sorted(premises) if p in memory._props]
            refs = sorted(p for p in premises if p not in memory._props)
            justifications.append({"props": props, "refs": refs, "q": q})
        rows.append((did, node.payload, int(node.withheld), memory.rules.get(did, "default"),
                     json.dumps(justifications)))
    return rows


def _meta(memory: ChronoEpistemicMemory) -> dict[str, str]:
    return {
        "ledger_key": memory.ledger.key.hex(),
        "fitted_rates": json.dumps({r: memory.rates[r] for r in sorted(memory.fitted)}),
        "pinned": json.dumps(memory.reliability.fixed),
        "derivation_outcomes": json.dumps(memory.derivation.outcomes),
    }


def open_memory(store: Store, tenant: str, factory=ChronoEpistemicMemory, **config) -> ChronoEpistemicMemory:
    """Load a tenant's memory and keep it persisted.  `config` (rates, dynamics,
    implications, ...) is code, not data, and is supplied on every open."""
    meta = store.meta(tenant)
    ledger = Ledger(bytes.fromhex(meta["ledger_key"]) if "ledger_key" in meta else None)
    count = 0
    for observation, tombstone in store.observations(tenant):
        ledger.restore(observation, tombstone)
        count += 1
    memory = factory(ledger=ledger, **config)
    memory.reliability.fixed.update(json.loads(meta.get("pinned", "{}")))
    for relation, rate in json.loads(meta.get("fitted_rates", "{}")).items():
        memory.rates[relation] = rate
        memory.fitted.add(relation)
    memory.derivation.outcomes = {rule: [tuple(row) for row in rows] for rule, rows
                                  in json.loads(meta.get("derivation_outcomes", "{}")).items()}
    memory.replay()

    damaged = False
    withheld = []
    for did, _, statement, hidden, rule, raw in store.derived_rows(tenant):
        stored = json.loads(raw)
        alive = []
        for j in stored:
            props = [(s, r, freeze(v)) for s, r, v in j["props"]]
            if all(ledger.supports((s, r), v) for s, r, v in props) and all(x in memory.graph.nodes for x in j["refs"]):
                alive.append((props, j["refs"], j["q"]))
        damaged |= len(alive) != len(stored)
        if not alive:
            continue
        js = []
        for props, refs, q in alive:
            ids = []
            for s, r, v in props:
                pid = prop_id(s, r, v)
                if pid not in memory.graph.nodes:
                    memory.graph.add_base(pid, 0.0)
                    memory._props[pid] = (s, r, v)
                ids.append(pid)
            js.append((ids + refs, q))
        memory.graph.add_derived(f"der:{did}", js, payload=statement)
        memory.rules[did] = rule
        if hidden or len(alive) != len(stored):
            withheld.append(f"der:{did}")
    for nid in memory.graph.descendants(withheld) | set(withheld):
        node = memory.graph.nodes[nid]
        node.withheld, node.payload = True, None

    journal = _StoreJournal(store, tenant, count)
    journal.bind(memory)
    journal.load()
    memory.journal = journal
    if damaged or "ledger_key" not in meta:
        journal.changed(memory)
    return memory
