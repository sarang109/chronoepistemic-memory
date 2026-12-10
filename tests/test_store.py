"""Round trips, physical erasure and fail-closed loading (SQLite always; PostgreSQL
when CEM_TEST_POSTGRES_DSN is set)."""
import glob
import os
import pathlib
import tempfile
import unittest
import uuid

from cem.store import Store, open_memory

DSN = os.environ.get("CEM_TEST_POSTGRES_DSN")
SECRET = "zebrafish-syndrome-7731"


def populate(m):
    m.reliability.fix("user", 0.97)
    m.set_reliability("user", 0.97)
    c = m.observe("u", "condition", SECRET, "user", 0, text=f"I have {SECRET}")
    m.observe("u", "diet", "low-carb", "user", 0)
    m.observe("u", "city", "Oslo", "user", 1)
    m.observe("u", "city", "Bergen", "user", 40)
    m.derive("menu", f"Low-sugar places ({SECRET})", [([("u", "condition", SECRET)], [c.obs_id], 0.9),
                                                    ([("u", "diet", "low-carb")], [], 0.8)])
    m.derive("clinic", f"Clinic visits for {SECRET}", [([("u", "condition", SECRET)], [c.obs_id], 0.9)])
    m.derive("plan", "Weekly plan", [(["der:menu"], [], 0.9)])
    return c


def snapshot(m):
    return ({k: (f.t, dict(f.p)) for k, f in m.filters.items()},
            {k: (n.payload, n.withheld, sorted((sorted(p), q) for p, q in n.justifications))
             for k, n in m.graph.nodes.items() if k.startswith("der:")},
            m.reliability.rho("user"), m.rates)


class SQLiteStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.url = os.path.join(self.dir.name, "memory.db")
        self.tenant = "t-" + uuid.uuid4().hex
        self.stores = []

    def tearDown(self):
        for s in self.stores:
            s.close()
        self.dir.cleanup()

    def open(self, tenant=None):
        store = Store.connect(self.url)
        self.stores.append(store)
        return open_memory(store, tenant or self.tenant, rates={"city": 1 / 400})

    def test_round_trip(self):
        m = self.open()
        populate(m)
        m.refit_rates(["city"])
        m.feedback("plan", True)
        reopened = self.open()
        self.assertEqual(snapshot(reopened), snapshot(m))
        self.assertEqual(reopened.derivation.outcomes, m.derivation.outcomes)
        o = reopened.observe("u", "city", "Oslo", "user", 50)
        self.assertEqual(o.obs_id, "o5")
        self.assertEqual(len(self.open().history("u", "city")), 3)

    def test_erasure_survives_reload(self):
        m = self.open()
        c = populate(m)
        m.erase(c.obs_id, 60, reason="art17")
        reopened = self.open()
        self.assertEqual(snapshot(reopened), snapshot(m))
        self.assertEqual(reopened.ledger.tombstones[c.obs_id].reason, "art17")
        self.assertNotIn("der:clinic", reopened.graph.nodes)
        self.assertIsNone(reopened.statement("plan"))

    def test_rematerialised_text_replaces_the_old_bytes(self):
        m = self.open()
        c = populate(m)
        m.erase(c.obs_id, 60)
        m.rematerialise("menu", "Low-carb places")
        m.rematerialise("plan", "Weekly plan")
        self.assertEqual(self.open().statement("menu"), "Low-carb places")

    def test_tenants_are_isolated(self):
        populate(self.open())
        other = self.open("someone-else-" + uuid.uuid4().hex)
        self.assertEqual(len(other.ledger), 0)
        self.assertEqual(other.render_context(), "")

    def test_interrupted_erasure_fails_closed(self):
        m = self.open()
        c = populate(m)
        m.journal.changed = lambda memory: None  # crash before derivations are rewritten
        m.erase(c.obs_id, 60)
        reopened = self.open()
        self.assertNotIn("der:clinic", reopened.graph.nodes)
        self.assertIsNone(reopened.statement("menu"))
        self.assertIsNone(reopened.statement("plan"))
        self.assertNotIn(SECRET, reopened.render_context())

    def test_failed_write_leaves_memory_unchanged(self):
        m = self.open()

        def boom(o):
            raise OSError("disk full")

        m.journal.observed = boom
        with self.assertRaises(OSError):
            m.observe("u", "city", "Oslo", "user", 0)
        self.assertEqual(len(m.ledger), 0)
        self.assertEqual(m.belief("u", "city"), (None, 0.0))

    def test_erased_bytes_leave_the_database_files(self):
        m = self.open()
        c = populate(m)

        def raw():
            return b"".join(pathlib.Path(p).read_bytes() for p in glob.glob(self.url + "*"))

        self.assertIn(SECRET.encode(), raw())
        m.erase(c.obs_id, 60)
        self.assertNotIn(SECRET.encode(), raw())


@unittest.skipUnless(DSN, "set CEM_TEST_POSTGRES_DSN to test PostgreSQL")
class PostgresStore(SQLiteStore):
    def setUp(self):
        super().setUp()
        self.url = DSN

    def test_erased_bytes_leave_the_database_files(self):
        self.skipTest("file-level check applies to SQLite")


if __name__ == "__main__":
    unittest.main()
