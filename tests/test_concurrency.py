"""Two writers on one tenant, and names that must not outlive their data."""
import os
import tempfile
import unittest
import uuid

from cem.api import MemoryTools, open_agent_memory
from cem.canonicalize import Resolver
from cem.store import StaleMemory, Store


class TestTwoWriters(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.url = self.database()
        self.stores = [Store.connect(self.url), Store.connect(self.url)]
        self.run_id = uuid.uuid4().hex  # a server database is shared between runs

    def database(self) -> str:
        return os.path.join(self.dir.name, "m.db")

    def tenant(self, name: str = "t") -> str:
        return f"{self.run_id}-{name}"

    def tearDown(self):
        for store in self.stores:
            store.close()
        self.dir.cleanup()

    def test_a_stale_copy_cannot_write(self):
        first = open_agent_memory(self.stores[0], self.tenant())
        first.observe("user", "home_city", "Oslo", "user_direct", 1.0)
        second = open_agent_memory(self.stores[1], self.tenant())
        second.forget("user", "home_city", t=2.0)
        self.assertTrue(first.journal.stale())
        with self.assertRaises(StaleMemory):
            first.observe("user", "employer", "Acme", "user_direct", 3.0)
        again = open_agent_memory(self.stores[0], self.tenant())
        self.assertEqual(again.belief("user", "home_city", 3.0), (None, 0.0))
        self.assertEqual(again.belief("user", "employer", 3.0), (None, 0.0))

    def test_tools_never_serve_what_another_process_erased(self):
        server = MemoryTools.for_store(self.stores[0], self.tenant())
        server.observe("user", "home_city", "Oslo", "user_direct")
        self.assertIn("Oslo", server.recall("where does the user live")["context"])
        MemoryTools.for_store(self.stores[1], self.tenant()).forget("user", "home_city")
        self.assertNotIn("Oslo", server.recall("where does the user live")["context"])
        server.observe("user", "employer", "Acme", "user_direct")  # works again after reloading

    def test_tenants_do_not_disturb_each_other(self):
        a = open_agent_memory(self.stores[0], self.tenant("a"))
        b = open_agent_memory(self.stores[1], self.tenant("b"))
        a.observe("user", "home_city", "Oslo", "user_direct", 1.0)
        b.observe("user", "home_city", "Lima", "user_direct", 1.0)
        a.observe("user", "home_city", "Pune", "user_direct", 2.0)
        self.assertFalse(a.journal.stale() or b.journal.stale())


@unittest.skipUnless(os.environ.get("CEM_TEST_POSTGRES_DSN"), "set CEM_TEST_POSTGRES_DSN to run")
class TestTwoWritersPostgres(TestTwoWriters):
    def database(self) -> str:
        return os.environ["CEM_TEST_POSTGRES_DSN"]


class TestNamesDoNotOutliveData(unittest.TestCase):
    def test_erased_spelling_is_not_reused(self):
        tools = MemoryTools()
        tools.observe("user", "employer", "Initech Solutions", "user_direct")
        tools.forget("user", "employer")
        again = tools.observe("user", "employer", "initech solutions", "user_direct")
        self.assertEqual(again["value"], "initech solutions")

    def test_configured_aliases_survive(self):
        resolver = Resolver()
        resolver.add_alias("NYC", "New York")
        resolver.learn("Oslo")
        resolver.retain(set())
        self.assertEqual((resolver.resolve("nyc"), resolver.resolve("oslo")), ("New York", "oslo"))


if __name__ == "__main__":
    unittest.main()
