"""States are superseded, events accumulate and are corrected, plans condition nothing, and only
privacy erasure destroys anything."""
import json
import os
import sqlite3
import tempfile
import unittest

from cem import ChronoEpistemicMemory
from cem.extraction import RuleExtractor, parse_candidates
from cem.ingest import Pipeline, agent_memory
from cem.memory import KindConflict
from cem.retrieval import Retriever
from cem.store import Store, open_memory


class TestStateChanges(unittest.TestCase):
    def test_supersession_keeps_the_history_and_separates_valid_from_recorded_time(self):
        m = ChronoEpistemicMemory()
        m.observe("u", "city", "Oslo", "s", 0)
        m.observe("u", "city", "Rome", "s", 100)
        m.observe("u", "city", "Lima", "s", 50, recorded_at=120)  # learned late
        spans = m.state_history("u", "city")
        self.assertEqual([(x.value, x.valid_from, x.valid_until, x.recorded_at, x.status) for x in spans],
                         [("Oslo", 0, 50, 0, "superseded"), ("Lima", 50, 100, 120, "superseded"),
                          ("Rome", 100, None, 100, "current")])
        self.assertEqual(m.belief("u", "city")[0], "Rome")
        self.assertEqual(m.belief_as_of("u", "city", valid_at=10, known_at=200)[0], "Oslo")
        m.observe("u", "city", "Rome", "s", 130, modality="negate")
        self.assertEqual(m.state_history("u", "city")[-1].status, "retracted")
        self.assertEqual(len(m.history("u", "city")), 4)


class TestRepeatedEvents(unittest.TestCase):
    def test_another_purchase_does_not_supersede_an_earlier_one(self):
        m = ChronoEpistemicMemory()
        m.observe("u", "purchase", "bike", "s", 1, kind="event")
        m.observe("u", "purchase", "lamp", "s", 2, kind="event")
        m.observe("u", "purchase", "bike", "s", 9, kind="event")  # a second bike
        m.observe("u", "purchase", "lamp", "s", 2, kind="event")  # the same lamp, restated
        events = m.events("u", "purchase", 10)
        self.assertEqual([(e.value, e.t_event, e.records) for e in events],
                         [("bike", 1, 1), ("lamp", 2, 2), ("bike", 9, 1)])
        self.assertTrue(all(e.status == "occurred" for e in events))
        m.derive("thanks", "Send a lock for the bike", [([("u", "purchase", "bike")], [], 1.0)])
        m.derive("both", "Bike and lamp", [([("u", "purchase", "bike"), ("u", "purchase", "lamp")], [], 1.0)])
        self.assertGreater(m.derived("thanks", 10_000), 0.95)  # an event does not go stale
        self.assertGreater(m.derived("both", 10), 0.6)         # events do not exclude each other
        self.assertEqual(m.prop_conf_of("u", "purchase", "bike", 0), 0.0)  # not before it happened

    def test_a_slot_cannot_hold_both_states_and_events(self):
        m = ChronoEpistemicMemory()
        m.observe("u", "city", "Oslo", "s", 0)
        with self.assertRaises(KindConflict):
            m.observe("u", "city", "Rome", "s", 1, kind="event")
        m.observe("u", "purchase", "bike", "s", 0, kind="event")
        with self.assertRaises(KindConflict):
            m.observe("u", "purchase", "car", "s", 1)
        self.assertEqual(len(m.ledger), 2)


class TestCorrectedEvents(unittest.TestCase):
    def setUp(self):
        self.m = ChronoEpistemicMemory()
        self.first = self.m.observe("u", "expense", "$50 dinner", "s", 3, kind="event")
        self.m.observe("u", "expense", "$12 taxi", "s", 4, kind="event")

    def test_a_correction_revises_one_occurrence_and_keeps_what_was_said(self):
        self.m.correct_event("u", "expense", self.first.event_id, "$40 dinner", "s", t=20)
        events = self.m.events("u", "expense", 30)
        self.assertEqual([(e.value, e.t_event) for e in events], [("$40 dinner", 3), ("$12 taxi", 4)])
        self.assertEqual(self.m.prop_conf_of("u", "expense", "$50 dinner", 30), 0.0)
        self.assertEqual([o.value for o in self.m.history("u", "expense")],
                         ["$50 dinner", "$40 dinner", "$12 taxi"])

    def test_a_retraction_is_a_revision_not_an_erasure(self):
        self.m.retract_event("u", "expense", self.first.event_id, "s", t=20)
        self.assertEqual([e.status for e in self.m.events("u", "expense", 30)], ["retracted", "occurred"])
        self.assertIn("$50 dinner", [o.value for o in self.m.history("u", "expense")])
        self.assertNotIn("$50 dinner", self.m.render_context(30))
        with self.assertRaises(KeyError):
            self.m.correct_event("u", "expense", "event:none", "x", "s")


class TestConflictingEventReports(unittest.TestCase):
    def test_the_better_supported_value_wins_over_the_latest_one(self):
        m = ChronoEpistemicMemory()
        m.set_reliability("receipt", 0.98)
        m.set_reliability("rumour", 0.3)
        first = m.observe("u", "purchase", "bike", "receipt", 1, kind="event")
        m.observe("u", "purchase", "kayak", "rumour", 2, kind="event", event_id=first.event_id)
        [event] = m.events("u", "purchase", 3)
        self.assertEqual((event.value, event.status), ("bike", "occurred"))


class TestPlans(unittest.TestCase):
    def test_a_plan_is_provenance_only(self):
        m = ChronoEpistemicMemory()
        m.observe("u", "city", "Oslo", "s", 0)
        o = m.observe("u", "city", "Rome", "s", 5, kind="plan")
        self.assertEqual((o.kind, o.modality), ("plan", "plan"))
        self.assertEqual(m.belief("u", "city")[0], "Oslo")


class TestPrivacyRequests(unittest.TestCase):
    def test_erasure_destroys_one_event_and_what_rests_on_it_only(self):
        m = ChronoEpistemicMemory()
        secret = m.observe("u", "purchase", "pregnancy test", "s", 1, kind="event", event_id="visit-about-test")
        m.observe("u", "purchase", "lamp", "s", 2, kind="event")
        m.derive("note", "Congratulate on the pregnancy test", [([("u", "purchase", "pregnancy test")], [], 1.0)])
        r = Retriever(m)
        r.recall("purchase", t=3)
        m.forget("u", "purchase", event_id=secret.event_id)
        kept = json.dumps([(o.value, o.text, o.event_id) for o in m.ledger]) + m.render_context(3)
        self.assertNotIn("pregnancy", kept)
        self.assertNotIn("visit-about-test", kept + repr(r.utility.uses))
        self.assertEqual([e.value for e in m.events("u", "purchase", 3)], ["lamp"])
        self.assertIsNone(m.statement("note"))


class TestExtraction(unittest.TestCase):
    def test_purchases_are_events_and_intentions_are_plans(self):
        found = RuleExtractor().extract("I bought a bike yesterday. I live in Oslo. I will move to Rome.")
        self.assertEqual([(c.relation, c.value, c.kind) for c in found],
                         [("purchase", "bike", "event"), ("home_city", "Oslo", "state"), ("home_city", "Rome", "plan")])

    def test_a_model_cannot_turn_a_core_state_into_an_event(self):
        reply = ('[{"subject": "user", "relation": "home_city", "value": "Oslo", "kind": "event"},'
                 ' {"subject": "user", "relation": "custom:workout", "value": "5k", "kind": "event"}]')
        self.assertEqual([c.kind for c in parse_candidates(reply, "x")], ["state", "event"])

    def test_a_plan_is_not_turned_into_a_fact_by_a_core_relation(self):
        reply = json.dumps([{"subject": "user", "relation": "employer", "value": "Acme", "kind": "plan",
                             "modality": "assert", "source_span": "Acme"}])
        [candidate] = parse_candidates(reply, "Acme from May")
        self.assertEqual(candidate.kind, "plan")

        class Fixed:
            def extract(self, text):
                return [candidate]

        memory = agent_memory()
        Pipeline(memory, Fixed()).ingest("Acme from May", "user", 1)
        self.assertEqual(memory.prop_conf_of("user", "employer", "Acme", 1), 0.0)
        self.assertEqual([o.modality for o in memory.ledger], ["plan"])

    def test_the_pipeline_keeps_both_purchases(self):
        p = Pipeline(agent_memory())
        p.ingest("I bought a bike.", "user_direct", t=1)
        p.ingest("I bought a lamp.", "user_direct", t=2)
        self.assertEqual([e.value for e in p.memory.events("user", "purchase")], ["bike", "lamp"])


OLD_SCHEMA = """CREATE TABLE observation (
    tenant_id TEXT NOT NULL, seq INTEGER NOT NULL, obs_id TEXT NOT NULL, subject_id TEXT NOT NULL,
    relation TEXT NOT NULL, value_json TEXT, text_span TEXT, source TEXT NOT NULL, modality TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL, t_event DOUBLE PRECISION NOT NULL, t_recorded DOUBLE PRECISION NOT NULL,
    erased INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (tenant_id, obs_id))"""


class TestPersistence(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "m.db")

    def tearDown(self):
        self.dir.cleanup()

    def test_events_and_corrections_survive_a_reload(self):
        store = Store.sqlite(self.path)
        m = open_memory(store, "t")
        first = m.observe("u", "expense", "$50", "s", 3, kind="event")
        m.correct_event("u", "expense", first.event_id, "$40", "s", t=5)
        store.close()
        store = Store.sqlite(self.path)
        self.assertEqual([(e.value, e.records) for e in open_memory(store, "t").events("u", "expense", 9)],
                         [("$40", 2)])
        store.close()

    def test_a_database_written_before_kinds_is_migrated(self):
        db = sqlite3.connect(self.path)
        db.execute(OLD_SCHEMA)
        db.execute("INSERT INTO observation VALUES ('t', 0, 'o1', 'u', 'city', '\"Oslo\"', NULL, 's', 'assert', "
                   "1.0, 0, 0, 0)")
        db.commit()
        db.close()
        store = Store.sqlite(self.path)
        m = open_memory(store, "t")
        self.assertEqual(m.belief("u", "city")[0], "Oslo")
        self.assertEqual(m.history("u", "city")[0].kind, "state")
        m.observe("u", "purchase", "bike", "s", 1, kind="event")
        self.assertEqual(len(open_memory(store, "t").events("u", "purchase", 2)), 1)
        store.close()


if __name__ == "__main__":
    unittest.main()
