"""Echo discounting, admission control, consolidation and cited model derivations."""
import json
import unittest

from cem import ChronoEpistemicMemory
from cem.consolidate import ModelDeriver, consolidate, premise_rematerialiser
from cem.shared import SharedMemory


class TestEcho(unittest.TestCase):
    def setup(self, window):
        m = ChronoEpistemicMemory(rates={"owner": 1 / 500}, echo_window=window)
        m.reliability.fix("lead", 0.97)
        m.reliability.fix("bot", 0.8)
        m.observe("svc", "owner", "payments", "lead", 0)
        for i in range(20):
            m.observe("svc", "owner", "mallory", "bot", 1 + i * 1e-4)
        return m

    def test_repetition_cannot_manufacture_evidence(self):
        self.assertEqual(self.setup(0.0).belief("svc", "owner", 2)[0], "mallory")  # the attack works
        self.assertEqual(self.setup(7.0).belief("svc", "owner", 2)[0], "payments")

    def test_spam_at_one_instant_counts_once(self):
        once, many = (ChronoEpistemicMemory(echo_window=1.0) for _ in range(2))
        once.observe("s", "r", "x", "a", 0)
        for _ in range(10):
            many.observe("s", "r", "x", "a", 0)
        self.assertEqual(once.belief("s", "r", 0), many.belief("s", "r", 0))

    def test_repeat_after_the_window_counts_fully_and_replay_agrees(self):
        a, b = ChronoEpistemicMemory(echo_window=7.0), ChronoEpistemicMemory()
        for m in (a, b):
            m.observe("s", "r", "x", "src", 0)
            m.observe("s", "r", "x", "src", 30)
        self.assertEqual(a.belief("s", "r", 30), b.belief("s", "r", 30))
        before = a.belief("s", "r", 30)
        a.replay()
        self.assertEqual(a.belief("s", "r", 30), before)


class TestAdmission(unittest.TestCase):
    def test_untrusted_writes_are_quarantined_until_a_track_record_exists(self):
        m = ChronoEpistemicMemory(rates={"owner": 1 / 500, "tier": 1 / 500})
        m.reliability.fix("agent:lead", 0.98)
        shared = SharedMemory(m, shared_subjects=["svc"], min_history=3)
        for i, rel in enumerate(["owner", "tier", "region", "queue"]):
            shared.write("lead", "svc", rel, "x", i)
        shared.write("newbie", "svc", "owner", "evil", 5)
        self.assertEqual(m.belief("svc", "owner", 5)[0], "x")
        self.assertEqual(len(shared.quarantine()), 1)
        for i, rel in enumerate(["owner", "tier", "region", "queue"]):
            shared.write("newbie", "svc", rel, "x", 6 + i)  # agrees with confident beliefs
        self.assertTrue(shared.trusted("newbie"))
        self.assertEqual(shared.write("newbie", "svc", "owner", "y", 20).modality, "assert")

    def test_private_subjects_are_not_gated(self):
        shared = SharedMemory(ChronoEpistemicMemory(), shared_subjects=["svc"])
        self.assertEqual(shared.write("newbie", "me", "note", "x", 0).modality, "assert")


class TestConsolidation(unittest.TestCase):
    def build(self, **kw):
        m = ChronoEpistemicMemory(rates={"city": 1 / 900, "diet": 1 / 900}, **kw)
        a = m.observe("u", "city", "Oslo", "s", 0)
        m.observe("u", "city", "Oslo", "s", 40)
        m.observe("u", "diet", "vegan", "s", 10)
        return m, a

    def test_summary_keeps_time_spans_and_premises(self):
        m, _ = self.build()
        text = consolidate(m, "sum", "u", t=41)
        self.assertIn("day 0 to 40", text)
        self.assertEqual(len(m.premises("sum")), 2)

    def test_summary_is_rebuilt_without_erased_facts(self):
        m, _ = self.build(rematerialiser=premise_rematerialiser)
        consolidate(m, "sum", "u", t=41)
        m.forget("u", "diet")
        self.assertIsNone(m.statement("sum"))  # its only justification used the erased fact
        self.assertNotIn("vegan", m.render_context())

    def test_model_deriver_enforces_citations(self):
        m, _ = self.build()
        facts = [("u", "diet", "vegan")]
        good = ModelDeriver(m, lambda s, u: json.dumps({"statement": "Suggest vegan places", "cites": ["F1"], "q": 0.8}))
        self.assertEqual(good.derive("g", facts), "Suggest vegan places")
        self.assertAlmostEqual(m.derived("g", 10) / m.prop_conf_of("u", "diet", "vegan", 10), 0.8)
        for bad in ({"statement": "x", "cites": []}, {"statement": "x", "cites": ["F9"]}, {}):
            self.assertIsNone(ModelDeriver(m, lambda s, u, bad=bad: json.dumps(bad)).derive("b", facts))
        self.assertNotIn("der:b", m.graph.nodes)


if __name__ == "__main__":
    unittest.main()
