"""Validity-aware ranking, utility tiers and historical recall."""
import unittest

from cem import ChronoEpistemicMemory
from cem.retrieval import COLD, HOT, Retriever, Utility, bm25

ALIASES = {"home_city": ["live", "address", "home"], "test_runner": ["test", "tests"]}


def setup():
    m = ChronoEpistemicMemory(rates={"home_city": 1 / 900, "test_runner": 1 / 365, "travel": 1 / 5})
    m.reliability.fix("user", 0.97)
    m.observe("user", "home_city", "Boston", "user", 0)
    m.observe("user", "home_city", "Austin", "user", 500)
    m.observe("user", "travel", "Denver", "user", 500)
    m.observe("repo", "test_runner", "vitest", "user", 500)
    m.derive("ship", "Ship the badge to the Austin home", [([("user", "home_city", "Austin")], [], 0.95)])
    return m, Retriever(m, aliases=ALIASES)


class TestRecall(unittest.TestCase):
    def test_relevant_current_value_comes_first(self):
        _, r = setup()
        items = r.recall("where do I live", t=501)
        self.assertEqual(items[0].key, "slot:user|home_city")
        self.assertIn("Austin", items[0].text)
        self.assertFalse(items[0].history)

    def test_stale_items_rank_below_valid_ones(self):
        _, r = setup()
        items = r.recall("user travel home city", t=560)
        keys = [i.key for i in items]
        self.assertLess(keys.index("slot:user|home_city"), keys.index("slot:user|travel")
                        if "slot:user|travel" in keys else len(keys))

    def test_historical_question_returns_superseded_values(self):
        _, r = setup()
        items = r.recall("where did I live before?", t=501)
        home = next(i for i in items if i.key == "slot:user|home_city")
        self.assertEqual([v for _, v, _ in home.history], ["Boston", "Austin"])
        self.assertIn("Boston", r.render(items))

    def test_erasure_purges_utility_log(self):
        m, r = setup()
        r.recall("where do I live", t=501)
        m.forget("user", "home_city")
        self.assertNotIn("slot:user|home_city", r.utility.uses)
        self.assertNotIn("der:ship", r.utility.uses)
        self.assertNotIn("Austin", r.render(r.recall("where do I live", t=502)))


class TestUtility(unittest.TestCase):
    def test_activation_decays_and_use_restores_it(self):
        u = Utility()
        u.touch("a", 0)
        self.assertEqual(u.tier(u.activation("a", 0)), HOT)
        self.assertEqual(u.tier(u.activation("a", 1000)), COLD)
        for day in range(995, 1000):
            u.touch("a", day)
        self.assertEqual(u.tier(u.activation("a", 1000)), HOT)

    def test_archive_does_not_change_belief(self):
        m, r = setup()
        before = m.belief("repo", "test_runner", 1000)
        items = r.recall("which tests", t=1000)
        self.assertEqual(items[0].tier, COLD)  # still found when nothing warmer matches
        self.assertEqual(m.belief("repo", "test_runner", 1000), before)

    def test_bm25_prefers_rarer_terms(self):
        scores = bm25(["austin", "user"], {"a": ["user", "austin"], "b": ["user", "boston"]})
        self.assertGreater(scores["a"], scores["b"])


if __name__ == "__main__":
    unittest.main()
