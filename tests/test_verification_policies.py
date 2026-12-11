"""The verification-policy benchmark: policies see the same beliefs, and the one-step optimum is the library's rule."""
import json
import os
import unittest

from cembench import decisions as world
from experiments import verification_policy_benchmark as vp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "e10_decisions_oracle.json")


@unittest.skipUnless(os.path.exists(RESULTS), "needs the saved tuned knowledge")
class VerificationPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULTS) as fh:
            tuned = json.load(fh)["tuned on development seeds"]
        process = world.PROCESSES[0]
        cls.rows = {}
        for row in vp.episode_rows((process, 3, 4, tuned)):
            cls.rows[(row[2], row[3], row[4])] = dict(zip(vp.KEYS, row[5:]))

    def test_one_question_exhaustive_search_is_the_library_rule(self):
        for error in vp.ERROR_COSTS:
            greedy = self.rows[("greedy VOI", error, 1)]
            exhaustive = self.rows[("exhaustive VOI", error, 1)]
            self.assertAlmostEqual(greedy["cost"], exhaustive["cost"], places=6)
            self.assertEqual(greedy["questions"], exhaustive["questions"])

    def test_policies_are_distinct_runs(self):
        names = {name for name, _error, _budget in self.rows}
        self.assertEqual(names, set(vp.POLICIES))
        costs = {name: self.rows[(name, 10, 3)]["cost"] for name in vp.POLICIES}
        self.assertNotEqual(costs["random"], costs["no verification"])

    def test_no_verification_asks_nothing(self):
        for (name, _e, _b), row in self.rows.items():
            if name == "no verification":
                self.assertEqual(row["questions"], 0)

    def test_world_choose_is_restored(self):
        self.assertEqual(world.choose.__module__, "cembench.decisions")


if __name__ == "__main__":
    unittest.main()
