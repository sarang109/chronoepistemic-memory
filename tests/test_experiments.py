"""Smoke tests so the experiment scripts cannot rot unnoticed."""
import unittest

from experiments import ablations, pilot_simulation


class TestExperiments(unittest.TestCase):
    def test_pilot_runs_and_time_awareness_helps(self):
        out = pilot_simulation.run(3, 12, "random")
        sjr, lww = out["SJR, learned hazard (proposed)"], out[pilot_simulation.LWW.name]
        self.assertLess(sjr["slot_brier"], lww["slot_brier"])
        self.assertLess(sjr["decision_cost"], lww["decision_cost"])
        self.assertIn(pilot_simulation.LearnedTTL.name, out)

    def test_leakage_vanishes_only_with_complete_lineage(self):
        leak = ablations.leakage(trials=40)
        self.assertEqual((leak["0.0"], leak["1.0"]), (1.0, 0.0))
        self.assertGreater(leak["0.5"], 0.0)


if __name__ == "__main__":
    unittest.main()
