import json
import os
import random
import unittest

from experiments import decision_benchmark as bench
from experiments import e11_toolsandbox as e11
from experiments import e11_uncertainty as u

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROLLOUTS = os.path.join(ROOT, "results", "e11_rollouts_gpt-6-luna.jsonl")
COUNTS = os.path.join(ROOT, "results", "e11_uncertainty_gpt-6-luna_counts.csv.gz")
SAVED = os.path.join(ROOT, "results", "e11_decisions_gpt-6-luna.csv.gz")


@unittest.skipUnless(os.path.exists(ROLLOUTS) and os.path.exists(COUNTS), "needs the saved rollouts and counts")
class Uncertainty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, cls.rollouts, cls.lines = e11.load_table("gpt-6-luna")
        cls.cases = u.cases(cls.rollouts, cls.lines)

    def test_point_estimates_are_the_saved_pass_rates(self):
        point = u.estimate(self.cases)
        for family, rates in self.table.items():
            for mode, value in rates.items():
                self.assertAlmostEqual(point[family][mode], value)

    def test_pricing_the_counts_reproduces_the_saved_costs(self):
        rows = [r for r in u.load(COUNTS) if r["system"] == "full SJR"]
        priced = u.priced(rows, self.table, bench.costs_at(10), set(self.table), None)
        saved = [r for r in e11.load_decisions(SAVED) if r["system"] == "full SJR" and r["kind"].split("|")[0] in self.table]
        self.assertAlmostEqual(sum(c[0] for c in priced.values()), sum(r["cost"] for r in saved), places=2)
        self.assertAlmostEqual(sum(c[1] for c in priced.values()), sum(r["decisions"] for r in saved))

    def test_draws_stay_in_the_unit_interval_and_centre_on_the_estimate(self):
        rng = random.Random(0)
        draws = [u.draw(self.cases, rng) for _ in range(300)]
        for family, modes in draws[0].items():
            for mode in modes:
                values = [d[family][mode] for d in draws]
                self.assertTrue(all(0 <= v <= 1 for v in values))
        mean = sum(d["fredrik_phone"]["lookup"] for d in draws) / len(draws)
        self.assertAlmostEqual(mean, u.estimate(self.cases)["fredrik_phone"]["lookup"], delta=0.06)

    def test_the_headline_gap_survives_the_rate_uncertainty(self):
        with open(os.path.join(ROOT, "results", "e11_uncertainty_gpt-6-luna.json")) as fh:
            summary = json.load(fh)
        both = summary["comparisons"]["judged|Kaplan-Meier + premise links"]
        self.assertLess(both["both"]["ci95"][1], 0)


if __name__ == "__main__":
    unittest.main()
