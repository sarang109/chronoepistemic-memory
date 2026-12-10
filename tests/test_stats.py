"""The reported statistics, against hand-computed values."""
import unittest

from cembench import stats


class TestStats(unittest.TestCase):
    def test_scores(self):
        self.assertAlmostEqual(stats.brier([1.0, 0.0, 0.5], [1, 1, 0]), (0 + 1 + 0.25) / 3)
        self.assertEqual(stats.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(stats.auroc([0.5, 0.5], [1, 0]), 0.5)
        self.assertAlmostEqual(stats.ece([0.8] * 5, [1, 1, 1, 1, 0]), 0.0)
        self.assertAlmostEqual(stats.ece([1.0, 1.0], [1, 0]), 0.5)

    def test_mcnemar_and_holm(self):
        a, b = [True] * 8 + [False] * 2, [False] * 8 + [True] * 2
        self.assertAlmostEqual(stats.mcnemar(a, b), 2 * (1 + 10 + 45) / 1024)
        self.assertEqual(stats.mcnemar(a, a), 1.0)
        self.assertEqual(stats.holm({"x": 0.01, "y": 0.04, "z": 0.03}), {"x": 0.03, "z": 0.06, "y": 0.06})

    def test_bootstrap_respects_clusters(self):
        a = [1.0] * 20 + [0.0] * 20
        b = [0.0] * 40
        free = stats.paired_bootstrap(a, b, resamples=2000)
        clustered = stats.paired_bootstrap(a, b, ["u1"] * 20 + ["u2"] * 20, resamples=2000)
        self.assertEqual(free["difference"], 0.5)
        self.assertGreater(free["ci95"][0], 0.2)
        self.assertEqual(clustered["ci95"], [0.0, 1.0])  # two clusters carry almost no information


if __name__ == "__main__":
    unittest.main()
