import random
import unittest

from experiments import calibration_benchmark as cb


class Isotonic(unittest.TestCase):
    def test_the_map_is_non_decreasing(self):
        rng = random.Random(1)
        p = [rng.random() for _ in range(500)]
        y = [float(rng.random() < q ** 2) for q in p]
        values = [v for _, v in cb.fit_isotonic(p, y)]
        self.assertEqual(values, sorted(values))

    def test_equal_confidences_get_one_value(self):
        curve = cb.fit_isotonic([0.9] * 4 + [0.5] * 4, [1, 1, 0, 0, 1, 0, 0, 0])
        self.assertEqual(cb.apply_isotonic(curve, 0.9), 0.5)
        self.assertEqual(cb.apply_isotonic(curve, 0.5), 0.25)

    def test_an_overconfident_predictor_is_pulled_down(self):
        rng = random.Random(2)
        p = [0.95] * 400
        y = [float(rng.random() < 0.6) for _ in p]
        curve = cb.fit_isotonic(p, y)
        self.assertAlmostEqual(cb.apply_isotonic(curve, 0.95), sum(y) / len(y))

    def test_metrics_of_a_perfectly_calibrated_predictor(self):
        p = [0.8] * 10
        y = [1.0] * 8 + [0.0] * 2
        m = cb.measures(p, y)
        self.assertAlmostEqual(m["ece"], 0.0)
        self.assertAlmostEqual(m["brier"], 0.16)
        self.assertAlmostEqual(m["risk-coverage"]["curve"]["1.0"], 0.2)

    def test_regret_is_never_negative(self):
        rng = random.Random(3)
        p = [rng.random() for _ in range(200)]
        y = [float(rng.random() < q) for q in p]
        for setting in ("no check", "with a check"):
            self.assertGreaterEqual(cb.decision(p, y, setting)["regret"], -1e-9)


if __name__ == "__main__":
    unittest.main()
