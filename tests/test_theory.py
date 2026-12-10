"""Checks of Theorem 2, negative evidence and the robust-separation theorem (Theorem 10)."""
import math
import random
import unittest

from cem import ChronoEpistemicMemory, SlotFilter
from cem.theory import accepts_change, change_odds, rate_tolerance, separation_floor, time_aware_excess


class TestTheorem2Boundary(unittest.TestCase):
    def test_posterior_odds_closed_form(self):
        D, lam = 10**8, 1 / 200
        for p0_rho, rho_new, dt in [(0.99, 0.8, 5.0), (0.9, 0.6, 150.0), (0.999, 0.95, 1000.0)]:
            f = SlotFilter(D)
            f.observe(0.0, "v", p0_rho, lam)
            p = f.prob("v")
            f.observe(dt, "w", rho_new, lam)
            self.assertAlmostEqual(f.p["w"] / f.p["v"] / change_odds(rho_new, lam, dt, p), 1.0, places=4)
            self.assertEqual(f.map()[0] == "w", accepts_change(rho_new, lam, dt, p))


class TestNegativeEvidence(unittest.TestCase):
    def test_denial_multiplies_only_the_denied_value(self):
        f = SlotFilter(100)
        f.observe(0, "A", 0.9, 0.0)
        f.observe(0, "B", 0.6, 0.0)
        before_ab, before_br = f.p["A"] / f.p["B"], f.p["B"] / f.r
        f.observe(0, "A", 0.8, 0.0, negated=True)
        self.assertAlmostEqual(f.p["A"] / f.p["B"], before_ab * 0.2 / 0.8, places=9)
        self.assertAlmostEqual(f.p["B"] / f.r, before_br, places=9)
        self.assertAlmostEqual(sum(f.p.values()) + f.r * (100 - len(f.p)), 1.0, places=9)

    def test_denial_only_gives_no_map_value(self):
        f = SlotFilter(50)
        f.observe(0, "A", 0.9, 0.1, negated=True)
        self.assertIsNone(f.map()[0])

    def test_facade_conditions_on_denials(self):
        m = ChronoEpistemicMemory(rates={"city": 1 / 500})
        m.reliability.fix("user", 0.97)
        m.observe("u", "city", "Seattle", "user", 0)
        before = m.belief("u", "city", 100)[1]
        m.observe("u", "city", "Seattle", "user", 100, modality="negate")
        self.assertLess(m.prop_conf_of("u", "city", "Seattle", 100), 0.2 * before)

    def test_plans_still_do_not_condition(self):
        m = ChronoEpistemicMemory()
        m.observe("u", "city", "Oslo", "user", 0, modality="plan")
        self.assertEqual(m.belief("u", "city", 0), (None, 0.0))


class TestSelectorErasure(unittest.TestCase):
    def test_forget_removes_every_report_of_the_slot(self):
        m = ChronoEpistemicMemory()
        for t in (0, 5, 9):
            m.observe("u", "condition", "X", "user", t)
        m.observe("u", "city", "Austin", "user", 1)
        m.derive("d", "advice about X", [([("u", "condition", "X")], [], 0.9)])
        receipt = m.forget("u", "condition")
        self.assertEqual(len(receipt.obs_ids), 3)
        self.assertIn("der:d", receipt)
        self.assertEqual(m.belief("u", "condition"), (None, 0.0))
        self.assertEqual(m.belief("u", "city")[0], "Austin")


class TestTheorem10RobustSeparation(unittest.TestCase):
    def test_excess_identity_matches_simulation(self):
        rng = random.Random(0)
        for r, c in [(0.5, 2.0), (1.618, 0.4), (4.0, 3.0)]:
            deltas = [rng.expovariate(1 / r) for _ in range(200000)]  # lambda = 1
            mc = sum((math.exp(-c * d) - math.exp(-d)) ** 2 for d in deltas) / len(deltas)
            self.assertAlmostEqual(mc, time_aware_excess(c, r), delta=0.003)

    def test_tolerance_interval_is_exactly_where_time_awareness_wins(self):
        for r in (0.01, 0.1, 1.0, 1.618, 10.0, 1000.0):
            lo, hi = rate_tolerance(r)
            for edge in (lo, hi):
                self.assertAlmostEqual(time_aware_excess(edge, r) / separation_floor(r), 1.0, places=6)
            for c in (lo * 1.001, 1.0, hi * 0.999):
                self.assertLess(time_aware_excess(c, r), separation_floor(r))
            for c in (lo * 0.999, hi * 1.001):
                self.assertGreater(time_aware_excess(c, r), separation_floor(r))

    def test_uniform_interval(self):
        for r in (1e-6, 0.3, 3.0, 1e6):
            lo, hi = rate_tolerance(r)
            self.assertLessEqual(lo, 1 / 3 + 1e-9)
            self.assertGreaterEqual(hi, 1 + math.sqrt(2) / 2 - 1e-9)


if __name__ == "__main__":
    unittest.main()
