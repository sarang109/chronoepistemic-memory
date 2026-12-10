"""Set-valued and numeric relations."""
import math
import random
import unittest

from cem import ChronoEpistemicMemory
from cem.structured import NumericFilter, NumericLaw, SetFilter, SetLaw

WEIGHT = NumericLaw(jump_rate=1 / 400, diffusion=0.02, noise_sd=0.5, prior_mean=70, prior_sd=15, tolerance=2.0)


class TestSetFilter(unittest.TestCase):
    def test_transition_matches_two_state_chain(self):
        law = SetLaw(add_rate=0.01, remove_rate=0.03)
        f = SetFilter(law)
        f.observe(0, "french", 1 - 1e-12)
        rng = random.Random(0)
        hits = 0
        for _ in range(20000):
            state, t = True, rng.expovariate(law.remove_rate)
            while t < 50:
                state = not state
                t += rng.expovariate(law.remove_rate if state else law.add_rate)
            hits += state
        self.assertAlmostEqual(f.prob("french", 50), hits / 20000, delta=0.012)

    def test_one_claim_gives_the_source_reliability(self):
        f = SetFilter(SetLaw(0.0, 0.0, prior=0.05))
        f.observe(0, "french", 0.9)
        self.assertAlmostEqual(f.prob("french"), 0.9, places=9)
        self.assertEqual(f.prob("german"), 0.05)

    def test_elements_are_independent_and_removable(self):
        m = ChronoEpistemicMemory(dynamics={"languages": SetLaw(1e-4, 1e-4)})
        m.reliability.fix("user", 0.97)
        for lang in ("english", "french"):
            m.observe("u", "languages", lang, "user", 0)
        self.assertEqual(m.belief("u", "languages", 1)[0], ("english", "french"))
        m.observe("u", "languages", "french", "user", 2, modality="negate")
        m.observe("u", "languages", "french", "user", 3, modality="negate")
        self.assertEqual(m.belief("u", "languages", 3)[0], ("english",))
        self.assertGreater(m.prop_conf_of("u", "languages", "english", 3), 0.9)


class TestNumericFilter(unittest.TestCase):
    def test_converges_and_decays(self):
        f = NumericFilter(WEIGHT)
        for day in range(5):
            f.observe(day, 82.0, 0.95)
        mean, sd = f.mean_sd(4)
        self.assertAlmostEqual(mean, 82.0, delta=0.3)
        self.assertLess(sd, 1.0)
        self.assertGreater(f.prob(82.0, 4), 0.99)
        self.assertLess(f.prob(82.0, 400), f.prob(82.0, 40))

    def test_single_outlier_is_resisted_but_repeats_are_believed(self):
        f = NumericFilter(WEIGHT)
        for day in range(4):
            f.observe(day, 70.0, 0.9)
        f.observe(5, 110.0, 0.7)
        self.assertAlmostEqual(f.map(5)[0], 70.0, delta=1.0)
        f.observe(6, 110.0, 0.9)
        f.observe(7, 110.0, 0.9)
        self.assertAlmostEqual(f.map(7)[0], 110.0, delta=1.0)

    def test_mixture_stays_bounded_and_normalised(self):
        f = NumericFilter(WEIGHT)
        rng = random.Random(1)
        for day in range(200):
            f.observe(day, rng.uniform(50, 100), 0.8)
            self.assertLessEqual(len(f.mix), WEIGHT.components)
            self.assertTrue(math.isclose(sum(w for w, _, _ in f.mix), 1.0, rel_tol=1e-9))

    def test_facade_derivations_and_erasure(self):
        m = ChronoEpistemicMemory(dynamics={"weight": WEIGHT})
        o = m.observe("u", "weight", 82.0, "scale", 0)
        m.derive("dose", "Use the adult dose band", [([("u", "weight", 82.0)], [], 0.9)])
        self.assertGreater(m.derived("dose", 1), 0.5)
        self.assertIn("weight", m.render_context(1))
        self.assertIn("der:dose", m.erase(o.obs_id, 2))


if __name__ == "__main__":
    unittest.main()
