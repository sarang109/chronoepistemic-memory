"""Survival estimators, age-dependent filtering and rate shrinkage."""
import math
import random
import unittest

from cem import ChronoEpistemicMemory, SlotFilter
from cem.hazard import fit_hierarchical, fit_rate
from cem.phase import PhaseType, PhaseTypeFilter, expm, fit_hyperexponential
from cem.survival import fit_exponential, fit_weibull, kaplan_meier, median_survival, survival_at


def censored_weibull(rng, shape, scale, window, n):
    out = []
    for _ in range(n):
        t, c = rng.weibullvariate(scale, shape), rng.uniform(0, window)
        out.append((min(t, c), t <= c))
    return out


class TestSurvival(unittest.TestCase):
    def test_kaplan_meier_textbook_values(self):
        curve = kaplan_meier([(1, True), (2, False), (3, True), (4, True)])
        self.assertAlmostEqual(survival_at(curve, 1), 0.75)
        self.assertAlmostEqual(survival_at(curve, 3), 0.375)
        self.assertEqual(median_survival(curve), 3)

    def test_weibull_recovery_with_censoring(self):
        rng = random.Random(0)
        for shape in (0.6, 1.0, 2.5):
            fit = fit_weibull(censored_weibull(rng, shape, 100.0, 300.0, 4000))
            self.assertAlmostEqual(fit.shape, shape, delta=0.1 * shape)
            self.assertAlmostEqual(fit.scale, 100.0, delta=8.0)

    def test_censoring_is_not_ignored(self):
        data = censored_weibull(random.Random(1), 1.0, 100.0, 100.0, 4000)
        naive = sum(t for t, e in data if e) / sum(e for _, e in data)
        self.assertAlmostEqual(fit_exponential(data).scale, 100.0, delta=8.0)
        self.assertLess(naive, 60.0)

    def test_aic_prefers_the_right_family(self):
        data = censored_weibull(random.Random(2), 0.5, 100.0, 500.0, 3000)
        self.assertLess(fit_weibull(data).aic, fit_exponential(data).aic)


class TestPhaseType(unittest.TestCase):
    def test_expm_diagonal_and_erlang(self):
        m = expm([[-2.0, 0.0], [0.0, -5.0]], 3.0)
        self.assertAlmostEqual(m[0][0], math.exp(-6), places=12)
        self.assertAlmostEqual(PhaseType.erlang(3, 30).survival(10), math.exp(-1) * (1 + 1 + 0.5), places=10)

    def test_one_phase_equals_exponential_filter(self):
        a, b = SlotFilter(20), PhaseTypeFilter(20, PhaseType.exponential(0.05))
        rng = random.Random(3)
        t = 0.0
        for _ in range(60):
            t += rng.expovariate(0.2)
            v, rho, neg = rng.choice("ABC"), rng.uniform(0.5, 0.95), rng.random() < 0.2
            self.assertAlmostEqual(a.observe(t, v, rho, 0.05, neg), b.observe(t, v, rho, negated=neg), places=9)
        for v in "ABCZ":
            self.assertAlmostEqual(a.prob(v, t + 17, 0.05), b.prob(v, t + 17), places=9)

    def test_matches_simulated_hyperexponential_process(self):
        """Confidence in a value confirmed at a random moment, against the true process."""
        weights, rates, D = [0.5, 0.5], [0.2, 0.005], 200
        law = PhaseType.hyperexponential(weights, rates)
        f = PhaseTypeFilter(D, law)
        f.observe(0.0, 0, 1 - 1e-12)
        rng = random.Random(4)
        for horizon in (2.0, 10.0, 60.0):
            hits = 0
            for _ in range(20000):
                value, t = 0, rng.expovariate(rng.choices(rates, law.stationary())[0])
                while t < horizon:
                    value = rng.randrange(1, D) if value == 0 else rng.randrange(D)
                    t += rng.expovariate(rng.choices(rates, weights)[0])
                hits += value == 0
            self.assertAlmostEqual(f.prob(0, horizon), hits / 20000, delta=0.015)

    def test_facade_uses_dynamics(self):
        law = PhaseType.erlang(8, 365.0)  # a one-year lease
        m = ChronoEpistemicMemory(dynamics={"lease": law}, rates={"other": 1 / 365})
        for rel in ("lease", "other"):
            m.observe("u", rel, "old", "s", 0)
            m.observe("u", rel, "x", "s", 3000)  # long after: a detected change, so a fresh spell
        self.assertGreater(m.belief("u", "lease", 3090)[1], m.belief("u", "other", 3090)[1])  # too early to renew
        self.assertLess(m.belief("u", "lease", 3800)[1], m.belief("u", "other", 3800)[1])
        self.assertIn("half-life", m.render_context(3010))


class TestRemainingLifetime(unittest.TestCase):
    LAW = PhaseType.hyperexponential([0.8, 0.2], [0.2, 0.005])

    def test_stationary_phases_weigh_time_spent(self):
        self.assertAlmostEqual(self.LAW.stationary()[1], (0.2 / 0.005) / (0.8 / 0.2 + 0.2 / 0.005))
        for p, q in zip(PhaseType.erlang(4, 10).stationary(), [0.25] * 4):
            self.assertAlmostEqual(p, q)

    def test_filter_confidence_follows_the_remaining_lifetime(self):
        f = PhaseTypeFilter(100000, self.LAW)
        f.observe(0, "v", 1 - 1e-12)
        for d in (1, 30, 400):
            self.assertAlmostEqual(f.prob("v", d), self.LAW.remaining_survival(d), delta=1e-4)
        self.assertGreater(self.LAW.remaining_survival(30), self.LAW.survival(30) + 0.3)

    def test_em_recovers_the_holding_law_from_remaining_lifetimes(self):
        rng = random.Random(0)
        weights, rates = self.LAW.stationary(), [0.2, 0.005]
        data = []
        for _ in range(6000):
            t, c = rng.expovariate(rng.choices(rates, weights)[0]), rng.uniform(0, 600)
            data.append((min(t, c), t <= c))
        fitted = fit_hyperexponential(data, phases=2)
        for d in (2, 20, 200):
            self.assertAlmostEqual(fitted.remaining_survival(d), self.LAW.remaining_survival(d), delta=0.02)
            self.assertAlmostEqual(fitted.survival(d), self.LAW.survival(d), delta=0.05)


class TestShrinkage(unittest.TestCase):
    @staticmethod
    def sequences(rng, lam, n, horizon=300.0, D=20):
        out = []
        for _ in range(n):
            t, value, change, seq = 0.0, rng.randrange(D), rng.expovariate(lam), []
            while t < horizon:
                t += rng.expovariate(1 / 20)
                while change < t:
                    value = (value + rng.randrange(1, D)) % D
                    change += rng.expovariate(lam)
                seq.append((t, value, 0.97))
            out.append(seq)
        return out

    def test_prior_regularises_sparse_data(self):
        seqs = self.sequences(random.Random(5), 1 / 2000, 3)
        truth = 1 / 2000
        flat, shrunk = fit_rate(seqs, 20), fit_rate(seqs, 20, prior=(truth, 0.5))
        self.assertLess(abs(math.log(shrunk / truth)), abs(math.log(flat / truth)))

    def test_groups_are_pulled_towards_the_pool(self):
        rng = random.Random(6)
        groups = {"many": self.sequences(rng, 1 / 50, 20), "few": self.sequences(rng, 1 / 50, 1)}
        pooled, per_group = fit_hierarchical(groups, 20, sd=0.3)
        self.assertLess(abs(math.log(per_group["few"] / pooled)), 0.5)


if __name__ == "__main__":
    unittest.main()
