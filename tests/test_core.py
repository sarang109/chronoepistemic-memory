"""Executable checks of the blueprint's formal claims (run: python3 -m unittest -v)."""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cem import ChronoEpistemicMemory, JustificationGraph, SlotFilter, reverification_horizon, should_verify
from cem.hazard import fit_rate


class TestTheorem1Limits(unittest.TestCase):
    def test_last_write_wins_limit(self):
        f = SlotFilter(50)
        for t, v in [(0, "A"), (1, "A"), (2, "A"), (3, "B")]:
            f.observe(t, v, rho=1 - 1e-9, lam=0.01)
        v, p = f.map()
        self.assertEqual(v, "B")
        self.assertGreater(p, 0.999)

    def test_majority_vote_limit(self):
        f = SlotFilter(50)
        for t, v in [(0, "A"), (1, "B"), (2, "A"), (3, "B"), (4, "A")]:
            f.observe(t, v, rho=0.7, lam=0.0)
        self.assertEqual(f.map()[0], "A")  # 3 vs 2 votes, order irrelevant when lam = 0

    def test_mass_conserved(self):
        f = SlotFilter(20)
        rng = random.Random(0)
        t = 0.0
        for i in range(200):
            t += rng.random()
            f.observe(t, rng.randrange(20), 0.8, 0.05)
            total = sum(f.p.values()) + f.r * (f.D - len(f.p))
            self.assertAlmostEqual(total, 1.0, places=9)

    def test_staleness_decay(self):
        f = SlotFilter(1000)
        f.observe(0, "Boston", 0.95, 1 / 30)
        p0, p60 = f.prob("Boston", 0, 1 / 30), f.prob("Boston", 60, 1 / 30)
        self.assertAlmostEqual(p60 / p0, math.exp(-2), delta=0.01)


class TestExactTransition(unittest.TestCase):
    def test_semigroup(self):
        # Exact CTMC transition: advancing 10 + 20 days equals advancing 30 days at once.
        f1, f2 = SlotFilter(5), SlotFilter(5)
        for f in (f1, f2):
            f.observe(0, "A", 0.99, 0.1)
        f1.advance(10, 0.1); f1.advance(30, 0.1); f2.advance(30, 0.1)
        self.assertAlmostEqual(f1.p["A"], f2.p["A"], places=12)


def _simulate_validity(rng, lam, D, horizon):
    """True CTMC: was the value at time 0 also the value at `horizon`? (returns allowed)"""
    val, t = 0, rng.expovariate(lam)
    while t < horizon:
        val = rng.choice([x for x in range(D) if x != val])
        t += rng.expovariate(lam)
    return float(val == 0)


class TestTheorem3Separation(unittest.TestCase):
    """Evidence-triggered memories (confidence constant between observations)
    pay a calibration gap of at least Var_Q(g(Δ)) and a decision-cost gap
    min(C_v, C_err·E[1-g]) - E[min(C_v, C_err·(1-g))] relative to SJR."""

    def setUp(self):
        rng = random.Random(7)
        self.lam, self.D, n = 1 / 30, 40, 40000
        f = SlotFilter(self.D)
        f.observe(0.0, 0, 1 - 1e-12, self.lam)          # last evidence: a confirmed value at t0 = 0
        self.delta = [rng.uniform(0, 120) for _ in range(n)]
        self.g = [f.prob(0, d, self.lam) for d in self.delta]  # SJR (time-aware) confidence
        self.y = [_simulate_validity(rng, self.lam, self.D, d) for d in self.delta]

    def test_calibration_gap(self):
        g, y, n = self.g, self.y, len(self.y)
        brier = lambda c: sum((ci - yi) ** 2 for ci, yi in zip(c, y)) / n
        c_star = sum(y) / n                                 # best possible constant confidence
        mean_g = sum(g) / n
        var_g = sum((gi - mean_g) ** 2 for gi in g) / n
        gap_best_const = brier([c_star] * n) - brier(g)
        gap_lww = brier([1.0] * n) - brier(g)
        self.assertGreater(var_g, 0.05)
        self.assertAlmostEqual(gap_best_const, var_g, delta=0.01)
        self.assertAlmostEqual(gap_lww, sum((1 - gi) ** 2 for gi in g) / n, delta=0.01)
        # SJR's confidence is calibrated against the true process (validates the exact transition law)
        for lo in (0.0, 0.25, 0.5, 0.75):
            idx = [i for i, gi in enumerate(g) if lo <= gi < lo + 0.25]
            if len(idx) > 500:
                self.assertAlmostEqual(sum(y[i] for i in idx) / len(idx), sum(g[i] for i in idx) / len(idx), delta=0.03)

    @staticmethod
    def _gaps(g, y, ce=10.0, cv=1.0):
        n = len(y)
        sjr_cost = sum(cv if (1 - gi) * ce > cv else ce * (1 - yi) for gi, yi in zip(g, y)) / n
        best_constant_cost = min(cv, ce * (1 - sum(y) / n))  # best Δ-independent policy, even knowing Q
        predicted = min(cv, ce * (1 - sum(g) / n)) - sum(min(cv, ce * (1 - gi)) for gi in g) / n
        return best_constant_cost - sjr_cost, predicted

    def test_decision_gap(self):
        # Delays mostly beyond the horizon (~3 days): gap small but positive.
        measured, predicted = self._gaps(self.g, self.y)
        self.assertGreater(predicted, 0.0)
        self.assertAlmostEqual(measured, predicted, delta=0.03)
        # Delays straddling the horizon: gap is large.
        rng = random.Random(8)
        f = SlotFilter(self.D)
        f.observe(0.0, 0, 1 - 1e-12, self.lam)
        ds = [rng.uniform(0, 8) for _ in range(40000)]
        g = [f.prob(0, d, self.lam) for d in ds]
        y = [_simulate_validity(rng, self.lam, self.D, d) for d in ds]
        measured, predicted = self._gaps(g, y)
        self.assertGreater(predicted, 0.1)
        self.assertAlmostEqual(measured, predicted, delta=0.03)

    def test_exponential_delay_corollary(self):
        # Δ ~ Exp(mean m), D -> ∞, p0 = 1: Var(g) = r²/((1+2r)(1+r)²), r = m·λ; maximised at r = golden ratio.
        rng = random.Random(11)
        lam = 1 / 50
        for r in (0.5, (1 + 5 ** 0.5) / 2, 3.0):
            gs = [math.exp(-lam * rng.expovariate(lam / r)) for _ in range(200000)]
            mu = sum(gs) / len(gs)
            var = sum((x - mu) ** 2 for x in gs) / len(gs)
            self.assertAlmostEqual(var, r * r / ((1 + 2 * r) * (1 + r) ** 2), delta=0.002)
        phi = (1 + 5 ** 0.5) / 2
        f = lambda r: r * r / ((1 + 2 * r) * (1 + r) ** 2)
        self.assertTrue(all(f(phi) >= f(phi + d) for d in (-0.5, -0.1, 0.1, 0.5, 2.0)))


class TestTheorem4HazardLearning(unittest.TestCase):
    def test_rate_recovery(self):
        rng = random.Random(1)
        true_lam, D, seqs = 1 / 40, 30, []
        for _ in range(60):
            t, val, seq, nxt = 0.0, rng.randrange(D), [], rng.expovariate(true_lam)
            while t < 600:
                t += rng.expovariate(1 / 7)
                while nxt < t:
                    val = rng.choice([x for x in range(D) if x != val])
                    nxt += rng.expovariate(true_lam)
                seq.append((t, val if rng.random() < 0.9 else rng.randrange(D), 0.9))
            seqs.append(seq)
        est = fit_rate(seqs, D)
        self.assertLess(abs(math.log(est / true_lam)), math.log(1.5))


class TestTheorem5Propagation(unittest.TestCase):
    def test_incremental_equals_recompute(self):
        rng = random.Random(2)
        g = JustificationGraph()
        for i in range(20):
            g.add_base(f"b{i}", rng.random())
        ids = [f"b{i}" for i in range(20)]
        for i in range(60):
            js = [(rng.sample(ids, rng.randint(1, 3)), rng.uniform(0.5, 1)) for _ in range(rng.randint(1, 2))]
            g.add_derived(f"d{i}", js)
            ids.append(f"d{i}")
        for _ in range(30):
            g.set_base(f"b{rng.randrange(20)}", rng.random())
            inc = {k: n.conf for k, n in g.nodes.items()}
            g.recompute_all()
            for k, n in g.nodes.items():
                self.assertAlmostEqual(inc[k], n.conf, places=12)

    def test_classic_jtms_special_case(self):
        g = JustificationGraph()
        g.add_base("a", 1.0); g.add_base("b", 1.0)
        g.add_derived("c", [(["a", "b"], 1.0)])
        self.assertEqual(g.nodes["c"].label, "IN")
        g.set_base("a", 0.0)
        self.assertEqual(g.nodes["c"].label, "OUT")


class TestTheorem6Erasure(unittest.TestCase):
    def test_cascade_respects_alternative_support(self):
        g = JustificationGraph()
        for b in "xyz":
            g.add_base(b, 1.0)
        g.add_derived("d1", [(["x"], 1.0)])
        g.add_derived("d2", [(["x"], 1.0), (["y"], 1.0)])
        g.add_derived("d3", [(["d1", "z"], 1.0)])
        gone = set(g.erase("x"))
        self.assertEqual(gone, {"x", "d1", "d3"})
        self.assertIn("d2", g.nodes)
        for k in g.nodes:
            self.assertNotIn("x", g.ancestors(k) if not g.nodes[k].base else set())


class TestTheorem7Hysteresis(unittest.TestCase):
    def test_flip_bound(self):
        rng = random.Random(3)
        g = JustificationGraph(hi=0.6, lo=0.4)
        g.add_base("a", 0.5)
        g.add_derived("d", [(["a"], 1.0)])
        tv, prev = 0.0, 0.5
        for _ in range(2000):
            c = min(1, max(0, prev + rng.gauss(0, 0.05)))
            g.set_base("a", c)
            tv += abs(c - prev); prev = c
        flips_d = g.label_flips / 2  # base and derived flip together here
        self.assertLessEqual(flips_d, tv / (0.6 - 0.4) + 1)


class TestTheorem8Policy(unittest.TestCase):
    def test_threshold_and_horizon(self):
        self.assertTrue(should_verify(0.85, 10, 1))
        self.assertFalse(should_verify(0.95, 10, 1))
        h = reverification_horizon(0.99, 1 / 30, 10, 1)
        self.assertAlmostEqual(0.99 * math.exp(-h / 30), 0.9, places=9)


class TestFacade(unittest.TestCase):
    def test_end_to_end(self):
        m = ChronoEpistemicMemory(domain_size=1000, rates={"city": 1 / 60})
        m.reliability.fix("user_direct", 0.95)
        o1 = m.observe("user", "city", "Boston", "user_direct", 0)
        m.observe("user", "employer", "Acme", "user_direct", 0)
        m.derive("commute", "User commutes to Acme's Boston office",
                 [([("user", "city", "Boston"), ("user", "employer", "Acme")], [o1.obs_id], 0.95)])
        self.assertGreater(m.derived("commute", 1), 0.8)
        self.assertLess(m.derived("commute", 120), 0.3)       # silent staleness
        m.observe("user", "city", "Austin", "user_direct", 130)
        self.assertEqual(m.belief("user", "city", 130)[0], "Austin")
        self.assertEqual(len(m.history("user", "city")), 2)  # history preserved
        gone = m.erase(o1.obs_id, 140)
        self.assertIn("der:commute", gone)                   # derivative erasure
        self.assertTrue(m.to_verify(400, 10, 1))
        self.assertIn("half-life", m.render_context(131))


if __name__ == "__main__":
    unittest.main()
