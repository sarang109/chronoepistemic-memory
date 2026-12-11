"""The coupled slot world and its exact joint filter."""
import unittest

from cem import SlotFilter
from cembench.slotworld import JointHMM, LatestWins, Report, SJRSystem, World, episode
from experiments import coupled_hmm_baseline as bench


class TestJointFilter(unittest.TestCase):
    def test_one_slot_is_the_slot_filter(self):
        w = World(1, 4, (1 / 50,), ())
        h, f = JointHMM(w), SlotFilter(4)
        for t, v, rho in [(5, 0, 0.9), (30, 1, 0.7), (90, 1, 0.9)]:
            h.observe(t, 0, v, rho)
            f.observe(t, v, rho, 1 / 50)
        for v, x in enumerate(h.marginal(0, 120)):
            self.assertAlmostEqual(x, f.prob(v, 120, 1 / 50), places=9)

    def test_uncoupled_slots_are_independent_filters(self):
        w = World(2, 3, (1 / 60, 1 / 90), ())
        h, s = JointHMM(w), SJRSystem(w)
        for r in (Report(10, 0, 1, 0.9, 10), Report(25, 1, 2, 0.7, 25), Report(50, 0, 2, 0.7, 50)):
            h.observe(r.t, r.slot, r.value, r.rho)
            s.report(r)
        for slot in (0, 1):
            for a, b in zip(h.marginal(slot, 100), s.marginal(slot, 100)):
                self.assertAlmostEqual(a, b, places=9)

    def test_coupled_filter_matches_weighted_simulation(self):
        w = World(2, 3, (1 / 60, 1 / 90), ((0, 1, 0.8),), horizon=120, report_gap=1e9, queries=1)
        reports = [(10, 0, 1, 0.9), (25, 1, 2, 0.9), (50, 0, 2, 0.7), (60, 1, 2, 0.9)]
        h = JointHMM(w)
        for t, s, v, rho in reports:
            h.observe(t, s, v, rho)
        weight, total = [0.0] * 3, 0.0
        for seed in range(80000):
            run = episode(w, seed)
            x = 1.0
            for t, s, v, rho in reports:
                x *= rho if run.value_at(s, t) == v else (1 - rho) / 2
            weight[run.value_at(1, 100)] += x
            total += x
        for a, b in zip(h.marginal(1, 100), [x / total for x in weight]):
            self.assertAlmostEqual(a, b, delta=0.02)

    def test_kernel_rows_are_distributions_and_marginals_sum_to_one(self):
        h = JointHMM(World(3, 3, (1 / 60, 1 / 90, 1 / 70), ((0, 1, 0.8), (1, 2, 0.5))))
        for row in h.kernel:
            self.assertAlmostEqual(sum(p for _, p in row), 1.0, places=12)
        h.observe(5, 0, 1, 0.9)
        for slot in range(3):
            self.assertAlmostEqual(sum(h.marginal(slot, 40)), 1.0, places=12)

    def test_a_late_report_is_filed_where_it_was_said(self):
        w = World(2, 3, (1 / 60, 1 / 90), ((0, 1, 0.8),))
        a, b = JointHMM(w), JointHMM(w)
        reports = [(10, 0, 1, 0.9), (25, 1, 2, 0.9), (50, 0, 2, 0.7)]
        for r in reports:
            a.observe(*r[:2], r[2], r[3])
        for r in (reports[0], reports[2], reports[1]):  # the second was said before the third but heard after it
            b.observe(*r[:2], r[2], r[3])
        for slot in (0, 1):
            for x, y in zip(a.marginal(slot, 80), b.marginal(slot, 80)):
                self.assertAlmostEqual(x, y, places=9)
        self.assertEqual(b.rebuilds, 1)
        self.assertAlmostEqual(a.log_likelihood, b.log_likelihood, places=9)

    def test_state_count_grows_as_a_power(self):
        self.assertEqual(JointHMM(World(3, 3, (0.01,) * 3, ())).state_count(), 27)
        self.assertEqual(JointHMM(World(4, 3, (0.01,) * 4, ())).state_count(), 81)


class TestEpisodes(unittest.TestCase):
    def test_runs_repeat_and_have_truth_at_every_time(self):
        w = World()
        a, b = episode(w, 3), episode(w, 3)
        self.assertEqual([(r.t, r.slot, r.value) for r in a.reports], [(r.t, r.slot, r.value) for r in b.reports])
        self.assertEqual(a.queries, b.queries)
        for slot in range(w.slots):
            self.assertIn(a.value_at(slot, 100.0), range(w.domain))

    def test_dependents_follow_their_parents(self):
        w = World(2, 4, (1 / 40, 0.0), ((0, 1, 1.0),), horizon=2000)
        run = episode(w, 1)
        self.assertGreater(len(run.changes[1]), 1)
        self.assertEqual([d for d, _ in run.changes[0]], [d for d, _ in run.changes[1]])
        w = World(2, 4, (1 / 40, 0.0), (), horizon=2000)
        self.assertEqual(len(episode(w, 1).changes[1]), 1)

    def test_late_reports_arrive_after_they_were_said(self):
        run = episode(World(late=1.0), 2)
        self.assertTrue(all(r.arrives >= r.t for r in run.reports))
        self.assertTrue(any(r.arrives > r.t for r in run.reports))

    def test_bad_worlds_are_refused(self):
        with self.assertRaises(ValueError):
            World(2, 3, (0.01,), ())
        with self.assertRaises(ValueError):
            World(2, 3, (0.01, 0.01), ((0, 0, 0.5),))

    def test_latest_wins_trusts_the_newest(self):
        s = LatestWins(World())
        s.report(Report(1, 0, 2, 0.9, 1))
        s.report(Report(2, 0, 1, 0.7, 2))
        self.assertAlmostEqual(s.marginal(0, 3)[1], 0.7)


class TestBenchmark(unittest.TestCase):
    def test_fitting_picks_values_from_the_grid(self):
        w = World(2, 3, (1 / 120, 1 / 80), ((0, 1, 0.8),))
        old = bench.FIT_SEEDS
        bench.FIT_SEEDS = [1100, 1101]
        try:
            rates, links = bench.fit(w, bench.hmm_score, True)
        finally:
            bench.FIT_SEEDS = old
        self.assertTrue(all(r in bench.RATE_GRID or r == 1 / 110 for r in rates))
        self.assertIn(links[0][2], bench.LINK_GRID + [0.4])

    def test_an_oracle_hmm_scores_at_least_as_well_as_sjr_in_likelihood(self):
        w = World(2, 3, (1 / 120, 1 / 80), ((0, 1, 0.8),))
        runs = [episode(w, s) for s in range(1100, 1108)]
        self.assertGreaterEqual(bench.hmm_score(w, runs, w.rates, w.links), bench.sjr_score(w, runs, w.rates, w.links) - 1e-6)

    def test_summary_is_repeatable(self):
        rows = []
        for seed in (1, 2):
            for s in bench.SYSTEMS:
                for slot in (0, 1):
                    rows.append({"world": "chain of two, 4 values", "condition": "oracle parameters", "seed": seed,
                                 "system": s, "slot": slot, "t": 10.0, "p_true": 0.6, "p_map": 0.7, "correct": slot,
                                 "brier": 0.3, "nll": 0.5})
        meta = {"fit seeds": [1], "test seeds": [1, 2]}
        a, b = bench.summarise(rows, meta, 100), bench.summarise(rows, meta, 100)
        self.assertEqual(a, b)
        self.assertIn("coupled", bench.markdown(a))


if __name__ == "__main__":
    unittest.main()
