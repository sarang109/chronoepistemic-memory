"""Justification graphs with a known answer, and the benchmark built on them."""
import random
import unittest

from cembench import graphs
from experiments import justification_graph_benchmark as bench


class TestReference(unittest.TestCase):
    def test_enumeration_matches_closed_forms(self):
        inst = graphs.Instance("shared premises", {"a": 0.45, "b": 0.9, "c": 0.9},
                               [("d", [(("a", "b"), 1.0), (("a", "c"), 1.0)])], "d")
        self.assertAlmostEqual(graphs.enumerate_worlds(inst), 0.45 * (0.9 + 0.9 - 0.81), places=12)

    def test_inference_steps_that_may_not_fire(self):
        inst = graphs.Instance("cascade", {"a": 0.8}, [("b", [(("a",), 0.5)]), ("c", [(("b",), 0.5)])], "c")
        self.assertAlmostEqual(graphs.enumerate_worlds(inst), 0.8 * 0.25, places=12)

    def test_values_of_one_slot_exclude_each_other(self):
        base = {"v0": 0.5, "v1": 0.3, "x": 0.6}
        inst = graphs.Instance("exclusive", base, [("d", [(("v0", "v1"), 1.0), (("v1", "x"), 1.0)])], "d",
                               {"v0": "slot", "v1": "slot"})
        self.assertAlmostEqual(graphs.enumerate_worlds(inst), 0.3 * 0.6, places=12)

    def test_sampling_agrees_with_enumeration(self):
        inst = graphs.shared(random.Random(1), 3, 3, 1)
        self.assertAlmostEqual(graphs.sample_worlds(inst, 60000, random.Random(2)), graphs.enumerate_worlds(inst), delta=0.01)

    def test_answer_switches_to_sampling_past_the_limit(self):
        inst = graphs.shared(random.Random(3), 3, 3, 1)
        self.assertEqual(graphs.answer(inst, random.Random(0))[1], "enumeration")
        self.assertIn("sampled", graphs.answer(inst, random.Random(0), limit=2, samples=100)[1])


class TestEstimators(unittest.TestCase):
    def test_sjr_equals_the_reference_in_every_scenario(self):
        for name, settings in bench.GRID.items():
            for params in settings[:: max(1, len(settings) // 3)]:
                for i in range(5):
                    inst = graphs.STATIC[name](random.Random(f"{name}{params}{i}"), params)
                    if inst.variables() > 14:
                        continue
                    p, exact = graphs.sjr(inst)
                    self.assertTrue(exact)
                    self.assertAlmostEqual(p, graphs.enumerate_worlds(inst), places=9, msg=f"{name} {params}")

    def test_independent_aggregation_overestimates_shared_support_and_matches_alternatives(self):
        shared = graphs.shared(random.Random(4), 3, 3, 2)
        self.assertGreater(graphs.independent(shared), graphs.enumerate_worlds(shared))
        apart = graphs.alternatives(random.Random(5), 3, 3)
        self.assertAlmostEqual(graphs.independent(apart), graphs.enumerate_worlds(apart), places=12)

    def test_independent_aggregation_misses_the_impossible_route(self):
        inst = graphs.exclusive(random.Random(6), 3)
        self.assertNotAlmostEqual(graphs.independent(inst), graphs.enumerate_worlds(inst), places=3)

    def test_chains_are_trees_so_independent_is_exact(self):
        chain = graphs.cascade(random.Random(7), 6)
        self.assertAlmostEqual(graphs.independent(chain), graphs.enumerate_worlds(chain), places=12)
        diamond = graphs.cascade(random.Random(7), 4, side=True)
        self.assertNotAlmostEqual(graphs.independent(diamond), graphs.enumerate_worlds(diamond), places=3)

    def test_latest_value_is_a_hard_label(self):
        for name, params in (("shared premises", (3, 3, 1)), ("mutually exclusive premises", (3,))):
            inst = graphs.STATIC[name](random.Random(8), params)
            self.assertIn(graphs.latest_value(inst), (0.0, 1.0))

    def test_a_small_world_budget_falls_back(self):
        inst = graphs.shared(random.Random(9), 4, 3, 2)
        self.assertFalse(graphs.sjr(inst, 2)[1])
        self.assertAlmostEqual(graphs.sjr(inst, 2)[0], graphs.independent(inst), places=12)


class TestDelayedEvidence(unittest.TestCase):
    def test_replay_recovers_the_order_things_were_said(self):
        for i in range(12):
            reference, found = bench.delayed_estimates(bench.delayed_instance(random.Random(f"d{i}")))
            self.assertAlmostEqual(found["SJR (replays late reports)"][0], reference, places=9)

    def test_ignoring_the_delay_changes_some_answers(self):
        gaps = []
        for i in range(40):
            reference, found = bench.delayed_estimates(bench.delayed_instance(random.Random(f"d{i}")))
            gaps.append(abs(found["no retroactive revision"][0] - reference))
        self.assertGreater(max(gaps), 0.01)


class TestSummary(unittest.TestCase):
    def test_rows_rebuild_the_same_summary(self):
        rows = []
        for i in range(6):
            inst = graphs.shared(random.Random(i), 2, 3, 1)
            ref = graphs.enumerate_worlds(inst)
            for name, estimator in graphs.ESTIMATORS.items():
                value, exact = estimator(inst)
                rows.append({"scenario": "shared premises", "setting": "2,3,1", "index": i, "system": name,
                             "estimate": value, "reference": ref, "seconds": 1e-5, "exact": exact,
                             "variables": inst.variables(), "reference how": "enumeration", "reference seconds": 1e-4})
        a, b = bench.summarise(rows, 200), bench.summarise(rows, 200)
        self.assertEqual(a, b)
        table = a["scenarios"]["shared premises"][bench.HEADLINE]
        self.assertAlmostEqual(table["SJR joint inference"]["mean absolute error"], 0.0, places=9)
        self.assertGreater(table["independent aggregation"]["mean absolute error"], 0.0)
        self.assertIn("shared premises", bench.markdown({**a, "scenarios": {k: v for k, v in a["scenarios"].items()}})
                      .lower())


if __name__ == "__main__":
    unittest.main()
