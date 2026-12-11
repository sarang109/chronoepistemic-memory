"""The shared-premise identity, its bound, and what it does to decisions."""
import random
import unittest

from cem.justification import JustificationGraph
from cem.theory import (
    act_threshold,
    best_action,
    independent_route_probability,
    plug_in_regret,
    route_overestimate,
    route_overestimate_bound,
    shared_premise_regret,
    shared_route_probability,
    worst_shared_support,
)


class TestIdentity(unittest.TestCase):
    def test_two_routes_sharing_one_premise(self):
        rng = random.Random(1)
        for _ in range(500):
            a, b, c = rng.random(), rng.random(), rng.random()
            self.assertAlmostEqual(shared_route_probability(a, [b, c]), a * (b + c - b * c), places=12)
            self.assertAlmostEqual(independent_route_probability(a, [b, c]), a * b + a * c - a * a * b * c, places=12)
            self.assertAlmostEqual(route_overestimate(a, [b, c]), a * (1 - a) * b * c, places=12)

    def test_never_negative_and_within_the_bound_for_any_number_of_routes(self):
        rng = random.Random(2)
        for _ in range(2000):
            routes = [rng.random() for _ in range(rng.randint(1, 7))]
            s = rng.random()
            gap = route_overestimate(s, routes)
            self.assertGreaterEqual(gap, -1e-12)
            self.assertLessEqual(gap, route_overestimate_bound(s, routes) + 1e-12)

    def test_the_bound_is_tight_for_two_routes_and_empty_for_one(self):
        self.assertAlmostEqual(route_overestimate(0.3, [0.8, 0.5]), route_overestimate_bound(0.3, [0.8, 0.5]))
        self.assertAlmostEqual(route_overestimate(0.3, [0.8]), 0.0)
        self.assertAlmostEqual(route_overestimate(1.0, [0.8, 0.5]), 0.0)
        self.assertAlmostEqual(route_overestimate(0.0, [0.8, 0.5]), 0.0)

    def test_worst_support_is_one_half(self):
        s, size = worst_shared_support([0.9, 0.7])
        self.assertEqual(s, 0.5)
        grid = max(route_overestimate(i / 1000, [0.9, 0.7]) for i in range(1001))
        self.assertAlmostEqual(size, grid, places=6)
        with self.assertRaises(ValueError):
            worst_shared_support([0.1, 0.2, 0.3])

    def test_agrees_with_the_graph(self):
        a, b, c = 0.45, 0.9, 0.9
        g = JustificationGraph()
        conf = {"A": a, "B": b, "C": c}
        for k, v in conf.items():
            g.add_base(k, v)
        g.add_derived("d", [(["A", "B"], 1.0), (["A", "C"], 1.0)])
        self.assertAlmostEqual(g.joint(["d"], conf.__getitem__, exact_required=True).probability,
                               shared_route_probability(a, [b, c]), places=12)
        self.assertAlmostEqual(g.evaluate("d", conf.__getitem__), independent_route_probability(a, [b, c]), places=12)


class TestDecisions(unittest.TestCase):
    def test_the_example_flips_abstain_to_act(self):
        exact, independent = shared_route_probability(0.45, [0.9, 0.9]), independent_route_probability(0.45, [0.9, 0.9])
        self.assertEqual(best_action(exact, 10, 5), "abstain")
        self.assertEqual(best_action(independent, 10, 5), "act")
        self.assertAlmostEqual(shared_premise_regret(0.45, [0.9, 0.9], 10, 5), (1 - exact) * 10 - 5, places=12)

    def test_thresholds(self):
        self.assertAlmostEqual(act_threshold(10, 5), 0.5)
        self.assertAlmostEqual(act_threshold(10, 5, 1), 0.9)
        self.assertEqual(best_action(0.85, 10, 5, 1), "verify")
        self.assertEqual(best_action(0.95, 10, 5, 1), "act")
        self.assertEqual(best_action(0.2, 10, 5), "abstain")

    def test_regret_is_zero_on_one_side_and_bounded_by_error_times_the_gap(self):
        rng = random.Random(3)
        for _ in range(3000):
            a, b, c = rng.random(), rng.random(), rng.random()
            costs = rng.choice([(10, 5, None), (10, 5, 1), (50, 25, 1), (10, 2, None)])
            gap = route_overestimate(a, [b, c])
            regret = shared_premise_regret(a, [b, c], *costs)
            self.assertGreaterEqual(regret, -1e-12)
            self.assertLessEqual(regret, costs[0] * gap + 1e-12)
            exact = shared_route_probability(a, [b, c])
            if best_action(exact, *costs) == best_action(exact + gap, *costs):
                self.assertAlmostEqual(regret, 0.0)

    def test_plugging_in_the_true_probability_costs_nothing(self):
        for p in (0.0, 0.3, 0.7, 1.0):
            self.assertEqual(plug_in_regret(p, p, 10, 5, 1), 0.0)


if __name__ == "__main__":
    unittest.main()
