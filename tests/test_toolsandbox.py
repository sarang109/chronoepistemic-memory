import unittest

from cem.policy import Costs
from cembench import decisions as world
from cembench import toolsandbox as ts


class Installed(unittest.TestCase):
    def setUp(self):
        ts.install()
        self.addCleanup(ts.uninstall)

    def test_tasks_hold_their_values_in_the_world(self):
        for relation, task in ts.TASKS.items():
            pool = world.RELATIONS[relation][2].split()
            self.assertIn(task.truth, pool)
            self.assertTrue(set(task.alternatives) <= set(pool) - {task.truth})

    def test_only_the_slots_of_tasks_are_decided(self):
        episode = world.generate(world.Config("memoryless", 1, users=3))
        decided = {e["task"]["relations"][0] for e in episode.events if e["type"] == "decision"}
        self.assertEqual(decided, set(ts.TASKS))
        self.assertTrue(all(e["task"]["kind"] == "single" for e in episode.events if e["type"] == "decision"))
        self.assertEqual(sum(e["type"] == "decision" for e in episode.events), 3 * 12)

    def test_uninstall_restores_the_benchmark_world(self):
        ts.uninstall()
        self.assertIn("gym", world.RELATIONS)
        self.assertNotIn("boss", world.RELATIONS)
        self.assertIs(world.generate, ts._original["generate"])
        ts.install()

    def test_generation_is_repeatable(self):
        a = world.generate(world.Config("periodic", 4, users=2))
        b = world.generate(world.Config("periodic", 4, users=2))
        self.assertEqual(a.events, b.events)


class Rates(unittest.TestCase):
    def rows(self, passes):
        out = []
        for relation, task in ts.TASKS.items():
            for scenario in task.scenarios:
                for mode, flags in passes.items():
                    out += [{"relation": relation, "scenario": scenario, "mode": mode, "success": f} for f in flags]
        return out

    def test_alternatives_are_pooled_and_scenarios_averaged(self):
        table = ts.pass_rates(self.rows({"lookup": [1, 1], "truth": [1, 0], "alt0": [0, 0], "alt1": [1, 0]}))
        self.assertEqual(table["boss"], {"lookup": 1.0, "truth": 0.5, "alt": 0.25})

    def test_a_mode_with_no_rollouts_is_an_error(self):
        with self.assertRaises(ValueError):
            ts.pass_rates(self.rows({"lookup": [1], "truth": [1]}))


class Lines(unittest.TestCase):
    def rows(self, right, wrong):
        return ([{"relation": "r", "mode": "lookup", "effect": [x]} for x in right]
                + [{"relation": "r", "mode": "alt0", "effect": [x]} for x in wrong])

    def test_the_line_is_halfway_between_right_and_wrong(self):
        lines = ts.pass_lines(self.rows([0.9, 0.9, 0.9, 0.9, 0.2], [0.5, 0.3]))
        self.assertAlmostEqual(lines["r"], 0.7)

    def test_a_family_whose_wrong_values_score_like_right_ones_has_no_line(self):
        self.assertIsNone(ts.pass_lines(self.rows([0.8, 0.9, 0.9, 0.9], [0.85, 0.7]))["r"])


class Play(unittest.TestCase):
    def test_a_replay_is_priced_from_the_table_and_is_repeatable(self):
        from experiments import decision_benchmark as bench
        ts.install()
        self.addCleanup(ts.uninstall)
        table = {r: {"lookup": 0.9, "truth": 0.8, "alt": 0.1} for r in ts.TASKS}
        tuned = bench.tune([0], 2, None)
        episode = world.generate(world.Config("memoryless", 5, users=2))
        stream = world.records(episode, world.oracle_extraction)
        fits = world.Fits(stream, bench.knowledge_of(tuned))
        costs = Costs(error=10, verify=1.0, abstain=5.0, replan=0.0)
        runs = [ts.play(episode, stream, bench.build("full SJR", tuned, episode), fits, costs, 1, table)
                for _ in range(2)]
        self.assertEqual(runs[0], runs[1])
        total = {k: sum(v[k] for v in runs[0].values()) for k in ts.KEYS}
        self.assertEqual(total["decisions"], 24)
        self.assertAlmostEqual(total["completed"] + total["incorrect"] + total["abstained"], 24)
        self.assertAlmostEqual(total["cost"], total["questions"] + 10 * total["incorrect"] + 5 * total["abstained"])
        told = ts.play(episode, stream, bench.build("oracle truth", tuned, episode), fits, costs, 1, table)
        self.assertAlmostEqual(sum(v["incorrect"] for v in told.values()),
                               0.2 * sum(v["decisions"] - v["abstained"] for v in told.values()))
        self.assertTrue(all(k.endswith(("|stale", "|valid")) for k in runs[0]))

    def test_families_without_rollouts_are_skipped(self):
        from experiments import decision_benchmark as bench
        ts.install()
        self.addCleanup(ts.uninstall)
        tuned = bench.tune([0], 2, None)
        episode = world.generate(world.Config("memoryless", 5, users=2))
        stream = world.records(episode, world.oracle_extraction)
        fits = world.Fits(stream, bench.knowledge_of(tuned))
        table = {"homer_phone": {"lookup": 1.0, "truth": 1.0, "alt": 0.0}}
        out = ts.play(episode, stream, bench.build("latest-wins", tuned, episode), fits,
                      Costs(error=10, verify=1.0, abstain=5.0, replan=0.0), 1, table)
        self.assertTrue(out and all(k.startswith("homer_phone|") for k in out))


if __name__ == "__main__":
    unittest.main()
