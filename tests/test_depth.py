import unittest

from cembench import decisions as world
from cembench.variants import world_variant


class Depth(unittest.TestCase):
    def test_original_dependencies_are_one_deep(self):
        self.assertEqual({world.depth(r) for r in world.RELATIONS if r in world.DEPENDS}, {1})
        self.assertEqual(world.depth("home_city"), 0)

    def test_a_chain_is_generated_parents_first(self):
        chain = {"employer": ("home_city", 0.8), "manager": ("employer", 0.9), "current_project": ("manager", 0.8)}
        with world_variant(depends=chain):
            self.assertEqual([world.depth(r) for r in ("home_city", "employer", "manager", "current_project")], [0, 1, 2, 3])
            episode = world.generate(world.Config("memoryless", 3, 3))
            for user in ("u0", "u1", "u2"):
                for child, (parent, _) in chain.items():
                    # a dependent changes whenever it was forced to; every change of its parent is a candidate
                    self.assertIn((user, parent), episode.truth)
                    self.assertIn((user, child), episode.truth)

    def test_a_cycle_is_refused(self):
        with world_variant(depends={"employer": ("manager", 0.5), "manager": ("employer", 0.5)}):
            with self.assertRaises(ValueError):
                world.depth("employer")

    def test_the_original_world_is_generated_as_before(self):
        a = world.generate(world.Config("weibull", 5, 4))
        b = world.generate(world.Config("weibull", 5, 4))
        self.assertEqual(a.truth, b.truth)
        self.assertEqual(sorted({r for _, r in a.truth}), sorted(world.RELATIONS))


if __name__ == "__main__":
    unittest.main()
