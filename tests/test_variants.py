"""World variants, per-subject links and the robustness runner."""
import unittest

from cembench import decisions as world
from cembench import planners
from cembench.variants import SubjectLinks, draw_link_errors, with_subject_links, world_variant
from experiments import dependency_robustness as robust


def knowledge() -> planners.Knowledge:
    return planners.Knowledge({"user_direct": 0.96, "colleague": 0.6, "inferred": 0.75, "directory_tool": 0.99},
                              {"manager": ("employer", 0.9)}, 0.98, [(0.0, 1.0), (500.0, 0.2)])


class TestWorldVariant(unittest.TestCase):
    def test_tables_are_swapped_and_restored(self):
        before = {k: dict(getattr(world, k)) for k in ("RELATIONS", "DEPENDS", "SOURCES")}
        late = world.LATE_DAYS
        with world_variant(relations={"a": (100.0, 10.0, "x y z")}, depends={}, late_days=7.0):
            self.assertEqual(list(world.RELATIONS), ["a"])
            self.assertEqual(world.DEPENDS, {})
            self.assertEqual(world.LATE_DAYS, 7.0)
        for k, v in before.items():
            self.assertEqual(getattr(world, k), v)
        self.assertEqual(world.LATE_DAYS, late)

    def test_restored_after_an_error(self):
        before = dict(world.DEPENDS)
        with self.assertRaises(RuntimeError), world_variant(depends={}):
            raise RuntimeError
        self.assertEqual(world.DEPENDS, before)


class TestSubjectLinks(unittest.TestCase):
    def feed(self, off):
        p = with_subject_links(planners.Filtering(knowledge(), "x"), {}, off)
        for user in ("a", "b"):
            p.report(user, "employer", "Acme", "user_direct", 1.0)
            p.report(user, "manager", "Dana", "user_direct", 2.0)
            p.report(user, "employer", "Globex", "directory_tool", 50.0)
        return p

    def test_a_link_can_be_off_for_one_subject_only(self):
        p = self.feed({("a", "employer", "manager")})
        self.assertIsInstance(p.memory, SubjectLinks)
        followed = p.slot("b", "manager", 60.0).p
        ignored = p.slot("a", "manager", 60.0).p
        self.assertLess(followed, ignored - 0.05)

    def test_no_off_triples_is_the_plain_memory(self):
        a = self.feed(set())
        b = planners.Filtering(knowledge(), "y")
        for user in ("a", "b"):
            b.report(user, "employer", "Acme", "user_direct", 1.0)
            b.report(user, "manager", "Dana", "user_direct", 2.0)
            b.report(user, "employer", "Globex", "directory_tool", 50.0)
        self.assertAlmostEqual(a.slot("b", "manager", 60.0).p, b.slot("b", "manager", 60.0).p, places=12)

    def test_a_false_link_can_be_taught(self):
        p = with_subject_links(planners.Filtering(knowledge(), "x"), {("home_city", "manager"): 0.8}, set())
        p.report("a", "home_city", "Oslo", "user_direct", 1.0)
        p.report("a", "manager", "Dana", "user_direct", 2.0)
        before = p.slot("a", "manager", 60.0).p
        p.report("a", "home_city", "Lima", "directory_tool", 50.0)
        self.assertLess(p.slot("a", "manager", 60.0).p, before)


class TestLinkErrors(unittest.TestCase):
    def test_rates(self):
        users = [f"u{i}" for i in range(400)]
        true = {"manager": ("employer", 0.9), "gym": ("home_city", 0.7)}
        false = {("employer", "gym"): 0.8}
        off = draw_link_errors(users, true, false, 0.25, 0.5, "s")
        lost = sum((u, "employer", "manager") in off for u in users) / len(users)
        ignored = sum((u, "employer", "gym") in off for u in users) / len(users)
        self.assertAlmostEqual(lost, 0.25, delta=0.07)
        self.assertAlmostEqual(ignored, 0.5, delta=0.08)
        self.assertEqual(off, draw_link_errors(users, true, false, 0.25, 0.5, "s"))
        self.assertFalse(draw_link_errors(users, true, {}, 0.0, 0.0, "s"))


class TestRobustnessRunner(unittest.TestCase):
    def test_conditions_cover_every_factor(self):
        self.assertEqual({f for f, _, _ in robust.CONDITIONS},
                         {"clean", "missing links", "incorrect links", "shock strength", "source reliability",
                          "report delays"})

    def test_knowledge_scaling_is_clipped(self):
        k = robust.knowledge({"reliability": {"a": 0.99}, "dependencies": {"m": ["e", 0.9]}, "conclusion curve": []},
                             strength=0.5, reliability=0.2)
        self.assertLessEqual(k.reliability["a"], 0.999)
        self.assertLessEqual(k.dependencies["m"][1], 1.0)

    def test_one_episode_runs_and_repeats(self):
        tuned = {"reliability": {"user_direct": 0.96, "colleague": 0.6, "inferred": 0.75, "directory_tool": 0.99},
                 "dependencies": {"manager": ["employer", 0.9], "current_project": ["employer", 0.8],
                                  "gym": ["home_city", 0.7]}, "conclusion curve": [[0.0, 1.0], [500.0, 0.2]]}
        job = ("memoryless", 700, 2, tuned, "report delays", "50% late, 60 days", {"late": 0.5, "days": 60.0})
        a, b = robust.episode_rows(job), robust.episode_rows(job)
        self.assertEqual(a, b)
        self.assertEqual({r[4] for r in a}, {robust.SJR, robust.CLEAN, robust.NO_LINKS, robust.NEWEST})
        self.assertEqual(world.LATE_DAYS, 60.0)


if __name__ == "__main__":
    unittest.main()
