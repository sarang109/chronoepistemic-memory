"""Theorem 11: exact joint validity under shared and mutually exclusive support."""
import itertools
import math
import random
import unittest

from cem import ChronoEpistemicMemory, JustificationGraph
from cem.justification import InexactInference, InexactWarning
from cem.structured import NumericLaw


def sample_world(g, rng, base, groups):
    """Draw one possible world and return the truth of every node."""
    truth = {}
    for members in groups:
        u, acc = rng.random(), 0.0
        for k in members:
            truth[k] = False
        for k in members:
            acc += base[k]
            if u < acc:
                truth[k] = True
                break
    for nid, n in g.nodes.items():  # insertion order is topological
        if not n.base:
            truth[nid] = any(all(truth[p] for p in prem) and rng.random() < q for prem, q in n.justifications)
    return truth


class TestExactness(unittest.TestCase):
    def test_matches_possible_world_sampling_on_random_graphs(self):
        rng = random.Random(0)
        for _ in range(6):
            g = JustificationGraph()
            groups = [["a1", "a2", "a3"], ["b1"], ["c1", "c2"]]
            base = {}
            for members in groups:
                for k in members:
                    base[k] = rng.uniform(0.2, 0.9) / len(members)
                    g.add_base(k, base[k])
            ids = list(base)
            for i in range(7):
                js = [(rng.sample(ids, rng.randint(1, 2)), rng.uniform(0.6, 1.0)) for _ in range(rng.randint(1, 2))]
                g.add_derived(f"d{i}", js)
                ids.append(f"d{i}")
            group_of = {k: str(i) for i, members in enumerate(groups) for k in members}
            exact = g.joint(["d6", "d5"], base.__getitem__, group_of.__getitem__, max_worlds=10**9).probability
            n = 40000
            hits = 0
            for _ in range(n):
                w = sample_world(g, rng, base, groups)
                hits += w["d6"] and w["d5"]
            self.assertAlmostEqual(exact, hits / n, delta=0.012)

    def test_shared_premise_is_not_squared_and_values_exclude(self):
        m = ChronoEpistemicMemory(rates={"city": 1 / 100})
        m.observe("u", "city", "A", "s", 0)
        m.observe("u", "city", "B", "s", 1)
        m.derive("a", "if A", [([("u", "city", "A")], [], 1.0)])
        m.derive("a2", "also A", [([("u", "city", "A")], [], 1.0)])
        m.derive("b", "if B", [([("u", "city", "B")], [], 1.0)])
        m.derive("both", "A twice", [(["der:a", "der:a2"], [], 1.0)])
        m.derive("either", "A or B", [(["der:a"], [], 1.0), (["der:b"], [], 1.0)])
        pa, pb = m.prop_conf_of("u", "city", "A", 2), m.prop_conf_of("u", "city", "B", 2)
        self.assertAlmostEqual(m.derived("both", 2), pa)
        self.assertAlmostEqual(m.derived("either", 2), pa + pb)
        self.assertAlmostEqual(m.validity(["a", "b"], 2), 0.0)

    def test_falls_back_when_too_many_worlds(self):
        g = JustificationGraph()
        g.add_base("x", 0.5)
        g.add_derived("y", [(["x"], 1.0)])
        g.add_derived("z", [(["x", "y"], 1.0)])
        conf = {"x": 0.5}.__getitem__
        exact = g.joint(["z"], conf)
        self.assertEqual((exact.exact, exact.method), (True, "enumeration"))
        self.assertAlmostEqual(exact.probability, 0.5)
        approximate = g.joint(["z"], conf, max_worlds=1)
        self.assertEqual((approximate.exact, approximate.method), (False, "independence approximation"))
        self.assertAlmostEqual(approximate.probability, 0.25)
        with self.assertRaises(InexactInference) as caught:
            g.joint(["z"], conf, max_worlds=1, exact_required=True)
        self.assertEqual(caught.exception.result.worlds, 2)


def brute_force(g, roots, base, groups):
    """Sum over every combination of base values and of justifications firing."""
    outcomes = []
    for members in groups:
        rest = 1.0 - sum(base[k] for k in members)
        outcomes.append([(base[k], k) for k in members] + [(rest, None)])
    derived = [n for n in g.nodes.values() if not n.base]
    links = [(n.nid, i, q) for n in derived for i, (_, q) in enumerate(n.justifications)]
    total = 0.0
    for values in itertools.product(*outcomes):
        chosen = {k for _, k in values if k is not None}
        weight = math.prod(w for w, _ in values)
        for fired in itertools.product((True, False), repeat=len(links)):
            p = weight
            on = {}
            for (nid, i, q), f in zip(links, fired):
                on[nid, i] = f
                p *= q if f else 1.0 - q
            if p == 0.0:
                continue
            truth = {k: k in chosen for members in groups for k in members}
            for n in derived:
                truth[n.nid] = any(all(truth[x] for x in prem) and on[n.nid, i]
                                   for i, (prem, _) in enumerate(n.justifications))
            total += p * all(truth[r] for r in roots)
    return total


class TestAgainstEnumeration(unittest.TestCase):
    def test_small_graphs_with_shared_premises_and_alternatives(self):
        rng = random.Random(1)
        for trial in range(60):
            g = JustificationGraph()
            groups = [["a1", "a2"], ["b1", "b2"], ["c1"]]
            base = {}
            for members in groups:
                for k in members:
                    base[k] = rng.uniform(0.2, 0.95) / len(members)
                    g.add_base(k, base[k])
            ids = list(base)
            for i in range(4):
                js = [(rng.sample(ids, rng.randint(1, 3)), rng.choice([1.0, 0.7]))
                      for _ in range(rng.randint(1, 2))]
                g.add_derived(f"d{i}", js)
                ids.append(f"d{i}")
            group_of = {k: str(i) for i, members in enumerate(groups) for k in members}
            roots = rng.sample(ids, rng.randint(1, 2))
            result = g.joint(roots, base.__getitem__, group_of.get, max_worlds=10**6)
            self.assertTrue(result.exact)
            self.assertAlmostEqual(result.probability, brute_force(g, roots, base, groups), places=9,
                                   msg=f"trial {trial}, roots {roots}")


class TestEightExclusivePairs(unittest.TestCase):
    """Sixteen propositions in eight exclusive pairs: 3**8 worlds, over the default budget."""

    def memory(self):
        m = ChronoEpistemicMemory()
        for i in range(8):
            m.observe("u", f"r{i}", "a", "s", 0)
            m.observe("u", f"r{i}", "b", "s", 1)
        return m

    def test_conclusions_needing_both_values_are_impossible_not_probable(self):
        m = self.memory()
        for i in range(8):
            m.derive(f"d{i}", "x", [([("u", f"r{i}", "a"), ("u", f"r{i}", "b")], [], 1.0)])
        m.derive("any", "x", [([f"der:d{i}"], [], 1.0) for i in range(8)])
        result = m.infer(["any"], 2, exact_required=True)
        self.assertEqual((result.probability, result.exact, result.method), (0.0, True, "contradiction"))

    def test_a_real_overflow_is_reported_and_matches_enumeration_when_given_the_budget(self):
        m = self.memory()
        either = [([("u", f"r{i}", v)], [], 1.0) for i in range(8) for v in "ab"]
        m.derive("any", "x", either)
        approximate = m.infer(["any"], 2)
        self.assertEqual((approximate.exact, approximate.worlds), (False, 3**8))
        exact = m.infer(["any"], 2, max_worlds=3**8)
        none = math.prod(1 - m.prop_conf_of("u", f"r{i}", "a", 2) - m.prop_conf_of("u", f"r{i}", "b", 2)
                         for i in range(8))
        self.assertAlmostEqual(exact.probability, 1 - none, places=9)
        with self.assertRaises(InexactInference):
            m.infer(["any"], 2, exact_required=True)
        with self.assertWarns(InexactWarning):
            m.derived("any", 2)
        self.assertIn("approximate", m.render_context(2))

    def test_exclusion_also_applies_to_beliefs_no_derivation_cites(self):
        m = self.memory()
        self.assertEqual(m.validity([("u", "r0", "a"), ("u", "r0", "b")], 2), 0.0)

    def test_two_ranges_of_one_numeric_slot_are_flagged(self):
        law = NumericLaw(jump_rate=0.01, diffusion=0.1, noise_sd=1, prior_mean=70, prior_sd=15, tolerance=2)
        m = ChronoEpistemicMemory(dynamics={"weight": law})
        m.observe("u", "weight", 70, "s", 0)
        m.observe("u", "weight", 72, "s", 1)
        m.derive("both", "x", [([("u", "weight", 70), ("u", "weight", 72)], [], 1.0)])
        self.assertFalse(m.infer(["both"], 2).exact)


if __name__ == "__main__":
    unittest.main()
