"""Theorem 11: exact joint validity under shared and mutually exclusive support."""
import random
import unittest

from cem import ChronoEpistemicMemory, JustificationGraph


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
            exact = g.joint(["d6", "d5"], base.__getitem__, group_of.__getitem__, max_worlds=10**9)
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
        self.assertAlmostEqual(g.joint(["z"], conf), 0.5)
        self.assertAlmostEqual(g.joint(["z"], conf, max_worlds=1), 0.25)


if __name__ == "__main__":
    unittest.main()
