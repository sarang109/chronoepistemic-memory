"""Regression tests for erasure completeness, exact unlearning and propagation bounds."""
import random
import unittest

from cem import ChronoEpistemicMemory, JustificationGraph, Ledger


def stored_text(m):
    """Everything the memory still holds, as one string (for leakage probes)."""
    parts = [repr((o.value, o.text)) for o in m.ledger]
    parts += [repr((nid, n.payload)) for nid, n in m.graph.nodes.items()]  # withheld nodes included
    parts += [repr(list(f.p)) for f in m.filters.values()]
    parts += [repr(m._props), repr(m.ledger.tombstones), m.render_context()]
    return " ".join(parts)


class TestValueLevelErasure(unittest.TestCase):
    def test_proposition_and_premise_only_derivations_are_removed(self):
        m = ChronoEpistemicMemory()
        c = m.observe("user", "condition", "type-2 diabetes", "u", 0)
        m.observe("user", "diet", "low-carb", "u", 0)
        m.derive("tip", "Book places that suit diabetes", [([("user", "condition", "type-2 diabetes")], [], 0.9)])
        receipt = m.erase(c.obs_id, 1)
        self.assertIn("der:tip", receipt)
        self.assertNotIn("diabetes", stored_text(m))

    def test_value_with_other_support_survives(self):
        m = ChronoEpistemicMemory()
        a = m.observe("user", "city", "Austin", "u", 0)
        m.observe("user", "city", "Austin", "u", 5)
        m.derive("d", "Find a gym in Austin", [([("user", "city", "Austin")], [], 0.9)])
        m.erase(a.obs_id, 6)
        self.assertEqual(m.statement("d"), "Find a gym in Austin")

    def test_taint_propagates_to_descendants_of_survivors(self):
        m = ChronoEpistemicMemory()
        a = m.observe("u", "condition", "X", "s", 0)
        m.observe("u", "diet", "Y", "s", 0)
        m.derive("menu", "menu mentions X", [([("u", "condition", "X")], [a.obs_id], 0.9),
                                             ([("u", "diet", "Y")], [], 0.8)])
        m.derive("plan", "plan built on the menu text", [(["der:menu"], [], 0.9)])
        receipt = m.erase(a.obs_id, 1)
        self.assertEqual(set(receipt.withheld), {"der:menu", "der:plan"})
        self.assertNotIn("mentions X", stored_text(m))  # destroyed, not merely hidden
        self.assertNotIn("mentions X", m.render_context())
        self.assertNotIn("built on", m.render_context())
        self.assertGreater(m.derived("plan"), 0.0)  # still believed, just not quotable

    def test_rematerialiser_sees_only_surviving_premises(self):
        seen = []

        def rewrite(did, premises):
            seen.append((did, premises))
            return "rewritten " + did

        m = ChronoEpistemicMemory(rematerialiser=rewrite)
        a = m.observe("u", "condition", "X", "s", 0)
        m.observe("u", "diet", "Y", "s", 0)
        m.derive("menu", "menu mentions X", [([("u", "condition", "X")], [a.obs_id], 0.9),
                                             ([("u", "diet", "Y")], [], 0.8)])
        receipt = m.erase(a.obs_id, 1)
        self.assertEqual(receipt.withheld, [])
        self.assertEqual(seen, [("menu", ["u.diet = 'Y'"])])
        self.assertEqual(m.statement("menu"), "rewritten menu")

    def test_premise_must_have_been_observed(self):
        m = ChronoEpistemicMemory()
        m.observe("u", "city", "A", "s", 0)
        with self.assertRaises(KeyError):
            m.derive("d", "x", [([("u", "city", "B")], [], 0.9)])
        self.assertNotIn("der:d", m.graph.nodes)

    def test_tombstone_digest_is_keyed(self):
        a, b = Ledger(), Ledger()
        for led in (a, b):
            led.append("u", "condition", "X", "s", 0)
            led.erase("o1", 1)
        self.assertNotEqual(a.tombstones["o1"].digest, b.tombstones["o1"].digest)


def random_reports(rng, n=250):
    reports, t = [], 0.0
    for _ in range(n):
        t += rng.expovariate(1.0)
        late = rng.random() < 0.1
        reports.append((f"e{rng.randrange(4)}", rng.choice(["city", "job"]), rng.choice("ABC"),
                        rng.choice(["s1", "s2", "s3"]), max(0.0, t - 5) if late else t, t))
    return reports


def build(reports, skip=None):
    m = ChronoEpistemicMemory(domain_size=20)
    for i, (s, r, v, src, t, rec) in enumerate(reports):
        if i != skip:
            m.observe(s, r, v, src, t, recorded_at=rec)
    return m


def state(m):
    filters = {k: (f.t, dict(f.p), f.r) for k, f in m.filters.items()}
    return filters, {s: m.reliability.rho(s) for s in ("s1", "s2", "s3")}, m.rates


class TestTheorem9ExactUnlearning(unittest.TestCase):
    def test_erase_equals_never_observed(self):
        rng = random.Random(4)
        reports = random_reports(rng)
        for skip in rng.sample(range(len(reports)), 5):
            m = build(reports)
            m.erase(f"o{skip + 1}", 1e4)
            self.assertEqual(state(m), state(build(reports, skip)))

    def test_erase_equals_never_observed_after_fitting(self):
        reports = random_reports(random.Random(5), 120)
        m, never = build(reports), build(reports, 40)
        m.refit_rates()
        m.erase("o41", 1e4)
        never.refit_rates()
        self.assertEqual(state(m), state(never))

    def test_state_rebuilds_from_ledger(self):
        reports = random_reports(random.Random(6))
        m = build(reports)
        rebuilt = ChronoEpistemicMemory(domain_size=20, ledger=m.ledger)
        self.assertEqual(state(m), state(rebuilt))


class TestBitemporal(unittest.TestCase):
    def test_as_of_ignores_later_recordings(self):
        m = ChronoEpistemicMemory(rates={"city": 1 / 400})
        m.observe("u", "city", "Boston", "s", 0)
        m.observe("u", "city", "Austin", "s", 10, recorded_at=50)  # learned late
        self.assertEqual(m.belief_as_of("u", "city", valid_at=20, known_at=30)[0], "Boston")
        self.assertEqual(m.belief_as_of("u", "city", valid_at=20, known_at=60)[0], "Austin")


class TestTheorem5Truncation(unittest.TestCase):
    def test_error_bounded_by_eps_times_paths(self):
        rng = random.Random(9)
        eps = 0.02
        g = JustificationGraph()
        for i in range(5):
            g.add_base(f"b{i}", 0.5)
        ids = [f"b{i}" for i in range(5)]
        paths = {i: 0 for i in ids}  # Σ over truncation nodes of multiplicity-weighted paths into each node
        for i in range(25):
            js = [(rng.sample(ids, 2), rng.uniform(0.7, 1.0)) for _ in range(rng.randint(1, 2))]
            nid = f"d{i}"
            g.add_derived(nid, js)
            paths[nid] = sum(paths[p] + (not g.nodes[p].base) for prem, _ in js for p in prem)
            ids.append(nid)
        for _ in range(400):
            b = f"b{rng.randrange(5)}"
            g.set_base(b, min(1.0, max(0.0, g.nodes[b].conf + rng.uniform(-0.03, 0.03))), eps=eps)
            approx = {k: n.conf for k, n in g.nodes.items()}
            exact = {}
            for nid, n in g.nodes.items():  # insertion order is topological
                exact[nid] = n.conf if n.base else g._eval(n, exact.__getitem__)
            for nid in ids[5:]:
                self.assertLessEqual(abs(approx[nid] - exact[nid]), eps * (paths[nid] + 1) + 1e-12)

    def test_many_small_updates_cannot_drift(self):
        g = JustificationGraph()
        g.add_base("a", 0.5)
        g.add_derived("b", [(["a"], 1.0)])
        g.add_derived("c", [(["b"], 1.0)])
        for i in range(1, 41):
            g.set_base("a", 0.5 + 0.01 * i, eps=0.05)
        self.assertLessEqual(abs(g.nodes["c"].conf - g.nodes["b"].conf), 0.05)

    def test_long_chain_evaluates_without_recursion(self):
        g = JustificationGraph()
        g.add_base("n0", 1.0)
        for i in range(1, 5000):
            g.add_derived(f"n{i}", [([f"n{i - 1}"], 1.0)])
        self.assertEqual(g.evaluate("n4999", lambda k: 1.0), 1.0)


if __name__ == "__main__":
    unittest.main()
