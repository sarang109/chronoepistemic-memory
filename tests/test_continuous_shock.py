"""The probability-weighted dependency shock: its closed form and how the memory uses it."""
import itertools
import math
import random
import unittest

from cem import ChronoEpistemicMemory, SlotFilter
from cem.slot_filter import likelihoods

IMPLIED = {"employer": [("manager", 0.9)]}


def transition(D: int, lam: float, dt: float) -> list[list[float]]:
    """exp(G dt) for the generator of "jump to another value, uniformly, at rate lam", by a power series."""
    G = [[(lam / (D - 1) if x != w else -lam) * dt for w in range(D)] for x in range(D)]
    out = [[float(x == w) for w in range(D)] for x in range(D)]
    term = [row[:] for row in out]
    for k in range(1, 80):
        term = [[sum(term[x][y] * G[y][w] for y in range(D)) / k for w in range(D)] for x in range(D)]
        out = [[out[x][w] + term[x][w] for w in range(D)] for x in range(D)]
    return out


def brute_force(f: SlotFilter, t: float, v, rho: float, lam: float) -> float:
    """P(at least one jump between the clock and t | the report), from the transition matrix."""
    D, dt = f.D, t - f.t
    stay = math.exp(-lam * dt)
    T = transition(D, lam, dt)
    hit, miss = likelihoods(rho, D)
    prior = [f.p.get(x, f.r) for x in range(D)]
    quiet = sum(prior[x] * stay * (hit if x == v else miss) for x in range(D))
    jumped = sum(prior[x] * (T[x][w] - stay * (x == w)) * (hit if w == v else miss) for x in range(D) for w in range(D))
    return jumped / (quiet + jumped)


class TestJumpProbability(unittest.TestCase):
    def test_matches_a_list_of_every_case(self):
        rng = random.Random(1)
        for _ in range(200):
            D = rng.randint(2, 6)
            f = SlotFilter(D)
            lam = rng.uniform(0.001, 0.05)
            for k in range(rng.randint(1, 3)):
                f.observe(float(k * 7), rng.randrange(D), rng.uniform(0.5, 0.99), lam)
            t, v, rho = f.t + rng.uniform(0.5, 120.0), rng.randrange(D), rng.uniform(0.5, 0.99)
            self.assertAlmostEqual(f.jump_probability(t, v, rho, lam), brute_force(f, t, v, rho, lam), places=9)

    def test_does_not_touch_the_filter(self):
        f = SlotFilter(10)
        f.observe(0.0, "a", 0.9, 0.01)
        before = (dict(f.p), f.r, f.t)
        f.jump_probability(50.0, "b", 0.9, 0.01)
        self.assertEqual(before, (dict(f.p), f.r, f.t))

    def test_zero_before_any_evidence_or_in_the_same_instant(self):
        f = SlotFilter(10)
        self.assertEqual(f.jump_probability(5.0, "a", 0.9, 0.01), 0.0)
        f.observe(5.0, "a", 0.9, 0.01)
        self.assertEqual(f.jump_probability(5.0, "b", 0.9, 0.01), 0.0)

    def test_a_surprise_soon_is_probably_an_error_and_the_same_surprise_later_a_change(self):
        f = SlotFilter(12)
        f.observe(0.0, "a", 0.97, 1 / 200)
        soon = f.jump_probability(2.0, "b", 0.7, 1 / 200)
        later = f.jump_probability(400.0, "b", 0.7, 1 / 200)
        self.assertLess(soon, 0.05)
        self.assertGreater(later, 0.9)

    def test_repeating_what_is_believed_says_little_about_change(self):
        f = SlotFilter(12)
        f.observe(0.0, "a", 0.97, 1 / 200)
        confirm = f.jump_probability(10.0, "a", 0.97, 1 / 200)
        surprise = f.jump_probability(10.0, "b", 0.97, 1 / 200)
        self.assertLess(confirm, 0.1)
        self.assertGreater(surprise, confirm)

    def test_a_stronger_source_makes_a_surprise_more_likely_a_change(self):
        f = SlotFilter(12)
        f.observe(0.0, "a", 0.9, 1 / 100)
        weak, strong = (f.jump_probability(30.0, "b", rho, 1 / 100) for rho in (0.6, 0.99))
        self.assertLess(weak, strong)

    def test_is_a_probability_for_extreme_inputs(self):
        f = SlotFilter(3)
        f.observe(0.0, "a", 1.0, 0.0)
        for rho, lam, dt in itertools.product((0.0, 1.0), (0.0, 10.0), (1e-9, 1e9)):
            self.assertTrue(0.0 <= f.jump_probability(dt, "b", rho, lam) <= 1.0)


def build(arrivals, **kw):
    m = ChronoEpistemicMemory(implications=IMPLIED, rates={"employer": 1 / 200, "manager": 1 / 300}, **kw)
    m.reliability.fix("user", 0.97)
    m.reliability.fix("chat", 0.6)
    for i, (relation, value, t, source) in enumerate(arrivals):
        m.observe("u", relation, value, source, t, recorded_at=1000 + i)
    return m


def shocks(m):
    return [q for t, _, o, q in m._applied.get(("u", "manager"), []) if o is None]


EVENTS = [("employer", "A", 0.0, "user"), ("manager", "Dana", 1.0, "user"), ("employer", "B", 150.0, "chat")]


class TestMemory(unittest.TestCase):
    def test_the_default_is_unchanged(self):
        self.assertEqual(ChronoEpistemicMemory().shock_mode, "map")
        with self.assertRaises(ValueError):
            ChronoEpistemicMemory(shock_mode="soft")

    def test_map_mode_shocks_by_the_full_link_when_the_value_flips_and_not_otherwise(self):
        flips = build(EVENTS)
        self.assertEqual(shocks(flips), [0.9])
        weak = build([EVENTS[0], EVENTS[1], ("employer", "B", 3.0, "chat")])  # a weak source cannot unseat A so soon
        self.assertEqual(shocks(weak), [])

    def test_continuous_mode_shocks_by_the_chance_that_it_changed(self):
        m = build(EVENTS, shock_mode="continuous")
        (q,) = shocks(m)
        f = SlotFilter(1000)
        f.observe(0.0, "A", 0.97, 1 / 200)
        expected = 0.9 * f.jump_probability(150.0, "B", 0.6, 1 / 200)
        self.assertAlmostEqual(q, expected, places=6)
        self.assertLess(q, 0.9)

    def test_a_weak_surprise_soon_after_is_a_small_shock_not_none_and_not_full(self):
        weak = build([EVENTS[0], EVENTS[1], ("employer", "B", 3.0, "chat")], shock_mode="continuous")
        (q,) = shocks(weak)
        self.assertTrue(0.0 < q < 0.3)

    def test_a_confirming_report_adds_almost_nothing(self):
        m = build([*EVENTS[:2], ("employer", "A", 20.0, "user")], shock_mode="continuous")
        self.assertTrue(all(q < 0.05 for q in shocks(m)))

    def test_replaying_gives_the_same_state_and_never_doubles_a_shock(self):
        m = build(EVENTS, shock_mode="continuous")
        first = (shocks(m), {s: dict(f.p) for s, f in m.filters.items()})
        m.replay()
        self.assertEqual(first[0], shocks(m))
        for s, p in first[1].items():
            for v, x in p.items():
                self.assertAlmostEqual(m.filters[s].p[v], x, places=12)

    def test_arrival_order_does_not_matter(self):
        """A report heard late leaves the same belief as one heard in order (as for the default mode)."""
        a = build(EVENTS, shock_mode="continuous")
        order = [EVENTS[0], EVENTS[2], EVENTS[1]]
        b = ChronoEpistemicMemory(implications=IMPLIED, rates={"employer": 1 / 200, "manager": 1 / 300},
                                  shock_mode="continuous")
        b.reliability.fix("user", 0.97)
        b.reliability.fix("chat", 0.6)
        for i, (relation, value, t, source) in enumerate(order):
            b.observe("u", relation, value, source, t, recorded_at=1000 + i)
        for slot in a.filters:
            for v in a.filters[slot].p:
                self.assertAlmostEqual(a.filters[slot].p[v], b.filters[slot].p[v], places=9)

    def test_a_hypothetical_copy_keeps_the_mode(self):
        m = build(EVENTS, shock_mode="continuous")
        self.assertEqual(m.hypothetical(("u", "employer")).shock_mode, "continuous")
        self.assertEqual(m._memory_of(list(m.ledger)).shock_mode, "continuous")


if __name__ == "__main__":
    unittest.main()
