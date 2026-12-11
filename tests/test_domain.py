"""The categorical domain is closed, and the filters stay probability distributions."""
import random
import unittest

from cem import ChronoEpistemicMemory
from cem.phase import PhaseType, PhaseTypeFilter
from cem.slot_filter import DomainExhausted, SlotFilter

LAW = PhaseType.hyperexponential([0.5, 0.5], [0.2, 0.01])


def filters(domain: int):
    return {"slot": SlotFilter(domain), "phase": PhaseTypeFilter(domain, LAW)}


class TestOverflow(unittest.TestCase):
    def test_a_third_value_in_a_domain_of_two_is_refused_and_changes_nothing(self):
        for name, f in filters(2).items():
            with self.subTest(name):
                f.observe(0, "A", 0.9, 0.1)
                f.observe(1, "B", 0.9, 0.1)
                before = dict(f.p), f.r, f.t
                with self.assertRaises(DomainExhausted):
                    f.observe(2, "C", 0.9, 0.1)
                self.assertEqual((dict(f.p), f.r, f.t), before)
                self.assertEqual(f.prob("C", 5, 0.1), 0.0)

    def test_the_memory_refuses_before_writing_to_the_ledger(self):
        m = ChronoEpistemicMemory(domain_size=2)
        m.observe("u", "door", "open", "s", 0)
        m.observe("u", "door", "shut", "s", 1)
        with self.assertRaises(DomainExhausted):
            m.observe("u", "door", "ajar", "s", 2)
        self.assertEqual(len(m.ledger), 2)
        m.observe("u", "door", "ajar", "s", 2, modality="plan")  # a plan does not condition the slot

    def test_one_event_cannot_collect_more_values_than_the_domain_has(self):
        m = ChronoEpistemicMemory(domain_size=2)
        for value in ("a", "b"):
            m.observe("u", "visit", value, "s", 0, kind="event", event_id="v1")
        with self.assertRaises(DomainExhausted):
            m.observe("u", "visit", "c", "s", 0, kind="event", event_id="v1")
        self.assertEqual(len(m.events("u", "visit", 1)), 1)


class TestInvariants(unittest.TestCase):
    def check(self, f, domain: int, t: float):
        unseen = domain - len(f.p)
        self.assertGreaterEqual(unseen, 0)
        self.assertGreaterEqual(f.r, 0.0)
        self.assertAlmostEqual(sum(f.p.values()) + unseen * f.r, 1.0, places=8)
        for v in range(domain):
            p = f.prob(v, t, 0.05)
            self.assertTrue(-1e-12 <= p <= 1 + 1e-12, p)
        self.assertAlmostEqual(sum(f.prob(v, t, 0.05) for v in range(domain)), 1.0, places=8)

    def test_normalised_after_many_updates_denials_and_shocks(self):
        for domain in (2, 3, 12):
            for name, f in filters(domain).items():
                with self.subTest(name, domain=domain):
                    rng, t = random.Random(domain), 0.0
                    for _ in range(120):
                        t += rng.expovariate(0.5)
                        if rng.random() < 0.1:
                            f.shock(t, rng.random(), 0.05)
                        else:
                            f.observe(t, rng.randrange(domain), rng.choice([0.0, 0.4, 0.9, 1.0]), 0.05,
                                      negated=rng.random() < 0.3)
                        self.check(f, domain, t + rng.random() * 30)


class TestValidation(unittest.TestCase):
    def test_rates_probabilities_and_laws_are_checked(self):
        f = SlotFilter(5)
        for bad in (lambda: f.observe(0, "A", 0.9, -1.0), lambda: f.observe(0, "A", 1.5, 0.1),
                    lambda: f.shock(0, -0.1), lambda: SlotFilter(2.5), lambda: ChronoEpistemicMemory(default_rate=-1),
                    lambda: ChronoEpistemicMemory(rates={"x": float("nan")}),
                    lambda: PhaseType.exponential(0.0), lambda: PhaseType.exponential(-0.2),
                    lambda: PhaseType([0.5, 0.4], [[-1, 0], [0, -1]]), lambda: PhaseType([1.0], [[1.0]]),
                    lambda: PhaseType([1.0, 0.0], [[-1.0, 2.0], [0.0, -1.0]]), lambda: PhaseType.erlang(0, 5)):
            with self.assertRaises(ValueError):
                bad()


if __name__ == "__main__":
    unittest.main()
