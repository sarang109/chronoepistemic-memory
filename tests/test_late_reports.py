"""The same dated reports must lead to the same belief in whatever order they
arrive, including the doubts that changes in one fact cast on others.

Rates and source reliabilities are fixed throughout: learned reliabilities are
scored as reports arrive, so they depend on the order by design."""
import random
import unittest

from cem import ChronoEpistemicMemory
from cem.phase import PhaseType
from cem.reconsider import before_act

IMPLIED = {"employer": [("manager", 0.9)]}


def build(arrivals, implications=IMPLIED, **kw):
    """`arrivals` lists (relation, value, day it was true) in the order learned."""
    m = ChronoEpistemicMemory(implications=implications, **kw)
    for source in ("user", "chat"):
        m.reliability.fix(source, 0.99 if source == "user" else 0.7)
    for i, (relation, value, t, *source) in enumerate(arrivals):
        m.observe("u", relation, value, *(source or ["user"]), t, recorded_at=1000 + i)
    return m


def state(m):
    filters = {slot: (f.t, {v: round(p, 12) for v, p in f.p.items()}) for slot, f in m.filters.items()}
    doubts = {slot: sorted((t, q) for t, _, o, q in entries if o is None) for slot, entries in m._applied.items()}
    return filters, {slot: d for slot, d in doubts.items() if d}


# A, then B, then A again: the manager named on day 1 has been through two changes of employer
THERE_AND_BACK = [("employer", "A", 0), ("manager", "Dana", 1), ("employer", "B", 10), ("employer", "A", 20)]


class TestLateReports(unittest.TestCase):
    def test_a_late_report_of_a_change_and_back_still_casts_doubt(self):
        in_order = build(THERE_AND_BACK)
        delayed = build([THERE_AND_BACK[i] for i in (0, 1, 3, 2)])  # the stay at B is heard of last
        self.assertEqual(state(delayed), state(in_order))
        self.assertEqual(len(state(delayed)[1][("u", "manager")]), 2)  # into B and out of it
        for m in (in_order, delayed):
            self.assertLess(m.prop_conf_of("u", "manager", "Dana", 40), 0.05)
            d = before_act(m, [("u", "manager", "Dana")], cost_error=4, cost_verify=100, t=40)
            self.assertEqual(d.action, "abstain")

    def test_a_dependent_fact_reported_late_is_doubted_by_the_changes_since(self):
        delayed = build([THERE_AND_BACK[i] for i in (0, 2, 3, 1)])
        self.assertEqual(state(delayed), state(build(THERE_AND_BACK)))

    def test_a_late_report_can_take_a_doubt_away(self):
        # B on day 10 looks like a change after Dana was named, until a report shows the move was on day 3
        known = [("employer", "A", 0), ("manager", "Dana", 5), ("employer", "B", 10)]
        self.assertTrue(state(build(known))[1])
        learned = build([*known, ("employer", "B", 3)])
        self.assertEqual(state(learned)[1], {})
        self.assertGreater(learned.prop_conf_of("u", "manager", "Dana", 40), 0.5)

    def test_replaying_again_changes_nothing(self):
        for order in ((0, 1, 2, 3), (0, 1, 3, 2), (3, 2, 1, 0)):
            m = build([THERE_AND_BACK[i] for i in order])
            first = state(m)
            for _ in range(2):
                m.replay()
                self.assertEqual(state(m), first, order)

    def test_any_arrival_order_gives_the_chronological_state(self):
        chain = {"a": [("b", 0.8)], "b": [("c", 0.6)], "c": [("a", 0.3)], "d": [("c", 0.5)]}
        rng = random.Random(7)
        for case in range(150):
            history = [(rng.choice("abcde"), rng.choice("xyz"), day, rng.choice(("user", "chat")))
                       for day in sorted(rng.sample(range(200), rng.randint(3, 14)))]
            shuffled = rng.sample(history, len(history))
            kw = {"echo_window": 30.0} if case % 3 == 0 else {}
            if case % 5 == 0:
                kw["dynamics"] = {"b": PhaseType.hyperexponential([0.5, 0.5], [0.05, 0.005])}
            expected = state(build(history, chain, **kw))
            late = build(shuffled, chain, **kw)
            self.assertEqual(state(late), expected, (case, shuffled))
            late.replay()
            self.assertEqual(state(late), expected, (case, "replayed"))

    def test_what_was_known_earlier_does_not_include_the_late_report(self):
        m = build([THERE_AND_BACK[i] for i in (0, 1, 3, 2)])
        before = m.belief_as_of("u", "manager", valid_at=40, known_at=1002)[1]
        after = m.belief_as_of("u", "manager", valid_at=40, known_at=1003)[1]
        self.assertGreater(before, 0.5)
        self.assertLess(after, 0.05)

    def test_erasing_the_report_of_a_change_removes_its_doubt(self):
        m = build(THERE_AND_BACK)
        m.forget("u", "employer", "B")
        self.assertEqual(state(m)[1], {})
        self.assertGreater(m.prop_conf_of("u", "manager", "Dana", 40), 0.5)


if __name__ == "__main__":
    unittest.main()
