"""The verification policy against exhaustive one-step calculations."""
import copy
import itertools
import os
import tempfile
import unittest

from cem import ChronoEpistemicMemory
from cem.justification import InexactInference
from cem.memory import VERIFIED_SOURCE
from cem.phase import PhaseType
from cem.policy import Costs, Outcome, terminal, value_of_asking
from cem.reconsider import _Pricing, before_act, record_answer
from cem.store import Store, open_memory
from cem.structured import NumericLaw, SetLaw

D = 4
VALUES = ["a", "b", "c", "d"]


def memory(reports=(("a", "chat"), ("b", "chat"), ("a", "crm")), **kw):
    m = ChronoEpistemicMemory(domain_size=D, rates={"x": 0.02, "y": 0.005}, **kw)
    m.reliability.fix("chat", 0.7)
    m.reliability.fix("crm", 0.9)
    for day, (value, source) in enumerate(reports):
        m.observe("u", "x", value, source, day)
    m.observe("u", "y", "c", "crm", 3)
    m.derive("plan", "do it", [([("u", "x", "a"), ("u", "y", "c")], [], 0.95)])
    return m


def channel(answer, truth, rho):
    return rho if answer == truth else (1 - rho) / (D - 1)


def exhaustive(m, t, costs, rho, no_answer, deny_share):
    """Expected loss after asking about u.x = "a": enumerate every true value and
    every answer, apply the answer to a copy of the memory as `before_act` would,
    and take the best action on what is then believed."""
    prior = {v: m.prop_conf_of("u", "x", v, t) for v in VALUES}
    answers = {("confirm", "a"): lambda truth: channel("a", truth, rho)}
    for other in VALUES[1:]:
        answers["name", other] = lambda truth, other=other: (1 - deny_share) * channel(other, truth, rho)
    answers["deny", "a"] = lambda truth: deny_share * (1 - channel("a", truth, rho))

    def best(state):
        validity = state.infer(["plan"], t).probability
        value, p = state.belief("u", "x", t)
        # replanning with the believed value: that value, y as planned, and the inference's own 0.95
        alternative = None if value in ("a", None) else p * state.belief("u", "y", t)[1] * 0.95
        return terminal(validity, alternative, costs).loss

    total, mass = no_answer * best(m), no_answer
    for (kind, value), likelihood in answers.items():
        probability = (1 - no_answer) * sum(prior[x] * likelihood(x) for x in VALUES)
        if probability <= 0:
            continue
        after = copy.deepcopy(m)
        after.observe("u", "x", value, VERIFIED_SOURCE, t, modality="negate" if kind == "deny" else "assert",
                      confidence=(rho - 1 / D) / (0.995 - 1 / D))
        total += probability * best(after)
        mass += probability
    return total, mass


class TestAgainstExhaustiveCalculation(unittest.TestCase):
    def test_priced_value_equals_the_enumerated_one(self):
        histories = [(("a", "chat"),), (("a", "chat"), ("b", "chat"), ("a", "crm")),
                     (("a", "crm"), ("b", "crm")), (("a", "chat"), ("b", "chat"), ("c", "chat"), ("d", "chat"))]
        for reports, t, rho, no_answer, deny_share in itertools.product(
                histories, (3.0, 40.0), (0.995, 0.8), (0.0, 0.25), (0.0, 0.5, 1.0)):
            m = memory(reports)
            costs = Costs(error=20, verify=1)
            pricing = _Pricing(m, ["plan"], t, False)
            pid = next(k for k, v in pricing.premises.items() if v == ("u", "x", "a"))
            outcomes = pricing.outcomes(pid, rho, no_answer, deny_share)
            expected, mass = exhaustive(m, t, costs, rho, no_answer, deny_share)
            self.assertAlmostEqual(mass, 1.0, places=9)
            self.assertAlmostEqual(sum(o.probability for o in outcomes), 1.0, places=9)
            other = pricing.alternative()
            now = terminal(pricing.now.probability, None if other is None else other[0], costs)
            priced = value_of_asking(now.loss, outcomes, costs, 1.0)
            self.assertAlmostEqual(priced, now.loss - 1.0 - expected, places=9,
                                   msg=f"{reports} t={t} rho={rho} pi={no_answer} d={deny_share}")


def moved_on(justifications):
    """x and y both said "a"; x has since been reported as "b" twice."""
    m = ChronoEpistemicMemory(domain_size=D)
    m.reliability.fix("user", 0.9)
    for day, (relation, value) in enumerate([("x", "a"), ("y", "a"), ("x", "b"), ("x", "b")]):
        m.observe("u", relation, value, "user", day)
    for value in ("a", "b"):
        justifications(m, value)
    return m


class TestReplanKeepsTheStructure(unittest.TestCase):
    def test_alternative_supports_stay_alternatives(self):
        def either(m, value):
            if value == "a":
                m.derive("c", "c", [([("u", "x", "a")], [], 1.0), ([("u", "y", "a")], [], 1.0)])

        m = moved_on(either)
        b, a = m.prop_conf_of("u", "x", "b", 3), m.prop_conf_of("u", "y", "a", 3)
        d = before_act(m, ["c"], cost_error=20, cost_verify=1000, cost_replan=0, t=3)
        self.assertEqual(d.action, "replan")  # multiplying the two supports would have said "act"
        self.assertAlmostEqual(d.expected_loss, 20 * (1 - b) * (1 - a))
        self.assertEqual(sorted(d.replan), [("u", "x", "b"), ("u", "y", "a")])

    def test_a_replacement_the_structure_does_not_define_is_not_offered(self):
        def two_values(m, value):
            if value == "b":
                m.derive("c", "c", [([("u", "x", "a")], [], 1.0), ([("u", "x", "b")], [], 1.0)])

        m = moved_on(two_values)
        for day in (4, 5):
            m.observe("u", "x", "c", "user", day)
        d = before_act(m, ["c"], cost_error=20, cost_verify=1000, cost_replan=0, t=5)
        self.assertEqual((d.replan, d.action), (None, "abstain"))


def snapshot(m):
    return (len(m.ledger), {s: (f.t, dict(f.p), f.r) for s, f in m.filters.items()},
            {s: len(v) for s, v in m._applied.items()}, {s: len(v) for s, v in m._events.items()},
            len(m.graph.nodes), dict(m.reliability.total), m.now, {k: len(v) for k, v in m._linked.items()})


class TestPricedUpdateIsTheExecutedOne(unittest.TestCase):
    """Every priced answer, given to a full copy of the memory, leads to the priced belief."""

    def check(self, m, beliefs, premise, t, answers, rho=0.99):
        pricing = _Pricing(m, beliefs, t, False)
        pid = next(k for k, v in pricing.premises.items() if v == premise)
        before = snapshot(m)
        outcomes = pricing.outcomes(pid, rho, 0.0, 0.5)
        self.assertEqual(snapshot(m), before)  # pricing leaves the memory alone
        confidence = (rho - 1 / m.D) / (0.995 - 1 / m.D)
        priced = [(o.label, round(o.validity, 10)) for o in outcomes if o.probability > 0]
        for label, answer in answers:
            real = copy.deepcopy(m)
            record_answer(real, premise[:2], premise[2], answer, max(t, real.now), confidence)
            validity = round(real.infer(beliefs, max(t, real.now)).probability, 10)
            self.assertIn((label, validity), priced, f"{label} {answer}: {priced}")
        return outcomes

    def linked(self, **kw):
        m = ChronoEpistemicMemory(domain_size=D, implications={"x": [("y", 0.9)]}, **kw)
        m.reliability.fix("user", 0.9)
        m.observe("u", "x", "a", "user", 0)
        m.observe("u", "y", "c", "user", 0)
        m.derive("plan", "p", [([("u", "x", "a"), ("u", "y", "c")], [], 1.0)])
        return m

    def test_confirmation_denial_replacement_and_what_they_imply(self):
        answers = [("confirm", True), ("deny", False), ("replace", "b")]
        for kw in ({}, {"echo_window": 30.0}, {"rate_mode": "history_learned"}):
            self.check(self.linked(**kw), ["plan"], ("u", "x", "a"), 5, answers)
        outcomes = self.check(self.linked(), ["plan"], ("u", "x", "a"), 5, answers)
        replaced = [o for o in outcomes if o.label == "replace"]
        m = self.linked()
        m.implications.clear()
        unlinked = [o for o in self.check(m, ["plan"], ("u", "x", "a"), 5, answers) if o.label == "replace"]
        self.assertLess(replaced[0].alternative, unlinked[0].alternative)  # the change of x doubts y

    def test_an_answer_dated_before_a_linked_report(self):
        m = self.linked()
        m.observe("u", "y", "d", "user", 50, recorded_at=2)  # y is dated after the day the check is made
        self.check(m, ["plan"], ("u", "x", "a"), 5, [("confirm", True), ("deny", False), ("replace", "b")])

    def test_events_with_and_without_a_correction(self):
        for correct in (False, True):
            m = ChronoEpistemicMemory(domain_size=D)
            m.reliability.fix("hearsay", 0.6)
            o = m.observe("u", "purchase", "bike", "hearsay", 1, kind="event")
            if correct:
                m.correct_event("u", "purchase", o.event_id, "kayak", "hearsay", t=2)
                m.observe("u", "purchase", "bike", "hearsay", 1, kind="event", event_id=o.event_id)
            self.check(m, [("u", "purchase", "bike")], ("u", "purchase", "bike"), 3,
                       [("confirm", True), ("deny", False)])


class TestAnswersAverageToThePrior(unittest.TestCase):
    """Whatever may be answered, the expected belief after asking is the belief before."""

    def check(self, m, premise, t=0, rho=0.8, shares=(0.0, 0.5, 1.0), **places):
        pricing = _Pricing(m, [premise], t, False)
        pid = next(iter(pricing.premises))
        for share in shares:
            outcomes = pricing.outcomes(pid, rho, 0.1, share)
            self.assertAlmostEqual(sum(o.probability for o in outcomes), 1.0, places=12)
            self.assertAlmostEqual(sum(o.probability * o.validity for o in outcomes), pricing.now.probability,
                                   msg=f"{premise} deny share {share}", **places)

    def test_a_categorical_slot(self):
        m = ChronoEpistemicMemory(domain_size=D)
        m.reliability.fix("s", 0.6)
        m.observe("u", "x", "a", "s", 0)
        self.assertAlmostEqual(m.prop_conf_of("u", "x", "a", 0), 0.6)
        for rho in (0.8, 0.995, 0.4):
            self.check(m, ("u", "x", "a"), rho=rho)
        for day, value in enumerate("bcd", 1):  # every value reported: none unseen
            m.observe("u", "x", value, "s", day)
        self.check(m, ("u", "x", "a"), t=30)

    def test_an_aging_phase_type_slot(self):
        m = ChronoEpistemicMemory(domain_size=D, dynamics={"x": PhaseType.hyperexponential([0.5, 0.5], [0.1, 0.01])})
        m.observe("u", "x", "a", "user", 0)
        self.check(m, ("u", "x", "a"), t=20)

    def test_an_event_and_a_set_member(self):
        m = ChronoEpistemicMemory(domain_size=D, dynamics={"likes": SetLaw(0.001, 0.01, prior=0.2)})
        m.reliability.fix("hearsay", 0.6)
        m.observe("u", "purchase", "bike", "hearsay", 0, kind="event")
        m.observe("u", "likes", "tea", "hearsay", 0)
        self.check(m, ("u", "purchase", "bike"))
        self.check(m, ("u", "likes", "tea"))

    def test_a_numeric_range_says_it_is_approximate(self):
        law = NumericLaw(0.01, 0.0, 1.0, 50.0, 20.0, 2.0)
        m = ChronoEpistemicMemory(dynamics={"weight": law})
        m.observe("u", "weight", 70.0, "user", 0)
        d = before_act(m, [("u", "weight", 70.0)], cost_error=10, t=1)
        self.assertEqual((d.exact, d.method), (False, "a check of a numeric range is priced as a yes/no question"))
        with self.assertRaises(InexactInference):
            before_act(m, [("u", "weight", 70.0)], cost_error=10, t=1, exact_required=True)


class TestPricingIsNeverStored(unittest.TestCase):
    def test_a_database_backed_memory_keeps_only_real_answers(self):
        for config in ({}, {"rate_mode": "history_learned"}):  # the latter is priced on a full copy
            with tempfile.TemporaryDirectory() as tmp:
                stores, file = [], os.path.join(tmp, "m.db")

                def opened(path=file, config=config, stores=stores):
                    stores.append(Store.sqlite(path))
                    return open_memory(stores[-1], "t", **config)

                m = opened()
                m.observe("u", "x", "a", "user", 0)
                self.assertEqual(before_act(m, [("u", "x", "a")], cost_error=100, t=100).action, "verify")
                self.assertEqual((len(m.ledger), len(opened().ledger)), (1, 1))
                before_act(m, [("u", "x", "a")], cost_error=100, t=100, verify=lambda *a: True)
                self.assertEqual((len(m.ledger), len(opened().ledger)), (2, 2))
                for store in stores:
                    store.db.close()


class TestActions(unittest.TestCase):
    def test_terminal_choice(self):
        costs = Costs(error=10)
        self.assertEqual((costs.abstain, costs.replan), (5.0, 1.0))
        self.assertEqual(Costs(error=10, verify=100).replan, 1.0)
        self.assertEqual(terminal(0.9, None, costs).action, "act")
        self.assertEqual(terminal(0.1, 0.9, costs).action, "replan")
        self.assertEqual(terminal(0.1, None, costs).action, "abstain")
        self.assertEqual(terminal(0.1, 0.3, costs).action, "abstain")

    def test_a_check_that_cannot_change_anything_is_worth_less_than_nothing(self):
        costs = Costs(error=10)
        same = [Outcome("confirm", 1.0, 0.9, None)]
        self.assertAlmostEqual(value_of_asking(1.0, same, costs, 1.0), -1.0)

    def test_each_action_is_reachable(self):
        m = ChronoEpistemicMemory(rates={"x": 0.05})
        m.reliability.fix("user", 0.97)
        m.observe("u", "x", "a", "user", 0)
        m.observe("u", "x", "b", "user", 10)
        self.assertEqual(before_act(m, [("u", "x", "b")], cost_error=10, t=10).action, "act")
        old = before_act(m, [("u", "x", "a")], cost_error=10, cost_verify=100, t=11)
        self.assertEqual((old.action, old.replan), ("replan", [("u", "x", "b")]))
        self.assertEqual(before_act(m, [("u", "x", "b")], cost_error=10, t=100).action, "verify")
        stale = before_act(m, [("u", "x", "b")], cost_error=10, cost_verify=100, t=100)
        self.assertEqual(stale.action, "abstain")

    def test_an_answer_recomputes_what_rests_on_it(self):
        m = memory()
        before = m.infer(["plan"], 40).probability
        d = before_act(m, ["plan"], cost_error=50, t=40, verify=lambda s, r, v: v)
        self.assertIn("der:plan", d.updated)
        self.assertAlmostEqual(d.updated["der:plan"], m.infer(["plan"], 40).probability)
        self.assertGreater(d.updated["der:plan"], before)

    def test_an_unreliable_or_silent_verifier_is_asked_less(self):
        m = memory()
        self.assertEqual(before_act(m, ["plan"], cost_error=8, t=40).action, "verify")
        for kw in ({"verifier_error": 0.6}, {"no_answer": 0.95}):
            self.assertNotEqual(before_act(m, ["plan"], cost_error=8, t=40, **kw).action, "verify", kw)
        with self.assertRaises(ValueError):
            before_act(m, ["plan"], cost_error=8, t=40, verifier_error=0.0)  # better than the pinned 0.995

    def test_an_approximate_probability_is_reported_in_the_decision(self):
        m = ChronoEpistemicMemory()
        options = []
        for i in range(13):  # 13 premises shared by two conclusions: more worlds than the budget
            m.observe("u", f"r{i}", "v", "user", 0)
            options.append(("u", f"r{i}", "v"))
        m.derive("one", "one", [(options, [], 0.9)])
        m.derive("two", "two", [(options, [], 0.9)])
        d = before_act(m, ["one", "two"], cost_error=10, t=1)
        self.assertEqual((d.exact, d.method), (False, "independence approximation"))
        with self.assertRaises(InexactInference):
            before_act(m, ["one", "two"], cost_error=10, t=1, exact_required=True)

    def test_a_value_the_domain_has_no_room_for_is_not_asked_about(self):
        m = ChronoEpistemicMemory(domain_size=2)
        m.observe("u", "x", "a", "user", 0)
        m.observe("u", "x", "b", "user", 1)
        d = before_act(m, [("u", "x", "z")], cost_error=10, t=1, verify=lambda *a: True)
        self.assertEqual((d.action, d.asked, len(m.ledger)), ("abstain", [], 2))

    def test_verifying_an_event_revises_that_event(self):
        m = ChronoEpistemicMemory()
        m.reliability.fix("hearsay", 0.5)
        m.observe("u", "purchase", "bike", "hearsay", 1, kind="event")
        d = before_act(m, [("u", "purchase", "bike")], cost_error=10, t=2, verify=lambda s, r, v: True)
        self.assertEqual((d.action, [e.records for e in m.events("u", "purchase", 2)]), ("act", [2]))


if __name__ == "__main__":
    unittest.main()
