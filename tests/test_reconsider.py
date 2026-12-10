"""Algorithm 6 and learned inference reliability."""
import random
import unittest

from cem import ChronoEpistemicMemory
from cem.reconsider import VerificationBudget, batch_by_subject, before_act, rank_questions
from cem.reliability import DerivationReliability


def memory():
    m = ChronoEpistemicMemory(rates={"address": 1 / 600, "carrier": 1 / 20})
    m.reliability.fix("user", 0.98)
    m.observe("u", "address", "12 Elm St", "user", 0)
    m.observe("u", "carrier", "ACME", "user", 0)
    m.derive("ship", "Ship by ACME to 12 Elm St",
             [([("u", "address", "12 Elm St"), ("u", "carrier", "ACME")], [], 1.0)])
    return m


class TestBeforeAct(unittest.TestCase):
    def test_acts_without_asking_when_fresh_and_cheap_to_be_wrong(self):
        d = before_act(memory(), ["ship"], cost_error=2, cost_verify=1, t=1)
        self.assertTrue(d.act)
        self.assertEqual(d.asked, [])

    def test_asks_about_the_most_doubtful_premise_first(self):
        q = rank_questions(memory(), ["ship"], t=40)
        self.assertEqual(q[0].slot, ("u", "carrier"))

    def test_confirmations_restore_validity(self):
        m = memory()
        d = before_act(m, ["ship"], cost_error=20, cost_verify=1, t=60, verify=lambda s, r, v: True)
        self.assertTrue(d.act)
        self.assertGreater(d.validity, 0.95)
        self.assertEqual([q.slot[1] for q in d.asked], ["carrier", "address"])

    def test_refuted_premise_blocks_the_action(self):
        m = memory()
        answers = {"carrier": "Zed", "address": True}
        d = before_act(m, ["ship"], cost_error=20, t=60, verify=lambda s, r, v: answers[r])
        self.assertFalse(d.act)
        self.assertLess(d.validity, 0.1)
        self.assertEqual(m.belief("u", "carrier")[0], "Zed")  # the answer is now evidence

    def test_budget_limits_questions(self):
        budget = VerificationBudget(limit=1, window=7)
        d = before_act(memory(), ["ship"], cost_error=50, t=60, verify=lambda *a: True, budget=budget)
        self.assertEqual(len(d.asked), 1)
        self.assertEqual(d.reason, "verification budget spent")
        self.assertEqual(budget.remaining(70), 1)

    def test_without_a_verifier_returns_the_question(self):
        d = before_act(memory(), [("u", "carrier", "ACME")], cost_error=20, t=60)
        self.assertFalse(d.act)
        self.assertEqual(d.asked[0].slot, ("u", "carrier"))

    def test_batching(self):
        batches = batch_by_subject(rank_questions(memory(), ["ship"], t=60))
        self.assertEqual([len(b) for b in batches], [2])


class TestFeedbackLoop(unittest.TestCase):
    def test_new_derivations_use_the_learned_q(self):
        m = memory()
        for i in range(8):
            m.derive(f"guess{i}", "guess", [([("u", "carrier", "ACME")], [], None)], rule="habit")
            m.feedback(f"guess{i}", valid=False, t=0)
        self.assertLess(m.derivation.q("habit"), 0.7)
        m.derive("new", "guess", [([("u", "carrier", "ACME")], [], None)], rule="habit")
        self.assertLess(m.derived("new", 0), 0.7)

    def test_erasure_drops_the_outcomes_of_erased_derivations(self):
        m = memory()
        m.derive("g", "guess", [([("u", "carrier", "ACME")], [], None)], rule="habit")
        before = m.derivation.q("habit")
        m.feedback("g", valid=False, t=0)
        m.forget("u", "carrier")
        self.assertEqual(m.derivation.q("habit"), before)


class TestDerivationReliability(unittest.TestCase):
    def test_recovers_q_from_outcomes_with_uncertain_premises(self):
        rng = random.Random(0)
        d = DerivationReliability(prior_a=2, prior_b=2)
        for i in range(3000):
            c = rng.uniform(0.3, 1.0)
            d.record("habit", f"d{i}", c, rng.random() < 0.7 * c)
        self.assertAlmostEqual(d.q("habit"), 0.7, delta=0.03)

    def test_prior_and_forgetting(self):
        d = DerivationReliability()
        base = d.q("r")
        self.assertGreater(base, 0.9)
        d.record("r", "x", 1.0, False)
        self.assertLess(d.q("r"), base)
        d.forget("x")
        self.assertAlmostEqual(d.q("r"), base)


if __name__ == "__main__":
    unittest.main()
