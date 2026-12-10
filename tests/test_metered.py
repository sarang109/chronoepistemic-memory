"""Caching, pricing and the spending cap."""
import os
import tempfile
import unittest

from cembench.metered import BudgetExceeded, CachedModel, Meter, parallel

PRICES = {"m": {"input": 1.0, "cached_input": 0.5, "output": 10.0}}


class Client:
    model, extra = "m", {}

    def __init__(self):
        self.calls = 0

    def request(self, system, user):
        self.calls += 1
        return user.upper(), {"prompt_tokens": 100_000, "completion_tokens": 10_000,
                              "prompt_tokens_details": {"cached_tokens": 20_000}}


class TestMetered(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ledger = os.path.join(self.dir.name, "ledger.jsonl")
        self.cache = os.path.join(self.dir.name, "cache")

    def tearDown(self):
        self.dir.cleanup()

    def model(self, budget=10.0):
        return CachedModel(Client(), Meter(self.ledger, budget, PRICES), self.cache, "t")

    def test_price_and_cache(self):
        model = self.model()
        self.assertEqual((model("s", "a"), model("s", "a")), ("A", "A"))
        self.assertEqual(model.client.calls, 1)
        self.assertAlmostEqual(model.meter.spent, 0.08 + 0.01 + 0.1)

    def test_cap_holds_across_processes_but_cached_replies_stay_free(self):
        first = self.model(budget=0.3)
        first("s", "a")
        second = self.model(budget=0.3)  # a later run sees what was already spent
        second("s", "b")
        with self.assertRaises(BudgetExceeded):
            second("s", "c")
        self.assertEqual(second("s", "a"), "A")
        self.assertEqual(second.meter.summary()["t / m"]["calls"], 2)

    def test_unpriced_models_are_refused(self):
        model = self.model()
        model.client.model = "unknown"
        with self.assertRaises(ValueError):
            model("s", "a")
        self.assertEqual(model.client.calls, 0)

    def test_parallel_keeps_order_and_raises(self):
        self.assertEqual(parallel(lambda x: x * 2, range(50), 8), list(range(0, 100, 2)))
        with self.assertRaises(ZeroDivisionError):
            parallel(lambda x: 1 / x, [1, 0, 2], 2)


if __name__ == "__main__":
    unittest.main()
