import json
import os
import tempfile
import unittest
from unittest import mock

from cembench import budget, manifest
from cembench.longmemeval import excerpts
from cembench.metered import CachedModel, Meter, stage_of
from experiments import e8_stale as e8
from experiments import modelling, summarise

PRICES = {"m": {"input": 1.0, "output": 2.0}}


class TestBudget(unittest.TestCase):
    def test_characters_behave_as_the_published_runs_did(self):
        chars = budget.Budget("chars")
        self.assertEqual((chars.limit, chars.size("héllo")), (16000, 5))
        self.assertEqual(chars.truncate("abcdef", 4), "abcd")

    def test_token_budgets_are_respected_with_or_without_a_tokenizer(self):
        tokens = budget.Budget("tokens", encoder=None)
        text = "On 3 March 2024 the user moved from Lima to Kyoto, and bought 12 chairs. " * 20
        self.assertLess(tokens.size(text), len(text) / 2)
        self.assertGreater(tokens.size(text), len(text) / 7)
        for n in (0, 1, 7, 100, 10_000):
            cut = tokens.truncate(text, n)
            self.assertTrue(text.startswith(cut))
            self.assertEqual(tokens.size(cut), min(n, tokens.size(text)))
        self.assertEqual(tokens.describe()["counted with"], "estimate from word and punctuation pieces")

    def test_excerpts_stay_inside_the_budget_they_are_given(self):
        history = [(float(i), "user", f"I planted tree number {i} in the garden") for i in range(50)]
        tokens = budget.Budget("tokens", encoder=None)
        text, chosen = excerpts(history, "which tree", 100, tokens.size)
        self.assertTrue(0 < len(chosen) < 50)
        self.assertLessEqual(tokens.size(text), 100)


class Client:
    model, extra = "m", {}

    def request(self, system, user):
        return "yes", {"prompt_tokens": 1000, "completion_tokens": 10}


class TestAccounting(unittest.TestCase):
    def test_each_call_counts_towards_its_stage_even_when_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            meter = Meter(os.path.join(folder, "ledger"), 1.0, PRICES)
            for tag in ("e4 extract", "e4 read", "e4 read", "e4 judge", "e7 select", "e3 attacker"):
                CachedModel(Client(), meter, os.path.join(folder, "cache"), tag)("s", tag)
            self.assertEqual({k: (v["calls"], v["from cache"]) for k, v in meter.by_stage.items()},
                             {"extraction": (1, 0), "reading": (2, 1), "judging": (1, 0), "retrieval": (1, 0),
                              "other": (1, 0)})
            self.assertAlmostEqual(meter.by_stage["reading"]["usd at list price"], 2 * 0.00102)
            self.assertAlmostEqual(meter.spent, 5 * 0.00102)  # the cached call was not paid again
            self.assertIn("| e4 | reading | m | 1 |", summarise.spending(os.path.join(folder, "ledger")))
        self.assertEqual(stage_of(""), "other")

    def test_repeated_runs_and_other_providers_are_cached_apart(self):
        paths = {CachedModel(Client(), None, "c", "t", sample, family)._path("s", "u")
                 for sample, family in ((0, ""), (1, ""), (0, "local"))}
        self.assertEqual(len(paths), 3)

    def test_another_family_needs_its_own_endpoint(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CEM_LLM_BASE_URL_LOCAL"):
                modelling.model("t", "local:llama")
        with mock.patch.dict(os.environ, {"CEM_LLM_BASE_URL_LOCAL": "http://localhost:1/v1"}, clear=True):
            made = modelling.model("t", "local:llama:8b", shared=object())
        self.assertEqual((made.client.model, made.family), ("llama:8b", "local"))
        env = {"CEM_LLM_BASE_URL": "http://localhost:1/v1", "CEM_LLM_API_KEY": "k", "CEM_LLM_MODEL": "m"}
        with mock.patch.dict(os.environ, env, clear=True):
            tuned = modelling.model("t", "ft:base:org", shared=object())
        self.assertEqual((tuned.client.model, tuned.family), ("ft:base:org", ""))


class TestRunRecords(unittest.TestCase):
    def test_a_manifest_names_files_without_their_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            data = os.path.join(folder, "data.json")
            with open(data, "w") as fh:
                fh.write("[]")
            made = manifest.build({"data": data, "limit": 3}, datasets={"d": data},
                                  prompts=manifest.prompts_of(e8), seeds=13)
        self.assertNotIn(folder, json.dumps(made))
        self.assertEqual(made["config"], {"data": "data.json", "limit": 3})
        self.assertEqual(len(made["datasets"]["d"]["sha256"]), 64)
        self.assertIn("e8_stale.EXTRACT", made["prompts"])

    def test_frozen_splits(self):
        with open(os.path.join(modelling.ROOT, "experiments", "splits.json")) as fh:
            frozen = json.load(fh)
        dev, test = (set(frozen["longmemeval-s"][part]) for part in ("dev", "test"))
        self.assertEqual((len(dev), len(test), len(dev & test)), (50, 450, 0))
        modelling.frozen("stale", "sample", frozen["stale"]["sample"])
        with self.assertRaises(RuntimeError):
            modelling.frozen("stale", "sample", frozen["stale"]["sample"][1:])

    def test_a_run_with_other_settings_writes_under_another_name(self):
        try:
            self.assertEqual(modelling.start_run("chars"), "")
            self.assertEqual(modelling.start_run("tokens", 2, "local:llama"), "_tokens_local-llama_sample2")
            self.assertEqual(budget.current().unit, "tokens")
        finally:
            budget.use("chars")


class TestTables(unittest.TestCase):
    def test_saved_tables_come_from_their_rows(self):
        self.assertEqual(summarise.check(["e3_", "e4_test", "e8_stale"]), [])  # both STALE runs

    def test_repeated_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for run, flip in enumerate((0, 1)):
                paths.append(os.path.join(folder, f"{run}.jsonl"))
                with open(paths[-1], "w") as fh:
                    for i in range(20):
                        for arm, right in (("a", i % 2 == 0 or i == flip), ("b", i % 4 == 0)):
                            fh.write(json.dumps({"arm": arm, "question_id": i, "correct": right}) + "\n")
            text = summarise.repeats(paths)
        self.assertIn("# 2 runs, 40 (arm, item) pairs", text)
        self.assertIn("| a | 0.525 | 0.500 | 0.550 |", text)


if __name__ == "__main__":
    unittest.main()
