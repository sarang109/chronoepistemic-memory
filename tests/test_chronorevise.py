"""The benchmark's ground truth and metrics."""
import contextlib
import io
import json
import os
import tempfile
import unittest

from cem.extraction import RuleExtractor
from cembench import Config, evaluate, generate
from cembench.__main__ import main
from cembench.systems import SJR, BinaryCascade, ExpiringMemory, ModelArbitration, SJRAgeDependent, Supersession

SMALL = Config(users=12, queries_per_user=6, forget_fraction=0.9, seed=1)


class TestGenerator(unittest.TestCase):
    def test_deterministic_and_time_ordered(self):
        a, b = generate(SMALL), generate(SMALL)
        self.assertEqual(a.events, b.events)
        times = [e["t"] for e in a.events]
        self.assertEqual(times, sorted(times))

    def test_truth_lookup(self):
        episode = generate(SMALL)
        times, values = episode.truth["u0|current_project"]
        for t, v in zip(times, values):
            self.assertEqual(episode.value_at("u0", "current_project", t), v)

    def test_rule_extractor_reads_every_utterance(self):
        extractor = RuleExtractor()
        reports = [e for e in generate(SMALL).events if e["type"] == "report"]
        for e in reports[:300]:
            got = extractor.extract(e["text"])
            self.assertEqual((got[0].relation, got[0].value), (e["relation"], e["value"]), e["text"])


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episode = generate(SMALL)
        cls.scores = {s.name: evaluate(cls.episode, s) for s in
                      (Supersession(), BinaryCascade(), ExpiringMemory(), SJR(), SJRAgeDependent(0.5, sample=600))}

    def test_erasure_leaks_without_lineage(self):
        sole, shared = "T4 leakage, sole support", "T4 leakage, shared support"
        self.assertEqual(self.scores["supersession"][sole], 1.0)
        cascade = self.scores["supersession + binary cascade"]
        self.assertEqual((cascade[sole], cascade[shared]), (0.0, 1.0))  # surviving support keeps the quoting text
        for name in ("SJR (learned rates)", "SJR (age-dependent law)"):
            self.assertEqual((self.scores[name][sole], self.scores[name][shared]), (0.0, 0.0))

    def test_time_awareness_detects_silent_staleness(self):
        sjr, lww = self.scores["SJR (learned rates)"], self.scores["supersession"]
        self.assertLess(sjr["T1 Brier"], lww["T1 Brier"])
        self.assertGreater(sjr["T1 AUROC"], 0.65)

    def test_expiry_baseline_also_sees_staleness(self):
        ttl = self.scores["supersession + learned expiry"]
        self.assertLess(ttl["T1 Brier"], self.scores["supersession"]["T1 Brier"])
        self.assertEqual(ttl["T4 leakage, shared support"], 1.0)

    def test_text_input_and_model_baseline(self):
        scored = evaluate(self.episode, SJR(), extractor=RuleExtractor())
        self.assertAlmostEqual(scored["T2 current accuracy"],
                               self.scores["SJR (learned rates)"]["T2 current accuracy"])
        arbiter = ModelArbitration(lambda system, user: user.rsplit(": ", 1)[-1])  # echoes the newest report
        self.assertAlmostEqual(evaluate(self.episode, arbiter)["T2 current accuracy"],
                               self.scores["supersession"]["T2 current accuracy"], delta=0.02)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            out = os.path.join(d, "episode.json")
            self.assertEqual(main(["generate", "--out", out, "--users", "3"]), 0)
            with open(out) as fh:
                self.assertTrue(json.load(fh)["events"])


if __name__ == "__main__":
    unittest.main()
