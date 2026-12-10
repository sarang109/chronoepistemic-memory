"""Parsers for real temporal data, on small hand-made payloads (no network)."""
import json
import os
import random
import subprocess
import tempfile
import unittest

from datasources import gitrepo, registries, spells, wikidata
from experiments import real_hazards


def binding(s, o, start, end=None):
    row = {"s": {"value": f"http://x/{s}"}, "o": {"value": f"http://x/{o}"}, "start": {"value": start}}
    if end:
        row["end"] = {"value": end}
    return row


class TestSpells(unittest.TestCase):
    def test_runs_are_merged_and_last_is_censored(self):
        got = spells({"s": [(0, "a"), (5, "a"), (10, "b")]}, 30)
        self.assertEqual(got, [("s", 0, 10, True), ("s", 10, 20, False)])


class TestWikidata(unittest.TestCase):
    def test_successor_and_vacancy(self):
        day = wikidata.to_day
        rows = [binding("Q1", "A", "2000-01-01T00:00:00Z"),
                binding("Q1", "B", "2002-01-01T00:00:00Z", "2003-01-01T00:00:00Z"),
                binding("Q1", "C", "2005-01-01T00:00:00Z"),
                binding("Q2", "D", "not a date")]
        h = wikidata.parse(rows, day("2010-01-01T00:00:00Z"))
        self.assertEqual([v for _, v in h["Q1"]], ["A", "B", None, "C"])
        self.assertNotIn("Q2", h)

    def test_same_start_with_and_without_end(self):
        rows = [binding("Q1", "A", "2000-01-01T00:00:00Z"),
                binding("Q1", "B", "2000-01-01T00:00:00Z", "2001-01-01T00:00:00Z")]
        h = wikidata.parse(rows, wikidata.to_day("2010-01-01T00:00:00Z"))
        self.assertEqual([v for _, v in h["Q1"]], ["B", "A"])

    def test_query_mentions_the_property(self):
        self.assertIn("p:P169", wikidata.query("chief_executive_of_company"))


class TestRegistries(unittest.TestCase):
    def test_pypi_skips_prereleases_yanked_and_backports(self):
        def files(day, yanked=False):
            return [{"upload_time_iso_8601": f"2020-01-{day:02d}T00:00:00Z", "yanked": yanked}]

        payload = {"releases": {"1.0": files(1), "2.0": files(5), "1.1": files(9), "3.0rc1": files(10),
                                "2.1": files(12, yanked=True), "2.2": files(20)}}
        self.assertEqual([v for _, v in registries.parse_pypi(payload)], ["1.0", "2.0", "2.2"])

    def test_npm(self):
        payload = {"versions": {"1.0.0": {}, "1.1.0": {}},
                   "time": {"created": "2019-01-01T00:00:00Z", "1.0.0": "2020-01-01T00:00:00Z",
                            "1.1.0": "2020-02-01T00:00:00Z", "9.9.9": "2020-03-01T00:00:00Z"}}
        self.assertEqual([v for _, v in registries.parse_npm(payload)], ["1.0.0", "1.1.0"])


class TestGitRepository(unittest.TestCase):
    def test_reads_manifest_history(self):
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                   "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
                   "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

            def git(*args):
                subprocess.run(["git", "-C", d, *args], check=True, capture_output=True, env=env)

            git("init", "-q")
            for runner, version in [("jest", "^1"), ("vitest run", "^2")]:
                with open(os.path.join(d, "package.json"), "w") as fh:
                    json.dump({"scripts": {"test": runner}, "dependencies": {"left-pad": version}}, fh)
                git("add", "package.json")
                git("commit", "-qm", runner)
            histories, last = gitrepo.histories(d)
        self.assertEqual([v for _, v in histories["test_command"]], ["jest", "vitest run"])
        self.assertEqual([v for _, v in histories["dependency:left-pad"]], ["^1", "^2"])
        self.assertGreater(last, 0)


class TestEvaluation(unittest.TestCase):
    def test_time_aware_beats_constant_on_memoryless_data(self):
        rng = random.Random(0)
        rows = [(f"s{i % 200}", 0.0, rng.expovariate(1 / 100), True) for i in range(1200)]
        out = real_hazards.evaluate(rows, splits=2)
        aware = out["exponential, rate from remaining lifetimes"]["brier"]
        self.assertLess(aware, out["best single confidence (evidence-triggered)"]["brier"] - 0.02)
        self.assertLess(out["best single confidence (evidence-triggered)"]["brier"],
                        out["supersession (confidence 1)"]["brier"])


if __name__ == "__main__":
    unittest.main()
