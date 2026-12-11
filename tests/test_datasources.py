"""Parsers for real temporal data, on small hand-made payloads (no network)."""
import json
import math
import os
import random
import subprocess
import tempfile
import unittest

from cem.slot_filter import SlotFilter
from cem.survival import fit_exponential, kaplan_meier, survival_at
from datasources import coded_spells, gitrepo, registries, spells, wikidata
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


RATE, VALUES, END = 1 / 100, 3, 1000.0  # one change per 100 days among three values, watched for 1000


def simulated(slots=600, seed=0):
    """A known change process, censored at a known day: every change goes to one of
    the other values, so a value can return."""
    rng = random.Random(seed)
    histories = {}
    for i in range(slots):
        day, value, events = 0.0, rng.randrange(VALUES), []
        while day < END:
            events.append((day, value))
            day += rng.expovariate(RATE)
            value = rng.choice([v for v in range(VALUES) if v != value])
        histories[f"s{i}"] = events
    return coded_spells(histories, END)


class TestFixedHorizonScoring(unittest.TestCase):
    ROWS = simulated()

    def moments(self):
        return real_hazards.moments(self.ROWS, random.Random(1), 40000)

    def shares(self, horizon):
        lines = real_hazards.timelines(self.ROWS)
        found = [real_hazards.outcome(lines[m[0]], m, horizon) for m in self.moments()]
        known = [o for o in found if o is not None]
        return sum(n for n, _ in known) / len(known), sum(s for _, s in known) / len(known), len(found) - len(known)

    def test_outcomes_match_the_process_they_came_from(self):
        for horizon in (30, 100, 400):
            unchanged, same, excluded = self.shares(horizon)
            self.assertAlmostEqual(unchanged, math.exp(-RATE * horizon), delta=0.01)
            # the same value h days later, returns included: what the slot filter computes
            self.assertAlmostEqual(same, SlotFilter(VALUES)._decay(horizon, RATE)[0], delta=0.01)
            self.assertAlmostEqual(excluded / 40000, horizon / END, delta=0.01)

    def test_dropping_only_the_unknown_outcomes_would_be_biased(self):
        horizon = 400
        kept = [length > horizon for length, ended in ((end - day, ended) for _, day, end, ended, _ in self.moments())
                if ended or length > horizon]
        self.assertLess(sum(kept) / len(kept), math.exp(-RATE * horizon) - 0.003)

    def test_censored_fits_recover_the_rate(self):
        train = real_hazards.residuals(self.ROWS, random.Random(2))
        self.assertAlmostEqual(1 / fit_exponential(train).scale, RATE, delta=0.0004)
        self.assertAlmostEqual(survival_at(kaplan_meier(train), 100), math.exp(-1), delta=0.01)

    def test_the_time_split_sees_nothing_after_the_cut(self):
        cut = real_hazards.split_day(self.ROWS)
        past = real_hazards.before(self.ROWS, cut)
        self.assertTrue(all(start + length <= cut + 1e-9 for _, start, length, _, _ in past))
        ended_later = {(r[0], r[1]) for r in self.ROWS if r[1] < cut < r[1] + r[2]}
        self.assertTrue(ended_later and not any(ended for s, start, _, ended, _ in past if (s, start) in ended_later))
        total = sum(r[2] for r in self.ROWS)
        self.assertAlmostEqual(sum(r[2] for r in past) / total, 0.7, delta=0.005)

    def test_time_aware_beats_constant_on_both_splits(self):
        out = real_hazards.evaluate(self.ROWS, splits=2)
        for split in ("entity", "chronological"):
            predictors = out[split]["predictors"]
            aware = predictors["exponential, rate from remaining lifetimes"]["brier"]
            constant = predictors["best single confidence (evidence-triggered)"]["brier"]
            self.assertLess(aware, constant - 0.02, split)
            self.assertLess(constant, predictors["supersession (confidence 1)"]["brier"], split)
        row = out["entity"]["horizons"]["365"]
        self.assertAlmostEqual(row["excluded"] / (row["excluded"] + row["queries"]), 0.365, delta=0.03)
        self.assertGreater(row["came back"], 0.2)


if __name__ == "__main__":
    unittest.main()
