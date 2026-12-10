"""Shadow-mode logging and analysis."""
import os
import tempfile
import unittest

from cem import ChronoEpistemicMemory
from cem.shadow import ShadowLog


def build():
    memory = ChronoEpistemicMemory(rates={"home_city": 1 / 100})
    log = ShadowLog(memory, key=b"k" * 32)
    for i in range(30):
        user = f"user-{i}"
        memory.observe(user, "home_city", "Oslo", "user_direct", 0.0)
        fresh = log.compare(user, user, "home_city", "Oslo", 1.0)
        old = log.compare(user, user, "home_city", "Oslo", 900.0)
        log.label(fresh, "Oslo")
        log.label(old, "Lima")  # moved in the meantime
    return log


class TestShadow(unittest.TestCase):
    def test_shadow_withholds_old_values_and_the_interval_excludes_zero(self):
        report = build().report(resamples=200)
        stale = report["stale assertion rate"]
        self.assertEqual((stale["incumbent"], stale["shadow"]), (0.5, 0.0))
        self.assertLess(stale["ci95"][1], 0.0)
        self.assertEqual(report["correct assertion rate"]["difference"], 0.0)
        self.assertEqual(report["withheld by shadow"], 0.5)

    def test_log_holds_no_raw_values_and_a_user_can_be_removed(self):
        log = build()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "shadow.jsonl")
            log.save(path)
            with open(path) as fh:
                text = fh.read()
            for raw in ("Oslo", "oslo", "Lima", "user-3"):
                self.assertNotIn(raw, text)
            again = ShadowLog(log.memory, key=b"k" * 32)
            again.load(path)
        self.assertEqual(again.forget("user-3"), 2)
        self.assertEqual(again.report(resamples=50)["users"], 29)

    def test_nothing_labelled(self):
        self.assertEqual(ShadowLog(ChronoEpistemicMemory()).report(), {"labelled": 0})


if __name__ == "__main__":
    unittest.main()
