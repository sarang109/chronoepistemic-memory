import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import check_reproducibility as repro  # noqa: E402
import check_submission as sub  # noqa: E402


class Reproducibility(unittest.TestCase):
    def test_overlapping_seeds_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "splits.json")
            with open(path, "w") as fh:
                json.dump({"a": {"fitting seeds": [1, 2, 3], "test seeds": [3, 4]}, "b": {"development": [1], "test": [2]}}, fh)
            problems = repro.check_splits(path)
        self.assertEqual(len(problems), 1)
        self.assertIn("a:", problems[0])

    def test_the_frozen_splits_of_this_repository_are_disjoint(self):
        self.assertEqual(repro.check_splits(os.path.join(ROOT, "experiments", "splits.json")), [])

    def test_a_table_needs_its_summary(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "x.csv.gz"), "wb").close()
            failures, warnings = repro.check_results(d)
            self.assertEqual(len(failures), 1)
            self.assertEqual(len(warnings), 1)
            open(os.path.join(d, "x.json"), "w").close()
            with open(os.path.join(d, "x.manifest.json"), "w") as fh:
                json.dump({"uncommitted changes outside results": True}, fh)
            failures, warnings = repro.check_results(d)
        self.assertEqual(failures, [])
        self.assertEqual(len(warnings), 1)


class Submission(unittest.TestCase):
    def test_generic_identifiers_are_found(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.md")
            with open(path, "w") as fh:
                fh.write("write to someone@example.org\nsee github.com/someone/project\nat /Users/jo/work/\nfine line\n")
            hits = sub.scan([path], d)
        self.assertEqual(len(hits), 3)

    def test_private_patterns_stay_out_of_the_repository(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, ".anonymity_patterns"), "w") as fh:
                fh.write("# names\nJane Doe\n")
            path = os.path.join(d, "a.md")
            with open(path, "w") as fh:
                fh.write("by jane doe\n")
            self.assertEqual(len(sub.scan([path], d)), 1)
        ignored = subprocess.run(["git", "-C", ROOT, "check-ignore", ".anonymity_patterns"], capture_output=True)
        self.assertEqual(ignored.returncode, 0)

    def test_pages_are_counted(self):
        with tempfile.TemporaryDirectory() as d:
            pdf = os.path.join(d, "p.pdf")
            with open(pdf, "wb") as fh:
                fh.write(b"%PDF /Type /Pages /Kids [] /Type /Page /Type/Page /Type /Page")
            self.assertEqual(sub.pdf_pages(pdf), 3)


class EvidenceMap(unittest.TestCase):
    def test_every_linked_result_exists(self):
        import re
        docs = os.path.join(ROOT, "docs")
        for name in ("evidence_map.md", "reproducibility.md"):
            with open(os.path.join(docs, name), encoding="utf-8") as fh:
                links = re.findall(r"\]\((\.\./[^)]+)\)", fh.read())
            for link in links:
                self.assertTrue(os.path.exists(os.path.normpath(os.path.join(docs, link))), link)


if __name__ == "__main__":
    unittest.main()
