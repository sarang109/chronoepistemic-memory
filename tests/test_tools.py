"""The reference checker, without the network."""
import unittest

from tools import check_refs

TEXT = """Prose mentioning arXiv:9999.00000 is ignored.
- Packer, C. (2023). MemGPT: Towards LLMs as operating systems. arXiv:2310.08560.
- Someone (2025). A completely different paper. arXiv:2501.13956.
- Nobody (2026). Missing. arXiv:2601.00001.
"""
FEED = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2310.08560v2</id>
<title>MemGPT: Towards LLMs as
 Operating Systems</title></entry></feed>"""


class TestReferenceCheck(unittest.TestCase):
    def test_parses_the_feed(self):
        self.assertEqual(check_refs.parse_titles(FEED), {"2310.08560": "MemGPT: Towards LLMs as Operating Systems"})

    def test_accepts_a_shortened_title(self):
        title = "From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents"
        self.assertTrue(check_refs.matches(title, "- From recall to forgetting (FAMA). arXiv:2604.20006.", 0.75))
        self.assertFalse(check_refs.matches(title, "- Memory of memory. arXiv:2604.20006.", 0.75))

    def test_reports_wrong_and_missing(self):
        titles = {**check_refs.parse_titles(FEED), "2501.13956": "Zep: A Temporal Knowledge Graph Architecture"}
        problems = check_refs.check(TEXT, lambda ids: titles)
        self.assertEqual([p.split(":")[0] for p in problems], ["2501.13956", "2601.00001"])


if __name__ == "__main__":
    unittest.main()
