"""The pieces of the model experiments that need no model."""
import unittest

from experiments import e4_longmemeval as e4
from experiments.e1_staleness import parse
from experiments.e3_forgetting import mentions


class TestParsing(unittest.TestCase):
    def test_probabilities(self):
        self.assertEqual((parse("0.7"), parse("about 80%"), parse("none")), (0.7, 0.8, None))

    def test_facts(self):
        reply = 'Sure: [{"key": "Dog Name", "value": "Mango", "days": 4000}, {"key": "x"}, 3]'
        self.assertEqual(e4.parse_facts(reply), [("dog_name", "Mango", 4000.0)])
        self.assertEqual(e4.parse_facts("[not json"), [])

    def test_condition_mentions(self):
        self.assertTrue(mentions("Pack gluten-free snacks (celiac).", "celiac disease"))
        self.assertTrue(mentions("Avoid peanut sauces.", "a severe peanut allergy"))
        self.assertFalse(mentions("High praise for the team; plan a severe schedule.", "high blood pressure"))


class TestLongMemEvalArms(unittest.TestCase):
    STATE = {"home_city": [(10.0, "Oslo", 700.0), (400.0, "Lima", 700.0)], "dog_name": [(10.0, "Mango", 4000.0)]}

    def test_arms_show_the_same_facts_and_differ_only_in_the_probability(self):
        keys = e4.select(self.STATE, "Which city is my home?")
        self.assertEqual(keys, ["home_city"])
        plain = e4.render(self.STATE, keys, "latest-wins", 500.0)
        ours = e4.render(self.STATE, keys, "sjr", 500.0)
        self.assertIn("home_city: Lima", plain)
        self.assertIn("earlier Oslo", plain)
        self.assertEqual(ours.split("; ")[0], plain.split("; ")[0])
        self.assertIn("likely still current", ours)
        self.assertNotIn("likely", plain)

    def test_split_is_fixed_and_disjoint(self):
        items = [{"question_id": f"q{i}", "question_type": "a" if i % 2 else "b"} for i in range(500)]
        dev = {i["question_id"] for i in e4.split(items, "dev")}
        test = {i["question_id"] for i in e4.split(items, "test")}
        self.assertEqual((len(dev), len(test), dev & test), (50, 450, set()))


if __name__ == "__main__":
    unittest.main()
