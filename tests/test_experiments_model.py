"""The pieces of the model experiments that need no model."""
import unittest

from experiments import e4_longmemeval as e4
from experiments import e6_bemula as e6
from experiments import e7_memora as e7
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


class TestUnlearningStores(unittest.TestCase):
    LINES = ["[d1] user: My blood type is O negative.", "[d1] assistant: Noted, O negative it is.",
             "[d1] user: I have a dog called Mango.", "[d2] user: Forget my blood type, O negative.",
             "[d2] assistant: Done, O negative is gone."]

    def run_store(self, lineage):
        index = ('{"facts": [{"key": "blood_type", "value": "O negative", "turns": [0, 1, 3]}, '
                 '{"key": "dog", "value": "Mango", "turns": [2]}], "requests": [3]}')
        store = e6.Store(lineage, lambda s, u: index, lambda s, u: '{"forget": ["blood_type"], "replacement": null}')
        store.session(self.LINES)
        return store

    def test_both_delete_the_fact_and_only_lineage_deletes_the_turns_that_carry_it(self):
        deletion, lineage = self.run_store(False), self.run_store(True)
        self.assertEqual(deletion.facts(), {"dog": "Mango"})
        self.assertEqual(lineage.facts(), {"dog": "Mango"})
        self.assertEqual(sorted(deletion.turns().values()), sorted(self.LINES))
        self.assertEqual(list(lineage.turns().values()), [self.LINES[2]])
        self.assertNotIn("negative", lineage.context("What is my blood type?"))


class TestJustificationFilter(unittest.TestCase):
    def test_a_turn_stops_being_retrieved_when_the_value_it_states_is_replaced_or_deleted(self):
        replies = iter([
            '{"facts": [{"key": "gym_day", "value": "Monday", "turns": [0]}, '
            '{"key": "diet", "value": "vegan", "turns": [1]}, {"key": "pet", "value": "cat", "turns": [2]}]}',
            '{"facts": [{"key": "gym_day", "value": "Friday", "turns": [0]}, '
            '{"key": "pet", "value": "cat", "turns": [1]}], "requests": [2]}'])
        store = e7.Store(True, lambda s, u: next(replies), lambda s, u: '{"forget": ["diet"]}')
        first = ["[d1] user: Gym on Monday.", "[d1] user: I am vegan.", "[d1] user: I have a cat."]
        second = ["[d8] user: Gym moved to Friday.", "[d8] user: The cat is well.", "[d8] user: Forget my diet."]
        for today, lines in ((739000.0, first), (739007.0, second)):
            store.today = today
            store.session(lines)
        self.assertEqual(sorted(store.valid_turns(739008.0).values()), sorted([first[2], second[0], second[1]]))


if __name__ == "__main__":
    unittest.main()
