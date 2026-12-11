"""The pieces of the model experiments that need no model."""
import json
import unittest

from experiments import e4_longmemeval as e4
from experiments import e6_bemula as e6
from experiments import e7_memora as e7
from experiments import e8_stale as e8
from experiments.e1_staleness import parse, queries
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


class TestStalenessQueries(unittest.TestCase):
    ROWS = [(f"s{i}", start, 50.0, start < 450, i % 3 + int(start // 50)) for i in range(40)
            for start in range(0, 500, 50)]

    def test_every_query_has_a_known_outcome_and_exclusions_are_counted(self):
        for split in ("entity", "chronological"):
            items, train, excluded = queries(self.ROWS, split, seed=0, limit=100)
            self.assertTrue(items and train)
            self.assertLessEqual(max(excluded.values()), 3 * len(self.ROWS))
            self.assertEqual(sorted(excluded.values()), [excluded[h] for h in sorted(excluded)])
            self.assertNotIn(1095, {h for _, h, _, _ in items})  # nothing is watched that long

    def test_a_held_out_slot_is_not_fitted_on(self):
        items, train, _ = queries(self.ROWS, "entity", seed=0, limit=100)
        self.assertFalse({q[0] for q in items} & {r[0] for r in train})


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

    def test_each_rate_mode_logs_where_the_rate_came_from(self):
        for mode, source in (("model_estimated", "model"), ("history_learned", "pooled"), ("fixed", "default")):
            log = []
            e4.render(self.STATE, ["home_city"], "sjr", 500.0, mode, log)
            self.assertEqual([(e["relation"], e["source"]) for e in log], [("home_city", source)], mode)

    def test_history_learned_rates_pool_over_keys_that_are_not_shown(self):
        log, busier = [], []
        e4.render(self.STATE, ["home_city"], "sjr", 500.0, "history_learned", log)
        changes = [(float(day), f"dog{day}", 30.0) for day in range(11, 40)]
        e4.render({**self.STATE, "dog_name": changes}, ["home_city"], "sjr", 500.0, "history_learned", busier)
        self.assertGreater(busier[0]["rate"], log[0]["rate"])

    def test_split_is_fixed_and_disjoint(self):
        items = [{"question_id": f"q{i}", "question_type": "a" if i % 2 else "b"} for i in range(500)]
        dev = {i["question_id"] for i in e4.split(items, "dev")}
        test = {i["question_id"] for i in e4.split(items, "test")}
        self.assertEqual((len(dev), len(test), dev & test), (50, 450, set()))


class TestStaleArms(unittest.TestCase):
    def test_the_matched_expiry_arm_shows_a_doubt_without_weighing_it(self):
        state = {"gym": [(10.0, "Summit", 100.0)]}
        doubts = [(20.0, "gym")]
        expiry = e8.render(state, doubts, ["gym"], "expiry with doubts", 110.0)
        self.assertIn(f"{0.97 / 2:.0%} likely still current; doubtful since", expiry)
        self.assertEqual(expiry, e8.render(state, doubts, ["gym"], "expiry with doubts", 110.0, "model_estimated", []))
        weighed = e8.render(state, doubts, ["gym"], "sjr invalidation", 110.0)
        self.assertLess(int(weighed.split("; ")[1].split("%")[0]), 48)  # the doubt counts against it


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


class TestRevisedFilter(unittest.TestCase):
    FIRST = ["[d1] user: Coffee cost $4.", "[d1] user: Gym on Monday, and I have a cat.", "[d1] user: I am vegan."]
    SECOND = ["[d2] user: Coffee cost $5.", "[d2] user: Gym moved to Friday.", "[d2] user: Still vegan, as I said."]

    def run_store(self, kind):
        def fact(key, value, turn, sort="state", changed=True):
            return {"key": key, "value": value, "turns": [turn], "kind": sort, "changed": changed}

        replies = iter([
            json.dumps({"facts": [fact("coffee", "$4", 0, "event"), fact("gym_day", "Monday", 1),
                                  fact("pet", "cat", 1), fact("diet", "vegan", 2)]}),
            json.dumps({"facts": [fact("coffee", "$5", 0, "event"), fact("gym_day", "Friday", 1),
                                  fact("diet", "plant based", 2, changed=False)]})])
        store = kind(True, lambda s, u: next(replies), lambda s, u: "{}")
        for today, lines in ((739000.0, self.FIRST), (739001.0, self.SECOND)):
            store.today = today
            store.session(lines)
        return store

    def test_events_accumulate_rewordings_are_not_changes_and_one_live_fact_keeps_a_turn(self):
        revised, strict = self.run_store(e7.Revised), self.run_store(e7.Typed)
        self.assertEqual(revised.facts()["coffee"], "$4")
        self.assertEqual(revised.facts()["coffee_2"], "$5")
        self.assertEqual(revised.facts()["diet"], "vegan")
        self.assertEqual(len(revised.valid_turns(739002.0)), 6)  # the gym turn still carries the cat
        self.assertNotIn(self.FIRST[1], strict.valid_turns(739002.0).values())
        revised.memory.forget("user", "gym_day", t=739002.0)
        self.assertNotIn(self.FIRST[1], revised.valid_turns(739002.0).values())

    def test_a_replaced_turn_is_labelled_rather_than_dropped_but_a_forgotten_one_is_gone(self):
        replies = iter([
            '{"facts": [{"key": "gym_day", "value": "Monday", "turns": [0], "kind": "state", "changed": true}, '
            '{"key": "diet", "value": "vegan", "turns": [1], "kind": "state", "changed": true}]}',
            '{"facts": [{"key": "gym_day", "value": "Friday", "turns": [0], "kind": "state", "changed": true}], '
            '"requests": [1]}'])
        store = e7.Revised(True, lambda s, u: next(replies), lambda s, u: '{"forget": ["diet"]}')
        first = ["[d1] user: Gym on Monday.", "[d1] user: I am vegan."]
        second = ["[d2] user: Gym moved to Friday.", "[d2] user: Forget my diet."]
        for today, lines in ((739000.0, first), (739001.0, second)):
            store.today = today
            store.session(lines)
        marked = e7.turns_for("marked filter", store, 739002.0)
        self.assertEqual(sorted(marked.values()), sorted([first[0] + " [since changed: gym day = Friday]", second[0]]))
        self.assertIn(first[0], e7.turns_for("forgetting only", store, 739002.0).values())
        self.assertNotIn(first[0], e7.turns_for("revised filter", store, 739002.0).values())

    def test_the_labelled_store_keeps_every_turn_and_says_which_are_out_of_date(self):
        replies = iter([
            '{"facts": [{"key": "gym_day", "value": "Monday", "turns": [0], "kind": "state", "changed": true}, '
            '{"key": "diet", "value": "vegan", "turns": [1], "kind": "state", "changed": true}]}',
            '{"facts": [{"key": "gym_day", "value": "Friday", "turns": [0], "kind": "state", "changed": true}], '
            '"requests": [1]}'])
        store = e7.store_for("labelled store", True,
                             {"index": lambda s, u: next(replies), "select": lambda s, u: '{"forget": ["diet"]}'})
        first = ["[d1] user: Gym on Monday.", "[d1] user: I am vegan."]
        second = ["[d2] user: Gym moved to Friday.", "[d2] user: Drop my diet."]
        for today, lines in ((739000.0, first), (739001.0, second)):
            store.today = today
            store.session(lines)
        self.assertEqual(sorted(e7.turns_for("labelled store", store, 739002.0).values()),
                         sorted([first[0] + " [since changed: gym day = Friday]",
                                 first[1] + " [since removed: diet]", *second]))


if __name__ == "__main__":
    unittest.main()
