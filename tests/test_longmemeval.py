"""The LongMemEval adapter, on a small file in the same layout."""
import contextlib
import io
import json
import os
import tempfile
import unittest

from cembench import longmemeval
from cembench.__main__ import main


def turn(role, content, evidence=False):
    return {"role": role, "content": content, "has_answer": evidence}


ITEM = {
    "question_id": "q1", "question_type": "knowledge-update", "question": "Where do I live now?", "answer": "Lima",
    "question_date": "2023/09/01 (Fri) 10:00",
    "haystack_dates": ["2023/06/10 (Sat) 09:00", "2023/01/05 (Thu) 09:00"],  # deliberately unsorted
    "haystack_session_ids": ["b", "a"], "answer_session_ids": ["b"],
    "haystack_sessions": [
        [turn("user", "I live in Lima.", True), turn("assistant", "Noted.")],
        [turn("user", "I live in Oslo."), turn("assistant", "I live in Kyoto. " + "padding " * 400)],
    ],
}


class TestAdapter(unittest.TestCase):
    def test_turns_are_in_time_order(self):
        self.assertEqual([t[2] for t in longmemeval.turns(ITEM)][0], "I live in Oslo.")

    def test_beliefs_come_from_user_turns_and_fit_the_budget(self):
        text, recall = longmemeval.context(ITEM, "sjr", budget=800)
        self.assertLessEqual(len(text), 800)
        self.assertIn("currently believed", text)
        self.assertIn("'Lima'", text)
        self.assertNotIn("Kyoto", text)  # the long assistant turn does not fit and is never a belief
        self.assertEqual(recall, 1.0)

    def test_retrieval_baseline_has_no_belief_block(self):
        text, _ = longmemeval.context(ITEM, "retrieval", budget=800)
        self.assertNotIn("currently believed", text)
        with self.assertRaises(ValueError):
            longmemeval.context(ITEM, "other")

    def test_reader_and_judge(self):
        prompts = []

        def reader(system, user):
            prompts.append(user)
            return " Lima "

        summary, hypotheses = longmemeval.run([ITEM], "sjr", reader, lambda system, user: "Yes.")
        self.assertEqual(summary["all"]["accuracy"], 1.0)
        self.assertEqual(hypotheses, [{"question_id": "q1", "hypothesis": "Lima"}])
        self.assertIn("Today is 2023-09-01", prompts[0])

    def test_command_line_without_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "items.json")
            with open(path, "w") as fh:
                json.dump([ITEM], fh)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["longmemeval", "--data", path]), 0)
            self.assertIsNone(json.loads(out.getvalue())["all"]["accuracy"])


if __name__ == "__main__":
    unittest.main()
