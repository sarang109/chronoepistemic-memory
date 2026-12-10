"""Extraction contract, canonicalisation, admission and implicit invalidation."""
import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from cem.canonicalize import Resolver
from cem.extraction import ModelExtractor, RuleExtractor, parse_candidates
from cem.ingest import Pipeline, agent_memory
from cem.llm import ChatClient
from cem.ontology import normalise_relation


def one(text):
    return [(c.relation, c.value, c.modality) for c in RuleExtractor().extract(text)]


class TestRuleExtractor(unittest.TestCase):
    def test_assertions(self):
        self.assertEqual(one("I live in Seattle."), [("home_city", "Seattle", "assert")])
        self.assertEqual(one("I just started at Fabrikam"), [("employer", "Fabrikam", "assert")])
        self.assertEqual(one("We migrated to vitest."), [("test_runner", "vitest", "assert")])

    def test_modalities(self):
        self.assertEqual(one("I'm planning to move to Austin next month."), [("home_city", "Austin", "plan")])
        self.assertEqual(one("I no longer live in Boston."), [("home_city", "Boston", "negate")])
        self.assertEqual(one("If I moved to Paris I'd learn French.")[:1], [("home_city", "Paris", "hypothetical")])
        self.assertEqual(one("Sam said you moved to Denver."), [("home_city", "Denver", "reported_by_other")])

    def test_an_airline_is_not_a_destination(self):
        rules = RuleExtractor()
        self.assertEqual(rules.extract("I'm flying Spirit Airlines."), [])
        self.assertEqual(rules.extract("I'm flying to Porto.")[0].value, "Porto")
        self.assertEqual(rules.extract("I am visiting Kyoto.")[0].value, "Kyoto")

    def test_questions_are_not_facts(self):
        self.assertEqual(one("Do I live in Seattle?"), [])


class TestModelExtractor(unittest.TestCase):
    def test_valid_reply(self):
        reply = json.dumps([{"subject": "user", "relation": "lives in", "value": "Oslo", "modality": "assert",
                             "source_span": "I'm in Oslo now", "confidence": 0.9}])
        got = ModelExtractor(lambda system, user: f"```json\n{reply}\n```").extract("I'm in Oslo now")
        self.assertEqual([(c.relation, c.value, c.confidence) for c in got], [("home_city", "Oslo", 0.9)])

    def test_malformed_rows_are_dropped_and_unsupported_spans_discounted(self):
        rows = [{"subject": "user", "relation": "nonsense thing", "value": "x"},
                {"subject": "user", "relation": "home_city", "value": ""},
                {"subject": "user", "relation": "home_city", "value": "Rome", "modality": "bogus"},
                {"subject": "user", "relation": "home_city", "value": "Rome", "confidence": 7},
                {"subject": "user", "relation": "custom:shoe_size", "value": "44", "source_span": "invented"}]
        got = parse_candidates(json.dumps(rows), "some text")
        self.assertEqual([(c.relation, c.confidence) for c in got], [("custom:shoe_size", 0.5)])
        self.assertEqual(parse_candidates("no json here", ""), [])
        self.assertEqual(parse_candidates("[not json]", ""), [])


class TestChatClient(unittest.TestCase):
    def test_drops_a_refused_temperature(self):
        sent = []

        def urlopen(request, timeout):
            body = json.loads(request.data)
            sent.append("temperature" in body)
            if "temperature" in body:
                raise urllib.error.HTTPError(request.full_url, 400, "bad request", None,
                                             io.BytesIO(b'{"error": "temperature is not supported"}'))
            return io.BytesIO(b'{"choices": [{"message": {"content": "ok"}}]}')

        client = ChatClient("https://example.test/v1", "key", "model")
        with mock.patch("urllib.request.urlopen", urlopen):
            self.assertEqual((client("s", "u"), client("s", "u")), ("ok", "ok"))
        self.assertEqual(sent, [True, False, False])

    def test_rate_limits_back_off_and_an_empty_account_is_not_retried(self):
        def failing(body):
            def urlopen(request, timeout):
                raise urllib.error.HTTPError(request.full_url, 429, "slow down", {"retry-after": "0.1"},
                                             io.BytesIO(body))
            return urlopen

        client = ChatClient("https://example.test/v1", "key", "model", retries=3)
        for body, waits in ((b'{"error": "rate_limit_exceeded"}', [1, 2, 4]), (b'{"code": "insufficient_quota"}', []),
                            (b'{"code": "billing_not_active"}', [])):
            slept = []
            with mock.patch("urllib.request.urlopen", failing(body)), mock.patch("time.sleep", slept.append), \
                    self.assertRaises(urllib.error.HTTPError):
                client("s", "u")
            self.assertEqual(slept, waits)


class TestCanonicalisation(unittest.TestCase):
    def test_relations(self):
        self.assertEqual(normalise_relation("Lives In"), "home_city")
        self.assertIsNone(normalise_relation("zzz"))
        self.assertIsNone(normalise_relation("custom:Bad Name!"))

    def test_resolver_is_conservative(self):
        r = Resolver()
        self.assertEqual(r.resolve("San Francisco"), "San Francisco")
        self.assertEqual(r.resolve("san  francisco."), "San Francisco")
        self.assertEqual(r.resolve("Python 3.12"), "Python 3.12")
        self.assertEqual(r.resolve("Python 3.13"), "Python 3.13")  # digits differ: not a typo
        self.assertEqual(r.resolve("Austin"), "Austin")
        self.assertEqual(r.resolve("Boston"), "Boston")


class TestPipeline(unittest.TestCase):
    def test_ingest_then_recall(self):
        m = agent_memory()
        p = Pipeline(m)
        p.ingest("I live in Seattle. I work at Contoso.", "user_direct", 0)
        self.assertEqual(m.belief("user", "home_city", 1)[0], "Seattle")
        self.assertEqual(m.belief("user", "employer", 1)[0], "Contoso")

    def test_new_employer_casts_doubt_on_manager_and_team(self):
        m = agent_memory()
        m.reliability.fix("u", 0.97)
        p = Pipeline(m)
        p.ingest("I work at Contoso. My manager is Dana. I live in Oslo.", "u", 0)
        before = m.prop_conf_of("user", "manager", "Dana", 10)
        city = m.prop_conf_of("user", "home_city", "Oslo", 10)
        p.ingest("I just started at Fabrikam.", "u", 10)
        self.assertLess(m.prop_conf_of("user", "manager", "Dana", 10), 0.1 * before)
        self.assertAlmostEqual(m.prop_conf_of("user", "home_city", "Oslo", 10), city)
        self.assertEqual(m.last_evidence("user", "manager"), 0)  # a shock is not evidence about the slot
        self.assertIn("last evidence 10d ago", m.render_context(10, min_conf=0.0))

    def test_erasing_the_trigger_removes_its_implication(self):
        m = agent_memory()
        p = Pipeline(m)
        p.ingest("I work at Contoso. My manager is Dana.", "u", 0)
        before = m.belief("user", "manager", 10)
        trigger = p.ingest("I just started at Fabrikam.", "u", 10)[0]
        m.erase(trigger.obs_id, 11)
        self.assertEqual(m.belief("user", "manager", 10), before)

    def test_low_confidence_is_rejected_and_confidence_discounts_reliability(self):
        m = agent_memory()
        rows = [{"subject": "user", "relation": "home_city", "value": "Rome", "confidence": 0.1,
                 "source_span": "x"},
                {"subject": "user", "relation": "employer", "value": "Acme", "confidence": 0.5,
                 "source_span": "x"}]
        p = Pipeline(m, extractor=ModelExtractor(lambda s, u: json.dumps(rows)))
        written = p.ingest("x", "u", 0)
        self.assertEqual([o.relation for o in written], ["employer"])
        self.assertEqual(len(p.rejected), 1)
        self.assertLess(m.belief("user", "employer", 0)[1], 0.5)


class TestClient(unittest.TestCase):
    def test_refuses_plaintext_remote_endpoints_and_missing_config(self):
        with self.assertRaises(ValueError):
            ChatClient("http://example.com/v1", "k", "m")
        ChatClient("http://localhost:11434/v1", "k", "m")
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            ChatClient.from_env()


if __name__ == "__main__":
    unittest.main()
