import collections
import math
import os
import random
import tempfile
import unittest

from cem.extraction import Candidate
from cem.policy import Costs
from cem.verifier import UNSEEN, ask_closed, ask_open, closed_answers, open_answers
from cembench import decisions as world
from cembench import planners
from experiments import decision_benchmark as bench


def knowledge():
    return planners.Knowledge({"user_direct": 0.96, "directory_tool": 0.99, "colleague": 0.6, "inferred": 0.75},
                              dict(world.DEPENDS), 0.98, [(100.0, 0.7), (400.0, 0.4)])


class TestGenerator(unittest.TestCase):
    def test_deterministic_and_different_by_process(self):
        first = world.generate(world.Config("memoryless", 3, users=3))
        self.assertEqual(first.events, world.generate(world.Config("memoryless", 3, users=3)).events)
        self.assertNotEqual(first.events, world.generate(world.Config("periodic", 3, users=3)).events)
        frozen = bench.splits()
        self.assertFalse(set(frozen["development seeds"]) & set(frozen["confirmation seeds"]))

    def test_episodes_hold_every_kind_of_difficulty(self):
        episodes = [world.generate(world.Config(p, 0, users=8)) for p in world.PROCESSES]
        decisions = [e for ep in episodes for e in ep.events if e["type"] == "decision"]
        self.assertEqual({e["task"]["kind"] for e in decisions}, set(bench.KINDS))
        self.assertTrue(all(e["t"] >= 240 for e in decisions))
        followed = total = unchanged = silent = wrong = reports = 0
        for ep in episodes:
            for (user, relation), (times, _) in ep.truth.items():
                unchanged += len(times) == 1
                if relation == "manager":
                    parent = set(ep.truth[(user, "employer")][0][1:])
                    total += len(parent)
                    followed += len(parent & set(times))
                    mentions = [e["t"] for e in ep.events if e["type"] == "report" and e["user"] == user
                                and e["relation"] == relation]
                    silent += sum(not any(t <= m <= t + 5 for m in mentions) for t in times[1:])
            for e in ep.events:
                if e["type"] == "report":
                    reports += 1
                    wrong += e["value"] != ep.value_at(e["user"], e["relation"], e["t"])
        self.assertGreater(followed / total, 0.75)                       # implicit invalidation ...
        self.assertTrue(unchanged and silent)                            # ... unannounced, among stable facts
        self.assertTrue(0.05 < wrong / reports < 0.3)                    # conflicting reports

    def test_purchases_add_up(self):
        ep = world.generate(world.Config("memoryless", 1, users=2))
        (user, item), day = next(iter(ep.purchases.items()))
        self.assertFalse(ep.owns(user, item, day - 1))
        self.assertTrue(ep.owns(user, item, day + 10_000))

    def test_rule_extraction_loses_what_it_cannot_read(self):
        read = world.extraction_with()
        self.assertEqual(read({"text": "I moved to Oslo."}), ("home_city", "Oslo"))
        self.assertIsNone(read({"text": "These days Oslo is where I call home."}))

        class Article:
            def extract(self, text):
                return [Candidate("user", "purchase", "a kayak", kind="event")]

        self.assertEqual(world.extraction_with(Article())({"text": "x"}), ("purchase", "kayak"))

    def test_a_conclusion_cites_what_had_been_read(self):
        ep = world.generate(world.Config("memoryless", 0, users=2))
        stream = world.records(ep, world.oracle_extraction)
        concluded = next(e for e in stream if e["type"] == "conclude")
        said = {}
        for e in stream[:stream.index(concluded)]:
            if e["type"] == "report" and e["user"] == concluded["user"]:
                said[e["relation"]] = e["value"]
        self.assertEqual(concluded["premises"], [(r, said[r]) for r in world.CONCLUSION_PREMISES if r in said])


class TestBaselines(unittest.TestCase):
    def survival(self, fusion):
        s = planners.Survival(knowledge(), "exponential", fusion=fusion)
        for day in (0, 10, 20):
            s.report("u", "home_city", "Oslo", "user_direct", day)
        return s

    def test_guarded_rule_needs_corroboration_from_weak_sources(self):
        s = self.survival("guarded")
        s.report("u", "home_city", "Lima", "colleague", 30)
        item = s.slot("u", "home_city", 31)
        self.assertEqual(item.value, "Oslo")
        self.assertLess(item.p, 0.5)
        s.report("u", "home_city", "Lima", "colleague", 40)
        self.assertEqual(s.slot("u", "home_city", 41).value, "Lima")
        trusted = self.survival("guarded")
        trusted.report("u", "home_city", "Lima", "user_direct", 30)
        self.assertEqual(trusted.slot("u", "home_city", 31).value, "Lima")

    def test_every_rule_ages_a_value(self):
        for fusion in planners.Survival.FUSIONS:
            s = self.survival(fusion)
            self.assertGreater(s.slot("u", "home_city", 21).p, s.slot("u", "home_city", 600).p, fusion)

    def test_kaplan_meier_tail_is_not_zero(self):
        law = planners.with_exponential_tail([(10.0, 0.5), (20.0, 0.0)], 15.0)
        self.assertEqual(law(5.0), 1.0)
        self.assertEqual(law(10.0), 0.5)
        self.assertAlmostEqual(law(25.0), 0.5 * math.exp(-1.0))

    def test_isotonic_recalibration_is_monotone(self):
        pairs = [(i / 100, (i * 7919) % 100 < i) for i in range(100)]
        points = planners.isotonic(pairs)
        values = [planners.recalibrated(points, i / 50) for i in range(51)]
        self.assertEqual(values, sorted(values))
        self.assertTrue(0 < values[0] < values[-1] < 1)
        self.assertEqual(planners.recalibrated([], 0.3), 0.3)

    def test_filter_without_decay_stops_ageing_but_still_updates(self):
        still, aged = (planners.Filtering(knowledge(), "x", decay=d) for d in ("none", "learned"))
        for system in (still, aged):
            for day in (0, 10):
                system.report("u", "home_city", "Oslo", "user_direct", day)
        self.assertEqual(still.slot("u", "home_city", 11).p, still.slot("u", "home_city", 700).p)
        self.assertGreater(aged.slot("u", "home_city", 11).p, aged.slot("u", "home_city", 700).p)
        for day in (200, 210):
            still.report("u", "home_city", "Lima", "user_direct", day)
        self.assertEqual(still.slot("u", "home_city", 700).value, "Lima")

    def test_only_dependency_tracking_doubts_the_dependent_fact(self):
        p = {}
        for tracking in (True, False):
            s = planners.Filtering(knowledge(), "x", dependencies=tracking)
            s.report("u", "employer", "Acme", "user_direct", 0)
            s.report("u", "manager", "Dana", "user_direct", 1)
            s.report("u", "employer", "Globex", "user_direct", 100)
            p[tracking] = s.slot("u", "manager", 101).p
        self.assertAlmostEqual(p[False], 0.96 * math.exp(-100 / 180), delta=0.05)  # only age
        self.assertLess(p[True], p[False] / 3)

    def test_premise_links_judge_a_conclusion_by_its_premises(self):
        s = planners.Survival(knowledge(), "exponential", links=True)
        s.report("u", "employer", "Acme", "user_direct", 0)
        s.report("u", "current_project", "Atlas", "user_direct", 0)
        s.conclude("access", "u", [("employer", "Acme"), ("current_project", "Atlas")], 1)
        items = s.concluded("access", "u", 5)
        self.assertGreater(s.validity(items, 5), max(i.p for i in items))   # either premise is enough
        for item in items:
            s.verified(item, False, 5)
        self.assertLess(s.validity(s.concluded("access", "u", 5), 5), 0.1)

    def test_a_tracked_conclusion_is_repaired_through_its_premise(self):
        s = planners.Filtering(knowledge(), "x")
        s.report("u", "employer", "Acme", "user_direct", 0)
        s.report("u", "current_project", "Atlas", "user_direct", 0)
        s.conclude("access", "u", [("employer", "Acme"), ("current_project", "Atlas")], 1)
        items = s.concluded("access", "u", 400)
        self.assertEqual(sorted(i.relation for i in items), ["current_project", "employer"])
        before = s.validity(items, 400)
        s.verified(items[0], True, 400)
        self.assertGreater(s.validity(s.concluded("access", "u", 400), 400), before)


class TestOneVerifierChannel(unittest.TestCase):
    """The simulated verifier, the lookahead and the update describe the same thing."""

    def system(self):
        s = planners.Filtering(knowledge(), "x")
        s.report("u", "employer", "Acme", "colleague", 0)
        s.report("u", "employer", "Globex", "colleague", 3)
        s.report("u", "current_project", "Atlas", "user_direct", 3)
        s.purchase("u", "bike", "colleague", 3)
        s.conclude("access", "u", [("employer", "Globex"), ("current_project", "Atlas")], 3)
        return s

    def test_the_simulated_verifier_answers_as_often_as_the_channel_says(self):
        domain = world.domain_of("manager")
        self.assertEqual(len(domain), planners.DOMAIN)
        rng, n = random.Random(1), 60000
        for believed, share in (("Dana", 0.0), ("Dana", 1.0), ("Ines", 0.0), (None, 0.0)):
            counts = collections.Counter(ask_open("Dana", believed, domain, 0.9, share, rng) for _ in range(n))
            expected = dict(open_answers(lambda v: float(v == "Dana"), believed, domain, len(domain), 0.9, share))
            for answer, mass in expected.items():
                if answer is not UNSEEN:
                    self.assertAlmostEqual(counts[answer] / n, mass, delta=0.006, msg=(believed, share, answer))
        yes = sum(ask_closed(False, 0.9, rng) for _ in range(n))
        self.assertAlmostEqual(yes / n, dict(closed_answers(0.0, 0.9))[True], delta=0.006)

    def test_the_expected_belief_after_asking_is_the_belief_before(self):
        s = self.system()
        slot = s.slot("u", "employer", 40)
        premise = next(i for i in s.concluded("access", "u", 40) if i.relation == "employer")
        for item in (slot, premise, s.bought("u", "bike", 40)):
            total = mean = 0.0
            for answer, mass in world.answers_to(s, item, 40):
                if mass <= 0:
                    continue
                after = s.fork(item)
                after.verified(item, answer, 40)
                total += mass
                mean += mass * after.memory.prop_conf_of("u", item.relation, item.value, 40)
            self.assertAlmostEqual(total, 1.0, places=9)
            self.assertAlmostEqual(mean, item.p, places=9, msg=item)

    def test_pricing_an_answer_leaves_every_system_as_it_was(self):
        for s in (self.system(), planners.Survival(knowledge(), "exponential", links=True),
                  planners.LatestWins(knowledge())):
            s.report("u", "manager", "Dana", "colleague", 5)
            before = s.slot("u", "manager", 40)
            after = s.fork(before)
            after.verified(before, "Ines", 40)
            self.assertEqual(s.slot("u", "manager", 40), before, s.name)
            self.assertEqual(after.slot("u", "manager", 40).value, "Ines", s.name)


class TestLateArrival(unittest.TestCase):
    def setUp(self):
        self.episode = world.generate(world.Config("memoryless", 3, users=4))

    def test_the_same_records_arrive_some_of_them_late(self):
        on_time = world.records(self.episode, world.oracle_extraction)
        late = world.records(self.episode, world.oracle_extraction, world.LATE_SHARE)
        self.assertTrue(all(e["at"] == e["t"] for e in on_time))

        def said(stream):
            return sorted((e["t"], e["type"], e["user"], e.get("value", e.get("item", ""))) for e in stream
                          if e["type"] in ("report", "purchase"))

        self.assertEqual(said(late), said(on_time))
        self.assertEqual([e["at"] for e in late], sorted(e["at"] for e in late))
        reports = [e for e in late if e["type"] in ("report", "purchase")]
        self.assertTrue(all(e["at"] >= e["t"] for e in reports))
        self.assertAlmostEqual(sum(e["at"] > e["t"] for e in reports) / len(reports), world.LATE_SHARE, delta=0.04)
        self.assertTrue(all(e["at"] == e["t"] for e in late if e["type"] in ("decision", "conclude")))

    def test_a_conclusion_rests_on_what_had_arrived(self):
        late = world.records(self.episode, world.oracle_extraction, 0.6)
        for i, e in enumerate(late):
            if e["type"] == "conclude":
                for relation, value in e["premises"]:
                    heard = [r for r in late[:i] if r["type"] == "report" and r["user"] == e["user"]
                             and r["relation"] == relation]
                    self.assertEqual(value, max(heard, key=lambda r: r["t"])["value"])

    def test_every_memory_reads_a_late_report_as_of_the_day_it_was_said(self):
        know = knowledge()
        for s in (planners.LatestWins(know), planners.Survival(know, "exponential"), planners.Filtering(know, "x")):
            s.report("u", "home_city", "Oslo", "user_direct", 100)
            s.report("u", "home_city", "Lima", "user_direct", 10, heard=120)
            self.assertEqual(s.slot("u", "home_city", 130).value, "Oslo", s.name)

    def test_a_change_heard_of_late_still_doubts_the_dependent_fact(self):
        for s in (planners.DoubtFlags(knowledge(), 0.9, 0.2), planners.Survival(knowledge(), "exponential", flags=True),
                  planners.Filtering(knowledge(), "x")):
            s.report("u", "employer", "Acme", "user_direct", 0)
            s.report("u", "manager", "Dana", "user_direct", 1)
            s.report("u", "employer", "Globex", "user_direct", 20)
            s.report("u", "manager", "Ines", "user_direct", 21)
            sure = s.slot("u", "manager", 40).p
            s.report("u", "employer", "Initech", "user_direct", 30, heard=35)
            self.assertLess(s.slot("u", "manager", 40).p, sure / 3, s.name)


class TestLateStays(unittest.TestCase):
    def setUp(self):
        self.episode = world.generate(world.Config("memoryless", 3, users=4, stays=True))
        self.stream = world.records(self.episode, world.oracle_extraction)

    def test_news_of_a_stay_arrives_after_the_return(self):
        self.assertTrue(self.episode.stays)
        for (user, relation), (start, end) in self.episode.stays.items():
            before, during = (self.episode.value_at(user, relation, t) for t in (start - 0.01, start + 0.01))
            self.assertNotEqual(during, before)
            self.assertEqual(self.episode.value_at(user, relation, end + 0.01), before)
            said = [e for e in self.stream if e["type"] == "report" and e["user"] == user and e["relation"] == relation]
            stay = [e for e in said if start <= e["t"] < end]
            self.assertTrue(stay and all(e["at"] >= end + world.HEARD_AFTER[0] for e in stay))
            self.assertTrue(all(e["at"] == e["t"] for e in said if not start <= e["t"] < end))

    def test_without_stays_the_world_is_unchanged(self):
        plain = world.generate(world.Config("memoryless", 3, users=4))
        self.assertEqual((plain.stays, [e for e in plain.events if "arrives" in e]), ({}, []))

    def test_a_decision_is_counted_apart_only_while_the_fact_is_unmentioned_since_the_stay(self):
        user = next(u for u, relation in self.episode.stays if relation == "employer")
        end = self.episode.stays[(user, "employer")][1]
        task = {"relations": ["manager"]}
        heard = {(user, "employer", "stay"): True, (user, "manager"): end - 1}
        self.assertTrue(world.after_a_stay(self.episode, task, user, end + 40, heard))
        self.assertFalse(world.after_a_stay(self.episode, task, user, end + 40, {**heard, (user, "manager"): end + 1}))
        self.assertFalse(world.after_a_stay(self.episode, task, user, end + 40, {(user, "manager"): end - 1}))

    def test_only_a_flag_for_any_change_sees_a_stay_in_a_plain_store(self):
        seen = {}
        for doubt in planners.Survival.DOUBTS:
            s = planners.Survival(knowledge(), "exponential", flags=True, doubt=doubt)
            s.report("u", "employer", "Acme", "user_direct", 0)
            s.report("u", "manager", "Dana", "user_direct", 1)
            s.report("u", "employer", "Acme", "user_direct", 40)
            s.report("u", "employer", "Globex", "user_direct", 20, heard=45)
            seen[doubt] = s.slot("u", "manager", 50).p
        self.assertLess(seen["any"], seen["net"] / 3)


class TestPlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tuned = bench.tune([0], 3, None)
        cls.episode = world.generate(world.Config("bursty", 7, users=4))
        cls.stream = world.records(cls.episode, world.oracle_extraction)
        cls.fits = world.Fits(cls.stream, bench.knowledge_of(cls.tuned))

    def totals(self, name, budget):
        rows = world.play(self.episode, self.stream, bench.build(name, self.tuned, self.episode), self.fits,
                          Costs(error=10, verify=1, abstain=5, replan=0), budget, 0.02, 0.05)
        return {k: sum(r[k] for r in rows.values()) for k in bench.KEYS}

    def test_every_system_accounts_for_every_decision(self):
        for name in bench.SYSTEMS:
            for budget in (0, 1):
                t = self.totals(name, budget)
                self.assertEqual(t["decisions"], t["completed"] + t["incorrect"] + t["abstained"], name)
                self.assertLessEqual(t["questions"], budget * t["decisions"], name)
                self.assertAlmostEqual(t["cost"], t["questions"] + 10 * t["incorrect"] + 5 * t["abstained"],
                                       msg=name)

    def test_bounds(self):
        self.assertEqual(self.totals("oracle truth", 1)["incorrect"], 0)
        self.assertEqual(self.totals("latest-wins", 3)["questions"], 0)

    def test_the_same_question_gets_the_same_answer(self):
        item = planners.Item("u0", "home_city", "Oslo", 0.5)
        answers = {world.verifier(self.episode, item, [], 300.0, 0.5, 0.0) for _ in range(5)}
        self.assertEqual(len(answers), 1)

    def test_later_reports_do_not_change_an_earlier_fit(self):
        cut = [e for e in self.stream if e["t"] < 300]
        a = world.Fits(cut, bench.knowledge_of(self.tuned)).at(300.0)
        b = self.fits.at(300.0)
        self.assertEqual(a["rates"], b["rates"])
        self.assertEqual([a["kaplan-meier"]["*"](d) for d in (10, 100, 500)],
                         [b["kaplan-meier"]["*"](d) for d in (10, 100, 500)])

    def test_tables_come_from_the_saved_rows(self):
        rows = bench.episode_rows(("memoryless", 1, 2, None, self.tuned, "as-said"))
        rows += bench.episode_rows(("periodic", 1, 2, None, self.tuned, "as-said"))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.csv.gz")
            bench.save_rows(path, rows)
            loaded = bench.load_rows(path)
        meta = {"extraction": "oracle", "split": "development", "seeds": [1], "users": 2}
        summary = bench.summarise(loaded, meta, resamples=200)
        self.assertEqual(set(summary["settings"]["10,1"]), set(bench.SYSTEMS))
        self.assertIn("Full SJR minus Kaplan-Meier survival", bench.markdown(summary))


if __name__ == "__main__":
    unittest.main()
