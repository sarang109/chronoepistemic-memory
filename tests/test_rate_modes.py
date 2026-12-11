"""Where change rates come from, and that a replayed prediction cannot see the future."""
import math
import random
import tempfile
import unittest

from cem import ChronoEpistemicMemory
from cem.hazard import RefitSchedule, evidence
from cem.store import Store, open_memory

CITIES = ["Oslo", "Lima", "Pune", "Kyiv", "Cork", "Lyon"]


def stream(seed: int, start: float, count: int, step: float, users: int = 4):
    """(user, value, source, day) reports of slots that change now and then."""
    rng, day, held = random.Random(seed), start, {}
    for _ in range(count):
        day += rng.uniform(0.2, 2.0) * step
        user = f"u{rng.randrange(users)}"
        if user not in held or rng.random() < 0.3:
            held[user] = rng.choice(CITIES)
        said = held[user] if rng.random() < 0.9 else rng.choice(CITIES)
        yield user, said, rng.choice(["chat", "crm"]), day


def feed(memory, reports):
    for user, value, source, day in reports:
        memory.observe(user, "city", value, source, day)


def predictions(memory, t):
    return [(memory.belief(f"u{i}", "city", t), memory.prop_conf_of(f"u{i}", "city", "Oslo", t)) for i in range(4)]


class TestNoLookAhead(unittest.TestCase):
    def check(self, memory, refit=False):
        feed(memory, stream(1, 0, 60, 4))
        if refit:
            memory.refit_rates()
        cut = memory.now
        before = predictions(memory, cut + 30)
        past = [memory.belief_as_of(f"u{i}", "city", cut / 2, cut) for i in range(4)]
        rate = memory.rate("city")
        feed(memory, stream(2, cut + 1, 300, 0.3))  # a much faster-changing future
        if refit:
            memory.refit_rates()
            self.assertNotAlmostEqual(memory.rate("city"), rate)
        self.assertEqual(predictions(memory.as_known_at(cut), cut + 30), before)
        self.assertEqual([memory.belief_as_of(f"u{i}", "city", cut / 2, cut) for i in range(4)], past)

    def test_history_learned(self):
        self.check(ChronoEpistemicMemory(domain_size=12, rate_mode="history_learned",
                                         refit_schedule=RefitSchedule(every_days=50)))

    def test_history_learned_by_report_count(self):
        self.check(ChronoEpistemicMemory(domain_size=12, rate_mode="history_learned",
                                         refit_schedule=RefitSchedule(every_days=None, every_reports=20)))

    def test_whole_ledger_fit_is_replayed_from_the_prefix(self):
        self.check(ChronoEpistemicMemory(domain_size=12), refit=True)

    def test_fixed(self):
        self.check(ChronoEpistemicMemory(domain_size=12, rate_mode="fixed", rates={"city": 0.01}))

    def test_a_model_estimate_is_not_visible_before_it_was_made(self):
        m = ChronoEpistemicMemory(rate_mode="model_estimated")
        m.observe("u", "city", "Oslo", "chat", 1)
        m.set_rate("city", 0.5, source="model", at=10)
        self.assertEqual(m.as_known_at(5).rate_info("city").source, "default")
        self.assertEqual(m.as_known_at(10).rate_info("city").source, "model")


class TestSchedule(unittest.TestCase):
    def test_a_refit_uses_only_reports_before_the_boundary(self):
        schedule = RefitSchedule(every_days=10)
        recorded = [1.0, 5.0, 10.0, 12.0, 20.0]
        self.assertEqual([schedule.usable(recorded, now) for now in (9, 10, 19.9, 20, 31)], [0, 2, 2, 4, 5])
        self.assertEqual(RefitSchedule(every_days=None, at=(12.0,)).usable(recorded, 100), 3)
        self.assertEqual(RefitSchedule(every_days=None, every_reports=2).usable(recorded, 0), 4)
        with self.assertRaises(ValueError):
            RefitSchedule(every_days=0)

    def test_nothing_is_fitted_until_the_first_boundary(self):
        m = ChronoEpistemicMemory(domain_size=12, rate_mode="history_learned",
                                  refit_schedule=RefitSchedule(every_days=1000), rates={"city": 0.02})
        feed(m, stream(3, 0, 40, 5))
        self.assertEqual((m.rate("city"), m.rate_info("city").source), (0.02, "configured"))
        m.advance_clock(1000)
        info = m.rate_info("city")
        self.assertEqual((info.source, info.reports, info.prior), ("fitted", 40, 0.02))
        self.assertGreaterEqual(info.changes, 3)
        self.assertLessEqual(info.through, 1000)

    def test_incremental_and_bulk_loading_agree(self):
        config = {"domain_size": 12, "rate_mode": "history_learned", "refit_schedule": RefitSchedule(every_days=25)}
        grown = ChronoEpistemicMemory(**config)
        feed(grown, stream(4, 0, 80, 3))
        loaded = ChronoEpistemicMemory(ledger=grown.ledger, **config)
        self.assertEqual(predictions(loaded, grown.now), predictions(grown, grown.now))
        self.assertEqual(loaded.estimates, grown.estimates)


class TestPooling(unittest.TestCase):
    def test_a_sparse_relation_borrows_the_pooled_rate_and_says_so(self):
        m = ChronoEpistemicMemory(domain_size=12, rate_mode="history_learned",
                                  refit_schedule=RefitSchedule(every_days=None, at=(10_000,)))
        feed(m, stream(5, 0, 120, 3))
        m.observe("u0", "pet", "cat", "chat", m.now)
        m.advance_clock(10_000)
        pet, unseen, city = m.rate_info("pet"), m.rate_info("hobby"), m.rate_info("city")
        self.assertEqual((pet.source, pet.reports, pet.changes), ("pooled", 1, 0))
        self.assertAlmostEqual(pet.rate, pet.prior)
        self.assertEqual((unseen.source, unseen.reports, unseen.rate), ("pooled", 0, pet.prior))
        self.assertEqual(city.source, "fitted")

    def test_evidence_counts(self):
        sequences = [[(0, "a", 0.9), (1, "a", 0.9), (2, "b", 0.9), (3, "a", 0.9, True)], [(0, "c", 0.9)]]
        self.assertEqual(evidence(sequences), (2, 5, 1))


class TestModes(unittest.TestCase):
    def test_each_mode_refuses_the_others_estimates(self):
        fixed = ChronoEpistemicMemory(rate_mode="fixed")
        model = ChronoEpistemicMemory(rate_mode="model_estimated")
        learned = ChronoEpistemicMemory(rate_mode="history_learned")
        for memory in (fixed, model, learned):
            with self.assertRaises(ValueError):
                memory.refit_rates()
        with self.assertRaises(ValueError):
            fixed.set_rate("city", 0.1, source="model")
        with self.assertRaises(ValueError):
            learned.set_rate("city", 0.1)
        with self.assertRaises(ValueError):
            ChronoEpistemicMemory(rate_mode="guessed")
        with self.assertRaises(ValueError):
            ChronoEpistemicMemory(refit_schedule=RefitSchedule())

    def test_setting_a_rate_reconditions_what_is_already_held(self):
        late = ChronoEpistemicMemory()
        late.observe("u", "city", "Oslo", "chat", 0)
        late.observe("u", "city", "Lima", "chat", 10)
        late.set_rate("city", 0.5)
        early = ChronoEpistemicMemory(rates={"city": 0.5})
        early.observe("u", "city", "Oslo", "chat", 0)
        early.observe("u", "city", "Lima", "chat", 10)
        self.assertEqual(late.belief("u", "city", 12), early.belief("u", "city", 12))


class TestLogging(unittest.TestCase):
    def test_every_prediction_records_the_rate_and_its_source(self):
        m = ChronoEpistemicMemory(rate_mode="model_estimated")
        m.set_rate("city", math.log(2) / 100, source="model")
        m.observe("u", "city", "Oslo", "chat", 0)
        m.rate_log = []
        m.belief("u", "city", 50)
        m.prop_conf_of("u", "city", "Oslo", 60)
        m.belief_as_of("u", "city", 0, 0)
        self.assertEqual([(e["t"], e["source"], e["relation"]) for e in m.rate_log],
                         [(50, "model", "city"), (60, "model", "city"), (0, "model", "city")])


class TestErasureAndStorage(unittest.TestCase):
    def test_a_learned_rate_forgets_an_erased_report(self):
        config = {"domain_size": 12, "rate_mode": "history_learned", "refit_schedule": RefitSchedule(every_days=20)}
        reports = list(stream(6, 0, 50, 3))
        erased, never = ChronoEpistemicMemory(**config), ChronoEpistemicMemory(**config)
        feed(erased, reports)
        gone = list(erased.ledger)[3]
        erased.erase(gone.obs_id, erased.now)
        for user, value, source, day in reports[:3] + reports[4:]:
            never.observe(user, "city", value, source, day)
        self.assertEqual(erased.rate("city"), never.rate("city"))
        self.assertEqual(predictions(erased, erased.now), predictions(never, never.now))

    def test_a_reopened_memory_refits_the_same_rates(self):
        config = {"domain_size": 12, "rate_mode": "history_learned", "refit_schedule": RefitSchedule(every_days=20)}
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/m.db"
            store = Store.sqlite(path)
            memory = open_memory(store, "t", **config)
            feed(memory, stream(7, 0, 40, 3))
            expected = predictions(memory, memory.now)
            store.db.close()
            reopened = open_memory(Store.sqlite(path), "t", **config)
            self.assertEqual(predictions(reopened, reopened.now), expected)
            self.assertEqual(reopened.rate_info("city"), memory.rate_info("city"))
            reopened.journal.store.db.close()


if __name__ == "__main__":
    unittest.main()
