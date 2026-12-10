"""Latency of the persisted memory on SQLite (hypothesis H6: p95 write < 5 ms,
read < 2 ms per slot, excluding model extraction).

Usage: python3 experiments/latency.py [--slots 500] [--writes 5000]
Writes results/latency.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.api import open_agent_memory
from cem.store import Store


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def timed(samples, fn):
    start = time.perf_counter()
    fn()
    samples.append(1000 * (time.perf_counter() - start))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=500)
    ap.add_argument("--writes", type=int, default=5000)
    ap.add_argument("--derived", type=int, default=300)
    a = ap.parse_args()
    rng = random.Random(0)
    relations = ["home_city", "employer", "current_project", "team"]
    with tempfile.TemporaryDirectory() as d:
        store = Store.sqlite(os.path.join(d, "m.db"))
        m = open_agent_memory(store, "bench")
        subjects = [f"e{i}" for i in range(a.slots // len(relations))]
        writes, reads, derives, derived_reads = [], [], [], []
        for i in range(a.writes):
            s, r = rng.choice(subjects), rng.choice(relations)
            timed(writes, lambda: m.observe(s, r, f"v{rng.randrange(20)}", "user_direct", i / 10))
        now = a.writes / 10
        for i in range(a.derived):
            s, r = rng.choice([k for k in m.filters])
            value = m.belief(s, r, now)[0]
            timed(derives, lambda: m.derive(f"d{i}", "conclusion", [([(s, r, value)], [], 0.9)]))
        for _ in range(2000):
            s, r = rng.choice(subjects), rng.choice(relations)
            timed(reads, lambda: m.belief(s, r, now + 1))
            did = f"d{rng.randrange(a.derived)}"
            timed(derived_reads, lambda: m.derived(did, now + 1))
        erase = []
        for oid in rng.sample([o.obs_id for o in m.ledger], 20):
            timed(erase, lambda: m.erase(oid, now))
        store.close()
    report = {
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "slots": a.slots, "observations": a.writes, "derived": a.derived,
        "ms": {name: {"p50": round(percentile(xs, 0.5), 4), "p95": round(percentile(xs, 0.95), 4)}
               for name, xs in [("write", writes), ("read_slot", reads), ("derive", derives),
                                ("read_derived", derived_reads), ("erase", erase)]},
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "latency.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
