"""P0.5: how do latency and memory grow with what is stored?

  python experiments/scalability_benchmark.py            # the full ranges, several repetitions
  python experiments/scalability_benchmark.py --quick    # small ranges, one repetition (also what the tests run)

Each setting runs in a fresh process, so peak memory is that setting's alone, and is
repeated; latencies are pooled over the repetitions and reported as median and 95th
percentile.  Hardware is written into the results.

  records                      100 to 100,000 stored records, 100 slots
  slots                        10 to 1,000 slots with 20 reports each
  dependency depth             an implication chain of 1 to 10 relations, and a conclusion resting on
                               a conclusion ... resting on a conclusion, 1 to 10 deep
  justification alternatives   1 to 50 routes to one conclusion, with one premise shared by all of them
                               and with premises drawn from a small pool so that they overlap densely
  replay                       a report arriving late into a slot with 10 to 10,000 reports already there,
                               and the whole ledger replayed

Measured per setting: insertion of a report, query of a belief, verification planning
(`before_act` on a conclusion; the scan of every stored slot for what to verify), the
replay, and inference over the justification graph.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem import ChronoEpistemicMemory
from cem.reconsider import before_act

REPEATS = 3
CALLS = 200
FULL = {
    "records": [100, 1_000, 10_000, 100_000],
    "slots": [10, 100, 1_000],
    "implication chain": [1, 2, 4, 6, 8, 10],
    "conclusion depth": [1, 2, 4, 6, 8, 10],
    "alternatives, one shared premise": [1, 2, 5, 10, 20, 50],
    "alternatives, dense overlap": [1, 2, 5, 10, 20, 50],
    "replay": [10, 100, 1_000, 10_000],
}
QUICK = {"records": [100, 1_000], "slots": [10, 100], "implication chain": [1, 4], "conclusion depth": [1, 4],
         "alternatives, one shared premise": [1, 5], "alternatives, dense overlap": [1, 5], "replay": [10, 100]}


def time_calls(fn, calls: int, limit: float = 20.0) -> list[float]:
    """Seconds per call for up to `calls` calls; stops early (after five) once `limit` seconds have gone."""
    out = []
    for i in range(calls):
        started = time.perf_counter()
        fn(i)
        out.append(time.perf_counter() - started)
        if len(out) >= 5 and sum(out) > limit:
            break
    return out


def fill(m: ChronoEpistemicMemory, slots: int, records: int, rng: random.Random, relation: str = "r") -> float:
    """`records` reports spread over `slots` subjects, one every tenth of a day; returns the latest day."""
    for i in range(records):
        m.observe(f"s{i % slots}", relation, f"v{rng.randrange(6)}", "user", i / 10.0)
    return records / 10.0


def memory(**kw) -> ChronoEpistemicMemory:
    m = ChronoEpistemicMemory(domain_size=50, rates={"r": 1 / 100}, **kw)
    m.reliability.fix("user", 0.95)
    return m


def common(m: ChronoEpistemicMemory, slots: int, now: float, rng: random.Random, calls: int) -> dict[str, list[float]]:
    out = {}
    out["insert"] = time_calls(lambda i: m.observe(f"s{rng.randrange(slots)}", "r", f"v{rng.randrange(6)}", "user", now + i), calls)
    now += calls
    out["query"] = time_calls(lambda i: m.belief(f"s{rng.randrange(slots)}", "r", now + 1.0), calls)
    return out


def run_records(n: int, rng: random.Random, calls: int, slots: int | None = None) -> dict[str, list[float]]:
    slots = slots or min(100, n)
    m = memory()
    now = fill(m, slots, n, rng)
    out = common(m, slots, now, rng, calls)
    out["verification scan"] = time_calls(lambda i: m.to_verify(now + 5.0, 10.0, 1.0), min(calls, 5))
    started = time.perf_counter()
    m.replay()
    out["full replay"] = [time.perf_counter() - started]
    return out


def run_slots(slots: int, rng: random.Random, calls: int) -> dict[str, list[float]]:
    return run_records(slots * 20, rng, calls, slots)


def run_chain(depth: int, rng: random.Random, calls: int) -> dict[str, list[float]]:
    relations = [f"r{i}" for i in range(depth + 1)]
    implications = {relations[i]: [(relations[i + 1], 0.8)] for i in range(depth)}
    m = ChronoEpistemicMemory(domain_size=50, default_rate=1 / 100, implications=implications)
    m.reliability.fix("user", 0.95)
    for i in range(200):
        for j, r in enumerate(relations):
            m.observe(f"s{i % 20}", r, f"v{rng.randrange(6)}", "user", i + j / 100)
    out = {}
    out["insert"] = time_calls(lambda i: m.observe(f"s{i % 20}", relations[0], f"v{rng.randrange(6)}", "user", 300.0 + i), calls)
    out["query"] = time_calls(lambda i: m.belief(f"s{i % 20}", relations[-1], 600.0), calls)
    return out


def run_conclusion_depth(depth: int, rng: random.Random, calls: int) -> dict[str, list[float]]:
    m = memory()
    for i in range(2 * depth + 2):
        m.observe("u", f"r{i}", "a", "user", float(i))
        m.observe("u", f"r{i}", "b", "colleague", float(i) + 0.5)
    previous = None
    for level in range(depth):
        routes = [([("u", f"r{2 * level}", "a"), ("u", f"r{2 * level + 1}", "a")], [], 0.95),
                  ([("u", f"r{2 * level}", "b")], [], 0.9)]
        if previous:
            routes.append(([previous, ("u", f"r{2 * level}", "a")], [], 0.9))
        m.derive(f"c{level}", "conclusion", routes)
        previous = f"der:c{level}"
    top = f"der:c{depth - 1}"
    t = float(2 * depth + 2)
    out = {"infer": time_calls(lambda i: m.infer([top], t), calls),
           "verification planning": time_calls(lambda i: before_act(m, [top], 10.0, 1.0, t=t), min(calls, 50))}
    result = m.infer([top], t)
    out["worlds needed"] = [float(result.worlds)]
    out["exact"] = [float(result.exact)]
    return out


def run_alternatives(k: int, rng: random.Random, calls: int, dense: bool) -> dict[str, list[float]]:
    m = memory()
    pool = 14
    for i in range(max(k * 3, pool) + 1):
        m.observe("u", f"r{i}", "a", "user", float(i))
    routes = []
    for j in range(k):
        premises = [("u", "r0", "a")] if not dense else []
        premises += [("u", f"r{rng.randrange(1, pool + 1)}", "a") for _ in range(3)] if dense else [("u", f"r{j + 1}", "a")]
        routes.append((list(dict.fromkeys(premises)), [], 0.95))
    m.derive("c", "conclusion", routes)
    t = float(pool + k * 3 + 2)
    out = {"infer": time_calls(lambda i: m.infer(["der:c"], t), calls),
           "verification planning": time_calls(lambda i: before_act(m, ["der:c"], 10.0, 1.0, t=t), min(calls, 30))}
    out["worlds needed"] = [float(m.infer(["der:c"], t).worlds)]
    out["exact"] = [float(m.infer(["der:c"], t).exact)]
    return out


def run_replay(n: int, rng: random.Random, calls: int) -> dict[str, list[float]]:
    m = memory()
    for i in range(n):
        m.observe("u", "r", f"v{rng.randrange(6)}", "user", float(i))
    out = {"late report": time_calls(lambda i: m.observe("u", "r", f"v{rng.randrange(6)}", "user", rng.uniform(0, n - 1),
                                                         recorded_at=n + 1 + i), min(calls, 50))}
    started = time.perf_counter()
    m.replay()
    out["full replay"] = [time.perf_counter() - started]
    return out


RUNNERS = {
    "records": run_records, "slots": run_slots, "implication chain": run_chain, "conclusion depth": run_conclusion_depth,
    "alternatives, one shared premise": lambda n, rng, calls: run_alternatives(n, rng, calls, False),
    "alternatives, dense overlap": lambda n, rng, calls: run_alternatives(n, rng, calls, True),
    "replay": run_replay,
}


def rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def measure(job: tuple) -> dict:
    scenario, size, repeat, calls = job
    before = rss_bytes()
    rng = random.Random(f"{scenario}/{size}/{repeat}")
    result = RUNNERS[scenario](size, rng, calls)
    return {"scenario": scenario, "size": size, "repeat": repeat, "latencies": result, "peak megabytes":
            max(0, rss_bytes() - before) / 1e6}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarise(parts: list[dict]) -> dict:
    cells: dict[tuple, dict] = {}
    for part in parts:
        cell = cells.setdefault((part["scenario"], part["size"]), {"ops": {}, "memory": []})
        cell["memory"].append(part["peak megabytes"])
        for op, values in part["latencies"].items():
            cell["ops"].setdefault(op, []).extend(values)
    out: dict = {}
    for (scenario, size), cell in cells.items():
        ops = {}
        for op, values in cell["ops"].items():
            if op in ("worlds needed", "exact"):
                ops[op] = statistics.median(values)
            else:
                ops[op] = {"median milliseconds": 1000 * statistics.median(values),
                           "p95 milliseconds": 1000 * percentile(values, 0.95), "calls": len(values)}
        out.setdefault(scenario, {})[str(size)] = {"operations": ops, "peak megabytes": statistics.median(cell["memory"])}
    return out


def hardware() -> dict:
    info = {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
            "cores": os.cpu_count()}
    try:
        info["cpu"] = (subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                      timeout=10).stdout.strip() if sys.platform == "darwin" else
                       next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")))
        info["memory gigabytes"] = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30, 1)
    except (OSError, StopIteration, ValueError):
        pass
    return info


def markdown(s: dict) -> str:
    lines = ["# P0.5: scalability", "",
             f"Hardware: {', '.join(f'{k} {v}' for k, v in s['hardware'].items())}. {s['repeats']} repetitions per setting "
             f"in fresh processes; latencies are pooled over repetitions (median / 95th percentile, milliseconds); "
             "peak memory is the growth of the process's resident set while the setting ran.", ""]
    for scenario, sizes in s["results"].items():
        ops = list(dict.fromkeys(op for cell in sizes.values() for op in cell["operations"]))
        shown = [o for o in ops if o not in ("worlds needed", "exact")]
        lines += [f"## {scenario}", "", "| Size | " + " | ".join(shown) + " | Peak MB |" + (" Worlds | Exact |" if "worlds needed" in ops else ""),
                  "|---" * (len(shown) + 2 + (2 if "worlds needed" in ops else 0)) + "|"]
        for size, cell in sizes.items():
            row = [f"{cell['operations'][o]['median milliseconds']:.3f} / {cell['operations'][o]['p95 milliseconds']:.3f}"
                   if o in cell["operations"] else "-" for o in shown]
            extra = (f" {cell['operations']['worlds needed']:.0f} | {bool(cell['operations']['exact'])} |"
                     if "worlds needed" in cell["operations"] else "")
            lines.append(f"| {size} | " + " | ".join(row) + f" | {cell['peak megabytes']:.1f} |" + extra)
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    grid, repeats, calls = (QUICK, 1, 30) if a.quick else (FULL, REPEATS, CALLS)
    jobs = [(scenario, size, r, calls) for scenario, sizes in grid.items() for size in sizes for r in range(repeats)]
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        parts = pool.map(measure, jobs, chunksize=1)
    summary = {"hardware": hardware(), "repeats": repeats, "calls per repetition": calls, "results": summarise(parts)}
    name = os.path.join(a.out, "scalability_benchmark" + ("_quick" if a.quick else ""))
    with open(name + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(name + ".md", "w") as fh:
        fh.write(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
