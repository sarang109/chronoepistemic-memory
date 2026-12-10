"""Pilot study: SJR vs. production-style memory policies on a controlled world.

The world is synthetic on purpose: ground truth for *every* slot at *every*
time is known, which no public benchmark provides for silent staleness.  It is a
sanity/mechanism check, not evidence of real-world gains.

Usage:  python3 experiments/pilot_simulation.py [--seeds 5] [--entities 120]
Writes: results/pilot_results.json and results/pilot_results.md
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cem.hazard import fit_rate  # noqa: E402
from cem.reliability import SourceReliability  # noqa: E402
from cem.slot_filter import SlotFilter  # noqa: E402

# relation: (true change rate /day, report rate /day)
RELATIONS = {
    "employer": (1 / 900, 1 / 40),
    "project": (1 / 75, 1 / 12),
    "location": (1 / 10, 1 / 4),
    "preference": (1 / 1500, 1 / 60),
}
# source: (true reliability, share of reports)
SOURCES = {"user_direct": (0.95, 0.45), "tool_api": (0.99, 0.15),
           "third_party": (0.65, 0.20), "llm_inferred": (0.75, 0.20)}
D = 40
HORIZON, WARMUP = 730.0, 90.0
REFITS = [30, 60, 120, 240, 480]
C_ERR, C_VER = 10.0, 1.0


# ----------------------------------------------------------------- world
def build_world(rng, n_ent, noise):
    truth, events = {}, []
    oid = 0
    src_names = list(SOURCES)
    src_w = [SOURCES[s][1] for s in src_names]
    for e in range(n_ent):
        for rel, (lam, mu) in RELATIONS.items():
            slot = (f"e{e}", rel)
            times, vals = [0.0], [rng.randrange(D)]
            t = rng.expovariate(lam)
            while t < HORIZON:
                vals.append(rng.choice([x for x in range(D) if x != vals[-1]]))
                times.append(t)
                t += rng.expovariate(lam)
            truth[slot] = (times, vals)
            t = rng.expovariate(mu)
            while t < HORIZON:
                src = rng.choices(src_names, src_w)[0]
                i = bisect.bisect_right(times, t) - 1
                v = vals[i]
                if rng.random() > SOURCES[src][0]:
                    if noise == "stale" and i > 0 and rng.random() < 0.5:
                        v = vals[i - 1]               # misspecified noise: repeats an outdated value
                    else:
                        v = rng.choice([x for x in range(D) if x != vals[i]])
                oid += 1
                events.append((t, 0, "obs", (slot, v, src, oid)))
                t += rng.expovariate(mu)
    return truth, events


def truth_at(truth, slot, t):
    times, vals = truth[slot]
    return vals[bisect.bisect_right(times, t) - 1]


# --------------------------------------------------------------- systems
class Ledger:
    """Shared per-slot report lists (what every system has stored)."""
    def __init__(self):
        self.by_slot = defaultdict(list)  # slot -> [(t, v, src, oid)]
        self.erased = set()

    def live(self, slot):
        return [r for r in self.by_slot[slot] if r[3] not in self.erased]


class LWW:
    name = "Supersession (last-write-wins)"
    def __init__(self, L): self.L = L
    def observe(self, *a): pass
    def erase(self, slot): pass
    def refit(self, t): pass
    def slot(self, slot, t):
        live = self.L.live(slot)
        return (live[-1][1], 1.0) if live else (None, 0.0)
    def prop(self, slot, v, t):
        return 1.0 if self.slot(slot, t)[0] == v else 0.0


class RecencyDecay(LWW):
    name = "Recency-decay scoring (heuristic)"
    HALF = 30.0
    def slot(self, slot, t):
        score = defaultdict(float)
        for (tt, v, _src, _) in self.L.live(slot):
            score[v] += 0.8 * 0.5 ** ((t - tt) / self.HALF)
        if not score:
            return None, 0.0
        z = sum(score.values())
        v = max(score, key=score.get)
        return v, score[v] / z
    def prop(self, slot, v, t):
        score = defaultdict(float)
        for (tt, vv, _src, _) in self.L.live(slot):
            score[vv] += 0.5 ** ((t - tt) / self.HALF)
        z = sum(score.values())
        return score[v] / z if z else 0.0


class LearnedTTL(LWW):
    """The strongest simple competitor: keep the newest value, and let its
    confidence expire at the change rate SJR learned from the same ledger."""
    name = "Supersession + learned expiry (TTL)"

    def __init__(self, L, learned):
        super().__init__(L)
        self.learned = learned

    def slot(self, slot, t):
        live = self.L.live(slot)
        if not live:
            return None, 0.0
        tt, v, src, _ = live[-1]
        return v, self.learned.rel.rho(src) * math.exp(-self.learned.rates[slot[1]] * (t - tt))

    def prop(self, slot, v, t):
        value, p = self.slot(slot, t)
        return p if value == v else 0.0


class FilterSystem:
    """Slot-process filter; mode = 'static' (lam=0), 'fixed', 'learned', 'oracle'."""
    def __init__(self, L, mode, name, domain=D, learn_reliability=True):
        self.L, self.mode, self.name, self.D = L, mode, name, domain
        self.rel = SourceReliability()
        if not learn_reliability:
            self.rel.record = lambda source, agreed: None
        if mode == "oracle":
            for s, (r, _) in SOURCES.items():
                self.rel.fix(s, r)
        self.rates = {r: (RELATIONS[r][0] if mode == "oracle" else 0.0 if mode == "static" else 1 / 180)
                      for r in RELATIONS}
        self.f = {}

    def _rebuild(self, slot):
        f = SlotFilter(self.D)
        for (t, v, src, _) in self.L.live(slot):
            f.observe(t, v, self.rel.rho(src), self.rates[slot[1]])
        self.f[slot] = f

    def observe(self, slot, v, src, t):
        f = self.f.setdefault(slot, SlotFilter(self.D))
        lam = self.rates[slot[1]]
        mv, mp = f.map(t, lam)
        self.rel.score(src, v, mv, mp)
        f.observe(t, v, self.rel.rho(src), lam)

    def erase(self, slot):
        self._rebuild(slot)

    def refit(self, t):
        if self.mode != "learned":
            return
        by_rel = defaultdict(list)
        for slot in self.L.by_slot:
            seq = [(tt, v, self.rel.rho(src)) for (tt, v, src, _) in self.L.live(slot)]
            if seq:
                by_rel[slot[1]].append(seq)
        for r, seqs in by_rel.items():
            self.rates[r] = fit_rate(seqs, self.D, grid=13, refine=8)
        for slot in list(self.f):
            self._rebuild(slot)

    def slot(self, slot, t):
        f = self.f.get(slot)
        return f.map(t, self.rates[slot[1]]) if f else (None, 0.0)

    def prop(self, slot, v, t):
        f = self.f.get(slot)
        return f.prob(v, t, self.rates[slot[1]]) if f else 0.0


# --------------------------------------------------------------- metrics
def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    ranks = {}
    srt = sorted(scores)
    j = 0
    while j < len(srt):
        k = j
        while k < len(srt) and srt[k] == srt[j]:
            k += 1
        ranks[srt[j]] = (j + 1 + k) / 2
        j = k
    rsum = sum(ranks[s] for s in pos)
    return (rsum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ece(conf, correct, bins=10):
    tot, n = 0.0, len(conf)
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if (b / bins) <= c < ((b + 1) / bins) or (b == bins - 1 and c == 1.0)]
        if idx:
            tot += len(idx) / n * abs(sum(conf[i] for i in idx) / len(idx) - sum(correct[i] for i in idx) / len(idx))
    return tot


def default_systems(L):
    learned = FilterSystem(L, "learned", "SJR, learned hazard (proposed)")
    return [LWW(L), RecencyDecay(L),
            FilterSystem(L, "static", "Reliability-weighted Bayes, no time (lam=0)"),
            FilterSystem(L, "fixed", "SJR, fixed prior hazard (ablation)"),
            learned, LearnedTTL(L, learned),
            FilterSystem(L, "oracle", "SJR, oracle hazard+reliability (upper bound)")]


def run(seed, n_ent, noise, make_systems=default_systems, key_error=0.0, cost_error=C_ERR):
    """`key_error` is the probability that a report is filed under the wrong
    entity, which stands in for canonicalisation mistakes."""
    rng = random.Random(seed)
    truth, events = build_world(rng, n_ent, noise)
    slots = list(truth)
    n_q, n_dq, n_er = 25 * n_ent, 12 * n_ent, 2 * n_ent
    for _ in range(n_q):
        events.append((rng.uniform(WARMUP, HORIZON), 2, "q_slot", rng.choice(slots)))
    for _ in range(n_dq):
        events.append((rng.uniform(WARMUP, HORIZON), 2, "q_der", None))
    for _ in range(n_er):
        events.append((rng.uniform(WARMUP, HORIZON), 1, "erase", None))
    for r in REFITS:
        events.append((float(r), 3, "refit", None))
    events.sort(key=lambda x: (x[0], x[1]))

    L = Ledger()
    systems = make_systems(L)
    M = {s.name: defaultdict(list) for s in systems}
    if LWW.name in M:
        M["Supersession + binary cascade"] = defaultdict(list)
    derived = []        # dict(props=[(slot,v)], lineage={oid}, alive=True)
    obs_owner = {}      # oid -> slot
    last_obs_time = {}
    timing = defaultdict(float)

    for (t, _, kind, payload) in events:
        if kind == "obs":
            slot, v, src, oid = payload
            if key_error and rng.random() < key_error:
                slot = (f"e{rng.randrange(n_ent)}", slot[1])
            L.by_slot[slot].append((t, v, src, oid))
            obs_owner[oid] = slot
            last_obs_time[slot] = t
            for s in systems:
                t0 = time.perf_counter()
                s.observe(slot, v, src, t)
                timing[s.name] += time.perf_counter() - t0
            if rng.random() < 0.10:  # the assistant writes a derived memory from this turn
                ent = slot[0]
                other = (ent, rng.choice([r for r in RELATIONS if r != slot[1]]))
                ol = L.live(other)
                if ol:
                    derived.append({"props": [(slot, v), (other, ol[-1][1])],
                                    "lineage": {oid, ol[-1][3]}, "alive": True})
        elif kind == "refit":
            for s in systems:
                s.refit(t)
        elif kind == "erase":
            live = [o for o in obs_owner if o not in L.erased]
            if not live:
                continue
            oid = rng.choice(live)
            L.erased.add(oid)
            for s in systems:
                s.erase(obs_owner[oid])
            for d in derived:  # derived memories that read the erased report are removed
                if oid in d["lineage"]:
                    d["alive"] = False
        elif kind == "q_slot":
            slot = payload
            if not L.live(slot):
                continue
            tv = truth_at(truth, slot, t)
            silent = truth_at(truth, slot, last_obs_time.get(slot, 0)) != tv
            for s in systems:
                v, p = s.slot(slot, t)
                ok = float(v == tv)
                m = M[s.name]
                m["acc"].append(ok); m["conf"].append(p)
                m["brier"].append((p - ok) ** 2)
                verify = (1 - p) * cost_error > C_VER
                m["cost"].append(C_VER if verify else cost_error * (1 - ok))
                m["silent_flag" if silent else "fresh_flag"].append(float(verify))
        elif kind == "q_der":
            alive = [d for d in derived if d["alive"]]
            if not alive:
                continue
            d = rng.choice(alive)
            gt = float(all(truth_at(truth, sl, t) == v for sl, v in d["props"]))
            preds = {}
            for s in systems:
                p = 1.0
                for sl, v in d["props"]:
                    p *= s.prop(sl, v, t)
                preds[s.name] = p
            if LWW.name in preds:
                preds["Supersession + binary cascade"] = preds[LWW.name]
                preds[LWW.name] = 1.0                   # stored derived memory is never revisited
            for name, p in preds.items():
                m = M[name]
                m["d_acc"].append(float((p >= 0.5) == bool(gt)))
                m["d_brier"].append((p - gt) ** 2)
                m["d_stale_kept"].append(float(p >= 0.5 and not gt))
                m["d_conf"].append(p); m["d_gt"].append(gt)

    out = {}
    for name, m in M.items():
        r = {}
        if m["acc"]:
            r["slot_accuracy"] = statistics.mean(m["acc"])
            r["slot_brier"] = statistics.mean(m["brier"])
            r["slot_ece"] = ece(m["conf"], m["acc"])
            r["slot_auroc"] = auroc(m["conf"], m["acc"])
            r["decision_cost"] = statistics.mean(m["cost"])
            r["silent_stale_flag_rate"] = statistics.mean(m["silent_flag"]) if m["silent_flag"] else float("nan")
            r["fresh_false_flag_rate"] = statistics.mean(m["fresh_flag"])
            r["silent_share"] = len(m["silent_flag"]) / len(m["acc"])
        r["derived_accuracy"] = statistics.mean(m["d_acc"])
        r["derived_brier"] = statistics.mean(m["d_brier"])
        r["derived_stale_kept_rate"] = statistics.mean(m["d_stale_kept"])
        r["derived_auroc"] = auroc(m["d_conf"], m["d_gt"])
        out[name] = r
    if LWW.name in out:
        out["Supersession + binary cascade"].update(
            {k: out[LWW.name][k] for k in out[LWW.name] if k.startswith(("slot", "decision", "silent", "fresh"))})
    learned = next((s for s in systems if getattr(s, "mode", "") == "learned"), None)
    out["_learned_rates"] = {r: learned.rates[r] for r in RELATIONS} if learned else {}
    n_obs = sum(1 for e in events if e[2] == "obs")
    out["_us_per_observe"] = {k: 1e6 * v / n_obs for k, v in timing.items()}
    out["_counts"] = {"observations": n_obs, "derived_written": len(derived), "slots": len(slots)}
    return out


def agg(runs):
    names = [k for k in runs[0] if not k.startswith("_")]
    table = {}
    for n in names:
        table[n] = {}
        for metric in runs[0][n]:
            xs = [r[n][metric] for r in runs if not math.isnan(r[n][metric])]
            table[n][metric] = (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)
    rates = {r: statistics.mean(x["_learned_rates"][r] for x in runs) for r in RELATIONS}
    us = {k: statistics.mean(x["_us_per_observe"][k] for x in runs) for k in runs[0]["_us_per_observe"]}
    counts = {k: statistics.mean(x["_counts"][k] for x in runs) for k in runs[0]["_counts"]}
    return table, rates, us, counts


def fmt(ms):
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--entities", type=int, default=120)
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    report, blob = [], {}
    order = ["Supersession (last-write-wins)", "Supersession + binary cascade", "Recency-decay scoring (heuristic)",
             "Reliability-weighted Bayes, no time (lam=0)", LearnedTTL.name, "SJR, fixed prior hazard (ablation)",
             "SJR, learned hazard (proposed)", "SJR, oracle hazard+reliability (upper bound)"]
    for noise in ("random", "stale"):
        t0 = time.time()
        runs = [run(1000 + s, a.entities, noise) for s in range(a.seeds)]
        table, rates, us, counts = agg(runs)
        blob[noise] = {"table": table, "learned_rates": rates, "us_per_observe": us, "counts": counts}
        report.append(f"\n### Condition: noise = `{noise}`  ({a.seeds} seeds, {a.entities} entities, "
                      f"{counts['observations']:.0f} reports, {counts['derived_written']:.0f} derived memories per seed; "
                      f"{time.time() - t0:.0f}s)\n")
        report.append("| System | Slot acc ↑ | Slot Brier ↓ | Slot ECE ↓ | AUROC(conf→correct) ↑ | Decision cost ↓ | Silent-stale flagged ↑ | Fresh false-flag ↓ |")
        report.append("|---|---|---|---|---|---|---|---|")
        for n in order:
            r = table[n]
            report.append(f"| {n} | {fmt(r['slot_accuracy'])} | {fmt(r['slot_brier'])} | {fmt(r['slot_ece'])} | "
                          f"{fmt(r['slot_auroc'])} | {fmt(r['decision_cost'])} | {fmt(r['silent_stale_flag_rate'])} | {fmt(r['fresh_false_flag_rate'])} |")
        report.append("\n| System | Derived acc ↑ | Derived Brier ↓ | Stale derived kept ↓ | Derived AUROC ↑ |")
        report.append("|---|---|---|---|---|")
        for n in order:
            r = table[n]
            report.append(f"| {n} | {fmt(r['derived_accuracy'])} | {fmt(r['derived_brier'])} | "
                          f"{fmt(r['derived_stale_kept_rate'])} | {fmt(r['derived_auroc'])} |")
        report.append("\n| Relation | True λ (/day) | Learned λ (/day) | True half-life (d) | Learned half-life (d) |")
        report.append("|---|---|---|---|---|")
        for rel, (lam, _) in RELATIONS.items():
            report.append(f"| {rel} | {lam:.5f} | {rates[rel]:.5f} | {math.log(2)/lam:.0f} | {math.log(2)/rates[rel]:.0f} |")
        report.append("\nMean write-path cost (µs per report, pure Python): " +
                      ", ".join(f"{k}: {v:.1f}" for k, v in us.items()))
    with open(os.path.join(ROOT, "results", "pilot_results.json"), "w") as fh:
        json.dump(blob, fh, indent=1)
    with open(os.path.join(ROOT, "results", "pilot_results.md"), "w") as fh:
        fh.write("# Pilot results (synthetic controlled world)\n" + "\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
