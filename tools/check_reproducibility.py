"""Check that the saved results can be traced to code, configuration and seeds.

  python tools/check_reproducibility.py            # report, exit 1 on a failure
  python tools/check_reproducibility.py --strict   # treat warnings as failures

Failures
  - a results/*.csv.gz table with no summary (.json) beside it
  - a seed block in experiments/splits.json whose fitting and scored seeds overlap
Warnings
  - a manifest recording uncommitted changes to code when the table was written (run it again from a clean tree)
  - a table with no manifest (the manifest records the commit, configuration, seeds and models)
  - an experiment script that neither the Makefile nor the README mentions
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT = re.compile(r"fit|develop|recalibrat|tuning|tuned", re.I)
SCORED = re.compile(r"test|confirmation|scored", re.I)


def seed_lists(entry, path: str = "") -> list[tuple[str, list[int]]]:
    if isinstance(entry, list):
        return [(path, entry)] if entry and all(isinstance(x, int) for x in entry) else []
    if isinstance(entry, dict):
        return [item for k, v in entry.items() for item in seed_lists(v, f"{path}/{k}" if path else k)]
    return []


def check_splits(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        splits = json.load(fh)
    problems = []
    for name, entry in splits.items():
        lists = seed_lists(entry)
        fits = [(p, set(s)) for p, s in lists if FIT.search(p.rsplit("/", 1)[-1])]
        scored = [(p, set(s)) for p, s in lists if SCORED.search(p.rsplit("/", 1)[-1])]
        for fp, fs in fits:
            for sp, ss in scored:
                if fs & ss:
                    problems.append(f"splits.json: {name}: {fp} and {sp} share seeds {sorted(fs & ss)[:5]}")
    return problems


def check_results(results: str) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    for table in sorted(glob.glob(os.path.join(results, "*.csv.gz"))):
        stem = table[: -len(".csv.gz")]
        base = os.path.basename(stem)
        if not os.path.exists(stem + ".json") and not glob.glob(stem.rsplit("_counts", 1)[0] + ".json"):
            failures.append(f"{base}.csv.gz: no summary .json beside it")
        manifest = stem + ".manifest.json"
        if not os.path.exists(manifest):
            manifest = stem.rsplit("_counts", 1)[0] + ".manifest.json"
        if not os.path.exists(manifest):
            warnings.append(f"{base}.csv.gz: no manifest")
            continue
        with open(manifest, encoding="utf-8") as fh:
            info = json.load(fh)
        if info.get("uncommitted changes outside results"):
            warnings.append(f"{os.path.basename(manifest)}: written with uncommitted changes to code")
    return failures, warnings


def check_entry_points(root: str) -> list[str]:
    text = ""
    for name in ("Makefile", "README.md"):
        path = os.path.join(root, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                text += fh.read()
    helpers = {"__init__", "modelling", "summarise", "e5_model_free"}
    out = []
    for path in sorted(glob.glob(os.path.join(root, "experiments", "*.py"))):
        stem = os.path.basename(path)[:-3]
        with open(path, encoding="utf-8") as fh:
            runnable = "__main__" in fh.read()
        if runnable and stem not in helpers and stem not in text:
            out.append(f"experiments/{stem}.py: not in the Makefile or README")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    failures = check_splits(os.path.join(a.root, "experiments", "splits.json"))
    more_failures, warnings = check_results(os.path.join(a.root, "results"))
    failures += more_failures
    warnings += check_entry_points(a.root)
    for line in failures:
        print("FAIL", line)
    for line in warnings:
        print("warn", line)
    print(f"{len(failures)} failures, {len(warnings)} warnings")
    return 1 if failures or (a.strict and warnings) else 0


if __name__ == "__main__":
    sys.exit(main())
