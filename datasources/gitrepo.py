"""Repository memory from commit history: "this repository requires X at
version V" and when that stopped being true.  Reads git objects only; nothing
from the repository is executed."""
from __future__ import annotations

import json
import subprocess

SECTIONS = ("dependencies", "devDependencies", "peerDependencies")


def _git(path: str, *args: str) -> str:
    return subprocess.run(["git", "-C", path, "-c", "core.fsmonitor=false", *args], check=True,
                          capture_output=True, text=True, errors="replace", timeout=600).stdout


def manifest_facts(text: str) -> dict[str, str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    facts = {}
    for section in SECTIONS:
        for name, spec in (data.get(section) or {}).items():
            facts[f"dependency:{name}"] = str(spec)
    test = (data.get("scripts") or {}).get("test")
    if test:
        facts["test_command"] = str(test)
    return facts


def histories(path: str, manifest: str = "package.json") -> tuple[dict[str, list[tuple[float, object]]], float]:
    """Walk the first-parent history of the default branch, oldest first."""
    log = _git(path, "log", "--first-parent", "--reverse", "--format=%H %ct", "--", manifest).split("\n")
    out: dict[str, list[tuple[float, object]]] = {}
    previous: dict[str, str] = {}
    for line in filter(None, log):
        commit, stamp = line.split()
        day = int(stamp) / 86400.0
        try:
            facts = manifest_facts(_git(path, "show", f"{commit}:{manifest}"))
        except subprocess.CalledProcessError:
            continue  # the commit deleted the manifest
        if not facts:
            continue
        for slot in previous.keys() | facts.keys():
            if previous.get(slot) != facts.get(slot):
                out.setdefault(slot, []).append((day, facts.get(slot)))  # None: removed
        previous = facts
    last = int(_git(path, "log", "-1", "--format=%ct")) / 86400.0
    return out, last
