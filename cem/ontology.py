"""Versioned relation ontology: the closed core set of slot keys.

Half-lives here are *assumed priors* for a cold start, not measurements; a
memory replaces them with rates fitted from its own ledger.  Free relations must
be written `custom:<snake_case>`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

VERSION = "1.1"
CUSTOM = re.compile(r"^custom:[a-z][a-z0-9_]{0,63}$")


@dataclass(frozen=True)
class Relation:
    name: str
    half_life_days: float
    synonyms: tuple[str, ...] = ()
    implies_stale: tuple[tuple[str, float], ...] = ()  # (relation, probability it changed too)
    kind: str = "state"  # "event": occurrences accumulate and none replaces another, so no half-life


def _r(name, half_life, synonyms="", implies=(), kind="state"):
    return Relation(name, half_life, tuple(s.strip() for s in synonyms.split(",") if s.strip()), tuple(implies), kind)


CORE = {r.name: r for r in [
    _r("home_city", 900, "lives in, home, address, residence, moved to, city, live",
       [("commute", 0.9), ("gym", 0.8)]),
    _r("employer", 1100, "works at, works for, company, job at, joined",
       [("team", 0.95), ("manager", 0.95), ("job_title", 0.7), ("commute", 0.6)]),
    _r("team", 500, "team, squad, group", [("manager", 0.8)]),
    _r("manager", 500, "manager, boss, reports to, lead"),
    _r("job_title", 800, "title, role, position"),
    _r("commute", 600, "commute, gets to work"),
    _r("gym", 500, "gym, fitness club"),
    _r("current_project", 75, "project, working on, building"),
    _r("travel_location", 5, "travelling to, visiting, trip, flight"),
    _r("dietary_preference", 900, "diet, eats, vegetarian, vegan"),
    _r("relationship_status", 1500, "married, partner, single"),
    _r("phone", 1500, "phone, number, mobile"),
    _r("email", 1800, "email, mail address"),
    _r("test_runner", 700, "tests, test framework, jest, vitest, pytest"),
    _r("build_tool", 900, "build, bundler"),
    _r("package_manager", 900, "package manager, install"),
    _r("runtime_version", 300, "node version, python version, runtime"),
    _r("deploy_target", 600, "deploys to, hosting, deployment"),
    _r("purchase", math.inf, "bought, purchased, expense", kind="event"),
    _r("attended", math.inf, "went to, took part in", kind="event"),
]}


def normalise_relation(name: str) -> str | None:
    """Map a surface form to a core relation or a well-formed custom one."""
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    if key in CORE:
        return key
    if CUSTOM.match(key):
        return key
    spaced = key.replace("_", " ")
    for relation in CORE.values():
        if spaced in relation.synonyms:
            return relation.name
    return None


def kind_of(relation: str) -> str | None:
    """The kind of a core relation; None for custom ones, where the record says."""
    known = CORE.get(relation)
    return None if known is None else known.kind


def default_rates() -> dict[str, float]:
    return {r.name: math.log(2) / r.half_life_days for r in CORE.values() if r.kind == "state"}


def default_implications() -> dict[str, tuple[tuple[str, float], ...]]:
    return {r.name: r.implies_stale for r in CORE.values() if r.implies_stale}


def aliases() -> dict[str, tuple[str, ...]]:
    return {r.name: r.synonyms for r in CORE.values()}
