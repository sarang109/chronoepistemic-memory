"""Wikidata statements with start (P580) and end (P582) qualifiers.

The relations used are single-valued at any moment, so a holder's validity ends
at the stated end or when the next holder starts.
"""
from __future__ import annotations

import datetime as dt

from . import fetch_json

ENDPOINT = "https://query.wikidata.org/sparql"

# label -> (property, optional class restriction on the subject)
RELATIONS = {
    "head_coach_of_football_club": ("P286", "wd:Q476028"),
    "chief_executive_of_company": ("P169", None),
    "head_of_government_of_city": ("P6", "wd:Q515"),
    "football_club_of_player": ("P54", None),
}

QUERY = """SELECT ?s ?o ?start ?end WHERE {{
  {{ SELECT DISTINCT ?s WHERE {{ ?s p:{prop} ?x . ?x pq:P580 ?any . {restrict} }} LIMIT {limit} }}
  ?s p:{prop} ?statement .
  ?statement ps:{prop} ?o ; pq:P580 ?start .
  OPTIONAL {{ ?statement pq:P582 ?end }}
}}"""


def to_day(literal: str) -> float | None:
    try:
        parsed = dt.datetime.fromisoformat(literal.replace("Z", "+00:00"))
    except ValueError:
        return None  # years before 1, or placeholder dates
    return parsed.timestamp() / 86400.0


def query(label: str, limit: int = 1500) -> str:
    prop, cls = RELATIONS[label]
    restrict = f"?s wdt:P31 {cls} ." if cls else ""
    return QUERY.format(prop=prop, restrict=restrict, limit=limit)


def parse(rows: list[dict], observed_until: float, since: float = 0.0) -> dict[str, list[tuple[float, object]]]:
    """SPARQL bindings -> histories.  A stated end with no successor becomes a
    change to the sentinel value None (the post fell vacant)."""
    statements: dict[str, list[tuple[float, float | None, str]]] = {}
    for row in rows:
        start = to_day(row["start"]["value"])
        end = to_day(row["end"]["value"]) if "end" in row else None
        if start is None or not since <= start <= observed_until:
            continue
        slot = row["s"]["value"].rsplit("/", 1)[-1]
        statements.setdefault(slot, []).append((start, end, row["o"]["value"].rsplit("/", 1)[-1]))
    histories = {}
    for slot, items in statements.items():
        items.sort(key=lambda item: (item[0], float("inf") if item[1] is None else item[1], item[2]))
        events: list[tuple[float, object]] = []
        for i, (start, end, value) in enumerate(items):
            events.append((start, value))
            successor = items[i + 1][0] if i + 1 < len(items) else None
            if end is not None and start < end <= observed_until and (successor is None or successor > end + 1):
                events.append((end, None))
        histories[slot] = events
    return histories


def fetch(label: str, limit: int = 1500) -> list[dict]:
    return fetch_json(ENDPOINT, {"query": query(label, limit), "format": "json"},
                      headers={"Accept": "application/sparql-results+json"})["results"]["bindings"]
