"""Public sources of real validity intervals (no keys, no private data).

Every source returns "histories": {slot id: [(start_day, value), ...]} in time
order plus the day observation ended, from which `spells` derives durations.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence

USER_AGENT = "cem-research/0.2 (temporal validity study)"  # deliberately carries no personal details

Spell = tuple[str, float, float, bool]  # (slot, start_day, length_days, ended_by_a_change)


def fetch_json(url: str, params: dict | None = None, retries: int = 3, timeout: float = 90.0, headers=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def spells(histories: Mapping[str, Sequence[tuple[float, object]]], observed_until: float) -> list[Spell]:
    """Maximal runs of one value per slot.  The last run of a slot is censored."""
    return [run[:4] for run in coded_spells(histories, observed_until)]


def coded_spells(histories: Mapping[str, Sequence[tuple[float, object]]], observed_until: float) -> list[tuple]:
    """`spells` with a code saying which value each run had: equal codes within a
    slot mean the same value, so a value that returns can be told from one that
    never changed.  The values themselves are not kept."""
    out = []
    for slot, events in histories.items():
        runs: list[tuple[float, object]] = []
        for start, value in sorted(events, key=lambda e: e[0]):
            if not runs or runs[-1][1] != value:
                runs.append((start, value))
        codes: dict[str, int] = {}
        for i, (start, value) in enumerate(runs):
            ended = i + 1 < len(runs)
            end = runs[i + 1][0] if ended else observed_until
            code = codes.setdefault(repr(value), len(codes))
            if end > start:
                out.append((slot, start, end - start, ended, code))
    return out
