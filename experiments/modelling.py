"""Shared set-up for experiments that call a model: one cache, one ledger, one cap."""
from __future__ import annotations

import json
import os

from cem.llm import ChatClient
from cembench.metered import CachedModel, Meter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".cache", "llm")
LEDGER = os.path.join(ROOT, ".cache", "llm_ledger.jsonl")
BUDGET_USD = float(os.environ.get("CEM_BUDGET_USD", "45"))


def meter() -> Meter:
    with open(os.path.join(ROOT, "experiments", "prices.json")) as fh:
        return Meter(LEDGER, BUDGET_USD, json.load(fh)["usd_per_million_tokens"])


def model(tag: str, name: str | None = None, effort: str | None = None, shared: Meter | None = None,
          sample: int = 0) -> CachedModel:
    extra = {"reasoning_effort": effort} if effort else {}
    client = ChatClient.from_env(name, timeout=180.0, retries=24, extra=extra)  # runs share one rate limit
    return CachedModel(client, shared or meter(), CACHE, tag, sample)
