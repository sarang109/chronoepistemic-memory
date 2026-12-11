"""Shared set-up for experiments that call a model: one cache, one ledger, one cap."""
from __future__ import annotations

import json
import os
import re

from cem.llm import ChatClient
from cembench import budget
from cembench.metered import CachedModel, Meter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".cache", "llm")
LEDGER = os.path.join(ROOT, ".cache", "llm_ledger.jsonl")
BUDGET_USD = float(os.environ.get("CEM_BUDGET_USD", "45"))


def add_run_arguments(ap) -> None:
    ap.add_argument("--budget-unit", choices=tuple(budget.LIMITS), default="tokens",
                    help='what the context budget counts; "chars" reproduces the published tables')
    ap.add_argument("--sample", type=int, default=0,
                    help="number of a repeated run; each is asked and cached separately")


def start_run(unit: str, sample: int = 0, model: str | None = None) -> str:
    """Set the context budget and return what to add to output names, so that a run
    with other settings never overwrites the published one."""
    budget.use(unit)
    return (("_tokens" if unit == "tokens" else "")
            + (f"_{re.sub(r'[^A-Za-z0-9.-]+', '-', model)}" if model else "")
            + (f"_sample{sample}" if sample else ""))


def frozen(benchmark: str, part: str, ids) -> None:
    """Refuse to run if a split no longer holds the items frozen in experiments/splits.json."""
    with open(os.path.join(ROOT, "experiments", "splits.json")) as fh:
        expected = json.load(fh)[benchmark][part]
    if sorted(ids) != sorted(expected):
        raise RuntimeError(f"the {part} items of {benchmark} differ from experiments/splits.json: "
                           "another dataset version, or the split code changed")


def meter() -> Meter:
    with open(os.path.join(ROOT, "experiments", "prices.json")) as fh:
        return Meter(LEDGER, BUDGET_USD, json.load(fh)["usd_per_million_tokens"])


def model(tag: str, name: str | None = None, effort: str | None = None, shared: Meter | None = None,
          sample: int = 0) -> CachedModel:
    """`name` is a model of the endpoint in CEM_LLM_BASE_URL, or "family:model" for another
    endpoint given by CEM_LLM_BASE_URL_<FAMILY> and CEM_LLM_API_KEY_<FAMILY>.  Every model
    needs a price in experiments/prices.json.  `sample` numbers repeated runs, which are
    asked and cached separately."""
    extra = {"reasoning_effort": effort} if effort else {}
    settings = {"timeout": 180.0, "retries": 24, "extra": extra}  # runs share one rate limit
    other = name is not None and ":" in name and not name.startswith("ft:")  # "ft:" names a fine-tuned model
    family, _, chosen = name.partition(":") if other else ("", "", name)
    if family:
        suffix = family.upper().replace("-", "_")
        base = os.environ.get(f"CEM_LLM_BASE_URL_{suffix}")
        if not base:
            raise RuntimeError(f"set CEM_LLM_BASE_URL_{suffix} to use {name!r}")
        client = ChatClient(base, os.environ.get(f"CEM_LLM_API_KEY_{suffix}", ""), chosen, **settings)
    else:
        client = ChatClient.from_env(chosen, **settings)
    return CachedModel(client, shared or meter(), CACHE, tag, sample, family)
