"""Model calls that are cached, priced and capped.

Every reply is stored under a hash of the exact request, so a rerun costs
nothing and reproduces the same outputs even for models that cannot be made
deterministic.  Spending is recorded in an append-only ledger shared between
processes, and a call is refused once the cap is reached.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait


class BudgetExceeded(RuntimeError):
    pass


class Meter:
    def __init__(self, ledger: str, budget_usd: float, prices: dict[str, dict[str, float]]):
        """`prices[model]` has dollars per million tokens: input, cached_input, output."""
        self.ledger, self.budget, self.prices = ledger, budget_usd, prices
        self.spent = 0.0
        self._offset = 0
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(ledger)), exist_ok=True)
        self._catch_up()

    def _catch_up(self) -> None:
        if not os.path.exists(self.ledger):
            return
        with open(self.ledger, "rb") as fh:
            fh.seek(self._offset)
            for line in fh:
                if not line.endswith(b"\n"):
                    break  # another process is part way through writing it
                self.spent += json.loads(line)["usd"]
                self._offset += len(line)

    def cost(self, model: str, usage: dict) -> float:
        price = self.prices[model]
        prompt = usage.get("prompt_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return ((prompt - cached) * price["input"] + cached * price.get("cached_input", price["input"])
                + usage.get("completion_tokens", 0) * price["output"]) / 1e6

    def check(self, model: str) -> None:
        if model not in self.prices:
            raise ValueError(f"no price listed for {model!r}; refusing to spend unmetered money")
        with self._lock:
            self._catch_up()
            if self.spent >= self.budget:
                raise BudgetExceeded(f"spent ${self.spent:.2f} of ${self.budget:.2f}")

    def record(self, model: str, usage: dict, tag: str) -> None:
        row = {"model": model, "tag": tag, "usd": self.cost(model, usage),
               "prompt_tokens": usage.get("prompt_tokens", 0),
               "completion_tokens": usage.get("completion_tokens", 0)}
        with self._lock:
            with open(self.ledger, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self._catch_up()

    def summary(self) -> dict:
        out: dict[str, dict] = {}
        if os.path.exists(self.ledger):
            with open(self.ledger, encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    key = f"{row['tag']} / {row['model']}"
                    entry = out.setdefault(key, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0})
                    entry["calls"] += 1
                    for field in ("prompt_tokens", "completion_tokens", "usd"):
                        entry[field] += row[field]
        return out


class CachedModel:
    """`model(system, user) -> text`, usable wherever a completion function is expected."""

    def __init__(self, client, meter: Meter, cache_dir: str, tag: str, sample: int = 0):
        self.client, self.meter, self.cache_dir, self.tag, self.sample = client, meter, cache_dir, tag, sample

    def _path(self, *request) -> str:
        parts = [self.client.model, self.client.extra, *request, self.sample]
        key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        return os.path.join(self.cache_dir, key[:2], key + ".json")

    def cached(self, system: str, user: str) -> str | None:
        return self._read(self._path(system, user))

    def _read(self, path: str) -> str | None:
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)["text"]

    def __call__(self, system: str, user: str) -> str:
        return self._reply(self._path(system, user), lambda: self.client.request(system, user))

    def chat(self, messages: list[dict]) -> str:
        return self._reply(self._path(messages), lambda: self.client.complete(messages))

    def _reply(self, path: str, send: Callable) -> str:
        hit = self._read(path)
        if hit is not None:
            return hit
        self.meter.check(self.client.model)
        text, usage = send()
        self.meter.record(self.client.model, usage, self.tag)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary = f"{path}.{threading.get_ident()}.tmp"
        with open(temporary, "w", encoding="utf-8") as fh:
            json.dump({"text": text, "usage": usage}, fh)
        os.replace(temporary, path)  # a crash never leaves a half-written reply
        return text


def parallel(function: Callable, items: Iterable, workers: int = 16) -> list:
    """Results in input order.  The first failure cancels what has not started."""
    items: Sequence = list(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, item) for item in items]
        done, pending = wait(futures, return_when=FIRST_EXCEPTION)
        for future in pending:
            future.cancel()
        for future in done:
            if future.exception():
                raise future.exception()
        return [future.result() for future in futures]
