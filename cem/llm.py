"""Minimal client for any chat-completions compatible endpoint (stdlib only).

Configure with CEM_LLM_BASE_URL, CEM_LLM_API_KEY and CEM_LLM_MODEL.  Everything
that uses a model accepts a plain callable `complete(system, user) -> str`, so
tests and other clients need no network.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

Complete = Callable[[str, str], str]


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0, retries: int = 2,
                 extra: dict | None = None):
        """`extra` is merged into every request body (for example a reasoning setting)."""
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("refusing to send an API key over a non-https connection")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key, self.model, self.timeout, self.retries = api_key, model, timeout, retries
        self.extra = dict(extra or {})
        self.temperature: float | None = 0  # dropped for good if the model refuses it

    @classmethod
    def from_env(cls, model: str | None = None, **kwargs) -> ChatClient:
        missing = [n for n in ("CEM_LLM_BASE_URL", "CEM_LLM_API_KEY", "CEM_LLM_MODEL") if not os.environ.get(n)]
        if missing:
            raise RuntimeError("set " + ", ".join(missing) + " to use a language model")
        return cls(os.environ["CEM_LLM_BASE_URL"], os.environ["CEM_LLM_API_KEY"],
                   model or os.environ["CEM_LLM_MODEL"], **kwargs)

    def __call__(self, system: str, user: str) -> str:
        return self.request(system, user)[0]

    def request(self, system: str, user: str) -> tuple[str, dict]:
        """The reply and the token usage the endpoint reported.  An empty `system` is left out."""
        messages = [{"role": "system", "content": system}] if system else []
        return self.complete([*messages, {"role": "user", "content": user}])

    def complete(self, messages: list[dict]) -> tuple[str, dict]:
        """`request` for a whole conversation."""
        attempt = 0
        while True:
            payload = {"model": self.model, "messages": messages, **self.extra}
            if self.temperature is not None:
                payload["temperature"] = self.temperature
            request = urllib.request.Request(self.url, json.dumps(payload).encode(), {
                "Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
            wait = min(2 ** attempt, 60)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.load(response)
                    return data["choices"][0]["message"]["content"] or "", data.get("usage") or {}
            except urllib.error.HTTPError as error:
                if error.code == 400 and "temperature" in payload and b"temperature" in error.read():
                    self.temperature = None  # some models only accept their default
                    continue
                if error.code not in (429, 500, 502, 503, 504, 529) or attempt >= self.retries:
                    raise
                body = error.read() if error.code == 429 and error.fp is not None else b""
                if b"insufficient_quota" in body or b"billing_not_active" in body:
                    raise  # an account without credit does not recover by waiting
                after = (error.headers or {}).get("retry-after")
                if after and after.replace(".", "", 1).isdigit():
                    wait = max(wait, float(after))  # a short hint must not cancel the backoff
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
                if attempt >= self.retries:
                    raise
            time.sleep(wait)
            attempt += 1
