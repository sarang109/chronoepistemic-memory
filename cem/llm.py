"""Minimal client for any chat-completions compatible endpoint (stdlib only).

Configure with CEM_LLM_BASE_URL, CEM_LLM_API_KEY and CEM_LLM_MODEL.  Everything
that uses a model accepts a plain callable `complete(system, user) -> str`, so
tests and other clients need no network.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

Complete = Callable[[str, str], str]


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0, retries: int = 2):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("refusing to send an API key over a non-https connection")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key, self.model, self.timeout, self.retries = api_key, model, timeout, retries

    @classmethod
    def from_env(cls) -> ChatClient:
        missing = [n for n in ("CEM_LLM_BASE_URL", "CEM_LLM_API_KEY", "CEM_LLM_MODEL") if not os.environ.get(n)]
        if missing:
            raise RuntimeError("set " + ", ".join(missing) + " to use a language model")
        return cls(os.environ["CEM_LLM_BASE_URL"], os.environ["CEM_LLM_API_KEY"], os.environ["CEM_LLM_MODEL"])

    def __call__(self, system: str, user: str) -> str:
        body = json.dumps({"model": self.model, "temperature": 0,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        request = urllib.request.Request(self.url, body, {
            "Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")
