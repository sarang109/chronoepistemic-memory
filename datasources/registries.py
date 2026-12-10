"""Package registries: "the latest version of X" is a fact with exact, timestamped
supersession, directly relevant to coding agents."""
from __future__ import annotations

import datetime as dt
import re
import urllib.parse

from . import fetch_json

PYPI = ("requests numpy pandas django flask fastapi pytest black mypy ruff boto3 click pydantic sqlalchemy celery "
        "pillow scipy matplotlib httpx aiohttp rich typer poetry setuptools urllib3 jinja2 werkzeug attrs six "
        "protobuf").split()
NPM = ("react vue express lodash axios typescript webpack vite jest vitest eslint prettier next rollup esbuild "
       "chalk commander zod redux svelte").split()

STABLE = re.compile(r"^\d+(\.\d+){0,3}(\.post\d+)?$")


def _day(stamp: str) -> float:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() / 86400.0


def _history(releases: list[tuple[float, str]]) -> list[tuple[float, object]]:
    """Releases in time order, keeping only those that raised the latest version
    (back-ports to old branches do not change what "latest" means)."""
    out: list[tuple[float, object]] = []
    best: tuple[int, ...] = ()
    for when, version in sorted(releases):
        key = tuple(int(x) for x in re.findall(r"\d+", version))
        if key > best:
            best = key
            out.append((when, version))
    return out


def parse_pypi(payload: dict) -> list[tuple[float, object]]:
    releases = []
    for version, files in payload.get("releases", {}).items():
        live = [f for f in files if not f.get("yanked")]
        if STABLE.match(version) and live:
            releases.append((min(_day(f["upload_time_iso_8601"]) for f in live), version))
    return _history(releases)


def parse_npm(payload: dict) -> list[tuple[float, object]]:
    times = payload.get("time", {})
    versions = payload.get("versions", {})
    return _history([(_day(stamp), v) for v, stamp in times.items() if v in versions and STABLE.match(v)])


def fetch_pypi(name: str) -> dict:
    return fetch_json(f"https://pypi.org/pypi/{urllib.parse.quote(name, safe='')}/json")


def fetch_npm(name: str) -> dict:
    return fetch_json(f"https://registry.npmjs.org/{urllib.parse.quote(name, safe='@')}")
