"""What a run was: enough to tell whether two results are comparable.

Written next to the results.  Paths are reduced to file names so that nothing
about the machine's user ends up in a committed file.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess

from . import budget

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(folder: str, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", folder, *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def dataset(path: str) -> dict:
    """A file by its content hash; a clone by its commit."""
    if os.path.isdir(path):
        return {"name": os.path.basename(os.path.abspath(path)), "commit": _git(path, "rev-parse", "HEAD")}
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return {"name": os.path.basename(path), "sha256": digest.hexdigest()}


def prompts_of(*modules) -> dict:
    """The instructions to models that these modules hold as constants."""
    return {f"{module.__name__.rsplit('.', 1)[-1]}.{name}": value for module in modules
            for name, value in sorted(vars(module).items())
            if name.isupper() and isinstance(value, str) and len(value) > 60}


def build(config: dict, *, models: dict | None = None, datasets: dict | None = None, prompts: dict | None = None,
          seeds: object = None, meter=None) -> dict:
    changed = _git(ROOT, "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results")
    return {
        "written": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": _git(ROOT, "rev-parse", "HEAD"),
        "uncommitted changes outside results": None if changed is None else bool(changed),
        "python": platform.python_version(),
        "config": {k: os.path.basename(v) if isinstance(v, str) and os.sep in v else v for k, v in config.items()},
        "context budget": budget.current().describe(),
        "models": models or {},
        "datasets": {name: dataset(path) for name, path in (datasets or {}).items()},
        "prompts": prompts or {},
        "seeds": seeds,
        **({"calls by stage": meter.by_stage} if meter is not None else {}),
    }


def write(path: str, config: dict, **parts) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(build(config, **parts), fh, indent=1)
        fh.write("\n")
