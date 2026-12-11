"""Pre-submission checks that are about the paper's packaging rather than its content.

  python tools/check_submission.py --paper PAPER.md [--pdf PAPER.pdf] [--limit 9] [--anonymity] [--refs]

  --anonymity  scan the tracked files (and the paper) for what would identify the authors: e-mail
               addresses, home-directory paths, repository owner URLs, and every regular expression
               in the untracked file .anonymity_patterns (one per line: names, institutions,
               user names).  The patterns are kept out of the repository on purpose.
  --pdf        count the pages of the built PDF and compare with --limit (the page budget of the
               main text; appendices and references usually do not count, so this checks the total
               and says so)
  --refs       check every arXiv id in the paper's reference list (network; sends ids only)
  --paper      the paper text to scan with --anonymity or whose references --refs checks
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERIC = {
    "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "home directory": re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/"),
    "repository owner URL": re.compile(r"github\.com/[A-Za-z0-9_-]+/[A-Za-z0-9._-]+"),
}
TEXT = (".py", ".md", ".txt", ".toml", ".json", ".yml", ".yaml", ".cfg", ".ini", ".sql", "Makefile")
ALLOWED_EMAILS = ("noreply@",)


def tracked(root: str) -> list[str]:
    out = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [os.path.join(root, f) for f in out if f.endswith(TEXT) and f and "BLUEPRINT" not in f]


def patterns(root: str) -> list[re.Pattern]:
    path = os.path.join(root, ".anonymity_patterns")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [re.compile(line.strip(), re.I) for line in fh if line.strip() and not line.startswith("#")]


def scan(paths: list[str], root: str) -> list[str]:
    own = patterns(root)
    hits = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(lines, 1):
            for label, rx in GENERIC.items():
                for m in rx.finditer(line):
                    if label == "e-mail address" and m.group(0).startswith(ALLOWED_EMAILS):
                        continue
                    hits.append(f"{os.path.relpath(path, root)}:{number}: {label}: {m.group(0)}")
            for rx in own:
                if rx.search(line):
                    hits.append(f"{os.path.relpath(path, root)}:{number}: matches a private pattern")
    return hits


def pdf_pages(path: str) -> int:
    with open(path, "rb") as fh:
        return len(re.findall(rb"/Type\s*/Page(?![s\w])", fh.read()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--paper")
    ap.add_argument("--pdf")
    ap.add_argument("--limit", type=int, default=9)
    ap.add_argument("--anonymity", action="store_true")
    ap.add_argument("--refs", action="store_true")
    a = ap.parse_args()
    failed = False
    if a.anonymity:
        paths = tracked(a.root) + ([a.paper] if a.paper else [])
        hits = scan(paths, a.root)
        print(f"anonymity: {len(hits)} hits in {len(paths)} files" + ("" if os.path.exists(os.path.join(a.root, '.anonymity_patterns'))
                                                                          else " (no .anonymity_patterns: names not checked)"))
        for h in hits[:40]:
            print("  ", h)
        failed |= bool(hits)
    if a.pdf:
        pages = pdf_pages(a.pdf)
        print(f"pdf: {pages} pages against a budget of {a.limit} (references and appendices usually sit outside it)")
        failed |= pages > a.limit
    if a.refs and a.paper:
        failed |= subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_refs.py"), a.paper]).returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
