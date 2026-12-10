"""Check that every arXiv id cited in a Markdown file exists and has the cited title.

  python tools/check_refs.py PATH.md

Only arXiv ids are sent over the network.  Exits 1 on a missing id or a title
that does not match the line that cites it.
"""
from __future__ import annotations

import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence

ID = re.compile(r"arXiv[:\s]\s*(\d{4}\.\d{4,5})", re.I)
ATOM = "{http://www.w3.org/2005/Atom}"
API = "https://export.arxiv.org/api/query"


def cited(markdown: str) -> list[tuple[str, str]]:
    """(id, citing line) for each id on a reference-list line."""
    return [(ident, line) for line in markdown.splitlines() if line.lstrip().startswith("- ")
            for ident in ID.findall(line)]


def parse_titles(atom: bytes) -> dict[str, str]:
    titles = {}
    for entry in ET.fromstring(atom).iter(f"{ATOM}entry"):
        ident = re.search(r"abs/(\d{4}\.\d{4,5})", entry.findtext(f"{ATOM}id", ""))
        if ident:
            titles[ident.group(1)] = " ".join(entry.findtext(f"{ATOM}title", "").split())
    return titles


def fetch_titles(ids: Sequence[str]) -> dict[str, str]:
    query = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "reference-check/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return parse_titles(response.read())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def matches(title: str, line: str, overlap: float) -> bool:
    """Reference lists often give only the part before or after the colon."""
    said = _words(line)
    parts = [_words(part) for part in [title, *re.split(r"[:?]\s+", title)]]
    return any(words and len(words & said) >= overlap * len(words) for words in parts)


def check(markdown: str, titles_for: Callable[[Sequence[str]], dict[str, str]] = fetch_titles,
          overlap: float = 0.75) -> list[str]:
    references = cited(markdown)
    if not references:
        return []
    titles = titles_for(sorted({ident for ident, _ in references}))
    problems = []
    for ident, line in references:
        title = titles.get(ident)
        if title is None:
            problems.append(f"{ident}: not found on arXiv")
        elif not matches(title, line, overlap):
            problems.append(f"{ident}: arXiv title is {title!r}")
    return problems


def main(argv=None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if len(paths) != 1:
        print("usage: check_refs.py PATH.md", file=sys.stderr)
        return 2
    with open(paths[0], encoding="utf-8") as fh:
        text = fh.read()
    problems = check(text)
    print("\n".join(problems) or f"{len({i for i, _ in cited(text)})} arXiv references match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
