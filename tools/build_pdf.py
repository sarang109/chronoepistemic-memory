"""Render BLUEPRINT.md to BLUEPRINT.html and BLUEPRINT.pdf with no third-party
Python packages: a small Markdown subset converter + headless Chrome.

Usage: python3 tools/build_pdf.py [input.md]
"""
import html
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Charter", "Georgia", "Times New Roman", serif; font-size: 10.4pt; line-height: 1.45; color: #1b1b1b; }
h1 { font-size: 21pt; margin: 0 0 4pt; line-height: 1.15; }
h2 { font-size: 14.5pt; margin: 20pt 0 6pt; border-bottom: 1px solid #bbb; padding-bottom: 3pt; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; page-break-after: avoid; }
h4 { font-size: 10.8pt; margin: 10pt 0 3pt; page-break-after: avoid; }
p { margin: 5pt 0; text-align: justify; }
code { font-family: "SF Mono", "Menlo", "Consolas", monospace; font-size: 8.6pt; background: #f3f3f3; padding: 0 2px; border-radius: 2px; }
pre { font-family: "SF Mono", "Menlo", "Consolas", monospace; font-size: 7.9pt; line-height: 1.32; background: #f6f6f6; border: 1px solid #e0e0e0;
      padding: 6pt 8pt; white-space: pre-wrap; word-break: break-word; page-break-inside: avoid; border-radius: 3px; }
pre code { background: none; padding: 0; font-size: inherit; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 8.4pt; page-break-inside: auto; }
th, td { border: 1px solid #cfcfcf; padding: 2.5pt 4pt; vertical-align: top; text-align: left; }
th { background: #eef1f5; }
tr { page-break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #8aa; background: #f7fafa; color: #333; }
hr { border: none; border-top: 1px solid #ccc; margin: 12pt 0; }
ul, ol { margin: 4pt 0 4pt 18pt; padding: 0; }
li { margin: 2pt 0; }
a { color: #1a4f8a; text-decoration: none; }
"""


def inline(text: str) -> str:
    codes = []

    def stash(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = text.replace("\\|", "|")
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)


def split_row(line: str):
    line = line.strip().strip("|")
    cells = re.split(r"(?<!\\)\|", line)
    return [c.strip() for c in cells]


def convert(md: str) -> str:
    lines = md.split("\n")
    out, i = [], 0
    para = []

    def flush_para():
        if para:
            buf = []
            for k, l in enumerate(para):
                if k and para[k - 1].rstrip().endswith("**") and l.startswith("**"):
                    buf.append("<br>")
                buf.append(inline(l.strip()))
            out.append("<p>" + " ".join(buf).replace(" <br> ", "<br>") + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush_para()
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            flush_para()
            lvl = len(m.group(1))
            hid = re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", m.group(2)).lower()).strip("-")[:60]
            out.append(f"<h{lvl} id='{hid}'>{inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if re.match(r"^\s*---+\s*$", line):
            flush_para(); out.append("<hr>"); i += 1; continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?\s*$", lines[i + 1]):
            flush_para()
            head = split_row(line)
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(split_row(lines[j])); j += 1
            t = ["<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"]
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            out.append("".join(t) + "</tbody></table>")
            i = j
            continue
        if line.startswith(">"):
            flush_para()
            j, buf = i, []
            while j < len(lines) and lines[j].startswith(">"):
                buf.append(lines[j].lstrip("> ").strip()); j += 1
            out.append("<blockquote>" + inline(" ".join(buf)) + "</blockquote>")
            i = j
            continue
        if re.match(r"^\s*([-*]|\d+\.)\s+", line):
            flush_para()
            stack = []  # (indent, tag)
            j = i
            html_parts = []
            while j < len(lines) and (re.match(r"^\s*([-*]|\d+\.)\s+", lines[j]) or
                                      (lines[j].startswith("   ") and lines[j].strip() and stack)):
                l = lines[j]
                mm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", l)
                if not mm:  # continuation line of previous item
                    html_parts[-1] = html_parts[-1][:-5] + " " + inline(l.strip()) + "</li>"
                    j += 1
                    continue
                ind, mark, body = len(mm.group(1)), mm.group(2), mm.group(3)
                tag = "ol" if mark[0].isdigit() else "ul"
                while stack and ind < stack[-1][0]:
                    html_parts.append(f"</{stack.pop()[1]}>")
                if not stack or ind > stack[-1][0]:
                    stack.append((ind, tag)); html_parts.append(f"<{tag}>")
                html_parts.append(f"<li>{inline(body)}</li>")
                j += 1
            while stack:
                html_parts.append(f"</{stack.pop()[1]}>")
            # nest: move inner lists inside the preceding <li>
            s = "".join(html_parts)
            s = re.sub(r"</li><(ul|ol)>", r"<\1>", s)
            s = re.sub(r"</(ul|ol)>(?=<li>|</ul>|</ol>)", r"</\1></li>", s)
            out.append(s)
            i = j
            continue
        if not line.strip():
            flush_para(); i += 1; continue
        para.append(line)
        i += 1
    flush_para()
    return "\n".join(out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "BLUEPRINT.md")
    base = os.path.splitext(src)[0]
    md = open(src, encoding="utf-8").read()
    title = re.search(r"^#\s+(.*)$", md, re.M).group(1)
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
           f"<style>{CSS}</style></head><body>{convert(md)}</body></html>")
    with open(base + ".html", "w", encoding="utf-8") as fh:
        fh.write(doc)
    chrome = next((c for c in CHROME_CANDIDATES if os.path.exists(c)), None)
    if not chrome:
        sys.exit("No Chrome/Chromium/Edge found; open the .html and print to PDF manually.")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={base}.pdf", "file://" + os.path.abspath(base + ".html")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    print("wrote", base + ".html", "and", base + ".pdf")


if __name__ == "__main__":
    main()
