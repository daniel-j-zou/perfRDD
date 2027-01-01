#!/usr/bin/env python3
"""Local status page for the PerfRDD project.

Reads the tracked project files (the paper, the task board, the changelog, the research
log and the scope file) and writes one self-contained page, ``PerfRDD/dashboard.html``.
A small server on this computer serves that page, so its Refresh button can run this
script again. Standard library only.

    python code/tools/dashboard.py start    # start the server if needed, rebuild the page
    python code/tools/dashboard.py build    # fetch both repositories, rebuild, exit
    python code/tools/dashboard.py serve    # run the server in the foreground
    python code/tools/dashboard.py stop     # stop the server
    python code/tools/dashboard.py --brief  # print a short Markdown session brief, exit

Page: http://127.0.0.1:8780/

What it touches: it runs ``git fetch`` in ``manuscript/`` and ``code/``, and compiles a
copy of the paper in ``_build/dashboard/tex``. It never changes a checkout. Manuscript files
are read from ``origin/master``, not from the files on disk. It commits and pushes only when
the author adds, finishes, removes or restores a task with the buttons on the page, and then
only ``TODO.md`` and ``CHANGELOG.md`` of the manuscript repository.

Every number is counted from a source file at build time. If a section the script looks
for is missing, the page says so instead of showing zero.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import html
import io
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = pathlib.Path(__file__).resolve()
ROOT = SCRIPT.parents[2]  # PerfRDD/
CODE = ROOT / "code"
MANUSCRIPT = ROOT / "manuscript"
PAGE = ROOT / "dashboard.html"
CATALOG = ROOT / "data_sources.html"  # written by tools/data_catalog.py
TESTS = CODE / "tools" / "data_tests.py"  # history and tests of the data page
BUILD = ROOT / "_build" / "dashboard"
TEX = BUILD / "tex"
HOST, PORT = "127.0.0.1", 8780
URL = f"http://{HOST}:{PORT}/"
APP = "perfrdd-dashboard"
VERSION = hashlib.sha1(SCRIPT.read_bytes()).hexdigest()[:12]

PAPER = "differing_slopes.tex"
SUPPLEMENT = "differing_slopes_supplement.tex"
DOCUMENTS = [(PAPER, "Main paper"), (SUPPLEMENT, "Supplement")]
TEX_INPUTS = [PAPER, SUPPLEMENT, "ds_preamble.tex", "ds_macros.tex",
              "references.bib", "figures", "prelim/biometrika.bst"]
# The paper and the supplement read each other's .aux file. The repository's latexmkrc handles
# that by having latexmk call itself; here -norc and a fixed order do, so it cannot loop.
COMPILE_ORDER = [PAPER, SUPPLEMENT, PAPER]
LENGTHS = "briefs/section_lengths.json"  # where the sections of the two prior papers start
PAGE_LIMIT = 30      # JRSS-B asks for under 30 pages (PROJECT_SCOPE.md, "Goal")
REVIEW_DAYS = 7      # drift check: the scope review is stale after 7 days
ACTIVITY_DAYS = 7
HISTORY_DAYS = 60
# Finished work left out of "Last 7 days": entries up to this date whose title matches.
FINISHED = ("2026-12-16", r"referee|reviewer report|response letter")
# Side projects: the name used in TODO.md, "Side projects: current status", and the words that
# tie log entries and dataset tasks to the project.
THIS_PAPER = "Main paper"
READING = "Reading list"  # the section of TODO.md with the papers to read, in ### groups
PROJECTS = [
    ("Multiple scores", r"two-score|multi-?rule|threshold-rule|multiple scores|hmda|us_tracts|Arizona A-F|DEMRE 2024"),
    ("Binary Y", r"\bbinary\b|VLBW|birth.weight|GLM note|chile_cae|DEMRE files|oncotype"),
    ("Treatment intensities", r"\bdose|treatment intensit|\bUI\b|unemployment|placebo tests|SNF VBP"),
    ("Online", r"\bonline (student|threshold|regret)|adaptive.retrieval"),
]

ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND="ssh -o BatchMode=yes",
           PATH=os.pathsep.join([os.environ.get("PATH", ""), "/usr/local/bin",
                                 "/opt/homebrew/bin", "/Library/TeX/texbin", "/usr/bin", "/bin"]))


# ---------------------------------------------------------------- sources

def run(args, cwd=None, timeout=30, binary=False, data=None, env=None):
    """Return (ok, stdout). Never raises. On a timeout, stops the command and all it started."""
    try:
        p = subprocess.Popen(args, cwd=cwd, env=dict(ENV, **(env or {})), stdout=subprocess.PIPE,
                             stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False, b"" if binary else ""
    try:
        out, _ = p.communicate(data, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)  # p.pid is also its group: start_new_session
        p.communicate()
        return False, b"" if binary else ""
    return p.returncode == 0, out if binary else out.decode("utf-8", "replace").strip()


def git(repo, *args, **kw):
    return run(["git", "-C", str(repo), *args], **kw)


def paper_file(name, rev="origin/master"):
    ok, text = git(MANUSCRIPT, "show", f"{rev}:{name}")
    return text if ok else ""


def code_file(name):
    try:
        return (CODE / name).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def fetch_all():
    """Fetch both repositories; return the names of those that could not be reached."""
    failed = []
    for repo, name in ((MANUSCRIPT, "Overleaf"), (CODE, "GitHub")):
        if not git(repo, "fetch", "--quiet", "origin", timeout=45)[0]:
            failed.append(name)
    return failed


def count(repo, revs):
    ok, out = git(repo, "rev-list", "--count", revs)
    return int(out) if ok and out.isdigit() else None


# ---------------------------------------------------------------- text helpers

SYMBOLS = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "eta": "η",
           "theta": "θ", "lambda": "λ", "nu": "ν", "xi": "ξ", "rho": "ρ", "sigma": "σ",
           "tau": "τ", "phi": "φ", "psi": "ψ", "kappa": "κ", "Phi": "Φ", "perp": "⊥",
           "ll": "≪", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "times": "×", "to": "→",
           "mid": "|", "infty": "∞", "cdot": "·", "circ": "°", "in": "∈", "top": "ᵀ", "min": "min", "max": "max", "Q": "Q", "ind": "1"}


LABELS = {}  # LaTeX label -> printed number, from the compiled paper


def read_labels():
    for name, _ in DOCUMENTS[:2]:
        try:
            aux = (TEX / name.replace(".tex", ".aux")).read_text(errors="replace")
        except OSError:
            continue
        LABELS.update(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^{}]*)\}", aux))


def plain(text):
    """Turn light LaTeX and whitespace into readable plain text (for titles and notes)."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\\(?:eq)?ref\{([^}]*)\}", lambda m: LABELS.get(m[1]) or "?", text)
    text = re.sub(r"\\\(|\\\)|(?<!\\)\$", "", text)
    text = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", lambda m: SYMBOLS.get(m[1], m[0]), text)
    text = re.sub(r"\\(?:texttt|emph|textit|textbf|mathbb|mathcal|mathrm|hat|tilde|bar|E|Pp)"
                  r"(?![A-Za-z])", lambda m: {r"\E": "E", r"\Pp": "P"}.get(m[0], ""), text)
    text = text.replace("{,}", ",").replace("---", ", ").replace("--", "-")
    text = text.replace("``", '"').replace("''", '"').replace("~", " ").replace("\\$", "$")
    return re.sub(r"[{}]", "", text).strip()


def esc(text):
    return html.escape(str(text), quote=True)


def rich(text):
    """Escape, then render `code` and **bold** from the Markdown sources."""
    out = esc(plain(text))
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)


LINK = re.compile(r"\[([^\]]+)\]\((https://[^)\s]+)\)")  # a ) inside the address is written %29


def linked(text):
    """Like rich(), and Markdown links to https addresses become links."""
    out, at = "", 0
    for m in LINK.finditer(text):
        before = text[at:m.start()]
        out += rich(before) + (" " if before.endswith(" ") else "")
        out += f'<a href="{esc(m[2])}" target="_blank" rel="noopener">{esc(plain(m[1]))}</a>'
        at = m.end()
    rest = text[at:]
    return out + (" " if at and rest.startswith(" ") else "") + rich(rest)


def shorten(text, limit=120):
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:(") + "…"


def nice_date(value):
    d = value if isinstance(value, dt.date) else dt.date.fromisoformat(value)
    return f"{d:%b} {d.day}"


def plural(n, word, words=None):
    return f"{n} {word if n == 1 else (words or word + 's')}"


# ---------------------------------------------------------------- parsers

def uncommented(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


CHECK = re.compile(r"\[Check(?::[^\]]*)?\]")  # [Check], or [Check: a note], such as [Check: Consider Delete. ...]


def count_checks(tex):
    return len(CHECK.findall(uncommented(tex)))


def has_notes(tex):
    """Whether any mark carries a note, which is printed in the PDF and adds to its length."""
    return any(mark != "[Check]" for mark in CHECK.findall(uncommented(tex)))


def checks_by_section(tex):
    """[(title, number of [Check] marks)] in the paper's order."""
    parts = re.split(r"^\\section(\*?)\{(.+)\}", uncommented(tex), flags=re.M)
    rows, number = [("Abstract and front matter", len(CHECK.findall(parts[0])))], 0
    for star, title, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        if star:
            label = plain(title)
        else:
            number += 1
            label = f"{number}. {plain(title)}"
        rows.append((label, len(CHECK.findall(body))))
    return rows


def bracket_notes(tex):
    """The author's own [Note: ...] and [Need ...] remarks in the paper, brackets balanced."""
    text, notes = uncommented(tex), []
    for m in re.finditer(r"\[(?:Note|Need|TODO)\b", text):
        depth, end = 0, m.start()
        for end in range(m.start(), min(len(text), m.start() + 1500)):
            depth += {"[": 1, "]": -1}.get(text[end], 0)
            if depth == 0:
                break
        notes.append(plain(text[m.start() + 1:end]))
    return notes


def parse_board(text):
    """Checkbox items of TODO.md as a flat list; each item knows its parent and children."""
    items, stack, section = [], [], ""
    for at, line in enumerate(text.split("\n")):
        if re.match(r"#{1,2} ", line):
            section, stack = line.lstrip("# ").strip(), []
            continue
        m = re.match(r"(\s*)- \[([ xX])\] (.*)", line)
        if m:
            indent = len(m[1])
            while stack and stack[-1]["indent"] >= indent:
                stack.pop()
            item = {"indent": indent, "done": m[2] != " ", "lines": [m[3]], "section": section, "at": at,
                    "parent": stack[-1] if stack else None, "children": []}
            if stack:
                stack[-1]["children"].append(item)
            items.append(item)
            stack.append(item)
        elif stack and (not line.strip() or line.startswith(" ")):
            stack[-1]["lines"].append(line.strip())
        else:
            stack = []
    for item in items:
        body = " ".join(item["lines"]).strip()
        item["key"] = hashlib.sha1(body.encode()).hexdigest()[:12]
        bold = re.match(r"\*\*(.+?)\*\*\s*", body)
        if bold:
            item["title"], item["text"] = bold[1].rstrip("."), body[bold.end():].lstrip("—- ")
        else:
            first = re.split(r"(?<=[a-z)\]])\. ", body)[0]
            clause = first.split(": ")[0]
            item["title"] = shorten(clause if len(clause) >= 30 else first)
            item["text"] = "" if plain(body).rstrip(".") == plain(item["title"]).rstrip(".") else body
        tag = re.match(r"_\(owner: \w+ · for: ([^·)]+) · added [\d-]+\)_(?: — )?", item["text"])
        item["project"] = tag[1] if tag else ""
        item["text"] = item["text"][tag.end():] if tag else item["text"]
        owner = re.search(r"owner:\s*([^·,)\n]+)", body)
        item["owner"] = owner[1].strip() if owner else ""
        dates = re.findall(r"\b20\d\d-\d\d-\d\d\b", " ".join([item["section"], body]))
        item["date"] = max(dates) if dates else ""
        head = item["section"] + " " + item["title"] + " " + body[:200]
        if item["section"] == READING:
            item["group"] = "reading"
        elif item["project"]:
            item["group"] = "paper" if item["project"] == THIS_PAPER else "side"
        elif re.search(r"prelim", item["section"] + item["title"], re.I) or "prelim/prelim.tex" in head:
            item["group"] = "old"
        elif re.match(r"(Dataset search|Standing items)", item["section"]):
            item["group"] = "side"
        else:
            item["group"] = "paper"
        item["for_author"] = bool(re.match(r"Author\b", item["title"])
                                  or "author" in item["owner"].lower()
                                  or re.search(r"await(s|ing) the author|for the authors to", body))
    return items


def parse_projects(text):
    """{name: (date, status)} from `- **Name** _(status YYYY-MM-DD)_ — text` lines of TODO.md."""
    part = re.search(r"^## Side projects: current status\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return {m[1]: (m[2], re.sub(r"\s+", " ", m[3]).strip()) for m in re.finditer(
        r"^- \*\*(.+?)\*\* _\(status (20\d\d-\d\d-\d\d)\)_ [-–—]+ (.+?)(?=^- |^\s*$|\Z)",
        part[1] if part else "", re.M | re.S)}


def parse_entries(text, kind):
    """Dated `## YYYY-MM-DD - title (Claude)` headings of the log or the changelog."""
    out = []
    for m in re.finditer(r"^## (20\d\d-\d\d-\d\d)\s+[-–—]+\s+(.+)$", text, flags=re.M):
        out.append({"date": m[1], "kind": kind,
                    "title": re.sub(r"\s*\((?:Claude|Codex)[^)]*\)\s*$", "", m[2])})
    return out


def parse_priorities(text):
    """(review date, [priorities]) from the newest "Weekly scope review" log entry."""
    entry = re.search(r"^## (20\d\d-\d\d-\d\d) [-–—]+ Weekly scope review.*?(?=^## |\Z)", text, re.M | re.S)
    found = entry and re.search(r"\*\*Priorities (?:for the|this) week[^*]*\*\*[^:\n]*[:.]?\s*(.+?)(?:\n\s*\n|\Z)",
                                entry[0], re.S)
    if not found:
        return None, []
    listed = re.split(r"^(?:- |\d+\. )", found[1], flags=re.M)
    parts = listed[1:] if len(listed) > 1 else found[1].split(";")
    return entry[1], [p.strip().rstrip(".") for p in parts if p.strip()]


def parse_scope(text):
    def find(label):
        m = re.search(re.escape(label) + r"\D{0,60}?(20\d\d-\d\d-\d\d)", text)
        return m[1] if m else None
    q = re.search(r"^## Open questions for the author\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return {"reviewed": find("Last reviewed with the author"),
            "covers": find("Covers decisions up to"),
            "questions": re.sub(r"\s+", " ", q[1]).strip() if q else None}


# ---------------------------------------------------------------- history and compilation

def load_cache():
    try:
        return json.loads((BUILD / "cache.json").read_text())
    except (OSError, ValueError):
        return {}


def check_history(name, today, cache):
    """End-of-day [Check] counts of one document, from the first day that has any."""
    counts, points = cache.setdefault("checks", {}).setdefault(name, {}), []
    for back in range(HISTORY_DAYS, -1, -1):
        day = today - dt.timedelta(days=back)
        ok, rev = git(MANUSCRIPT, "rev-list", "-1", "--first-parent",
                      f"--before={day.isoformat()} 23:59:59", "origin/master")
        if not ok or not rev:
            continue
        if rev not in counts:
            counts[rev] = count_checks(paper_file(name, rev))
        if counts[rev] or points:
            points.append((day, counts[rev]))
    return points


def compile_paper(cache):
    """Compile origin/master if any input changed. Returns {file: {pages, undefined, ok}}."""
    ok, tree = git(MANUSCRIPT, "ls-tree", "-r", "origin/master", "--", *TEX_INPUTS)
    key = hashlib.sha1(tree.encode()).hexdigest() if ok else ""
    old = cache.get("compiled", {})
    if not key or (old.get("key") == key and all((TEX / d.replace(".tex", ".pdf")).exists()
                                                 for d, _ in DOCUMENTS if old["docs"].get(d, {}).get("pages"))):
        return old.get("docs", {})
    present = [p for p in TEX_INPUTS if git(MANUSCRIPT, "cat-file", "-e", f"origin/master:{p}")[0]]
    ok, archive = git(MANUSCRIPT, "archive", "origin/master", *present, binary=True, timeout=60)
    if not ok or not shutil.which("latexmk", path=ENV["PATH"]):
        return old.get("docs", {})
    TEX.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(TEX)
    docs = {}
    for name in COMPILE_ORDER:
        if name not in present:
            continue
        built, _out = run(["latexmk", "-norc", "-pdf", "-interaction=nonstopmode", name], cwd=TEX, timeout=120)
        try:
            log = (TEX / name.replace(".tex", ".log")).read_text(errors="replace")
        except OSError:
            log = ""
        pages = re.search(r"Output written on .*?\((\d+)\s+pages?", log.replace("\n", ""))
        docs[name] = {"ok": built, "pages": int(pages[1]) if pages else None,
                      "undefined": len(set(re.findall(
                          r"(?:Reference|Citation) [`']([^']+)' .{0,40}?undefined", log)))}
    cache["compiled"] = {"key": key, "docs": docs}
    return docs


def section_lengths(sections, end, top, bottom):
    """[(number, title, pages)]. A section starts at (page, y) and runs to the next one."""
    at = [page + min(max((y - top) / (bottom - top), 0), 1) for *_, page, y in sections]
    at.append(end[0] + min(max((end[1] - top) / (bottom - top), 0), 1))
    return [(s[0], s[1], after - before) for s, before, after in zip(sections, at, at[1:])]


def our_section_lengths(paper):
    """The same for the numbered sections of the compiled paper, or None if they cannot be found."""
    pdf = TEX / PAPER.replace(".tex", ".pdf")
    try:
        aux = pdf.with_suffix(".aux").read_text(errors="replace")
    except OSError:
        return None
    toc = re.findall(r"\\contentsline \{section\}\{\\numberline \{(\d+)\}(.+?)\}\{(\d+)\}\{section", aux)
    ok, boxes = run(["pdftotext", "-bbox-layout", str(pdf), "-"])
    closing = re.search(r"^\\section\*\{(.+)\}", re.split(r"^\\section\{", uncommented(paper), flags=re.M)[-1], re.M)
    if not (toc and ok and closing):
        return None
    pages = []  # for each page, its lines as (top, bottom, text), without the page number
    for page in boxes.split("<page ")[1:]:
        lines = [(float(a), float(b), html.unescape(" ".join(re.findall(r">([^<]*)</word>", words)))) for a, b, words in
                 re.findall(r'<line xMin="[\d.]+" yMin="([\d.]+)" xMax="[\d.]+" yMax="([\d.]+)">(.*?)</line>', page, re.S)]
        pages.append([line for line in lines if not re.fullmatch(r"\d+", line[2])])

    def heading(title, first, last):
        """(page, y) of a heading: of the lines that start its title, the one in the largest type."""
        found = [(b - a, -p, a) for p in range(first, min(last, len(pages)) + 1) for a, b, text in pages[p - 1]
                 for text in [re.sub(r"^\d+\s+", "", text)]
                 if text == title or len(text) > 12 and title.startswith(text)]
        return (-max(found)[1], max(found)[2]) if found else None
    starts = [heading(plain(title), int(page), int(page)) for _, title, page in toc]
    end = heading(plain(closing[1]), int(toc[-1][2]), len(pages))
    full = [lines for lines in pages if lines]
    if not end or None in starts:
        return None
    top = min(line[0] for lines in full for line in lines)
    bottom = sorted(max(line[1] for line in lines) for lines in full)[len(full) // 2]
    return section_lengths([(n, plain(title), *at) for (n, title, _), at in zip(toc, starts)], end, top, bottom)


# ---------------------------------------------------------------- page pieces

def missing(what):
    return f'<p class="missing">{esc(what)} The file’s format may have changed.</p>'


def item_html(item, show_children=True, skip=()):
    """One line for a task; its text and its open parts are inside the click-to-open details."""
    meta = [nice_date(item["date"])] if item["date"] else []
    kids = [c for c in item["children"] if not c["done"] and c not in skip] if show_children else []
    done, parts = sum(c["done"] for c in item["children"]), len(item["children"])
    if show_children and parts:
        meta.append(f"{done} of {parts} parts done" if done < parts else "all parts done, could be closed")
    title = rich(item["title"]) + (f'<span class="meta">{esc(" · ".join(meta))}</span>' if meta else "")
    inner = f'<div class="detail">{rich(item["text"])}</div>' if item["text"] else ""
    parts = len(open_parts(item))
    also = f'<span class="meta">also closes its {plural(parts, "open part")}</span>' if parts else ""
    inner += (f'<div class="acts" data-key="{item["key"]}"><button type="button" class="small" data-do="done">Mark done</button>'
              f'<button type="button" class="small" data-do="remove">Remove</button>{also}</div>')
    if kids:
        inner += "<ul>" + "".join(item_html(c, skip=skip) for c in kids) + "</ul>"
    return f"<li><details><summary>{title}</summary>{inner}</details></li>"


def open_parts(item):
    return [x for c in item["children"] for x in ([] if c["done"] else [c]) + open_parts(c)]


def reading_html(todo, items):
    """The papers still to read, under the ### groups of the reading list."""
    lines = todo.split("\n")
    groups = {}
    for i in items:
        at = next((k for k in range(i["at"], -1, -1) if lines[k].startswith("#")), 0)
        groups.setdefault(lines[at].lstrip("# "), []).append(i)
    out = ""
    for name, papers in groups.items():
        out += f'<h3>{esc(name)}</h3><ul class="tasks">'
        for i in papers:
            link = LINK.match(i["text"])
            rest = i["text"][link.end():].lstrip(",. ") if link else i["text"]
            out += (f'<li><details><summary><b>{rich(i["title"])}</b> {linked(link[0]) if link else ""}</summary>'
                    f'<div class="detail">{linked(rest)}</div><div class="acts" data-key="{i["key"]}">'
                    '<button type="button" class="small" data-do="done">Mark read</button>'
                    '<button type="button" class="small" data-do="remove">Remove</button></div></details></li>')
        out += "</ul>"
    return out


def line_chart(points):
    """End-of-day counts as a line, with a hover readout and a table twin."""
    w, h, left, right, top, bottom = 560, 190, 34, 44, 14, 26
    top_value = max(v for _, v in points)
    ymax = max(10, -(-top_value // 20) * 20)
    n = len(points)

    def x(i):
        return left + (w - left - right) * (i / (n - 1) if n > 1 else 0.5)

    def y(v):
        return top + (h - top - bottom) * (1 - v / ymax)
    grid = "".join(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                   f'<text class="tick" x="{left - 7}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>'
                   for t in (0, ymax / 2, ymax))
    step = max(1, -(-n // 6))
    ticks = "".join(f'<text class="tick" x="{x(i):.1f}" y="{h - 7}" text-anchor="middle">{nice_date(points[i][0])}</text>'
                    for i in range(n - 1, -1, -step))
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(points))
    hits = "".join(f'<rect class="hit" tabindex="0" x="{x(i) - (w / n) / 2:.1f}" y="0" width="{w / n:.1f}" height="{h}" '
                   f'data-x="{x(i):.1f}" data-y="{y(v):.1f}" data-tip="{nice_date(d)}: {v} left"/>'
                   for i, (d, v) in enumerate(points))
    last = points[-1][1]
    table = "".join(f"<tr><td>{nice_date(d)}</td><td>{v}</td></tr>" for d, v in reversed(points))
    return (f'<figure class="chart"><svg viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="Main-paper paragraphs left to check, {points[0][1]} on {nice_date(points[0][0])}, {last} now">'
            f'{grid}{ticks}<path class="line" d="{path}"/>'
            f'<circle class="dot" cx="{x(n - 1):.1f}" cy="{y(last):.1f}" r="4"/>'
            f'<text class="value" x="{x(n - 1) + 10:.1f}" y="{y(last) + 4:.1f}">{last}</text>'
            f'<g class="cursor" hidden><line y1="{top}" y2="{h - bottom}"/><circle r="4"/></g>{hits}</svg>'
            f'<div class="tip" hidden></div></figure>'
            f'<details class="table"><summary>Show as a table</summary><table><tr><th>Day</th>'
            f'<th>Left</th></tr>{table}</table></details>')


def bars(rows):
    top = max([v for _, v in rows] + [1])
    body = "".join(f'<tr><th scope="row">{esc(label)}</th><td><span class="bar" '
                   f'style="width:{100 * v / top:.1f}%"></span></td><td class="num">{v}</td></tr>'
                   for label, v in rows)
    return f'<table class="bars">{body}</table>'


def lengths_table(name, note, rows, leave_out=None):
    """Pages and shares of the numbered sections; `leave_out` adds shares without that section."""
    total = sum(pages for *_, pages in rows)
    rest = sum(pages for n, _, pages in rows if n != leave_out)

    def line(tag, label, *cells):
        return f'<tr><th scope="{tag}">{esc(label)}</th>' + "".join(f"<td>{esc(c)}</td>" for c in cells) + "</tr>"

    def share(pages, of):
        return f"{100 * pages / of:.0f}%"
    head = ["Pages", "Share"] + ([f"Without §{leave_out}"] if leave_out else [])
    body = "".join(line("row", f"{n}. {title}", f"{pages:.1f}", share(pages, total),
                        *([share(pages, rest) if n != leave_out else "–"] if leave_out else []))
                   for n, title, pages in rows)
    foot = line("row", "Main text", f"{total:.1f}", "", *([""] if leave_out else []))
    return (f'<div{" class=wide" if leave_out else ""}><h3>{esc(name)}</h3><p class="sub">{esc(note)}</p><table class="lengths"><thead><tr><th scope="col">Section</th>'
            + "".join(f'<th scope="col">{esc(h)}</th>' for h in head)
            + f"</tr></thead><tbody>{body}</tbody><tfoot>{foot}</tfoot></table></div>")


def lengths_html(paper, pages):
    ours = our_section_lengths(paper) if paper else None
    noted = " The notes inside the marks count in these lengths." if paper and has_notes(paper) else ""
    out = lengths_table("Our paper", f"{plural(pages, 'page')}, double-spaced. Proofs are in the supplement.{noted}", ours) if ours and pages else (
        "<div><h3>Our paper</h3>" + missing("The section headings could not be found in the compiled paper.") + "</div>")
    try:
        for p in json.loads(code_file(LENGTHS))["papers"]:
            out += lengths_table(p["name"], f"{plural(p['pages'], 'page')}. {p['note']}",
                                 section_lengths(p["sections"], p["end"], p["top"], p["bottom"]), p.get("leave_out"))
    except (ValueError, KeyError, TypeError):
        out += missing(f"The two prior papers could not be read from {LENGTHS}.")
    return f'<div class="papers">{out}</div>'


def status_row(state, label, text):
    icon = {"good": "✓", "warning": "!", "unknown": "?", "note": "–"}[state]
    return (f'<tr><td><span class="icon {state}" aria-hidden="true">{icon}</span></td>'
            f'<th scope="row">{esc(label)}</th><td>{text}</td></tr>')


def build(fetch=True):
    """Collect everything and write the page. One build at a time, across processes."""
    BUILD.mkdir(parents=True, exist_ok=True)
    with open(BUILD / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        failed = fetch_all() if fetch else []
        page = render(failed)
        tmp = PAGE.with_suffix(".tmp")
        tmp.write_text(page, encoding="utf-8")
        tmp.replace(PAGE)
    return failed


def render(failed):
    now = dt.datetime.now().astimezone()
    today, cache = now.date(), load_cache()
    docs = compile_paper(cache)
    read_labels()
    paper, supplement = paper_file(PAPER), paper_file(SUPPLEMENT)
    todo = paper_file("TODO.md")
    board = parse_board(todo)
    log_text = code_file("RESEARCH_LOG.md")
    log, (week_of, priorities) = parse_entries(log_text, "Research log"), parse_priorities(log_text)
    changes = parse_entries(paper_file("CHANGELOG.md"), "Paper")
    scope = parse_scope(code_file("PROJECT_SCOPE.md"))
    cache["checks"] = {k: v for k, v in cache.get("checks", {}).items() if isinstance(v, dict)}
    history, history_sup = (check_history(name, today, cache) for name in (PAPER, SUPPLEMENT))
    (BUILD / "cache.json").write_text(json.dumps(cache))

    open_items = [i for i in board if not i["done"]]
    # An open part of a finished item still has to be listed.
    tops = [i for i in open_items if i["parent"] is None or i["parent"]["done"]]

    # Remaining tasks for this paper: the week's priorities, the author's, then Claude's
    paper_notes = bracket_notes(paper)
    mine = [i for i in open_items if i["for_author"] and i["group"] == "paper"]
    newest = dict(key=lambda i: i["date"], reverse=True)
    ours = sorted((i for i in tops if i["group"] == "paper" and i not in mine), **newest)
    old = sorted((i for i in tops if i["group"] == "old"), **newest)
    questions = scope["questions"]
    has_question = bool(questions) and not re.match(r"None\b", questions)
    yours = ([f"<li class='flat'><b>Scope question.</b> {rich(questions)}</li>"] if has_question else [])
    yours += [item_html(i, show_children=False) for i in sorted(mine, **newest)]
    yours += [f"<li class='flat'><b>Your note in the paper.</b> {esc(re.sub(r'^Note: ', '', t))}</li>" for t in paper_notes]
    task_html = (f'<h3>This week <span class="meta">from the scope review of {nice_date(week_of)}</span></h3><ul>'
                 + "".join(f"<li>{rich(t[:1].upper() + t[1:])}</li>" for t in priorities) + "</ul>" if priorities else
                 missing("The newest weekly scope review in RESEARCH_LOG.md lists no priorities."))
    if board:
        task_html += (f'<h3>For you <span class="meta">{len(yours)}</span></h3><ul class="tasks">'
                      + ("".join(yours) or "<li>Nothing is waiting on you.</li>") + "</ul>"
                      f'<h3>For Claude <span class="meta">{len(ours)}</span></h3><ul class="tasks">'
                      + ("".join(item_html(i, skip=mine) for i in ours) or "<li>No open tasks.</li>") + "</ul>")
    else:
        task_html += missing("No tasks could be read from TODO.md.")
    if old:
        task_html += (f'<details class="more"><summary>From the prelim, may be out of date <span class="meta">{len(old)}</span>'
                      '</summary><ul class="tasks">' + "".join(item_html(i) for i in old) + "</ul></details>")

    # Papers to read
    papers = [i for i in board if i["group"] == "reading"]
    unread = [i for i in papers if not i["done"]]
    papers_html = (f'<p class="sub">{len(unread)} left. Click a title to open the paper, or the name to see why it matters.</p>'
                   + reading_html(todo, unread) if unread else "<p>You have read every paper on the list.</p>" if papers else
                   missing(f"No “{READING}” section was found in TODO.md."))

    # Side projects
    statuses, side = parse_projects(todo), [i for i in tops if i["group"] == "side"]
    project_html, listed = "", []
    for name, words in PROJECTS:
        date, status = statuses.get(name, (None, None))
        latest = next((e for e in log if re.search(words, e["title"], re.I)), None)
        theirs = [i for i in side if i not in listed and (i["project"] == name if i["project"] else
                                                          re.search(words, i["title"] + " " + i["text"], re.I))]
        listed += theirs
        project_html += f'<div class="project"><h3>{esc(name)}' + (
            f' <span class="meta">as of {nice_date(date)}</span></h3><p>{rich(status)}</p>' if status else
            "</h3>" + missing(f"No status line for “{name}” in TODO.md."))
        if latest and (not date or latest["date"] > date):
            project_html += (f'<p class="newer"><span class="icon warning" aria-hidden="true">!</span> Newer in the log, '
                             f'{nice_date(latest["date"])}: {rich(latest["title"])}</p>')
        if theirs:
            for_you = sum(i["for_author"] for i in theirs)
            project_html += (f'<details><summary>{plural(len(theirs), "open task")}'
                             + (f", {for_you} for you" if for_you else "") + '</summary><ul class="tasks">'
                             + "".join(item_html(i) for i in theirs) + "</ul></details>")
        project_html += "</div>"
    rest = [i for i in side if i not in listed]
    if rest:
        project_html += (f'<details class="more"><summary>Other ideas and datasets <span class="meta">{len(rest)}</span></summary>'
                         '<ul class="tasks">' + "".join(item_html(i) for i in rest) + "</ul></details>")

    # Paper review
    left, left_sup = count_checks(paper), count_checks(supplement)
    if paper:
        review_html = (line_chart(history) if len(history) > 1 else "") + bars(checks_by_section(paper))
    else:
        review_html = missing("The main paper could not be read from origin/master.")
    sections = sum(v for _, v in checks_by_section(paper)) if paper else 0
    mismatch = bool(paper) and not (left == sections == (history[-1][1] if history else 0))

    # Activity
    since = today - dt.timedelta(days=ACTIVITY_DAYS - 1)
    recent = [e for e in changes + log if e["date"] >= since.isoformat()
              and not (e["date"] <= FINISHED[0] and re.search(FINISHED[1], e["title"], re.I))]
    ok, dates = git(MANUSCRIPT, "log", "origin/master", f"--since={since.isoformat()} 00:00:00",
                    "--format=%cd", "--date=format-local:%Y-%m-%d", "--grep=^Update on Overleaf")
    saves = dates.split() if ok else []
    days = sorted({e["date"] for e in recent} | set(saves), reverse=True)
    activity_html = "".join(
        f'<h3>{nice_date(d)}</h3><ul class="activity">'
        + (f'<li><span class="kind">Overleaf</span><span>{plural(saves.count(d), "save")} from the editor</span></li>' if d in saves else "")
        + "".join(f'<li><span class="kind">{e["kind"]}</span><span>{rich(e["title"])}</span></li>' for e in recent if e["date"] == d)
        + "</ul>" for d in days) or "<p>No changes in the last 7 days.</p>"

    # Health
    health = []
    if scope["reviewed"]:
        age = (today - dt.date.fromisoformat(scope["reviewed"])).days
        health.append(status_row("good" if age <= REVIEW_DAYS else "warning", "Scope review",
                                 f"{nice_date(scope['reviewed'])}, {plural(age, 'day') + ' ago' if age else 'today'}"
                                 + (" (due every 7 days)" if age <= REVIEW_DAYS else ". Stale: run the weekly scope review.")))
    else:
        health.append(status_row("unknown", "Scope review", "No review date found in PROJECT_SCOPE.md"))
    if scope["covers"]:
        newer = [e for e in log if e["date"] > scope["covers"]]
        health.append(status_row("good" if not newer else "note", "Log since that review",
                                 f"{plural(len(newer), 'entry', 'entries')} not yet covered by the scope file"))
    for name, label in DOCUMENTS:
        d = docs.get(name)
        if not d or not d["pages"]:
            health.append(status_row("unknown", label, "No compiled PDF"))
            continue
        bad = [] if d["ok"] else ["LaTeX reported errors"]
        if d["undefined"]:
            bad.append(plural(d["undefined"], "undefined reference"))
        pdf = f"_build/dashboard/tex/{name.replace('.tex', '.pdf')}"
        health.append(status_row("warning" if bad else "good", label,
                                 f'<a href="{pdf}">{plural(d["pages"], "page")}</a>, '
                                 + (esc(", ".join(bad)) if bad else "compiles with no undefined references")))
    ahead, behind = count(CODE, "origin/main..HEAD"), count(CODE, "HEAD..origin/main")
    dirty = [l for l in git(CODE, "status", "--porcelain")[1].splitlines() if l.strip()]
    parts = [plural(ahead, "commit") + " not pushed"] if ahead else []
    parts += [plural(behind, "commit") + " behind GitHub"] if behind else []
    parts += [plural(len(dirty), "file") + " not committed"] if dirty else []
    health.append(status_row("warning" if parts else "good", "Code repository",
                             esc(", ".join(parts)) or "pushed and clean"))
    behind = count(MANUSCRIPT, "HEAD..origin/master")
    health.append(status_row("unknown" if behind is None else "note" if behind else "good", "Local manuscript copy",
                             "could not be compared with Overleaf" if behind is None else
                             f"{plural(behind, 'commit')} behind Overleaf; the next Claude session updates it"
                             if behind else "matches Overleaf"))

    main_pages = (docs.get(PAPER) or {}).get("pages")

    def trend(points):
        before = [v for d, v in points if d <= today - dt.timedelta(days=7)]
        if not before:
            return "no count from a week ago"
        change = points[-1][1] - before[-1]
        return "same as a week ago" if not change else f"{abs(change)} {'fewer' if change < 0 else 'more'} than a week ago"
    sup_pages = (docs.get(SUPPLEMENT) or {}).get("pages")

    def pdf_link(name, pages):
        return (f'<a href="_build/dashboard/tex/{name.replace(".tex", ".pdf")}">{plural(pages, "page")}</a>'
                if pages else "no PDF")
    hero_html = (
        f'<p class="hero"><span class="figure">{left if paper else "?"}</span> paragraphs left to check'
        f'<span class="meta">{trend(history)}</span></p>'
        f'<table class="facts"><tr><th scope="row">Length</th><td>{pdf_link(PAPER, main_pages)}{" with the notes in the marks" if paper and has_notes(paper) else ""}; JRSS-B asks for under {PAGE_LIMIT}</td></tr>'
        f'<tr><th scope="row">Supplement</th><td>{left_sup if supplement else "?"} left to check, {trend(history_sup)}; '
        f'{pdf_link(SUPPLEMENT, sup_pages)}</td></tr></table>')
    remote = git(MANUSCRIPT, "remote", "get-url", "origin")[1]
    project = re.fullmatch(r"https://(?:[^@/]+@)?git\.overleaf\.com/([0-9a-f]+)", remote)
    overleaf = (f'<a href="https://www.overleaf.com/project/{project[1]}">Open in Overleaf</a>' if project else "")
    alert = (f'<p class="alert" role="status">Couldn’t reach {esc(" or ".join(failed))}. '
             "The page shows the last version fetched.</p>" if failed else "")
    if mismatch:
        alert += ('<p class="alert" role="status">The [Check] counts disagree between the total, the sections '
                  "and the chart. Treat them as wrong until tools/dashboard.py is fixed.</p>")
    fill = {
        "STAMP": str(int(now.timestamp())), "URL": URL,
        "BUILT": f"{nice_date(today)}, {now.hour % 12 or 12}:{now:%M} {now:%p}",
        "COMMAND": esc(f"{sys.executable} {SCRIPT} start"), "OVERLEAF": overleaf, "ALERT": alert,
        "HERO": hero_html, "REVIEW": review_html, "TASKS": task_html,
        "CHOICES": "".join(f"<option>{esc(n)}</option>" for n in [THIS_PAPER] + [n for n, _ in PROJECTS]), "PROJECTS": project_html, "PAPERS": papers_html,
        "LENGTHS": lengths_html(paper, main_pages), "ACTIVITY": activity_html, "HEALTH": f'<table class="health">{"".join(sorted(health, key=lambda r: "icon warning" not in r))}</table>'}
    return re.sub(r"@@([A-Z]+)@@", lambda m: fill[m[1]], TEMPLATE)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PerfRDD status</title>
<style>
:root { color-scheme: light dark;
  --page:#f9f9f9; --surface:#fff; --ink:#191919; --ink2:#666; --grid:#e7e7e7; --axis:#c2c2c2;
  --series:#257de0; --good:#006c10; --warn-bg:#fbb315; --ring:rgba(11,11,11,.10); }
@media (prefers-color-scheme: dark) { :root {
  --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747;
  --series:#338ced; --good:#53c556; --ring:rgba(255,255,255,.10); } }
* { box-sizing:border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1180px; margin:0 auto; padding:28px 24px 60px; }
header { display:flex; flex-wrap:wrap; gap:8px 20px; align-items:center; margin-bottom:20px; }
h1 { font-size:22px; margin:0; } h2 { font-size:17px; margin:0 0 4px; } h3 { font-size:14px; margin:16px 0 4px; }
.built { color:var(--ink2); margin-right:auto; }
a { color:var(--series); }
button, .button { font:inherit; font-weight:600; padding:7px 16px; border-radius:8px; border:0; cursor:pointer;
  background:var(--ink); color:var(--surface); text-decoration:none; }
button:disabled { opacity:.6; cursor:default; }
:focus-visible { outline:2px solid var(--series); outline-offset:2px; }
.columns, .lower { transition:opacity .15s; } .refreshing .columns, .refreshing .lower { opacity:.5; }
.small { font-size:13px; font-weight:400; padding:3px 11px; background:transparent; color:var(--ink); border:1px solid var(--axis); }
.acts { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:6px 0 10px 17px; } .alert .small { margin-left:12px; }
.add { margin:0 0 4px; } .add > summary { font-weight:600; } .add form { display:grid; gap:10px; margin:8px 0 14px 17px; }
.add label { display:grid; gap:3px; font-size:13px; color:var(--ink2); } .row { display:flex; flex-wrap:wrap; gap:10px; align-items:end; }
input, select, textarea { font:inherit; color:var(--ink); background:var(--page); border:1px solid var(--axis); border-radius:6px; padding:6px 8px; width:100%; min-width:0; }
.static .acts, .static .add, .static .hint { display:none; }
.alert { background:var(--surface); border:1px solid var(--warn-bg); border-radius:8px; padding:10px 14px; margin:0 0 16px; overflow-wrap:anywhere; }
section { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:16px 18px; min-width:0; }
.hero { margin:4px 0 8px; } .figure { font-size:44px; line-height:1.1; font-weight:600; margin-right:4px; }
.facts th { width:92px; font-weight:600; padding:3px 10px 3px 0; vertical-align:top; } .facts td { padding:3px 0; }
h3 .meta { font-weight:400; }
.lower { margin-top:14px; }
.papers { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:16px 26px; align-items:start; }
.papers h3 { margin-top:0; } .papers .sub { margin-bottom:4px; } .papers .wide { grid-column:1/-1; }
@media (max-width:520px) { .papers { grid-template-columns:minmax(0,1fr); } }
.lengths { font-size:13px; } .lengths td, .lengths thead th + th { text-align:right; padding:3px 0 3px 10px; font-variant-numeric:tabular-nums; white-space:nowrap; }
.lengths th { padding:3px 0; vertical-align:top; } .lengths thead th { color:var(--ink2); }
.lengths tbody tr > *, .lengths tfoot tr > * { border-top:1px solid var(--grid); } .lengths tfoot { font-weight:600; } .lengths tfoot th { font-weight:600; }
.project { border-top:1px solid var(--grid); padding:12px 0; } .project:first-of-type { border-top:0; padding-top:4px; }
.project h3 { margin-top:0; } .project p { margin:2px 0 6px; } .newer { font-size:14px; }
.sub, .meta, .missing { color:var(--ink2); font-size:13px; } .sub { margin:0 0 10px; }
.columns { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:14px; align-items:start; }
.columns > div { display:grid; gap:14px; min-width:0; }
@media (max-width:860px) { .columns { grid-template-columns:minmax(0,1fr); } }
ul { margin:4px 0; padding-left:18px; } li { margin:5px 0; overflow-wrap:anywhere; }
ul.tasks, ul.activity { list-style:none; padding-left:0; } ul.tasks ul { list-style:none; padding-left:20px; }
summary { cursor:pointer; } .meta { padding-left:8px; } .flat { padding-left:17px; } .more > summary { font-weight:600; margin-top:12px; }
.more > summary .meta { font-weight:400; }
.detail { color:var(--ink2); font-size:14px; margin:4px 0 8px 17px; }
code { font:12.5px ui-monospace,Menlo,monospace; }
.activity li { display:grid; grid-template-columns:92px 1fr; } .kind { color:var(--ink2); font-size:13px; padding-top:1px; }
table { border-collapse:collapse; width:100%; font-size:14px; } th { text-align:left; font-weight:400; }
.bars { margin-top:12px; } .bars th { width:46%; padding:4px 10px 4px 0; } .bars td { padding:4px 0; }
.bars .num { width:48px; text-align:right; font-variant-numeric:tabular-nums; }
.bar { display:block; height:10px; background:var(--series); border-radius:0 4px 4px 0; }
.health td, .health th { padding:6px 10px 6px 0; vertical-align:top; } .health th { font-weight:600; width:34%; }
.health td:first-child { width:28px; }
.icon { display:inline-block; width:18px; height:18px; line-height:18px; border-radius:50%; text-align:center; font-size:12px; font-weight:700; }
.icon.good { color:var(--good); border:1px solid currentColor; line-height:16px; } .icon.warning { background:var(--warn-bg); color:#0b0b0b; }
.icon.unknown, .icon.note { color:var(--ink2); border:1px solid currentColor; line-height:16px; }
.chart { margin:8px 0 0; position:relative; } svg { width:100%; display:block; }
.grid { stroke:var(--grid); } .tick { fill:var(--ink2); font-size:11px; } .value { fill:var(--ink); font-size:13px; font-weight:600; }
.line { fill:none; stroke:var(--series); stroke-width:2; } .dot, .cursor circle { fill:var(--series); stroke:var(--surface); stroke-width:2; }
.cursor line { stroke:var(--axis); } .hit { fill:transparent; outline:none; }
.tip { position:absolute; pointer-events:none; background:var(--ink); color:var(--surface); font-size:12.5px; padding:3px 8px; border-radius:6px; transform:translate(-50%,-135%); white-space:nowrap; }
[hidden] { display:none; }
.table { color:var(--ink2); font-size:13px; } .table table { width:auto; margin-top:4px; } .table td, .table th { padding:1px 18px 1px 0; }
</style></head>
<body data-stamp="@@STAMP@@"><main>
<header><h1>PerfRDD status</h1><span class="built">Updated @@BUILT@@</span>@@OVERLEAF@@
<a class="hint" href="/data">Data sources</a> <button id="refresh" type="button">Refresh</button></header>
<p class="alert" id="message" role="status" hidden></p>@@ALERT@@
<div class="columns"><div>
<section><h2>Main paper</h2>@@HERO@@<h3>Left to check, by day and by section</h3><p class="sub">Paragraphs marked [Check], some with a note on what to cut. New or rewritten paragraphs add marks.</p>@@REVIEW@@</section>
<section><h2>Papers to read</h2>@@PAPERS@@</section>
<section><h2>Project health</h2>@@HEALTH@@</section>
</div><div>
<section><h2>Section lengths</h2>
<p class="sub">Share of the main text (numbered sections only). Page formats differ, so compare shares, not pages.</p>@@LENGTHS@@</section>
<section><h2>Remaining tasks</h2>
<p class="sub hint">Click a task for its details, to mark it done or to remove it.</p>
<details class="add"><summary>Add a task</summary><form id="add">
<label>Task <input name="title" required maxlength="200" autocomplete="off"></label>
<label>Details (optional) <textarea name="details" rows="2" maxlength="2000"></textarea></label>
<div class="row"><label>For <select name="owner"><option value="author">You</option><option>Claude</option></select></label>
<label>Project <select name="project">@@CHOICES@@</select></label><button type="submit">Add</button></div></form></details>
@@TASKS@@</section>
<section><h2>Side projects</h2>@@PROJECTS@@</section>
</div></div>
<div class="lower"><section><h2>Last 7 days</h2>@@ACTIVITY@@</section></div></main>
<script>
(() => {
  const button = document.getElementById("refresh"), message = document.getElementById("message");
  const live = location.protocol.startsWith("http");
  const say = (text, undo) => {
    message.textContent = text; message.hidden = false;
    if (!undo) return;
    const back = document.createElement("button");
    back.type = "button"; back.className = "small"; back.textContent = "Undo";
    back.addEventListener("click", () => change({ action: "undo", id: undo }, back));
    message.append(back);
  };
  const form = document.getElementById("add");
  const typing = () => Boolean(form.elements.title.value.trim() || form.elements.details.value.trim());
  // Ask the server to do something, then load the page it rebuilt. On failure, keep what is on screen.
  const call = async (name, body, pressed, busy, failed) => {
    const label = pressed.textContent, buttons = [...document.querySelectorAll("button")];
    buttons.forEach(b => { b.disabled = true; }); pressed.textContent = busy; document.body.classList.add("refreshing");
    try {
      const reply = await fetch("/" + name, { method: "POST", body, headers: { "X-Dashboard": name } });
      const result = await reply.json();
      if (!result.ok) throw new Error(result.error);
      if (result.message) sessionStorage.setItem("notice", JSON.stringify([result.message, result.undo]));
      if (name === "task") form.reset();
      location.reload();
    } catch (error) {
      say(error instanceof TypeError
        ? "The dashboard server isn’t running. Start a Claude session in PerfRDD, or run: @@COMMAND@@"
        : failed + error.message);
      message.scrollIntoView({ block: "nearest" });
      buttons.forEach(b => { b.disabled = false; }); pressed.textContent = label; document.body.classList.remove("refreshing");
    }
  };
  const change = (body, pressed) => call("task", JSON.stringify(body), pressed, "Saving…", "");
  const hours = (Date.now() / 1000 - Number(document.body.dataset.stamp)) / 3600;
  if (hours >= 24) say(`This page is ${Math.floor(hours / 24)} day${hours >= 48 ? "s" : ""} old. Refresh to update it.`);
  const notice = sessionStorage.getItem("notice");
  if (notice) { sessionStorage.removeItem("notice"); say(...JSON.parse(notice)); }
  if (!live) {  // opened as a plain file: a file cannot run the script, the server can
    const link = document.createElement("a");
    link.className = "button"; link.href = "@@URL@@"; link.textContent = "Open the live page";
    button.replaceWith(link); document.body.classList.add("static");
  } else {
    button.addEventListener("click", () => call("refresh", null, button, "Refreshing…", "The refresh failed: "));
    form.addEventListener("submit", event => {
      event.preventDefault();
      change({ action: "add", ...Object.fromEntries(new FormData(form)) }, form.querySelector("button"));
    });
    document.querySelectorAll(".acts button").forEach(b => b.addEventListener("click", () =>
      change({ action: b.dataset.do, key: b.parentElement.dataset.key }, b)));
    // A Claude session may have rebuilt the page while this tab was in the background.
    document.addEventListener("visibilitychange", async () => {
      if (document.hidden || button.disabled || typing()) return;
      try {
        const now = await (await fetch("/stamp")).json();
        if (now.stamp && now.stamp !== document.body.dataset.stamp) location.reload();
      } catch (error) { /* server off: keep showing this version */ }
    });
  }
  const chart = document.querySelector(".chart");
  if (chart) {
    const svg = chart.querySelector("svg"), tip = chart.querySelector(".tip"), cursor = svg.querySelector(".cursor");
    const hide = () => { tip.hidden = true; cursor.setAttribute("hidden", ""); };
    const show = hit => {
      const scale = svg.clientWidth / svg.viewBox.baseVal.width, { x, y, tip: text } = hit.dataset;
      cursor.removeAttribute("hidden");
      cursor.firstElementChild.setAttribute("x1", x); cursor.firstElementChild.setAttribute("x2", x);
      cursor.lastElementChild.setAttribute("cx", x); cursor.lastElementChild.setAttribute("cy", y);
      tip.textContent = text; tip.hidden = false;
      const half = tip.offsetWidth / 2;
      tip.style.left = Math.min(Math.max(x * scale, half), svg.clientWidth - half) + "px";
      tip.style.top = y * scale + "px";
    };
    svg.querySelectorAll(".hit").forEach(hit => {
      hit.addEventListener("pointerenter", () => show(hit)); hit.addEventListener("focus", () => show(hit));
      hit.addEventListener("blur", hide);
    });
    svg.addEventListener("pointerleave", hide);
  }
})();
</script></body></html>
"""


# ---------------------------------------------------------------- task edits from the page

BOARD, CHANGELOG = "TODO.md", "CHANGELOG.md"
ADDED = "## Tasks added on the status page"
CHANGES = "Task board: the author's changes on the status page"
STALE = "That task has changed on the board since this page was built. Refresh, then try again."
EDITING = threading.Lock()
LAST = {}  # the newest change made here, for Undo: id, what, before, after


class Refused(Exception):
    """Nothing was changed; the text says why and is shown on the page."""


def one_line(value, limit):
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) > limit:
        raise Refused(f"That is too long: {len(text)} characters, and the limit is {limit}.")
    return text.replace("**", "").replace("- [", "-[")  # no stray bold or checkbox in the Markdown


def add_task(todo, data, today):
    title, details = one_line(data.get("title"), 200), one_line(data.get("details"), 2000)
    owner, project = data.get("owner"), data.get("project")
    if not title:
        raise Refused("Write the task first.")
    if owner not in ("author", "Claude") or project not in [THIS_PAPER] + [n for n, _ in PROJECTS]:
        raise Refused("Choose who the task is for and which project it belongs to.")
    lines = todo.split("\n")
    if ADDED not in lines:
        first = next((i for i, l in enumerate(lines) if l.startswith("## ")), len(lines))
        lines[first:first] = [ADDED, "", "Added by the author on the status page (`../code/tools/dashboard.py`), newest first. The",
                              "same rules apply as for every other item here.", "", ""]
    start = lines.index(ADDED) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    at = next((i for i in range(start, end) if lines[i].startswith("- [")), None)
    block = textwrap.wrap(f"- [ ] **{title}** _(owner: {owner} · for: {project} · added {today})_"
                          + (f" — {details}" if details else ""), 90, subsequent_indent=" " * 6,
                          break_long_words=False, break_on_hyphens=False)
    if at is None:  # an empty section: after its introduction, before the blank line that ends it
        at = end - 1
    lines[at:at] = block
    return "\n".join(lines), f"Added for {'the author' if owner == 'author' else owner} ({project}): {title}"


def close_task(todo, action, key, today):
    hits = [i for i in parse_board(todo) if not i["done"] and i["key"] == key]
    if len(hits) != 1:
        raise Refused(STALE)
    item, lines = hits[0], todo.split("\n")
    parts = open_parts(item)
    for x in [item] + parts:
        lines[x["at"]] = lines[x["at"]].replace("- [ ]", "- [x]", 1)
    at = item["at"] + 1
    while at < len(lines) and lines[at].strip() and not re.match(r"\s*- |#", lines[at]):
        at += 1
    word = "Removed" if action == "remove" else "Read" if item["group"] == "reading" else "Done"
    also = f", with its {plural(len(parts), 'open part')}" if parts else ""
    lines[at:at] = [" " * (item["indent"] + 6) + f"_{word} {today} (author, on the status page){also}._"]
    return "\n".join(lines), f"{word}{also}: {item['title']}"


def log_change(text, what, today):
    head, line = f"## {today} — {CHANGES}", textwrap.fill(
        f"- {what.rstrip('.')}.", 95, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False)
    if head in text:
        start = text.index(head)
        end = text.find("\n## ", start)
        end = len(text) if end < 0 else end
        return text[:start] + text[start:end].rstrip("\n") + f"\n{line}\n" + text[end:]
    mark = "\n---\n\n"
    if mark not in text:
        raise Refused("CHANGELOG.md has an unexpected format, so nothing was changed.")
    at = text.index(mark) + len(mark)
    return text[:at] + f"{head}\n\nNo change to the paper.\n\n{line}\n\n" + text[at:]


def push_files(base, files, message):
    """Commit `files` on top of `base` and push, without touching any checkout."""
    index = {"GIT_INDEX_FILE": str(BUILD / "board.index")}

    def need(*args, **kw):
        ok, out = git(MANUSCRIPT, *args, **kw)
        if not ok:
            raise Refused(f"Git could not prepare the change (git {args[0]}), so nothing was changed.")
        return out
    need("read-tree", base, env=index)
    for name, text in files.items():
        blob = need("hash-object", "-w", "--stdin", data=text.encode())
        need("update-index", "--add", "--cacheinfo", f"100644,{blob},{name}", env=index)
    commit = need("commit-tree", need("write-tree", env=index), "-p", base, "-m", message)
    if git(MANUSCRIPT, "push", "--quiet", "origin", f"{commit}:refs/heads/master", timeout=60)[0]:
        return True
    # A push can arrive even when its answer is lost. Check before trying again.
    git(MANUSCRIPT, "fetch", "--quiet", "origin", timeout=45)
    return git(MANUSCRIPT, "merge-base", "--is-ancestor", commit, "origin/master")[0]


def change_board(data):
    """Make one change to the newest TODO.md on Overleaf. Returns what was done."""
    action, today = data.get("action"), dt.date.today().isoformat()
    BUILD.mkdir(parents=True, exist_ok=True)
    with EDITING:
        for _ in range(3):  # again if someone else pushed in between
            if not git(MANUSCRIPT, "fetch", "--quiet", "origin", timeout=45)[0]:
                raise Refused("Overleaf can’t be reached, so nothing was changed. Try again when you are online.")
            base, before = git(MANUSCRIPT, "rev-parse", "origin/master")[1], {}
            for name in (BOARD, CHANGELOG):
                ok, raw = git(MANUSCRIPT, "show", f"{base}:{name}", binary=True)
                if not ok:
                    raise Refused(f"{name} could not be read, so nothing was changed.")
                before[name] = raw.decode("utf-8")
            if action == "undo":
                if not LAST or data.get("id") != LAST["id"] or before != LAST["after"]:
                    raise Refused("The board has changed since then, so this can’t be undone from here. Ask Claude to restore it.")
                after, what = LAST["before"], f"Undid “{LAST['what']}”"
            else:
                todo, what = (add_task(before[BOARD], data, today) if action == "add" else
                              close_task(before[BOARD], action, data.get("key"), today))
                after = {BOARD: todo, CHANGELOG: log_change(before[CHANGELOG], what, today)}
            if push_files(base, after, shorten(f"Task board, status page: {what}", 100)):
                break
        else:
            raise Refused("Overleaf did not accept the change, so nothing was changed. Try again in a minute.")
        LAST.clear()
        if action != "undo":
            LAST.update(id=secrets.token_hex(8), what=what, before=before, after=after)
        return what


def save_verdicts(raw):
    """Hand the author's verdicts on data sources to the catalogue script, which checks them."""
    with EDITING:
        done = subprocess.run([sys.executable, "-I", str(CODE / "tools" / "data_catalog.py"), "save"],
                              input=raw, capture_output=True, timeout=180, env=ENV)
    if done.returncode:
        raise Refused("The catalogue script stopped: " + done.stderr.decode(errors="replace").strip()[-200:])
    return json.loads(done.stdout)


# ---------------------------------------------------------------- server

# Pages of the data catalogue's tests: the command of data_tests.py and the field of the address it takes.
TEST_PAGES = {"/data/history": ("history", "id"), "/data/tests": ("tests", "id"), "/data/test": ("state", "run"), "/data/file": ("file", "path")}


def data_tests(command, *args, given=None):
    """Hand a request of the data page to tools/data_tests.py, which checks it, and return its answer."""
    done = subprocess.run([sys.executable, "-I", str(TESTS), command, *args], input=given, capture_output=True, timeout=60)
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"ok": False, "error": (done.stderr.decode(errors="replace").strip().splitlines() or ["no answer"])[-1]}


class Handler(BaseHTTPRequestHandler):
    server_version = APP
    files = {"/": (PAGE, "text/html; charset=utf-8"), "/dashboard.html": (PAGE, "text/html; charset=utf-8"),
             "/data": (CATALOG, "text/html; charset=utf-8"),
             **{f"/_build/dashboard/tex/{n.replace('.tex', '.pdf')}":
                (TEX / n.replace(".tex", ".pdf"), "application/pdf") for n, _ in DOCUMENTS}}

    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for key, value in (("Content-Type", kind), ("Content-Length", str(len(data))),
                           ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                           ("X-Frame-Options", "DENY")):
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        """Only this computer's own address, so another website cannot read or call it."""
        if self.headers.get("Host") in (f"{HOST}:{PORT}", f"localhost:{PORT}"):
            return True
        self.reply(403, {"ok": False, "error": "wrong host"})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        path = self.path.split("?")[0]
        if path == "/ping":
            return self.reply(200, {"app": APP, "version": VERSION, "pid": os.getpid()})
        if path == "/stamp":
            found = re.search(r'data-stamp="(\d+)"', PAGE.read_text(encoding="utf-8")) if PAGE.exists() else None
            return self.reply(200, {"stamp": found[1] if found else None})
        if path in TEST_PAGES:
            command, field = TEST_PAGES[path]
            value = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get(field, [""])[0]
            out = data_tests(command, value)
            if command != "file" or not out.get("ok"):
                return self.reply(200 if out.get("ok") else 404, out)
            return self.reply(200, pathlib.Path(out["file"]).read_bytes(), out["kind"])
        if path not in self.files:
            return self.reply(404, {"ok": False, "error": "not found"})
        file, kind = self.files[path]
        if file == PAGE and not PAGE.exists():
            build(fetch=False)
        if not file.exists():
            return self.reply(404, {"ok": False, "error": "not built yet"})
        self.reply(200, file.read_bytes(), kind)

    def do_POST(self):
        if not self.allowed():
            return
        # The custom header makes a browser block this request from any other site.
        if self.path not in ("/refresh", "/task", "/verdicts", "/test", "/test-stop") or self.headers.get("X-Dashboard") != self.path[1:]:
            return self.reply(403, {"ok": False, "error": "not allowed"})
        try:
            if self.path == "/refresh":
                return self.reply(200, {"ok": True, "unreachable": build(fetch=True)})
            size = int(self.headers.get("Content-Length") or 0)
            if self.path == "/verdicts":
                return self.reply(200, save_verdicts(self.rfile.read(size) if 0 < size <= 500000 else b"{}"))
            if self.path == "/test":
                return self.reply(200, data_tests("start", given=self.rfile.read(size) if 0 < size <= 100000 else b"{}"))
            data = json.loads(self.rfile.read(size)) if 0 < size <= 20000 else None
            if self.path == "/test-stop" and isinstance(data, dict):
                return self.reply(200, data_tests("stop", str(data.get("run", ""))))
            if not isinstance(data, dict) or data.get("action") not in ("add", "done", "remove", "undo"):
                return self.reply(400, {"ok": False, "error": "The page sent something this server does not understand."})
            what, undo = change_board(data), LAST.get("id")
            build(fetch=False)
            self.reply(200, {"ok": True, "message": what, "undo": undo})
        except Refused as exc:
            self.reply(409, {"ok": False, "error": str(exc)})
        except Exception as exc:  # show the reason on the page
            self.reply(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.log_date_time_string()} {fmt % args}\n")


def ping():
    try:
        with urllib.request.urlopen(URL + "ping", timeout=2) as reply:
            info = json.load(reply)
        return info if info.get("app") == APP else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def serve():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=build, kwargs={"fetch": False}, daemon=True).start()
    print(f"{APP} {VERSION} at {URL}", file=sys.stderr, flush=True)
    server.serve_forever()


def stop():
    """Stop the server, but only if the process on the port says it is this one."""
    info = ping()
    if not info:
        return False
    os.kill(int(info["pid"]), signal.SIGTERM)
    for _ in range(30):
        if not ping():
            break
        time.sleep(0.1)
    return True


def detach(*args):
    BUILD.mkdir(parents=True, exist_ok=True)
    with open(BUILD / "server.log", "a") as log:
        subprocess.Popen([sys.executable, "-I", str(SCRIPT), *args], cwd=ROOT, env=ENV,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def start():
    """Make sure the current version is running and the page gets rebuilt. Returns at once."""
    info = ping()
    if info and info["version"] == VERSION:
        detach("build", "--no-fetch")
        return
    if info:
        stop()
    detach("serve")


# ---------------------------------------------------------------- session brief

BRIEF_STALE_DAYS = 14
BUILD_SUFFIXES = (".aux", ".log", ".fls", ".fdb_latexmk", ".synctex.gz", ".out", ".bbl", ".blg")
FROZEN = ("prelim/prelim.tex", "prelim/slides.tex")


def cut(text, limit):
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def brief_scope(text, today):
    """Lines for the scope file header: review date, coverage line, age, warning."""
    review = re.search(r"Last reviewed with the author:?\**:?\s*(20\d\d-\d\d-\d\d)", text)
    covers = re.search(r"Covers decisions up to:?\**:?\s*(.+)", text)
    if not review or not covers:
        raise ValueError("no 'Last reviewed with the author' or 'Covers decisions up to' line")
    age = (today - dt.date.fromisoformat(review[1])).days
    out = [f"- Last reviewed with the author: {review[1]}",
           f"- Covers decisions up to: {covers[1].strip()}",
           f"- Days since review: {age}"]
    if age > REVIEW_DAYS:
        out.append(f"WARNING: review is {age} days old")
    return out


def coverage_of(text):
    """(date, title) named in the 'Covers decisions up to' line, title may be None."""
    line = re.search(r"Covers decisions up to:?\**:?\s*(.+)", text)
    if not line:
        raise ValueError("no 'Covers decisions up to' line")
    d = re.search(r"(20\d\d-\d\d-\d\d)", line[1])
    if not d:
        raise ValueError("no date in 'Covers decisions up to'")
    t = re.search(r'["\u201c]([^"\u201d]+)["\u201d]', line[1])
    return d[1], t[1].strip() if t else None


DECISION_RULE_FROM = "2026-12-22"  # COLLABORATION.md: from this date an entry marks each author decision
# A line that opens with a decision label: "**Decision (author):** ...", also as a list item.
# Older forms are accepted too ("**Author decisions (date):**", "2. **Decision.**", plain "Decision (author):").
DECISION = re.compile(
    r"^\s*(?:(?:[-*]|\d+[.)])\s+)?"
    r"(?:\*\*((?:Author\s+[Dd]|D)ecisions?\b[^*\n]{0,70})\*\*[:.]?"
    r"|((?:Author\s+[Dd]|D)ecisions?\b[^*:.\n]{0,70}):)\s*")
LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def decision_lines(lines, start, end, limit=320):
    """(line number, text) of each decision line in lines[start:end], one log entry's body.

    A decision line runs to the end of its paragraph or list item. A label that stands alone
    takes the paragraph or list that follows it.
    """
    found = []
    j = start
    while j < end:
        m = DECISION.match(lines[j])
        if not m:
            j += 1
            continue
        at = j
        label = (m[1] or m[2]).strip().rstrip(":.").strip()
        parts = [lines[j][m.end():].strip()]
        alone = not parts[0]
        j += 1
        while j < end and not DECISION.match(lines[j]) and not lines[j].startswith("#"):
            if not lines[j].strip():
                if any(parts):
                    break
            elif LIST_ITEM.match(lines[j]) and not alone:
                break
            else:
                parts.append(lines[j].strip())
            j += 1
        text = " ".join(p for p in parts if p).replace("**", "")
        found.append((at + 1, cut(f"{label}: {text}" if text else label, limit)))
    return found


def brief_log(log, covers_line_text, limit=200):
    """Lines listing the log entries above the coverage entry (newest first in the file).

    An entry with decision lines shows them under its heading. Any other entry shows the
    first line that mentions the author.
    """
    date, title = coverage_of(covers_line_text)
    lines = log.split("\n")
    heads = [(i, m) for i, l in enumerate(lines)
             if (m := re.match(r"## (20\d\d-\d\d-\d\d)\s+[-\u2013\u2014]+\s+(.+?)\s*$", l))]
    if not heads:
        raise ValueError("no dated entry headings in the log")
    pos = None
    if title:
        for k, (i, m) in enumerate(heads):
            name = re.sub(r"\s*\((?:Claude|Codex)[^)]*\)\s*$", "", m[2])
            if m[1] == date and name.lower().startswith(title.lower()):
                pos = k
                break
    note = []
    if pos is None:
        note = [f"Coverage entry not found; listing all entries dated on or after {date}."]
        chosen = [k for k, (i, m) in enumerate(heads) if m[1] >= date]
    else:
        chosen = list(range(pos))
    out = note + [f"{len(chosen)} entries"]
    rows, marked, unmarked_old = [], 0, 0
    for k in chosen:
        i, m = heads[k]
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        head = f"- L{i + 1} {cut(re.sub(r' [(](?:Claude|Codex)[^)]*[)]$', '', lines[i][3:].strip()), 95)}"
        found = decision_lines(lines, i + 1, end)
        if found:
            marked += 1
            rows.append(head)
            rows += [f"    L{n} {text}" for n, text in found]
            continue
        unmarked_old += m[1] < DECISION_RULE_FROM
        body = [l.strip() for l in lines[i + 1:end] if l.strip()]
        pick = next((l for l in body if re.search(r"\bauthor\b", l, re.I)), None)
        snippet = cut(pick, limit) if pick else cut(" ".join(body), 160)
        rows.append(f"{head} :: {snippet}")
    summary = f"Decision lines: {marked} entries have one (copied under the heading, with its line number)."
    if unmarked_old:
        summary += (f" Entries dated before {DECISION_RULE_FROM} without one: {unmarked_old};"
                    " an author decision may sit in the body.")
    return out + [summary] + rows


def brief_board(text, today):
    projects = parse_projects(text)
    out = ["Side projects:"]
    if not projects:
        out.append("could not parse: no 'Side projects: current status' lines")
    for name, (date, status) in projects.items():
        first = re.split(r"(?<=[a-z0-9)])\. ", status)[0]
        out.append(f"- {name} ({date}): {cut(first, 110)}")
    items = [i for i in parse_board(text) if not i["done"]]
    unread = [i for i in items if i["group"] == "reading"]
    items = [i for i in items if i["group"] != "reading"]
    if unread:
        out.append(f"Reading list for the author: {plural(len(unread), 'paper')} left (TODO.md, \"{READING}\")")
    out.append(f"Open items: {len(items)}")
    for it in items:
        body = " ".join(it["lines"]).strip()
        bold = re.match(r"\*\*(.+?)\*\*", body)
        title = (bold[1].rstrip(".") if bold else body)
        owner = re.search(r"owner:\s*([^\u00b7,)\n_]+)", body)
        d = re.search(r"(?:since|added|week of)\s+(20\d\d-\d\d-\d\d)", body) or re.search(r"(20\d\d-\d\d-\d\d)", body)
        parts = [f"L{it['at'] + 1}", ("  " if it["indent"] else "") + cut(title, 110)]
        if owner:
            parts.append(f"[{owner[1].strip()}]")
        if d:
            age = (today - dt.date.fromisoformat(d[1])).days
            parts.append(f"{d[1]} {age}d" + (" STALE" if age > BRIEF_STALE_DAYS else ""))
        out.append("- " + " ".join(parts)[:190])
    return out


def brief_commits(since):
    out = []
    ok, log = git(CODE, "log", "origin/main", f"--since={since} 00:00", "--format=%h %as %s")
    out.append("code (origin/main):")
    if not ok:
        out.append("could not parse: git log failed on origin/main")
    else:
        out += [f"- {cut(l, 95)}" for l in log.split("\n") if l] or ["- none"]
    ok, log = git(MANUSCRIPT, "log", "origin/master", f"--since={since} 00:00", "--name-only",
                  "--format=@@%h %as %s")
    out.append("manuscript (origin/master):")
    touched = set()
    if not ok:
        out.append("could not parse: git log failed on origin/master")
        return out
    overleaf, files, agent = 0, {}, []
    for block in log.split("@@")[1:]:
        head, *names = [l for l in block.split("\n") if l.strip()]
        touched.update((head, n) for n in names if n in FROZEN)
        if re.match(r"\S+ \S+ Update on Overleaf", head):
            overleaf += 1
            for n in set(names):
                files[n] = files.get(n, 0) + 1
        else:
            agent.append(f"- {cut(head, 95)}")
    out += agent
    out.append(f"- Update on Overleaf: {overleaf} commits" + (
        "; files: " + ", ".join(f"{n} x{c}" for n, c in sorted(files.items(), key=lambda kv: -kv[1])) if files else ""))
    all_log = [(h, n) for h, n in touched]
    out.append("Frozen files (prelim/prelim.tex, prelim/slides.tex): " + (
        "touched by " + "; ".join(f"{h.split()[0]} {n}" for h, n in sorted(all_log)) if all_log
        else "no commit in the period touched them."))
    return out


def brief_repo(repo, fallback):
    ok, branch = git(repo, "symbolic-ref", "--short", "-q", "HEAD")
    ok2, head = git(repo, "rev-parse", "--short", "HEAD")
    ok3, up = git(repo, "rev-parse", "--abbrev-ref", "@{u}")
    base = up if ok3 else fallback
    ok4, lr = git(repo, "rev-list", "--left-right", "--count", f"HEAD...{base}")
    ab = f"ahead {lr.split()[0]}, behind {lr.split()[1]} vs {base}" if ok4 and len(lr.split()) == 2 else "ahead/behind unknown"
    ok5, st = git(repo, "status", "--porcelain", "-uno")
    changed = [re.sub(r"^\s*\S+\s+", "", l) for l in st.split("\n") if l.strip()] if ok5 else []
    ok6, un = git(repo, "ls-files", "--others", "--exclude-standard")
    untracked = [f for f in un.split("\n") if f and not f.endswith(BUILD_SUFFIXES)] if ok6 else []
    return [f"- {'branch ' + branch if ok and branch else 'detached'} @ {head if ok2 else '?'}; {ab}",
            f"  tracked changes: {', '.join(changed) if changed else 'none'}",
            f"  untracked files (excluding LaTeX build output): {len(untracked)}"]


def guarded(title, fn, *a):
    out = [f"## {title}"]
    try:
        out += fn(*a)
    except Exception as e:  # a section that cannot be parsed must not stop the brief
        out.append(f"could not parse: {e}")
    return out


def brief(today=None):
    """The session brief as Markdown text. Reads git objects only: no fetch, no file written."""
    today = today or dt.date.today()
    def show(repo, rev, name):
        ok, text = git(repo, "show", f"{rev}:{name}")
        if not ok:
            raise ValueError(f"cannot read {name} on {rev}")
        return text
    scope = log = board = None
    out = [f"# PerfRDD session brief, {today}"]
    def scope_sec():
        nonlocal scope
        scope = show(CODE, "origin/main", "PROJECT_SCOPE.md")
        lines = brief_scope(scope, today)
        ok, st = git(CODE, "status", "--porcelain", "--", "PROJECT_SCOPE.md")
        lines.append("- PROJECT_SCOPE.md has uncommitted edits in the checkout" if ok and st
                     else "- PROJECT_SCOPE.md has no uncommitted edits in the checkout" if ok
                     else "- could not parse: git status failed")
        return lines
    def log_sec():
        return brief_log(show(CODE, "origin/main", "RESEARCH_LOG.md"),
                         scope if scope else show(CODE, "origin/main", "PROJECT_SCOPE.md"))
    def board_sec():
        return brief_board(show(MANUSCRIPT, "origin/master", "TODO.md"), today)
    def commits_sec():
        return brief_commits(coverage_of(scope or show(CODE, "origin/main", "PROJECT_SCOPE.md"))[0])
    def repos_sec():
        return ["code:"] + brief_repo(CODE, "origin/main") + ["manuscript:"] + brief_repo(MANUSCRIPT, "origin/master")
    def checks_sec():
        return [f"- {name}: {count_checks(show(MANUSCRIPT, 'origin/master', name))}" for name in (PAPER, SUPPLEMENT)]
    out += guarded("1. Scope file", scope_sec)
    out += guarded("2. Log entries after the coverage entry", log_sec)
    out += guarded("3. Task board", board_sec)
    out += guarded("4. Commits since the coverage date", commits_sec)
    out += guarded("5. Repos", repos_sec)
    out += guarded("6. [Check] markers on origin/master", checks_sec)
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", nargs="?", choices=["start", "build", "serve", "stop"])
    parser.add_argument("--brief", action="store_true", help="print a Markdown session brief and exit")
    parser.add_argument("--no-fetch", action="store_true", help="build from what is already fetched")
    args = parser.parse_args()
    if args.brief:
        sys.stdout.write(brief())
        return
    if args.command is None:
        parser.error("a command or --brief is required")
    if args.command == "build":
        failed = build(fetch=not args.no_fetch)
        print(f"Wrote {PAGE}" + (f" (could not reach {', '.join(failed)})" if failed else ""))
    elif args.command == "serve":
        serve()
    elif args.command == "start":
        start()
        print(URL)
    else:
        print("Stopped." if stop() else "The dashboard server was not running.")


if __name__ == "__main__":
    main()
