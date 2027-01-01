#!/usr/bin/env python3
"""Catalogue of every data source the project has used, tried or considered.

The records live in ``experiments/datasets/catalog/``:

- ``sources.json``: sources with data or an adapter here. Facts, every recorded result with
  an exact quote and the place it comes from, what was never checked, our verdict, and the
  choices the verdict depends on.
- ``considered.json``: sources that were looked at but have no folder.
- ``author.json``: the author's own verdicts and notes. Only the author's words go here.

    python tools/data_catalog.py check    # every quote still occurs in its source file
    python tools/data_catalog.py build    # check, then write CATALOG.md and the page
    python tools/data_catalog.py save     # store the author's verdicts sent by the page (stdin)

``build`` writes ``experiments/datasets/CATALOG.md`` (tracked) and ``PerfRDD/data_sources.html``
(not tracked). Both are generated: edit the records, not the output. The status page
(``tools/dashboard.py``) serves the page at http://127.0.0.1:8780/data and runs ``save``.
Sizes and file counts are read from this computer at build time. Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import pathlib
import re
import subprocess
import sys

CODE = pathlib.Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATASETS = CODE / "experiments" / "datasets"
RECORDS = DATASETS / "catalog"
MARKDOWN = DATASETS / "CATALOG.md"
PAGE = ROOT / "data_sources.html"
NOT_SOURCES = {"__pycache__", "simulations", "catalog"}

# Display order. "Ours" is the agents' reading; the author's verdict is kept apart from it.
STATUSES = ["in the paper", "in a side-project note", "kept as a candidate", "waiting for data",
            "judged unfit by agents after estimating an effect",
            "judged unfit by agents without estimating an effect", "set aside by the author", "never evaluated"]
AUTHOR_CHOICES = ["Agree", "Disagree", "Look again", "Use it", "Drop it"]


# ---------------------------------------------------------------- reading and checking

def load(name, default=None):
    path = RECORDS / name
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def source_path(name):
    return ROOT / name if name.startswith("manuscript/") else CODE / name


def squeeze(text):
    return re.sub(r"\s+", " ", text).strip()


_files = {}


def file_text(name):
    if name not in _files:
        path = source_path(name)
        _files[name] = squeeze(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else None
    return _files[name]


def quotes(record):
    """Every (where, quote, file) in a record."""
    for item in record.get("evidence", []) + record.get("author_decisions", []):
        yield item.get("check") or "author decision", item.get("quote", ""), item.get("file", "")
    verdict = record.get("verdict") or record
    if verdict.get("quote"):
        yield "verdict", verdict["quote"], verdict.get("file", "")


def check(sources, considered):
    """Problems that would make the catalogue wrong. Empty when all is well."""
    problems = []
    for record in sources + considered:
        for where, quote, name in quotes(record):
            text = file_text(name)
            if text is None:
                problems.append(f"{record['id']}: {where}: no file {name!r}")
            elif squeeze(quote) not in text:
                problems.append(f"{record['id']}: {where}: quote not found in {name}: {quote[:70]!r}")
    ids = [r["id"] for r in sources + considered]
    problems += [f"{i}: listed twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    known = {r.get("folder") for r in sources}
    folders = {p.name for p in DATASETS.iterdir() if p.is_dir()} - NOT_SOURCES
    problems += [f"{f}: a folder without a record" for f in sorted(folders - known)]
    problems += [f"{f}: a record without a folder" for f in sorted(k for k in known - folders if k)]
    for record in sources:
        if record["verdict"]["status"] not in STATUSES:
            problems.append(f"{record['id']}: unknown status {record['verdict']['status']!r}")
        for field in ("outcomes", "not_checked", "choices", "superseded", "inconsistencies"):
            if not all(isinstance(x, str) for x in record.get(field, [])):
                problems.append(f"{record['id']}: {field} must be a list of plain texts")
    author = load("author.json", {})
    problems += [f"author.json: no source called {i!r}" for i in author if i not in ids]
    return problems


def on_disk(record):
    """What is on this computer for a source: (short text, has data)."""
    folder = record.get("folder")
    if not folder:
        return record.get("location", "not recorded"), bool(record.get("has_data"))
    base = DATASETS / (record.get("data_folder") or folder)
    places = [base / "data"] + [base / p for p in record.get("extra_data", [])]
    files = [p for place in places if place.exists() for p in place.rglob("*")
             if p.is_file() and not p.name.startswith(".") and p.name not in ("README.md", "ARCHIVED.txt")]
    archived = (base / "data" / "ARCHIVED.txt").exists()
    if not files:
        return ("archived on Dropbox, not on this computer" if archived else "no data files here"), archived
    size = sum(p.stat().st_size for p in files)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            break
        size /= 1000
    shown = f"{size:.0f} {unit}" if size >= 10 or unit == "bytes" else f"{size:.1f} {unit}"
    text = f"{shown} in {len(files):,} file{'s' if len(files) > 1 else ''}"
    if record.get("data_folder"):
        text += f", in {record['data_folder']}/"
    return text, True


def loaders(record):
    path = DATASETS / (record.get("folder") or "") / "adapter.py"
    if not record.get("folder") or not path.is_file():
        return []
    return re.findall(r"^def (load\w*)\(", path.read_text(encoding="utf-8", errors="replace"), re.M)


# ---------------------------------------------------------------- Markdown, for agents

def md(text):
    return str(text or "not recorded").replace("|", "\\|").replace("\n", " ")


def markdown(sources, considered, author, today):
    count = {s: sum(r["verdict"]["status"] == s for r in sources) for s in STATUSES}
    out = [
        "# Catalogue of data sources", "",
        f"Generated by `tools/data_catalog.py` on {today}. Do not edit this file: edit the records in",
        "`catalog/` and run `python tools/data_catalog.py build`. The same records make the page",
        "`PerfRDD/data_sources.html`, which has every result with its quote and filters.", "",
        f"{len(sources)} sources with data or an adapter, {len(considered)} considered and never set up.",
        "\"Our verdict\" is the agents' reading, and the author may disagree with it. The author's own",
        "verdicts are in `catalog/author.json` and take precedence. Agents never write there without",
        "the author's words.", "",
        "| status | sources |", "|---|---|", *[f"| {s} | {count[s]} |" for s in STATUSES if count[s]], ""]
    for status in STATUSES:
        rows = [r for r in sources if r["verdict"]["status"] == status]
        if not rows:
            continue
        out += [f"## {status.capitalize()} ({len(rows)})", "",
                "| source | rule and threshold | outcome | n | data here | why | author |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            mine = author.get(r["id"], {})
            own = " ".join(x for x in (mine.get("verdict"), mine.get("note")) if x)
            out.append(f"| **{md(r['name'])}** (`{r['id']}`) | {md(r['rule'])}; {md(r['threshold'])} | {md(r['outcome_type'])} "
                       f"| {md(r['n'])} | {md(on_disk(r)[0])} | {md(r['verdict']['reason'])} ({md(r['verdict'].get('date'))}) | {md(own) if own else ''} |")
        out.append("")
    out += [f"## Considered, never set up ({len(considered)})", "",
            "| source | what | why not | kind | date |", "|---|---|---|---|---|"]
    out += [f"| **{md(r['name'])}** (`{r['id']}`) | {md(r['what'])} | {md(r['why_not'])} | {md(r['reason_kind'])} | {md(r.get('date'))} |"
            for r in considered]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- the page

def page(sources, considered, author, today):
    data = []
    for r in sources:
        text, has = on_disk(r)
        data.append(dict(r, disk=text, has_data=has, loaders=loaders(r), kind="source"))
    for r in considered:
        data.append(dict(r, disk="never downloaded" if r.get("read_only") else "looked at, not kept as a folder",
                         has_data=False, kind="considered"))
    tests = load("tests.json", {})
    for setup in (s for source in tests.values() for s in source["setups"]):
        for group in setup["covariates"]:
            group.pop("columns")                       # the page needs only the names
            group.pop("effect_columns", None)
    blob = json.dumps({"records": data, "author": author, "statuses": STATUSES, "choices": AUTHOR_CHOICES, "tests": tests},
                      ensure_ascii=False).replace("</", "<\\/")
    template = pathlib.Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    template = template.replace("@@TESTS@@", pathlib.Path(__file__).with_name("data_tests.js").read_text(encoding="utf-8"))
    return (template.replace("@@DATE@@", html.escape(today)).replace("@@SOURCES@@", str(len(sources)))
            .replace("@@CONSIDERED@@", str(len(considered))).replace("@@DATA@@", blob))


def write(sources, considered):
    author, today = load("author.json", {}), dt.date.today().isoformat()
    MARKDOWN.write_text(markdown(sources, considered, author, today), encoding="utf-8")
    PAGE.write_text(page(sources, considered, author, today), encoding="utf-8")


# ---------------------------------------------------------------- the author's verdicts

def git(*args):
    done = subprocess.run(["git", "-C", str(CODE), *args], capture_output=True, text=True, timeout=60)
    return done.returncode == 0, done.stdout.strip()


def share(message):
    """Commit only the verdicts, and push only if nothing else would be pushed with them."""
    names = [str(p.relative_to(CODE)) for p in (RECORDS / "author.json", MARKDOWN)]
    if not git("commit", "--quiet", "--only", "-m", message, "--", *names)[0]:
        return "Saved on this computer. Git could not commit it, so ask Claude to."
    git("fetch", "--quiet", "origin")
    known, changed = git("diff", "--name-only", "origin/main...HEAD")
    if known and set(changed.split("\n")) <= set(names) and git("push", "--quiet", "origin", "HEAD:main")[0]:
        return "Saved and pushed."
    return "Saved and committed on this computer. It goes to GitHub with the next push."


def save(sources, considered, changes):
    """Store verdicts and notes exactly as the author wrote them. Returns (author, message)."""
    known = {r["id"]: r["name"] for r in sources + considered}
    author, today = load("author.json", {}), dt.date.today().isoformat()
    if not isinstance(changes, dict) or not changes:
        raise ValueError("there was nothing to save")
    for key, new in changes.items():
        verdict, note = new.get("verdict", ""), new.get("note", "").strip()
        if key not in known or verdict not in AUTHOR_CHOICES + [""] or len(note) > 4000:
            raise ValueError(f"the entry for {key!r} is not one this page can save")
        author.pop(key, None)
        if verdict or note:
            author[key] = {"verdict": verdict, "note": note, "date": today}
    path = RECORDS / "author.json"
    part = path.with_suffix(".part")
    part.write_text(json.dumps(author, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    part.replace(path)
    write(sources, considered)
    what = known[next(iter(changes))] if len(changes) == 1 else f"{len(changes)} sources"
    return author, share(f"Data catalogue: the author's verdict on {what}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["check", "build", "save"])
    args = parser.parse_args()
    sources, considered = load("sources.json", []), load("considered.json", [])
    if args.command == "save":
        try:
            author, message = save(sources, considered, json.load(sys.stdin))
            print(json.dumps({"ok": True, "author": author, "message": message}))
        except (ValueError, AttributeError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
        return 0
    problems = check(sources, considered)
    for problem in problems:
        print(problem, file=sys.stderr)
    total = sum(1 for r in sources + considered for _ in quotes(r))
    print(f"{len(sources)} sources, {len(considered)} considered, {total} quotes, {len(problems)} problems")
    if args.command == "build" and not problems:
        write(sources, considered)
        print(f"Wrote {MARKDOWN}\nWrote {PAGE}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
