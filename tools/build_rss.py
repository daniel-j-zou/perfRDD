"""Build the Royal Statistical Society layout of the paper and its supplement.

Author, 2026-12-29: "at the start of every day, create the rendering of the differing
slopes main paper and appendix into the rss format". A desktop-app scheduled task,
``perfrdd-daily-rss-render``, runs this script each morning.

What it does:

* fetches the manuscript repository and exports ``origin/master`` into
  ``../_build/rss/src`` (the shared ``manuscript/`` checkout is not touched);
* compiles ``differing_slopes_rss.tex``, the tracked RSS-template preview of the main
  paper, with ``latexmk`` (the repository's ``latexmkrc`` builds the companion first);
* writes ``differing_slopes_supplement_rss.tex`` in the build folder only: the front
  matter of the main preview with the supplement's title, then the supplement's body as
  it is. The manuscript repository has no RSS version of the supplement, and this script
  does not add one;
* copies both PDFs to ``../_build/rss/`` and prints the commit, page counts, undefined
  references and overfull lines wider than 10 pt.

Run (from code/):
    python tools/build_rss.py
"""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
MANUSCRIPT = WORKSPACE / "manuscript"
OUT = WORKSPACE / "_build" / "rss"
SRC = OUT / "src"
MAIN, SUPP = "differing_slopes_rss", "differing_slopes_supplement_rss"
SUPP_TITLE = ("Supplementary Material for ``Optimizing score threshold for "
              "score-explained treatment assignment models''")


def run(cmd, cwd=None, check=True):
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, errors="replace",
                          capture_output=True)


def export() -> str:
    fetch = run(["git", "-C", str(MANUSCRIPT), "fetch", "-q"], check=False)
    if fetch.returncode:
        print("warning: fetch failed, using the last fetched origin/master:",
              fetch.stderr.strip().splitlines()[-1:] or "")
    commit = run(["git", "-C", str(MANUSCRIPT), "log", "-1", "--format=%h %ad %s",
                  "--date=short", "origin/master"]).stdout.strip()
    data = subprocess.run(["git", "-C", str(MANUSCRIPT), "archive", "origin/master"],
                          check=True, capture_output=True).stdout
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(SRC)
    return commit


def write_supplement() -> None:
    """Front matter of the main preview + the supplement's body (build folder only)."""
    head = (SRC / f"{MAIN}.tex").read_text()
    supp = (SRC / "differing_slopes_supplement.tex").read_text()
    pre = head[:head.index(r"\title[")]
    pre = pre.replace(r"\externaldocument{differing_slopes_supplement}",
                      r"\externaldocument{differing_slopes_rss}")
    front = head[head.index(r"\author["):head.index(r"\CatchFileBetweenTags")]
    start = re.search(r"\\maketitle\s*", supp).end()
    body = supp[start:].replace("This document contains Appendices~1--7 of the paper.", "", 1)
    text = (pre + "\\title[Supplementary Material]{" + SUPP_TITLE + "}\n\n" + front
            + "\\abstract{This document contains Appendices~1--7 of the paper.}\n"
            + "\\maketitle\n\\renewcommand{\\thepage}{S\\arabic{page}}\n\n" + body)
    (SRC / f"{SUPP}.tex").write_text(text)


def compile_(name: str) -> dict:
    res = run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
              cwd=SRC, check=False)
    log = (SRC / f"{name}.log")
    text = log.read_text(errors="replace") if log.exists() else ""
    pdf = SRC / f"{name}.pdf"
    out = {"ok": res.returncode == 0 and pdf.exists(),
           "undefined": sorted(set(re.findall(r"Reference `([^']+)' on page", text))
                               | set(re.findall(r"Citation `([^']+)' on page", text))),
           "overfull": sum(float(x) > 10 for x in
                           re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", text))}
    m = re.search(r"Output written on .*\((\d+) pages?", text)
    out["pages"] = int(m.group(1)) if m else None
    if out["ok"]:
        shutil.copy2(pdf, OUT / f"{name}.pdf")
    else:
        errs = [l for l in text.splitlines() if l.startswith("!")][:5]
        out["errors"] = errs or res.stdout.strip().splitlines()[-5:]
    return out


def main() -> int:
    commit = export()
    print(f"manuscript origin/master: {commit}")
    write_supplement()
    status = 0
    for name in (MAIN, SUPP):
        r = compile_(name)
        if not r["ok"]:
            status = 1
            print(f"{name}: FAILED")
            for e in r["errors"]:
                print("   ", e)
            continue
        print(f"{name}.pdf: {r['pages']} pages, {len(r['undefined'])} undefined references, "
              f"{r['overfull']} lines more than 10 pt too wide -> {OUT / (name + '.pdf')}")
        if r["undefined"]:
            print("    undefined:", ", ".join(r["undefined"][:12]))
    return status


if __name__ == "__main__":
    sys.exit(main())
