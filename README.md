# PerfRDD research code

Computational source for the PerfRDD paper, including simulations and empirical
applications.

## Collaboration

Claude and Codex follow the tracked protocol in `COLLABORATION.md`. Verified findings
and methodological decisions are recorded in `RESEARCH_LOG.md`; current paper tasks are
tracked in the sibling manuscript repository at `../manuscript/TODO.md`.

Keep commands, inputs, and outputs reproducible, and do not add unrelated working-tree
changes to a task's commit.

## Catalogue of data sources

Every data source the project has used, tried or considered is listed at
<http://127.0.0.1:8780/data> (linked from the status page) and in
`experiments/datasets/CATALOG.md`. Each record shows what was measured, with the exact quote and
file behind every number, what was never checked, the agents' verdict, and the choices that
verdict depends on. The author gives their own verdict on the page. It is saved in
`experiments/datasets/catalog/author.json`, committed, and takes precedence over the agents'.

```sh
python tools/data_catalog.py check   # every quote still occurs in its source file
python tools/data_catalog.py build   # check, then rewrite CATALOG.md and the page
```

Both outputs are generated from the records in `experiments/datasets/catalog/`. When you add a
source, test one, or change what is concluded about one, edit its record in `sources.json` (or
`considered.json` if it has no folder) and run `build`. Put results that speak for a source in
the record too, not only the ones against it. Only the author's words go in `author.json`. Read
the author's verdict there before you drop, revive or describe a source.

## Status page

`tools/dashboard.py` builds a local status page from the tracked files and serves it at
<http://127.0.0.1:8780/>, where the Refresh button fetches both repositories and rebuilds
it. Building the page only reads: it never changes a checkout, commits or pushes.

The author can add a task, mark one done or remove one on the page. Each click edits the newest
`TODO.md` on Overleaf, adds a line to that day's entry in `CHANGELOG.md`, and pushes both, without
touching a checkout. "Done" and "Remove" both tick the item, with its open parts, and note the date;
the text stays in the file. Added tasks go under "Tasks added on the status page". These are the
author's own changes: agents treat them like any other board item.

```sh
python tools/dashboard.py start   # start the server if needed and rebuild the page
python tools/dashboard.py stop
```

`python tools/dashboard.py --brief` prints a plain-text Markdown session brief (about 16,000
characters) and exits. It does not start the server, fetch, compile LaTeX or write a file. It reads the
scope file and research log from `origin/main` and the task board and paper from `origin/master`, and
reports the scope review age (with a warning past 7 days), the log entries after the entry the scope
file covers with each `**Decision (author):**` line they hold (see `COLLABORATION.md`), the side-project status lines and open tasks with their age, the commits since the
coverage date (and whether a frozen prelim file was touched), the state of both repositories, and the
`[Check]` counts. A new session can read it in place of the raw scope file, log and board.

Claude's session-start hook runs `start`; Codex can run it by hand. The page finds its
content by these formats, so keep them when editing the files:

- `[Check]` at the start of a paragraph of the paper that the author has not cleared, and
  `[Check: a note]` where the note recommends a change, or starts with "Consider Delete" for text the
  author may cut for length (all are counted; a note is one line and contains no `]`; every
  mark, with or without a note, is wrapped in `\textcolor{red}{...}` so that it shows in the PDF);
- `- [ ]` items in `../manuscript/TODO.md`, with `_(owner: author)_` or a title starting
  with "Author" for the author's own tasks;
- for "Papers to read", `- [ ] **Authors (year)** — [title](https link), journal. Why it matters.`
  items under "Reading list" in `TODO.md`, in `###` groups ("Mark read" ticks them; they are not
  counted as tasks; write a `)` inside an address as `%29`);
- `- **Name** _(status YYYY-MM-DD)_ — text` lines under "Side projects: current status" in
  `TODO.md`, one for each project in the script's `PROJECTS` list; update the line and its
  date when you finish work on a side project (the page warns when the log is newer);
- `## YYYY-MM-DD - title (Claude)` headings in `RESEARCH_LOG.md` and the changelog, and in
  the "Weekly scope review" entry the line `**Priorities for the week** ...: a; b; c.`;
- "Last reviewed with the author", "Covers decisions up to" and "Open questions for the
  author" in `PROJECT_SCOPE.md`;
- for "Section lengths", the numbered `\section{...}` headings of the paper and the starred section
  that follows the last one, found in the compiled PDF with `pdftotext`. The two prior papers do not
  change, so their heading positions are stored in `briefs/section_lengths.json`.

## Reading briefs of the prior papers

`briefs/` holds one reading brief for each of the two closest prior papers:
`mukherjee_banerjee_ritov.md` (constant effect, SCENTS) and `wibisono_et_al.md`
(heterogeneous effect, ATT at a fixed cutoff). Each gives the model, the conditions and
results in the paper's wording, the estimator, the proof roadmap and the known slips, with
line pointers into the text copy of the paper under `../work/papers_txt/`. A session reads
them at start instead of the papers (author, 2026-12-20), and opens the paper itself before
writing any claim about it. If a brief is wrong against the paper, correct it and log the
correction.
