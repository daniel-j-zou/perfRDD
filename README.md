# PerfRDD research code

Computational source for the PerfRDD paper, including simulations and empirical
applications.

## Collaboration

Claude and Codex follow the tracked protocol in `COLLABORATION.md`. Verified findings
and methodological decisions are recorded in `RESEARCH_LOG.md`; current paper tasks are
tracked in the sibling manuscript repository at `../manuscript/TODO.md`.

Keep commands, inputs, and outputs reproducible, and do not add unrelated working-tree
changes to a task's commit.

## Status page

`tools/dashboard.py` builds a local status page from the tracked files and serves it at
<http://127.0.0.1:8780/>, where the Refresh button fetches both repositories and rebuilds
it. It only reads: it never changes a checkout, commits or pushes.

```sh
python tools/dashboard.py start   # start the server if needed and rebuild the page
python tools/dashboard.py stop
```

Claude's session-start hook runs `start`; Codex can run it by hand. The page finds its
content by these formats, so keep them when editing the files:

- `[Check]` at the start of a paragraph of the paper that the author has not cleared;
- `- [ ]` items in `../manuscript/TODO.md`, with `_(owner: author)_` or a title starting
  with "Author" for the author's own tasks, and the item titled "Reviewer report ...";
- `- **Name** _(status YYYY-MM-DD)_ — text` lines under "Side projects: current status" in
  `TODO.md`, one for each project in the script's `PROJECTS` list; update the line and its
  date when you finish work on a side project (the page warns when the log is newer);
- `\authornote{...}` in `../manuscript/response_to_referee.tex`;
- `## YYYY-MM-DD - title (Claude)` headings in `RESEARCH_LOG.md` and the changelog, and in
  the "Weekly scope review" entry the line `**Priorities for the week** ...: a; b; c.`;
- "Last reviewed with the author", "Covers decisions up to" and "Open questions for the
  author" in `PROJECT_SCOPE.md`.
