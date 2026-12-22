# Claude–Codex collaboration protocol

This is the canonical, tracked protocol for agents working on PerfRDD. Agent-specific
instruction files should point here rather than maintain competing versions.

## Shared sources of truth

- `PROJECT_SCOPE.md` is the current agreed scope and methodology of the paper, reviewed
  weekly with the author. Read it first, and run its drift check: tell the author if it
  is stale, missing a recorded decision, or contradicted by the planned work.
- `RESEARCH_LOG.md` records verified findings and methodological decisions.
- `../manuscript/TODO.md` records current tasks, ownership, and completion status.
- `../manuscript/CHANGELOG.md` is the human-readable edit trail of the paper: one entry
  per manuscript push describing what changed, where, and why, so the authors can follow
  updates without reading diffs.
- `../manuscript/811.tex` is the author's outline of the paper for the 811
  technical-writing course. It roughly tracks the current status of
  `differing_slopes.tex` (author, 2026-10-27): when a manuscript push changes the paper's
  sections, their contents or their status, update the matching part of the outline in
  the same push. Keep the author's own edits to it.
- `briefs/` holds reading briefs of the two closest prior papers (Mukherjee, Banerjee
  and Ritov; Wibisono et al.): the model, conditions, estimator and results in each
  paper's wording, with line pointers into its text copy. Sessions read them at start
  instead of the papers (author, 2026-12-20). They are for orientation: "Check against
  the source before writing it down" below still applies to every claim about a paper.
- `python tools/dashboard.py --brief` prints a short generated brief: the scope file's
  dates, the log entries newer than the scope file with their `**Decision (author):**`
  lines, the open board items, recent commits and the state of both repositories. Use it
  at start to choose which log entries and board items to read in full.
- Reproducible code and durable computational documentation live in this repository.
- Paper text, bibliography, figures, and the tracked task board live in `../manuscript/`.
- `../work/` and `../outputs/` are local scratch and review directories. Anything needed
  by another agent must be copied into a tracked repository and linked from the log.

## Starting and handing off work

1. Read `PROJECT_SCOPE.md`, the newest entries in `RESEARCH_LOG.md`, and the current
   manuscript task board.
2. Fetch the affected repository and inspect its branch, upstream divergence, and working
   tree. Preserve unrelated local changes; a dirty tree is not permission to rewrite them.
3. Record meaningful verified findings and decisions at the top of `RESEARCH_LOG.md`,
   dated and signed `Claude` or `Codex`. Never edit or delete another agent's entry; add a
   follow-up entry if a result changes.

   **Give each author decision its own line** (author, 2026-12-21). When an entry records
   something the author decided, the entry has a line that starts `**Decision (author):**`
   and states the decision in a sentence or two, under about 300 characters, with the
   author's words in quotation marks when they are short. Write one such line per
   decision; a bullet `- **Decision (author):** ...` is fine. Reasons and details go in
   the rest of the entry. A decision here is a choice that later sessions must follow:
   scope, model, method, data, wording, or how we work. A go-ahead for the task at hand
   is not one. Do not use the label for an agent's own choice or for a question that is
   still open. Why: sessions read most entries at start by heading only, and
   `python tools/dashboard.py --brief` copies these lines out, so the drift check sees
   every decision made since the scope file's last review. An entry dated 2026-12-22 or
   later with no such line is read as holding no author decision.
4. When adding, closing, or materially changing a task, update `../manuscript/TODO.md` and
   the research log together.
5. Report reproducible commands, inputs, outputs, and commit identifiers when relevant.
6. **Returning to a session after more than a day.** Step 1 runs once, and sessions stay
   open for weeks. When a session is used again after more than a day, it first reads the
   `RESEARCH_LOG.md` entries and the decision-history rows of `PROJECT_SCOPE.md` that are
   newer than its own last entry, and says in one line what changed, before it answers or
   reports results. Why: on 2026-12-10 a session idle since 2026-12-07 still treated a
   placebo as a pass/fail screen, two days after the author decided in another session
   that placebo results are "Report only" (research log, 2026-12-08 and 2026-12-10).

## Answering versus acting

- **Answer in chat unless asked to write.** When the author asks a question or says
  "explain", "tell me" or "give me X in detail", answer in the conversation. Do not edit
  the notebook, the paper or other files, and do not notify other sessions about it,
  until the author says to write it up, add it or push it. If the wanted output is
  unclear, ask in one line first: "Answer here, or write it into <file>?"
- **Name the object before editing math.** When a request points at "steps 1 and 2",
  "the proof", "the theorem" or "the split", first state in one line which result, file
  and section you take it to mean, then proceed. Several results have overlapping step
  lists (the unique-maximum result, the notebook's proof sketches, the trimmed-estimator
  CLT, the four-role split), and their numbers change as sections move. If unsure, ask.
- **Check against the source before writing it down.** Before a new or changed proof
  step, or a claim about a cited paper, goes into the notebook, the paper or code, check
  it against the paper itself (`../manuscript/Papers/`, text copies in
  `../work/papers_txt/`) and have it reviewed by an agent that did not write it. Take
  project status from `PROJECT_SCOPE.md`, the newest log entries and the task board,
  not from memory or older TODO notes.

## Git and publication policy

- After completing and verifying an authorized task, commit and push the affected
  repository by default so the other agent and the author can see the result. This
  **includes the manuscript / Overleaf repository**: the author wants paper updates pushed
  automatically. If the author explicitly says to keep work local or hold a push, follow
  that instruction.
- Every manuscript push must add a `../manuscript/CHANGELOG.md` entry (newest first,
  dated, signed, with the commit hash) summarizing the change in plain language.
- Before a manuscript push, compile the paper locally and confirm it builds without new
  errors or undefined references. The local TeX Live can build it (see the toolchain note
  in `RESEARCH_LOG.md`); do not push LaTeX you have not compiled.
- **Fetch immediately before every push.** If the push is rejected as non-fast-forward,
  fetch, rebase your task commit(s) onto the updated upstream, rerun the relevant checks,
  and only then push. Never force-push or overwrite the other agent's commits.
- **Draft mode for the look of a figure.** When the author says "draft mode", or asks for
  a second change to the look of the same figure in one sitting (colors, marker sizes,
  labels, arrows, placement), send the rendered image after each change and hold the
  commits and pushes of both repositories until the author says "push"; then push once.
  If the author's own Overleaf commits arrive during the task, say so, and leave the text
  the author is editing alone. Why: on 2026-12-08 Figure 1 of the paper took four pushed
  rounds in 78 minutes while the author edited its caption on Overleaf; two pushes were
  rejected and one pushed version was replaced two minutes later.
- **Registry tests before pushing an adapter.** After adding or changing a file under
  `experiments/datasets/` or `experiments/_core/`, run
  `OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest experiments.tests.test_registry experiments.tests.test_sample`
  (about 3 minutes) before pushing, and say in the log entry that it passed. A dose-only
  adapter, one with no `load() -> RDDSample`, sets `IN_REGISTRY = False`. Why:
  `test_registry` failed from 2026-11-02 to 2026-12-07, through nine such adapters, and
  nobody ran it.
- Stage only files belonging to the task. Do not include unrelated local changes in a
  cleanup or handoff commit.
- Do not force-push, rewrite shared history, discard another contributor's work, or push
  credentials, private data, generated secrets, or known-broken results.
- Manuscript claims and reported numbers must remain traceable to verified code and data.

## The shared `../manuscript/` checkout

- `../manuscript/` is a **read-only mirror of `origin/master`** (Overleaf), kept on a
  detached HEAD. Do not check out a branch, commit, rebase or bisect there. Make edits and
  do branch work in a separate worktree, e.g.
  `git -C ../manuscript worktree add --detach <dir> origin/master` (push with
  `git push origin HEAD:master`) or `git -C ../manuscript worktree add -b <task-branch>
  <dir> origin/master`.
- Before reading, quoting, reviewing or teaching from a paper file, make sure the copy is
  current: fetch, then confirm `git -C ../manuscript status -sb` shows `HEAD (no branch)`
  at `origin/master`, or read `git -C ../manuscript show origin/master:<file>`. Snapshots
  in `../work/session_context/` are dated copies, not the paper.
- Claude sessions run the workspace hook `.claude/hooks/manuscript_mirror.py` at start.
  It fetches, and moves the mirror to `origin/master` only when the checkout is clean,
  detached, has no commits missing upstream and no rebase, merge or bisect in progress.
  Otherwise it leaves the checkout alone and warns. Codex has no such hook: at the start,
  run `git -C ../manuscript fetch -q && git -C ../manuscript status -sb`, and if the
  mirror is clean and behind, `git -C ../manuscript checkout --detach origin/master`.
- Why: on 2026-12-03 the checkout was found on a merged Codex branch from 2026-09-30,
  517 commits behind, and a session described that draft to the author as the current
  paper (research log, same date).

## Avoiding collisions on shared files

Both agents push by default, so simultaneous edits to the same file are the main hazard.

- Before starting a task, claim it on `../manuscript/TODO.md`: mark it in progress with an
  owner and the files/sections you expect to touch, e.g.
  `_(owner: Claude · files: prefRDD.tex §trim · since 2026-08-31)_`. Clear the claim when
  the task is pushed.
- If a file you need is claimed in progress by the other agent, coordinate through the log
  rather than editing it concurrently.
- **Look for a second editor before editing shared text.** Before editing a manuscript
  file or a note, fetch and look at the last day's commits to that file and at the newest
  log entries. If another session or the author is moving or rewriting the same passage,
  tell the author in one line and build on that version, or wait for its push, before
  preparing edits. Why: on 2026-12-03 one session prepared nine fixes to an appendix that
  another session was moving to a note, and had to redo them as a patch.
- For anything beyond a small, self-contained edit to a file the other agent may also be
  in, work on a short-lived task branch and fast-forward it onto the mainline when the
  task is verified and pushed.

## Slide-deck collaboration (`manuscript/prelim/slides.tex`)

The deck is a single file that the author edits live through Overleaf, so its `master`
history moves on its own. Coordinate with in-file markers plus a logged branch claim.
There is **no lock registry or blocking Git hook** — an earlier tool-based lock was
removed because it added three-commit ceremony, crashed on ordinary source, and failed
silently. Finalization markers are advisory protocol, reported by the status helper,
and must remain lightweight and grep-able.

**Author markers (in `slides.tex`).**
- `% FINAL` on the same line as a frame's `\begin{frame}{...}` means the author has
  finalized that frame. Treat it as **read-only**: do not change its content, title,
  layout, or the marker. Edit it only after the author names that slide and asks for a
  revision. Find them with `rg -n '% FINAL' manuscript/prelim/slides.tex`.
- `% SECTION FINAL: <name>` followed later by `% END SECTION FINAL: <name>` marks an
  author-finalized section. Treat every line in that range as **read-only**, including
  commented-out frames and supporting prose. Only the author may revise the section;
  an agent must ask the author to remove the marker or explicitly name the requested
  revision before editing it. Find protected ranges with
  `python3 code/tools/slide_status.py`.
- `% TODO: ...` (a LaTeX comment, so it does not render) on or just below a frame's
  `\begin{frame}` line is an author edit request for that frame. Address it and delete the
  marker in the same commit. Do not add work to a `% FINAL` frame on a `% TODO`'s behalf
  without the author. (Bracketed `[TODO: ...]` also works but renders on the slide, so the
  comment form is preferred.)

**Agent deck claims.** Before any deck change beyond a single-frame `% TODO` fix:
1. Append a claim to `RESEARCH_LOG.md`, e.g.
   `## <date> - DECK CLAIM: Claude - <scope>; branch slides/<topic> (open)`.
2. Do the work on that short-lived `slides/<topic>` branch and compile it:
   `latexmk -pdf -interaction=nonstopmode -halt-on-error -cd manuscript/prelim slides.tex`.
3. Fetch, rebase the branch onto the updated `master`, recompile, fast-forward `master`,
   and push.
4. Append a one-line release follow-up to `RESEARCH_LOG.md` (`DECK CLAIM ... released`).

Before claiming, check for an open claim (`rg 'DECK CLAIM' code/RESEARCH_LOG.md | head`); if
another agent's is open, coordinate in the log rather than editing concurrently. A
single-frame `% TODO` fix needs no branch, but still fetch immediately before pushing.

**The author always wins.** The author's live Overleaf edits land on `master` continuously.
Fetch right before merging; if they touched your frames, rebase and re-apply. Never
force-push or discard their edits.

**Optional advisory check.** `python3 code/tools/slide_status.py` lists the current
`% FINAL` frames, `% SECTION FINAL` ranges, and the most recent deck claims. It is advisory
only — a plain text scan that never blocks a commit and never edits anything.

## Drafting manuscript prose

When writing or rewriting manuscript sections (Introduction, Discussion, application
narrative, and similar author-facing prose), follow the author's staged workflow rather
than drafting whole sections unprompted:

1. **Plan first.** Propose a paragraph-by-paragraph outline: for each paragraph, one line
   on what it should accomplish (its job in the argument), not the prose itself. Present
   the plan and wait for the author's approval or revisions.
2. **Write on request.** Only after the author approves the plan (and asks) do you draft
   the prose, matching *Biometrika* house style and the level and voice of the closest
   prior papers (e.g. Mukherjee, Banerjee & Ritov). Keep it terse; avoid contents-of-the-
   paper listing.
3. **Draft and finalize one paragraph at a time.** Provide the draft for a given
   paragraph, then iterate with the author to finalize it before moving on.

Additional standing rules for this workflow:
- Never invent citations. Use only keys already in `../manuscript/references.bib`; where a
  referenced work is not yet in the bibliography, name it in prose or leave a marked
  citation gap and defer it to a dedicated citation-gathering pass — do not fabricate a
  key or entry.
- The `\section*{To discuss.}` block at the top of `prelim/prelim.tex` is the author's
  working notes for advisor discussion, not manuscript prose. Do not treat it as draft
  text or rewrite it into the paper.
- No file names, script paths, run directories, commit hashes or references to the
  repositories, the notebook or the research log in the paper's text, including draft
  boxes (author, 2026-10-21: "This should be a paper"). Keep such pointers as LaTeX
  comments (`% Script: ...`) next to the result they support.
- No em dashes in manuscript prose (`---` or `--` used as a dash). Recast with commas, a
  colon, parentheses or a new sentence. Prefer short declarative sentences and plain,
  precise words; cut hype ("novel", "powerful") and vague qualifiers.
- Do not overclaim, in prose or in reports to the author. State the configuration a
  result was found in, keep estimation bias, identification and finite-sample variance
  separate, and say plainly when new evidence reverses an earlier conclusion.
