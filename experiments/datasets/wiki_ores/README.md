# Wikipedia edits flagged as damaging (built 2026-12-16)

A model gives every edit a probability of being damaging. Above a line, the edit gets a color on the
pages volunteer patrollers read. Where should the color start?

| Field | Value |
|---|---|
| **Q** | probability that the edit is damaging (ORES model, at the time of the edit), 0 to 1 |
| **Threshold** | three lines per language edition ("maybe", "likely", "very likely damaging"), changed two to four times; strictly above is colored |
| **Treatment** | the color (by default only the two higher ones are shown) |
| **Y** | 1 if somebody undid the edit within 48 hours |
| **X** | editor not signed in, new editor, has a user page, hour, weekend, age of the page, title length, digit in the title. R-squared of Q on X: 0.5 to 0.9 by edition, 0.57 in English |
| **n** | 86.2 million edits, 24 editions (43 million English), January 2019 to March 2020, all scores |
| **Source** | TeBlunthuis, Hill and Halfaker (2021), [doi:10.1145/3449130](https://doi.org/10.1145/3449130); data [doi:10.7910/DVN/E0RYJ4](https://doi.org/10.7910/DVN/E0RYJ4), CC0 |

## Files

The author downloads `dataverse_files.zip` (7 GB) in a browser; the archive blocks scripts. Then

    PYTHONPATH=. python -m experiments.datasets.wiki_ores.extract --zip ~/Downloads/dataverse_files.zip
    PYTHONPATH=. python -m experiments.scripts.wiki_flag_lines             # jumps, 3 minutes
    PYTHONPATH=. python -m experiments.scripts.wiki_flag_pooled            # pooled, and one moved line
    PYTHONPATH=. python -m experiments.scripts.wiki_flag_estimator [--line 0.45]

`extract` streams the full file (4 minutes, 2.1 GB of parquet in `data/processed/edits/`); nothing big
is unpacked. `adapter.build(wiki)` returns all edits of one edition, `adapter.load()` a standard sample.

## Three problems in the published files

1. **"Undone within 48 hours" is wrong in the files.** The code compares thousands of seconds with a
   limit in seconds, so every edit undone at any later date counts. About 30 percent of the yes values
   were undone after 48 hours. Rebuilt here from the time stamps.
2. **The larger sample mislabels the line.** Just below the "likely" line 5 percent of its edits carry
   the right label, just above 100 percent. The sampling groups and their weights use that label. The
   authors found the error and refitted the "very likely" line only.
3. **The weights count edits at all scores** although only edits near the line are fitted.

Together 2 and 3 make a false jump (`experiments/scripts/wiki_flag_published_check.py`, a maximum
likelihood version of the paper's model; share undone, below -> above the line):

| line | paper | its sample, its weights | its sample, 1 / sampling rate | corrected sample, its weights |
|---|---|---|---|---|
| maybe | 5.6 -> 17 | 11.2 -> 12.6 | 4.8 -> 4.8 | 5.0 -> 5.0 |
| likely | 25 -> 47 | 15.0 -> 43.6 | 38.3 -> 40.2 | 32.9 -> 32.6 |
| very likely | 73 -> 80 | not used by the paper | 74.9 -> 77.9 | 69.0 -> 76.8 |

The paper's "maybe" jump is not reproduced by this version, so its cause is not shown.

## What the full data show (no weights, no bootstrap)

Jump in percentage points, edits within 0.03 of the line, averaged over editions:

| line | jump (SE) | English alone | false line 0.04 below | 0.04 above | editions |
|---|---|---|---|---|---|
| maybe | +0.10 (0.05) | -0.1 (0.1) on 10 | +0.25 (0.09) | +0.16 (0.12) | 23 |
| likely | **+1.39 (0.19)** | +1.0 (0.3) on 36 | -0.08 (0.18) | +0.22 (0.21) | 21 |
| very likely | **+2.35 (0.63)** | +1.6 (0.3) on 87 | -0.25 (0.44) | +0.50 (0.38) | 18 |

- The color does work, but it changes the fate of one or two edits in a hundred, not twenty.
- Not-signed-in editors do not jump at the lines (-0.01 to +0.18). Edit counts are smooth in the big
  editions, except at the Spanish "very likely" line (not-signed-in +3.6 points). In some small editions
  the "maybe" line sits where the scores pile up.
- The effect grows with the score: +0.35 points (SE 0.17) per 0.1 of score. If a color costs 1.5
  undone edits per 100, that straight line puts the best start near 0.70, for a cost of 1 near 0.56 and
  of 2 near 0.84. The range is wide, because the slope is barely two standard errors.
- The Korean edition moved two lines on 10 May 2019 and kept its model. The change is +0.2 (SE 1.8) and
  +3.2 (6.3): in line with the jumps, too noisy to test anything. Other moves came with a new model.

## The estimator does not work here

English, "likely" line, logit in each arm. The same run at false lines, where the true effect is zero:

| line | at the line | 0.1 to 0.2 away |
|---|---|---|
| real (0.63) | -0.2 at score 0.6, -2.2 at 0.7 | +14 at 0.5, +12 at 0.4 |
| false, 0.35 | +1.7 at 0.3, -2.4 at 0.4 | +4.9 at 0.5 |
| false, 0.45 | +0.6 at 0.4, -2.5 at 0.5 | +19 at 0.3 |
| false, 0.78 | -2.8 at 0.8 | +23 at 0.9 |

The error of the method is 2 to 3 points at the line and far more away from it, against an effect of 1 to
2. The fit to the observed edits is within about 1 point, so the fit does not warn. Freer slopes do not help.
A likely reason, not tested: the score is itself a forecast of damage, so the outcome follows the score
as a whole, not the sum of a part from X and a separate part from the residual. More data will not help.

**Verdict.** The best-measured effect of all binary settings and the right shape for a best line inside the
range, but not an example for the estimator. Many lines at different scores identify the effect better
than one line and a model.

**Not in the file:** edits by bots, edits undone by bots, and edits undone by their own author.
