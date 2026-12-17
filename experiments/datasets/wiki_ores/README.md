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

## Fit only near the line (2026-12-17)

Author: "Try it and let me know if it's better", about the change that made Chile pass the false-line test.
Script `experiments/scripts/wiki_false_line.py` (`--summary` prints the comparison below); test in
`experiments/tests/test_false_line.py`; outputs in the git-ignored `experiments/runs/false_line_test/`.

English, "likely" line, 38.7 million edits from 20 February 2019. Score s = log-odds of the probability minus
the log-odds of the line, so the line is at s = 0 (probability 0.63). The outcome is fitted only on edits
within 0.4 of the line (probability 0.54 to 0.72), not everywhere between the "maybe" and "very likely"
lines. Seven false lines with arms of the same width, at probabilities 0.25 to 0.86. Trim 0.05, four roles
rotated, SE from 8 random parts. Points; the local jump at the real line is +1.61 (SE 0.21).

| fit | real line | false lines, at the line | false lines, 0.3 away | misfit near the line |
|---|---|---|---|---|
| between the neighbouring lines, as on 16 Dec | -0.67 (0.06) | -0.45 to -1.22 | up to 2.1 | -0.8 to -1.5 |
| within 0.4 | +1.19 (0.17) | -0.20 to -1.07 | up to 1.5 | -0.6 to -1.4 |
| within 0.4, X slopes differ by arm | +1.59 (0.17) | -0.78 to +0.12 | up to 6.4 | -0.3 to +0.2 |
| within 0.4, a shared curve in the score | +1.64 (0.17) | -0.71 to +0.18 | up to 2.1 | -0.7 to -0.3 |
| within 0.8, a shared curve in the score | +1.20 (0.11) | -0.69 to -1.09 | up to 2.5 | -0.8 to -0.4 |

"0.3 away" is 0.3 in s, about 0.07 in probability. The first row uses the same trim and measures as the
others, so its numbers differ from the table above.

- **At the line: better, and now right.** With X slopes that differ by arm, or with a shared curve, the
  effect at 0.63 is 1.6 points, the same as the local jump. False lines give -0.3 to +0.2 at six of seven
  lines and -0.7 to -0.8 at the one at 0.80.
- **Away from the line: still wrong.** 0.07 in probability from the line, false lines report errors up to
  1.5 to 6.4 points, and the error has the same shape at every line, real or false. The shared fit and the
  curve report an effect that falls with the score. Slopes that differ by arm report one that rises steeply
  (-3.4 to +7.2 points at the real line), and give a best line inside the range at every false line too.
- **Why.** Without an effect (`--simulate`: Y drawn from one logit) all three fits are within 0.4 points
  (one value 0.7), and the fit matches the outcomes. So the method is sound and the model does not fit the
  real edits. With one X slope for both arms, observed minus fitted is about +1 to +4.5 points at both
  edges of each window and -1 at the line. That is what a shared slope leaves when the true X slope
  differs on the two sides. Separate slopes absorb it, but then the change in slope is read as an effect
  that grows with the score.
- **After subtracting the false lines' average error,** as was done for Chile, the effect is flat:
  1.1 to 1.7 points (shared X slope) and 1.5 to 1.8 (shared curve) from probability 0.56 to 0.70. The
  error varies by 0.2 to 0.5 points from one false line to the next. A flat effect has no best line inside
  this range. Lower the line if a color costs less than about 1.6 undone edits per 100, raise it if more.
  The jumps at the three lines (+0.1, +1.4, +2.4 at 0.15, 0.63, 0.93) grow by about 0.25 points over
  0.07, too little to see here.
- A window of 0.8 is worse than 0.4 at the false lines (-0.7 to -1.2 at the line).

**Verdict.** Better than on 16 December. With a flexible enough fit, the effect at the line is now measured
correctly (1.6 points). The best line still cannot be read off, because 0.07 from the line the model's
error is as large as the effect. Not an example for the estimator.

**Not in the file:** edits by bots, edits undone by bots, and edits undone by their own author.
