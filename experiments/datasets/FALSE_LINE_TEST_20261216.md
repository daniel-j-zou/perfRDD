# False-line test of the birth-weight and Chile results (2026-12-16, Claude)

Author: "Run the test". Does the binary-outcome estimator report an effect at a line where no treatment
changes? Scripts `experiments/scripts/false_line_test.py` (runs) and `false_line_shift.py` (how far the
errors move Chile's best line); test `experiments/tests/test_false_line.py`; outputs in the git-ignored
`experiments/runs/false_line_test/`. No bootstrap.

## In short

- **Birth weight: the 3-point effect and the 1546 g line are not supported.** With the same model, false
  lines among infants who all get the extra care report 4.3 to 6.4 points. The effect at 1500 g itself
  falls from 3.0 to 0.9 points when only births within 250 g are used, and no best line survives.
- **Chile, same-year enrollment: usable when the fit uses only scores near the line.** With averages
  400-510 the effect at 458 is 8.5 points, against a local jump of 9.3, and false lines report at most about 1.
  Best lines 440, 464, 482 and 498 at costs of 5, 10, 15 and 20 points; the false-line errors move them by at
  most 8 score points. With all scores, as reported on 2026-12-15, the effect is 15.8 and the test shows it.
- **Chile, next-year enrollment: not stable.** Right size at the line, but the best line depends on how wide
  a range of scores is used.
- **Wikipedia edit flags (added 2026-12-17): right at the line, not away from it.** Fitted near the line,
  the effect at the "likely" line is 1.6 points, as the local jump says, but false lines show errors of up
  to 1.5 to 6.4 points 0.07 away, so there is still no best line.

## Design

- Same sample, score regression and residuals as the real runs. Only the two arms of the outcome fit change:
  they are cut at a false line inside a range of scores where everybody has the same real treatment.
- The fit models P(Y = 1 | residual, X), and which arm a unit falls in depends only on the residual and X.
  So if the model is right, both arms give the same function and the effect is zero everywhere.
- Trim: both arms must hold a share of at least eps at a residual (0.1 births, 0.05 Chile, as in the real runs).
- "Effect at the line": mean fitted effect of units within 50 g or 10 points of it. "Effect around it": the
  marginal effect tau at five lines: -300, -150, 0, +150, +300 g, or -60, -30, 0, +30, +60 points.
- Standard errors: the estimate on 8 disjoint random parts, sd / sqrt(8). Local jumps: local linear with X
  added, robust se (100 g; 20 points, or 30 where the text says 9.3).
- **The code is not the cause.** With the real line and all scores it returns the earlier results (3.02
  against 3.03 points at 1500 g; best lines 404, 456, 498 against 405, 456, 498 for the 2024 cohort).
  With Y drawn from the model and no effect it reports about zero: at most 0.3 points at the lines of 1500 g
  and more (1995-2002, constant slopes), and at most 0.9 in Chile. The false lines at 850 and 1000 g are too noisy to read
  (1 percent of births inside the trim).

## Birth weight

Points of one-year survival, round hundreds dropped, the constant-slope logit behind the 1546 g line.

**All births on the same side of 1500 g**

| line | births used | 1995-2002: local jump | effect at the line | effect around it | 1985-1991: local jump | effect at the line | effect around it |
|---|---|---|---|---|---|---|---|
| **1500 (real)** | 500-2500 | +0.1 (0.3) | **+3.0 (0.05)** | +4.1 / +3.7 / +3.1 / +2.7 / +2.2 | +1.2 (0.4) | **+4.1 (0.1)** | +4.0 / +4.5 / +4.3 / +3.9 / +3.4 |
| 1750 | 1500-2500 | -0.1 (0.2) | +0.4 (0.1) | +0.8 / +0.6 / +0.4 / +0.2 / -0.0 | +0.5 (0.3) | +0.8 (0.2) | +0.7 / +0.8 / +0.8 / +0.8 / +0.7 |
| 2000 | 1500-2500 | +0.1 (0.1) | +0.2 (0.1) | +0.9 / +0.5 / +0.1 / -0.2 / -0.5 | -0.0 (0.2) | +0.1 (0.1) | +1.1 / +0.5 / +0.0 / -0.3 / -0.6 |
| 2250 | 1500-2500 | +0.1 (0.1) | -0.1 (0.03) | +0.3 / +0.1 / -0.1 / -0.3 / -0.5 | +0.2 (0.1) | +0.0 (0.1) | +0.6 / +0.3 / +0.0 / -0.2 / -0.4 |
| 1050 | 500-1500 | +0.1 (0.5) | +4.3 (0.3) | -4.1 / +1.4 / +4.3 / +5.3 / +5.1 | -2.4 (0.7) | +5.4 (0.6) | -10.4 / -0.7 / +5.7 / +8.1 / +7.7 |
| 1250 | 500-1500 | +0.6 (0.4) | +4.4 (0.3) | +16.6 / +9.0 / +4.4 / +2.1 / +0.8 | -0.3 (0.6) | +6.4 (0.4) | +19.9 / +11.7 / +5.8 / +2.9 / +1.3 |

**250 g on each side**

| line | 1995-2002: effect at the line | effect around it | 1985-1991: effect at the line | effect around it |
|---|---|---|---|---|
| **1500 (real)** | **+0.9 (0.1)** | +0.7 / +0.9 / +1.1 / +1.1 / +0.7 | **+1.0 (0.3)** | +1.7 / +1.2 / +1.0 / +0.8 / +0.4 |
| 1750 | +0.3 (0.1) | +0.4 / +0.4 / +0.3 / +0.1 / -0.1 | +0.8 (0.2) | +1.1 / +1.0 / +0.8 / +0.7 / +0.5 |
| 2000 | +0.1 (0.1) | +0.0 / +0.0 / +0.1 / -0.0 / -0.1 | +0.1 (0.1) | +0.4 / +0.2 / +0.1 / +0.0 / -0.1 |
| 2250 | +0.0 (0.04) | +0.3 / +0.1 / +0.0 / -0.1 / -0.3 | +0.1 (0.1) | +0.7 / +0.4 / +0.1 / -0.1 / -0.3 |
| 1250 | +0.7 (0.3) | +0.2 / +0.4 / +0.7 / +1.0 / +0.8 | +0.3 (0.7) | -1.0 / -0.5 / +0.2 / +0.9 / +0.7 |

- **The size at 1500 g depends on which births are used**, which a correct model would not allow: 3.0 (all),
  1.8 (750-1750 g), 1.0 (1000-2000 g), 0.9 (1250-1750 g), 0.7 (1250-2250 g) in 1995-2002.
- **The error comes from the small infants.** Above 1500 g the false effects are under 1 point; below, 4 to 6.
- **Near the line only, the real effect is not clearly above the errors**: 0.9 and 1.0 points against up to 0.8.
  At costs of 2 and 3 points the best line is the bottom of the range (1200 g) in both periods.
- **False lines also have interior "best lines"** at cost zero (2020 to 2260 g), because the false effect falls
  from positive to negative across the line.
- **More flexible slopes** (`vary` of `vlbw_gestation_line.py`) are about right at most lines, but 300 g away
  they are off by up to 7 points above 1500 g and up to 20 below it. The real best line is then almost always
  an end of the range.
- Caveat: below 1500 g care may also change at 1000 g, so those lines are less clean than the ones above. The
  local jump at 1050 g in 1985-1991 is -2.4 (0.7), the opposite sign of the fitted effect.

## Chile

Points of university enrollment. Same year: cohorts 2024 and 2025 pooled (n = 446,450). Next year: 2023 and
2024 (439,786). Lines are averages of reading and math. The loan line (485) and the scholarship line (510) are
kept out of the arms of every false line.

**All scores with the same eligibility**

| line | scores used | same year: local jump | effect at the line | effect around it | next year: local jump | effect at the line | effect around it |
|---|---|---|---|---|---|---|---|
| **458 (real)** | all | +9.8 (0.8) | **+15.8 (0.5)** | +9.7 / +12.6 / +16.0 / +19.9 / +23.9 | +4.7 (0.9) | **+11.2 (0.3)** | +7.3 / +9.1 / +10.9 / +12.3 / +12.8 |
| 560 | 510 and up | +0.5 (0.9) | +1.8 (0.3) | +5.7 / +4.0 / +2.0 / -0.2 / -2.5 | +0.4 (0.8) | +2.0 (0.3) | +7.7 / +5.1 / +2.4 / -0.3 / -2.5 |
| 600 | 510 and up | +0.1 (0.9) | +0.9 (0.4) | +4.7 / +3.0 / +1.1 / -0.8 / -2.7 | -0.2 (0.8) | +1.5 (0.3) | +7.7 / +4.8 / +2.0 / -0.5 / -2.6 |
| 640 | 510 and up | -0.4 (0.9) | -0.6 (0.3) | +2.6 / +1.1 / -0.5 / -2.1 / -3.5 | -2.2 (0.8) | +0.5 (0.3) | +6.3 / +3.4 / +0.8 / -1.4 / -3.1 |
| 400 | below 458 | -2.0 (1.2) | -0.6 (0.9) | -0.5 / -0.5 / -0.7 / -1.1 / -2.0 | -0.3 (1.2) | -0.5 (0.9) | -1.3 / -1.3 / -1.2 / -1.0 / -0.3 |
| 420 | below 458 | +0.1 (0.9) | -0.3 (0.6) | -1.1 / -0.8 / -0.3 / +0.5 / +1.4 | -0.1 (1.0) | +0.2 (0.5) | -1.7 / -1.3 / -0.2 / +1.8 / +4.8 |

**58 points below and 52 above each line**

| line | scores used | same year: local jump | effect at the line | effect around it | next year: local jump | effect at the line | effect around it |
|---|---|---|---|---|---|---|---|
| **458 (real)** | 400-510 | +9.8 (0.8) | **+8.5 (0.6)** | +0.0 / +3.3 / +8.7 / +16.6 / +26.4 | +4.7 (0.9) | **+5.8 (0.5)** | +0.5 / +2.6 / +5.8 / +9.7 / +13.5 |
| 406 | 348-458 | +0.2 (1.1) | +0.0 (0.5) | -0.1 / -0.1 / -0.2 / -0.3 / -0.5 | +0.5 (1.1) | +0.0 (0.8) | -1.6 / -1.3 / -0.6 / +0.6 / +2.8 |
| 568 | 510-620 | -1.1 (0.9) | -0.4 (0.4) | +1.2 / +0.6 / -0.2 / -1.3 / -2.4 | -0.7 (0.8) | -0.5 (0.2) | +1.6 / +0.8 / -0.2 / -1.1 / -1.8 |
| 620 | 562-672 | -1.0 (0.9) | +0.2 (0.6) | +1.3 / +0.9 / +0.4 / -0.2 / -0.7 | -1.7 (0.8) | +0.1 (0.5) | +0.5 / +0.4 / +0.3 / -0.1 / -0.4 |
| 680 | 622-732 | +0.0 (1.0) | +0.1 (0.5) | +1.2 / +0.6 / +0.1 / -0.5 / -1.1 | +1.3 (0.9) | +0.3 (0.4) | +2.4 / +1.3 / +0.5 / -0.3 / -0.9 |
| 740 | 682-792 | +0.8 (1.2) | +1.0 (0.7) | +1.8 / +1.4 / +1.2 / +0.8 / +0.5 | +1.1 (1.0) | +0.9 (1.0) | +3.5 / +2.3 / +1.1 / -0.0 / -1.1 |

**Best line, equal weights** (e = end of the range, 358 to 558)

| scores used | same year, cost 5 | 10 | 15 | 20 | next year, cost 5 | 10 | 15 |
|---|---|---|---|---|---|---|---|
| all | 358e | 402 | 450 | 488 | 358e | 444 | 558e |
| 400-510 | 440 | 464 | 482 | 498 | 452 | 490 | 536 |
| 400-510, second split | 438 | 462 | 482 | 498 | 452 | 490 | 538 |
| 400-510, richer X | 438 | 464 | 482 | 496 | 456 | 490 | 530 |
| 400-510, each cohort alone | 436, 438 | 464, 462 | 484, 480 | 502, 494 | 454, 446 | 488, 484 | 522, 526 |
| 378-538 | 434 | 462 | 482 | 500 | 450 | 490 | 542 |
| 418-498 | 430 | 462 | 488 | 508 | 442 | 558e | 558e |
| 431-485 (stops at the loan line) | 378 | 450 | 500 | 550 | 558e | 558e | 558e |
| 400-510, corrected by each false line's error | 437-444 | 462-467 | 478-485 | 494-500 | 441-460 | 483-505 | none |

(The last row reads the crossing off the five points of "effect around it", so it differs by up to 3 points from
the curve itself.)

- **The misfit of 2026-12-15 is a range problem.** With all scores the fitted enrollment within 10
  points of 458 is 3 points too high; with 400-510 (98,940 students) it is within 0.7.
- **The effect rises with the score**: about 3 points at 428, 9 at 458, 17 at 488. At false lines it falls slightly
  or stays flat, so the rise is not produced by the method.
- **What a best line means here:** at a cost of 10 points (making 100 more students eligible is worth it if at least 10
  more enroll) the best line is about 463. The line in force, 458, is best at a cost of about 9 points.

## Wikipedia edit flags (follow-up, 2026-12-17)

Author: "Try it and let me know if it's better". The same near-the-line fit for the "likely damaging" line
on English Wikipedia (`experiments/scripts/wiki_false_line.py`; tables in `wiki_ores/README.md`).

- Better at the line: with X slopes that differ by arm, or a shared curve in the score, the effect at the
  line is 1.6 points, the same as the local jump, and false lines give -0.3 to +0.2 (one -0.7). With all
  edits between the neighbouring lines it was -0.7 at the real line and down to -1.2 at false lines.
- Not away from it: 0.07 in probability from the line, false lines report 1.5 to 6.4 points of error, with
  the same shape at every line, against an effect of 1.6. No best line can be read off.
- The simulation without an effect passes (errors within about 0.4), so the model, not the method, is at
  fault: a single X slope for both arms does not fit the edits.

## Limits

- The range 400-510 was chosen after seeing the run with all scores. The checks above vary it, the split and the cohort.
- A false line shows errors where everybody is treated alike. It cannot show an error that exists only near 458.
- 60 points from the line the estimates lean on the model; the narrowest range (27 points) gives a flatter curve.
- Four of the five false lines used for Chile are above 510, where far more students enroll.
- The reading and math weights were not re-estimated. Costs are illustrative.
- Reported beside the estimates, not as a screen (author, 2026-12-08, for the dose side track). The words "usable" and
  "not supported" are the agent's reading.
