# MIPS payment adjustments as a dose schedule (Claude, 2026-12-05)

Requested by the author: "i need data that does not take weeks. find more data" and "and test
them" (2026-12-05), for the dose-schedule (Treatment Intensities) side track. Open data, no login.

| Field | Value |
|---|---|
| **Dose A** | MIPS payment adjustment (% of Medicare Part B payments) in year t + 2, set by the final score of performance year t |
| **Score Q** | MIPS final score (0-100) |
| **Schedules** | one per performance year: a cut that is linear from the maximum (at a quarter of the performance threshold) to 0 at the threshold, then a small positive adjustment scaled for budget neutrality, plus an exceptional-performance bonus in 2017-2022 (thresholds below) |
| **Outcome Y** | from the year t + 2 file by NPI: still in MIPS (binary), final score, reports through a MIPS APM (binary) |
| **X** | log Medicare patients and allowed charges, log practice size, years in Medicare, small / rural / HPSA / hospital-based / non-patient-facing / facility-based / ASC flags, group reporting, specialty, state, year |
| **eta** | final score relative to clinicians of the same specialty, practice size, volume, flags, state and year |
| **Reference dose** | 0 (no adjustment) |

| Performance year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|
| Performance threshold (points) | 3 | 15 | 30 | 45 | 60 | 75 | 75 | 75 |
| Maximum cut (%) | 4 | 5 | 7 | 9 | 9 | 9 | 9 | 9 |
| Exceptional-performance threshold | 70 | 70 | 75 | 85 | 85 | 89 | none | none |

(From the CMS QPP rules as recalled; 2017-2019 agree with the files (zero adjustment at 3, 15
and 30 points, cuts of 4, 5 and 7%, bonus from 70, 70 and 75 points). The file's own adjustment
column is the dose, so the table is a guide, not an input.)

## Files

`python -m experiments.datasets.mips_qpp.download` (see `download.py` for URLs, the robots.txt
check and the rate limit) puts `puf_<year>.csv` in `data/raw/` (git-ignored; 0.34-0.41 GB a
year). One row per TIN/NPI: participation type (Individual, Group, MIPS APM, Virtual Group),
practice size, specialty, years in Medicare, state, Medicare patients, allowed charges, services
(2019 on), special-status flags, final score, payment adjustment percentage, category scores and
up to 10 measure scores per category. Medicare patients and allowed charges are reported at the
TIN level for group reporters.

## Checks (2017-2019 files)

- Rows 1,054,657 / 881,959 / 944,376 (2017 / 2018 / 2019); 0.66-0.77 million NPIs; 68% of 2017
  NPIs are in the 2019 file.
- The dose is an exact function of the score within a year: at every distinct score the
  adjustment takes one value to the cent for 100.00% / 100.00% / 99.99% of rows, and the
  medians are non-decreasing in the score.
- Group reporters share one final score: within each proxy TIN (practice size, state, Medicare
  patients, allowed charges) the score is identical for 100% of group TINs (2017: 50,688 TINs;
  2019: 21,798); MIPS APM entities 97-99.6%.
- The score piles up at the top: 36% (2019) to 65% (2018) of rows at 95-100.

## Screen (Claude, 2026-12-06)

`experiments/scripts/mips_dose.py`, logs `runs/dose_schedule/log_mips_all.txt` and
`log_mips_present_q_spline_drop2020_2021.txt` (git-ignored). Score Q = final score in year t,
dose A = payment adjustment (% of Part B payments in t + 2), reference 0; X as in `design()`;
2,455,739 clinician-years (2017-2022 performance years with a t + 2 file), R^2 of Q on X 0.23.
Cells with coverage below 80% are not reported. Effects with a spline in Q (identification only
from the change of schedule between years), percentage points (rotation sd):

| Outcome | cuts of 1-6% at scores 15-60 | bonuses of 0.5-1.75% at 75-100 |
|---|---|---|
| present in t + 2 (mean 0.68) | -2 to -15 (0.8-14) | +0.3 to +3.8 (1.1-5.3) |
| present, 2020 and 2021 dropped | -15 to +60, noise (4.5-82) | -0.3 to +5.7 (1.9-7.3) |
| final score in t + 2, points (mean 85) | -7 to +5, mixed signs (0.8-6) | -0.6 to -3.1 (0.3-1.2) |
| reports through an APM in t + 2 (mean 0.084) | +2.6 to +3.4 (0.5-2) | -0.2 to -0.9 (0.5-3) |

Verdict: weak. The cut effects come from performance years 2020 and 2021, the first years in
which cuts reached scores of 15-60, and also the years of the automatic COVID hardship exceptions
(rows at the threshold under a hardship are dropped), so low scorers in those years are probably
a selected group; with those two years dropped the cells are noise. Bonus effects are null. The year-to-year change of
schedule is confounded with the year's other rule changes (thresholds, scoring, eligibility).
Figures: `experiments/datasets/simulations/dose_schedule/settings/mips_present*.png`.

## Logit refit (Claude, 2027-01-01)

No payment adjustment: still in MIPS +1.3 pp (rotations -0.8 to +3.2; linear +0.8), without 2020-21 +0.4 (-1.0 to
+1.8). No effect found; 52-55% of clinicians are supported. Counting only clinicians with neighbours in the data at both doses
(all of them, with the local rule) the sign turns: -0.7 (-4.5 to +2.0) and -1.7 (-5.4 to +2.2). Two fold splits agree. Details: `../DOSE_SCHEDULE_DATASETS_20261028.md`, last section, and
`../simulations/dose_schedule/settings/LOGIT_SUMMARY.md`.
