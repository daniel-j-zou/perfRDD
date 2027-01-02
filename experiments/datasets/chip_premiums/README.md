# CHIP and Medicaid premiums for children as a dose schedule (Claude, 2026-12-05/06)

Requested by the author: "can you run these?" (2026-12-05), about the CHIP setting (outcome:
child insured) from the binary-outcome list of the same day.

| Field | Value |
|---|---|
| **Dose A** | monthly family premium (dollars) for children's Medicaid/CHIP at the family's income, in the child's state and year |
| **Score Q** | log(family income / poverty line), ACS `POVPIP` (top-coded at 501) |
| **Schedules** | one per state x year (January editions 2015-2020): 30 states charge a premium or enrollment fee above some income (the same 30 every year), 21 charge none (a flat $0 schedule); $0 below 151% of poverty everywhere; undefined above the state's upper income limit for children |
| **Outcome Y** | child insured (`HICOV`); public coverage (Medicaid, CHIP or other means-tested, `HINS4`) |
| **X** | child's age, sex, race and ethnicity, citizenship; householder's education, employment, hours, sex, age; family size, number of children; state, year |
| **eta** | family income relative to families with the same traits in the same state and year |
| **Reference dose** | $0 |

## Files

- `chip_premiums.csv` (tracked): 306 rows, editions January 2015-2020 x 50 states + DC.
  Children's income limits (Medicaid by age, separate CHIP, `chip_upper`) and premiums at 151,
  201, 251, 301 (and 351)% of poverty, the unit (monthly, quarterly, annual), family maximum,
  the printed cell (`premium_raw`) and footnotes. Transcribed by a Sonnet subagent from the
  KFF / Georgetown CCF 50-state survey tables with `build_chip_premiums.py`; sources and URLs in
  `SOURCES.md`; 10 random state-years re-checked against the PDFs by the subagent, and TX, PA,
  MD, IL, NC, MO (2018) looked over by Claude. No January 2014 edition has a premium table; the
  2021 and 2022 editions print none (premiums were waived or frozen during the public health
  emergency).
- `data/raw/kff/` (git-ignored): the PDFs. `kff.org` robots.txt allows all agents.
- `adapter.py`: `build()` extracts children 0-18 in households from ACS 1-year PUMS 2015-2019
  (`../aca_subsidy/data/raw/acs/`; 3,393,328 children, 3,348,279 with `POVPIP`); `frame()` adds
  score, outcomes and covariates. Insured 95.2%, public coverage 35.2%.
- `experiments/scripts/chip_dose.py`: dose assignment and the screen. The dose is a step
  between the published incomes (the premium at the highest listed income at or below the
  family's), the first printed amount (usually one child), divided by 12 or 3 for annual or
  quarterly amounts. Logs `runs/dose_schedule/log_chip_all.txt`.

## First screen (2026-12-06)

1,572,412 children with a defined dose, 380,883 with a premium above $0; R^2 of Q on X 0.376;
coverage 84-98% for premiums of $3-55 a month in every income bin from 100% to 400%.
Linear probability fits; effect in percentage points against $0 (rotation sd).

| Outcome, baseline | $3 | $11 | $20 | $40 | $55 |
|---|---|---|---|---|---|
| insured, linear in X | +0.15 to +0.22 | +0.5 to +0.7 | +0.7 to +1.1 | +1.2 to +1.6 | +1.8 to +2.2 |
| insured, spline in Q | -0.02 to +0.06 | -0.09 to +0.19 | -0.20 to +0.29 | -0.18 to +0.51 | +0.3 to +0.8 |
| public, linear in X | about -4 | -11 to -12 | -14 to -17 | -15 to -20 | -16 to -22 |
| public, spline in Q | +0.2 to +0.6 | -0.1 to +1.4 | -1.5 to +1.1 | -1.6 to -4.5 at 151%+ (sd 0.5-0.8) | -0.8 to -3.9 at 175%+ |

- Linear in X, the income gradient leaks into the dose effect (as for the ACA): insured rises
  and public coverage falls with income, and so do premiums.
- With a spline in the score, the effect comes from comparing states that charge with states
  that do not at the same income. Insured is flat; public coverage falls by 3-4.5 points at
  $40 a month at 201-400% of poverty (mean 39%). Taken together: premiums move children from
  public to private coverage rather than to no coverage.
- Weaknesses: the small-premium cells are slightly positive; identification is cross-state
  only (schedules hardly change within a state over 2015-2019), so state-specific income
  gradients of private coverage would bias it; the dose is approximated between the published
  incomes and ignores per-child amounts; the ACS cannot separate CHIP from Medicaid.

## Logit refit (Claude, 2027-01-01)

No premium: insured -0.01 pp (rotations -0.06 to +0.01), public coverage +0.17 (+0.05 to +0.26; linear +0.36; +0.09 under the local support rule), over
all children, 24% of whom pay a premium. No sampling error was computed. Details: `../DOSE_SCHEDULE_DATASETS_20261028.md`, last section, and
`../simulations/dose_schedule/settings/LOGIT_SUMMARY.md`.
