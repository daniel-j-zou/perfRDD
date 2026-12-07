# Medicare SNF Value-Based Purchasing: payment adjustment by readmission score (Claude, 2026-12-06)

| Field | Value |
|---|---|
| **Q** | SNF VBP performance score (0-100) of payment year FY t: the larger of achievement and improvement points on the inverted 30-day readmission rate (SNFRM) of the performance period (CY 2017 for FY 2019, FY t-2 after; April-December 2019 for FY 2022). FY 2022-23: the score the rule would have given (`would_be_score`) |
| **Dose** | `A` = 100 (incentive payment multiplier - 1), % of Medicare Part A payments in FY t. Reference `a_ref = 0` (no adjustment) |
| **Rule class** | A logistic exchange function of the score, rescaled each year so that about 60% of the 2% withhold is paid back: about -1.97% at score 0 to +1.6, +3.1, +2.1, +1.8, +1.8% at 100 (FY 2019, 2020, 2021, 2024, 2025). FY 2022-23: measure suppressed, every facility -0.8% (flat) |
| **X** | log certified beds, for-profit, government (non-profit the reference), in a hospital, continuing-care community, baseline-period readmission rate (+ missing flag), state and year indicators (from the June t provider file) |
| **Y** | `readmit`: readmission rate (%) in FY t, from the FY t+2 file; `readmit_pre` (placebo): FY t-1, from the FY t+1 file; `staff`: total nurse hours per resident day in the June t snapshot; `staff_pre` (placebo): June t-1 |
| **n** | 82,060 facility-years, FY 2019-2025 (14,555 in 2019 to 10,431 in 2025); 60,967 with `readmit`, 63,869 with `readmit_pre` |
| **Source** | data.cms.gov "Nursing homes including rehab services" archive, June snapshots 2019-2026, and the FY 2027 SNF VBP Facility-Level Dataset (author's browser downloads, 2026-12-06) |

## Getting the data (author)

data.cms.gov answers scripts with 403 on provider-data. From a browser:
1. https://data.cms.gov/provider-data/archived-data/nursing-homes: the June snapshot of each
   year 2019-2026 (`nursing-homes_2019-06-09.zip` ... `nursing-homes_2026-06-24.zip`), into
   `data/raw/archive/`. CMS replaces the SNF VBP file once a year (the FY 2027 file was
   released 2026-12-02), so one snapshot a year has every program year; each June zip holds
   that FY's file (checked: FY 2019 ... FY 2026, one per zip).
2. https://data.cms.gov/provider-data/dataset/284v-j9fz: "Download full dataset (CSV)", into
   `data/raw/FY_2027_SNF_VBP_Facility_Performance.csv` (13,163 facilities, 89 columns).

## The rule

- **Score.** On the inverted rate p = 1 - RSRR, with the year's achievement threshold AT and
  benchmark BM (in each year's aggregate file): achievement 10 [9 (p - AT)/(BM - AT) + 0.5],
  0 below AT and 100 at or above BM; improvement 10 [10 (p - b)/(BM - b) - 0.5] in [0, 90]
  when p beats the facility's baseline-period b; the score is the larger. **Check:** this
  reproduces every reported score of FY 2019-21 and 2024-25 (61,647 facilities, largest
  difference 0.00), so the would-be scores of the suppressed FY 2022-23 are the rule's.
- **Multiplier.** A logistic function of the score, scaled for the year's budget (CMS does
  not publish its parameters in the file; the dose is the reported multiplier).
- **Low volume.** Facilities with fewer than 25 eligible stays get a net-neutral multiplier
  and a footnote; they are dropped (FY 2022: 4,213).
- **FY 2026 on** the score combines several measures (readmissions, infections, staffing
  turnover, ...), so those years are left out of Q.

## Caveats

- **Timing.** The FY t multipliers are published around the start of FY t; facilities can
  foresee them from their quarterly confidential feedback reports.
- **The placebo is not dose-free.** `readmit_pre` (FY t-1) comes under the FY t-1
  multiplier, which is correlated with FY t's. Only FY 2019's placebo (FY 2018) precedes
  the program.
- **Staffing** is the payroll data of a recent quarter (the first quarter of FY t in the
  June t snapshot), so it measures a quick response only.
- **COVID.** Readmission rates of FY 2020-22 and their year-to-year persistence differ from
  the other years; year indicators absorb only the level.

## Results (Claude, 2026-12-06)

`python -m experiments.scripts.dose_settings_figures snf_readmit snf_readmit_pre snf_staff
snf_staff_pre snf_readmit_nospline` (figures and numbers in
`simulations/dose_schedule/settings/`). Main specification: a spline in the score, so the
effect comes from the differences between the years' schedules at the same score, mainly the
flat FY 2022-23 against the logistic years. Folds by facility. R^2 of Q on X is 0.09, so eta
is nearly the score itself.

Utility of multiplying every adjustment by theta (theta = 1 today), mean change among
facilities whose new and current doses are both supported (range over the three role rotations;
regenerated 2026-12-07 with that rule, before: the new dose only):

| Outcome (mean) | theta = 0 (no program) | theta = 0.5 | theta = 1.5 | supported at 0 / 0.5 / 1.5 |
|---|---|---|---|---|
| readmission rate, FY t (20.36%) | +0.02 pp (-0.04, 0.14) | +0.60 (-0.02, 1.07) | -0.04 (-0.05, -0.03) | 32 / 56 / 57% |
| **placebo**: rate in FY t-1 (20.18%) | 0.00 (-0.04, 0.06) | **+1.85 (1.58, 2.22)** | +0.02 (-0.02, 0.05) | 32 / 62 / 54% |
| nurse hours per resident day (3.84) | -0.03 (-0.04, -0.02) | +0.04 (-0.23, 0.37) | +0.013 (-0.001, 0.025) | 30 / 54 / 55% |
| **placebo**: a year earlier (3.84) | -0.01 (-0.04, 0.03) | -0.05 (-0.16, 0.01) | -0.001 (-0.004, 0.002) | 29 / 47 / 55% |

**Reading.**
- **Cuts toward zero (theta 0.25-0.875) are not credible.** The readmission "effects" there
  (+0.25 to +0.60 pp) are matched or exceeded by the placebo's (+0.24 to +3.31 pp; five of
  the six rotation ranges exclude 0): the year-to-year comparison at the same score picks up differences in how
  scores predict later rates in the COVID years.
- **Where the placebo is clean** (no program, or adjustments 1.5 times today's), readmissions
  and staffing move by at most a few hundredths: -0.04 pp of a 20% rate, +0.013 nurse hours
  per resident day (about 47 seconds). At the program's size (about +/-2% of Medicare Part A
  payments) the money itself does not detectably change readmissions or staffing.
- Without the spline in Q (`snf_readmit_nospline`) the readmission curve is the same.
