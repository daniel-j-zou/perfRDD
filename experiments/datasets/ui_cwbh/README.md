# CWBH unemployment claims (Landais 2015): weekly benefit schedules in five states, 1976-84

| Field | Value |
|---|---|
| **Q** | Highest-quarter earnings in the base period (LA, ID, MO, NM); WA uses the two highest quarters, which the file lacks (proxy: hqw and (bpw - hqw)/3). `load_dose()`: Q = score / the earnings at the cap kink of the claimant's schedule |
| **Threshold** | 1 (the cap kink) in every schedule; a floor kink below |
| **Treatment** | Dose A = weekly benefit amount from the formula, `clip(round(s / frac), min_b, max_b)`, as a share of the cap (`dose="relative"`, a_ref = 1) or in 1984 dollars (`dose="real"`) |
| **Rule class** | Kinked linear schedule; 19 state-period schedules in LA, ID, MO, NM (caps $85-205, $108-218 in 1984 dollars) |
| **X** | age, sex, race, education, dependents, household size, expected recall, industry, weeks worked, log(bpw / hqw) (sets potential duration), state x quarter-of-claim indicators |
| **Y** | `weeks_paid` (weeks of UI paid in the benefit year, all tiers; default), `duration` (first to last certified week, Landais's measure), `weeks_claimed`, `exhausted` (added 2026-12-06: 1 if tier-1 benefits paid `r2v36` reach the tier-1 entitlement `r2v26` less $1; 33.4% of the dose sample; 14,736 of the 15,103 claims with a tier-2 payment date `r2v37` count as exhausted). Washington, `load_wa(outcome)`: earnings, employment and recall after the claim from the state wage records (below) |
| **n** | 130,935 claims on the formula (LA, ID, MO, NM), 128,315 after trimming 1% tails of log Q; 107,140 people. WA adds 42,247 with an imputed score |
| **Source** | Landais (2015), "Assessing the welfare effects of unemployment benefits using the regression kink design", AEJ: Economic Policy 7(4); openICPSR 114581 (author's login) |

**Fit: the best UI data so far.** The formula reproduces 95.9% (ID), 97.5% (LA), 97.5% (MO) and
98.2% (NM) of reported benefits; 45% of claims are at the cap (the reference dose); R^2 of Q on X
is 0.44. Results: `DOSE_SCHEDULE_DATASETS_20261028.md` and
`simulations/dose_schedule/dose_applications_eval.tex`, Section 1b.

## Getting the data (author)

1. Sign in at https://www.openicpsr.org/openicpsr/project/114581/version/V1/view, download the
   project and accept the terms.
2. Unzip `Prog_AEJ_RKD/Data/` (2.3 GB), `Prog_AEJ_RKD/Programs/` and `LICENSE.txt` into `data/raw/`.

The first `claims()` call reads the week-level records (about 15 s) and caches one row per claim
in `data/processed/claims_<state>.parquet`.

## The rule

Parameters from Landais's state programs (`Programs/prog_<state>.do`), keyed on the date the
benefit year began; listed in `adapter.SCHED`. Rounding was read from the data (`rule_check`):
up to the next dollar everywhere, except Louisiana from 3 April 1983 (nearest dollar) and Idaho
from 1 July 1983 (down). Claims off the formula (2-4%) are dropped (`on_schedule=False` keeps
them). Landais instead drops claims on the wrong side of the kink and moves the others onto the
formula.

Sample filters follow `Programs/cleaning_cwbh_v1.do` and the state programs: monetarily
eligible, regular state UI, new claims, no denial, no separation disqualification (not recorded
in LA), benefit year begun before 1 Jan 1984 and after the first certified week in the state's
file, no gap of more than three weeks between certified weeks.

## Caveats

- **Data use.** The readme asks users to contact Bruce Meyer or Patricia Anderson for a formal
  agreement to use the CWBH files; the openICPSR deposit is CC BY 4.0. Settle this before
  publishing results.
- **Potential duration.** Tier-1 potential duration is min(maxdur, c x bpw / WBA), so a lower
  benefit lengthens it for claimants whose base-period earnings bind. The dose effect is the
  effect of the whole schedule. Extended benefits (EB, FSC) also changed potential duration in
  1980-83; the state x quarter indicators absorb their timing.
- **Washington** is left out of the default sample: its score is measured with error.
  `load_dose(states=STATES)` adds it with Landais's imputation (score = 25 x WBA in the interior).
- `WAwag.dta` (WA wage records) gives Washington a measured score and post-claim outcomes: see below.

## Washington wage records (Claude, 2026-12-06)

`Data/rawdata/WAwag.dta` holds Washington's quarterly UI wage records, 1979Q1-1983Q4, one row
per person, quarter and employer: 3,446,717 rows, 325,060 people, including 65,521 of the 65,753
WA claimants. `pwages` is the person's wages from that employer in the quarter (topcode 99,999,
4 rows), `fein` the employer id (0 = missing); `emp`, `totwage`, `taxwage` and `taxrate` describe
the employer. `wa_wages()` caches the person columns; `wa_frame()` and `load_wa(outcome)` use them.

- **Score.** The base period is the first four of the last five completed quarters before the
  quarter the benefit year began (tb). It lies inside the file for benefit years from 1980Q2:
  38,739 claims. The records reproduce the reported high quarter for 89.5% of these claims and
  base-period wages within 2% for 84% (exactly for 43%). With s = the average of the two highest
  quarters, WBA = s / 25 to the nearest dollar (down from 1 July 1983) matches 95% of interior
  claims whose base period matches and 91.6% of all claims; Landais's proxy score matches 4.5%
  of interior claims. Off-formula claims are dropped, as in the other states. The rounding is
  `WA_ROUND`, used only by `wa_frame`; the proxy path keeps `SCHED["WA"]["round"]` (up), so its
  sample (42,247 WA claims) is unchanged.
- **Outcomes** (1984 dollars; missing when the window passes 1983Q4): `earn_q1_3` and `earn_q5_8`
  (mean earnings a quarter in quarters 1-3 and 5-8 after tb), `employed_q1_4` (any earnings in
  quarters 1-4), `recall_q1_4` (earnings in quarters 1-4 from an employer that paid the claimant
  in tb or tb - 1), placebos before the claim `earn_pre` and `employed_pre` (quarters tb - 9 to
  tb - 6, the year before the base period), and `rel_*` = earnings / s. No measure of job
  satisfaction or of the job's quality beyond earnings and employer.
- **Check.** WA weeks paid reproduces the four-state result: every rate cut to 70% (60%) of
  today's changes weeks paid by -2.4 (-3.8) weeks; LA, ID, MO, NM give -2.15 at 70%.
- **Screen** (`python -m experiments.scripts.dose_settings_figures cwbh_wa_<outcome>`; figures in
  `simulations/dose_schedule/settings/`). Utility of cutting every rate to 70% and 60% of today's,
  cap fixed, over claimants whose new and current benefits are both supported (81-82% at 60%,
  87-88% at 70%); rotation range at 60%. Regenerated 2026-12-07 with that support rule (before:
  the new benefit only; every entry moved by under 1%):

  | Y | mean | 70% | 60% (rotations) |
  |---|---:|---:|---:|
  | earnings q1-3 ($ a quarter) | 2,145 | +874 | +1,336 (1,135 to 1,563) |
  | earnings q5-8 ($) | 2,429 | +1,041 | +1,607 (1,465 to 1,782) |
  | **placebo** earnings before the base period ($) | 3,586 | +932 | +1,387 (1,337 to 1,425) |
  | earnings q1-3 / s | 0.470 | +0.065 | +0.108 (0.084 to 0.130) |
  | earnings q5-8 / s | 0.553 | +0.075 | +0.126 (0.064 to 0.207) |
  | **placebo** earnings before / s | 0.724 | -0.023 | -0.031 (-0.038 to -0.023) |
  | employed in quarters 1-4 | 0.775 | +5.9 pp | +10.4 pp (7.4 to 12.3) |
  | **placebo** employed before | 0.916 | -1.3 pp | -1.8 pp (-2.2 to -1.0) |
  | back with a recent employer, quarters 1-4 | 0.464 | +5.2 pp | +9.5 pp (4.9 to 13.0) |

  Reading. Earnings in dollars fail the placebo: they scale with the score (Y roughly
  proportional to e^Q), which the additive baseline b(eta) + X'beta cannot absorb, so the fit
  puts the curvature into the dose. Employment and earnings relative to the score pass their
  placebos (small, opposite sign): lower benefits appear to raise employment within a year,
  mostly through returns to a recent employer. The relative-earnings gain is not replicated in
  the Upjohn data (`upjohn_rel_earn_post`: +0.024, -0.011 to +0.048) and the sign of the leakage
  depends on the scale of Y, so it is not yet credible.

