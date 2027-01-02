# Datasets for the dose-schedule extension (Claude, 2026-10-28)

The author asked for datasets that fit the continuous-dose setting of the advisor's draft
"Endogenous treatment intensity" (manuscript `dose_schedule_sketch.tex`), then: "I give you
access and download as much data as you'd like. Also, keep a list of potential datasets you
actually need me to do. Go try out, and see what sticks." This is groundwork for a possible
next paper, outside `PROJECT_SCOPE.md`.

## What the data must have

1. A dose (dollars, a percentage, a rate) set by a known formula from an observed score:
   A = s(Q, group).
2. Covariates that predict the score only partly, so units with the same dose differ in the
   latent part eta = Q - gamma'(1, X).
3. A reference dose (zero, a floor or a cap) held by many units across eta.
4. An outcome after the dose, and enough units.
5. Best: a second schedule for comparable units (another state, year, vendor or rate table),
   which makes the score-direction modifier testable (one one-to-one schedule cannot).
6. **The outcome is continuous or binary.** Continuous only from 2026-11-02; binary outcomes
   such as exit, default or coverage are allowed since 2026-12-05 (author: "I'm also fine with
   binary outcomes too, since we have machinery to tackle that"), fitted with the logit of
   `manuscript/binary_outcome_vlbw.tex`.
7. **Interpretable for a paper** (author, 2026-11-12): "A big component of success is
   interpretability. The goal is to present in a paper. I want the treatment to make sense,
   eta to be mostly interpretable." So the dose should be a lever a policymaker or clinician
   actually sets (a benefit amount, a grant, a drug dose), and X should be a natural set of
   observable traits, so that eta = Q - E(Q | X) reads as something nameable (earning
   capacity, need beyond what demographics predict, a patient's response). A higher R^2
   bought with covariates that make eta opaque (for example last year's outcome) is a bad
   trade.

## Method used

`experiments/methods/dose_schedule.py` (tests: `experiments/tests/test_dose_schedule.py`):
three-role rotation; OLS first stage; outcome fit with P_K(eta_hat), X, the tensor spline
P_k(eta_hat) x B(A) with f(e, a_ref) = 0 (or level indicators for a step schedule), and
(A - a_ref) Z; transport of every evaluation unit to every dose; averages within score bins.
`coverage` reports, for each score bin and dose, the share of the bin's units whose eta lies
inside the eta range (1-99%) of the units actually given that dose. Below about 90% the
transported value is an extrapolation. `modifier_test` adds (A - a_ref) T_hat,
T_hat = gamma_hat'(1, X), to the outcome fit; it is zero under the transport restriction
and has power only when the column is not absorbed by f (`r2_absorbed` < 1).

Runs: `python -m experiments.scripts.dose_schedule_apply <name>`, logs and JSON in
`experiments/runs/dose_schedule/`.

## Results so far

| Dataset | Dose on score | n | R^2 (Q on X) | Supported region | Main estimate | Modifier test | Verdict |
|---|---|---:|---:|---|---|---|---|
| `ui_upjohn` (new): WA 1988 + IL 1984 bonus experiments | weekly benefit / cap on log(score / cap kink); reference the cap (34% of claimants) | 27,038 | 0.51 | coverage 90-99% for doses 0.45-0.9 of the cap at all but the lowest score bin | weeks of UI paid: -2.7 to -3.2 at 60% of the cap vs the cap in the supported bins (mean 17.0; rotation sd 0.1-1.7), elasticity about 0.4 | -10.6 (se 4.3), r2_absorbed 0.98 | **sticks**; small n, two states, nominal dollars |
| `taxi` VTS | middle tip suggestion: $3 below $15, else 25% of the fare | 541,318 | 0.88 | 84-100% everywhere | tip +$0.32-0.41 at $3.75, +$1.47-1.60 at $6.25 vs $3, nearly flat in the fare | no power (r2_absorbed 1.00) | **sticks** with a linear baseline in distance; high doses unstable with a cubic baseline. Placebo (CMT rides with the VTS schedule, 2026-12-07): passes at $3.75 (0.05 vs 0.32 sd); at $5.50 0.38 vs 0.83 sd, so higher doses are partly leakage |
| `taxi` VTS + CMT | two schedules: VTS as above, CMT 20% of the fare at every fare (Haggag and Paci 2014: CMT 15/20/25%) | 1,019,330 | 0.88 | wide | tip about -$0.58 at $1, -$0.35 at $2, +$0.28 at $3.75, +$0.56 at $4.50, +$1.5-1.7 at $6.25 vs $3 | 0.028 (se 0.003): rejects | sticks; the rejection may reflect vendor differences (menus, fleets) |
| `ui_cwbh` (new, 2026-11-02): CWBH claims, LA, ID, MO, NM, benefit years 1976-83 (Landais 2015) | weekly benefit / cap on log(score / cap kink); 19 state-period schedules (caps $85-205); reference the cap (45% of claims); rule reproduced for 95.9-98.2% of claims after two rounding changes found in the data | 128,315 | 0.44 | coverage >= 90% for doses 0.45-0.9 of the cap in the middle score bins | weeks of UI paid: -2.3 to -3.5 at 60% of the cap, -1.5 to -2.7 at 75% (mean 14.2), elasticity 0.3-0.5; U at theta = 0.6: -3.1 (rotations 2.9-3.4). Budget-neutral cap 0.85 with rate x1.86: -0.32 weeks (rotations -0.33 to -0.31, 84% supported) | shares: absorbed (r2 1.00); in 1984 dollars: -0.075 (se 0.007), r2_absorbed 0.90, rejects | **sticks**: the main UI application. Data-use agreement to settle (readme: contact Meyer or Anderson). **Superseded 2026-11-19** by the main specification (exact schedule A = min(e^Q, 1), state among the modifiers): -2.2 to -4.5 weeks at 60% of the cap; estimates below 60% of the cap not robust; the family redesign shows no clear gain (see `manuscript/dose_schedule_applications.tex`, RESEARCH_LOG 2026-11-19) |
| `freddie_mac` (new, 2026-11-02): sample files 2008-2026 | up-front credit fee on the credit-score x LTV grid (fee not in the data) | 925,000 | 0.12 | about one 20-point band | not run; rates fall by about 8 bp at 11 of 12 grid cutoffs (640-740, 2009-22) against -1.6 at placebos | not run | does not stick: score barely predicted; grids would need rebuilding |
| `lending_club` (in hand) | interest rate (%) on the sub-grade rank; rate table by issue month (95% of loans at their cell's modal rate), many tables 2009-2013 | 171,175 | 0.40 | about +/- one grade of the rate's natural grade | default probability +0.6 to +1.8 pp at 15% vs 12% (grades B-D), +2.9 to +4.3 pp at 18% (grades C-E), where coverage >= 89% | 0.0002 (se 0.0003), r2_absorbed 0.96: not rejected | **sticks locally** |
| `erate` (in hand) | C1 discount (%), urban/rural matrices; reference 50% | 73,434 | 0.29 | NSLP share 5-57%, discounts 40-80% | log requested dollars next year +0.37 to +0.44 at 80% vs 50% (NSLP 33-62%) | 0.0005 (se 0.0001): rejects | partly; bunching at 49.5, low R^2 limits transport |
| `medicare_dsh` (new): IPPS impact files FY 2008-13 | DSH add-on (%) on the DPP: 0 to 15%, then 2.5% + 65% of the excess to 20.2%, then 82.5%; 12% cap for small hospitals; reproduced for every hospital-year 2007-27 but one | 19,061 | 0.37 | DPP 15-30% | exit by t+2: -0.9 to -1.1 pp at 2.5%, -2.4 to -2.6 pp at 8%; log Medicare cases t+1: +3% at 2.5%, +8 to +10% at 8%. Formula cut to 25% (as in FY 2014) for hospitals at <= 16%: exit +2.2 pp (rotations 1.5-2.8), cases -5.3% (1.8-7.3) | 0.0007 (se 0.0003), r2_absorbed 0.99 | **sticks**; DPP is CMS's projection basis, mild excess mass above 15%, financial outcomes need HCRIS. Placebo (ownership, 2026-12-07): mild leakage (1-2 pp, 0.05 sd); removing DSH lowers cases 6% (0.20 sd); smaller changes are within the leakage |
| `ca_lcff` (new): LEA-years 2020-21 to 2024-25 | concentration grant ($/ADA) = c x base x max(UPP - 0.55, 0), c = 0.50 then 0.65; reproduced to the dollar for districts | 10,645 | 0.82 | most bins for grants up to $1,500 | CAASPP % met next spring: ELA +0.7 to +2.3 pp at $1,000/ADA (math +1.1 to +1.9) in supported bins; c = 0 lowers ELA by 0.9 pp (rotations 0.3-1.5) | 0.0000 (se 0.0038): not rejected | **sticks**; small n, persistent score, COVID years, charter caps. Placebo (spring-2015 scores, 2026-12-07): **fails** for math (2.3 of 2.8 points), half for ELA (1.0 of 2.2): not credible as it stands |
| `medicare_ma_benchmarks` (new): counties 2017-26 | MA benchmark % (quartile steps, blended with last year) on the FFS rank; reproduced for 50,296 of 50,298 county-years | 31,181 | 0.51 | middle ranks | change in MA penetration: mostly 0 to +0.9 pp, rotation sd as large | 0.06 (se 0.04) | weak: clean rule, near-null and noisy effects; pre-ACA cap binds for 23% |
| `title1` (new): school districts, F-33 FY 2016-19 | Targeted-Grant weighted formula children per child on the SAIPE poverty share (convex, kinks at 15.58/22.11/30.16/38.24%, zero below 5%) | 43,205 | 0.59 | low and middle poverty bins | current spending per pupil: about -$60 to -$160 at supported doses, rotation sd $190-500 (mean $12,463); the formula predicts actual Title I money only as well as a line in the poverty share (R^2 0.52) | absorbed (r2 1.00) | does not stick: small, blurred dose; only 5% at dose 0 |
| `cms_esrd_qip` (new): dialysis Quality Incentive Program, PY 2014-2024 | Medicare payment cut 0 / 0.5 / 1 / 1.5 / 2% on TPS minus the year's minimum (10-point steps); reproduced for 91,681 of 91,681 facility-years | 57,328 | 0.46 (0.25 within year) | cuts of 0.5-1% for facilities 0-30 points below the minimum | TPS two years later: -0.4 to +1.5 points for a 0.5-1% cut (sd of Y 16.5; rotation sd 0.3-1.4), i.e. no detectable effect; 1.5-2% cuts too rare (768 and 451 facility-years) | 0.04 (se 0.06): not rejected | weak: clean rule and no bunching, but a null effect and rare high doses. Another session has a duplicate `esrd_qip/` (NBER mirror) |
| `cms_hrrp` (new): readmissions penalty | continuous cut, capped at 3%, from six readmission ratios (multi-score) | 10,608 | 0.14 | not run | not run | not run | weak fit: several scores, 84% already penalised at the heart-failure kink |
| `nhanes_lunch` (in hand) | free / reduced / paid lunch on the income-poverty ratio | 12,730 | 0.31 | wide | noisy, signs change across bins | not run | does not stick (small n, eligibility not take-up) |
| `mimic_titration` (new, 2026-11-12; open 100-patient demo only) | heparin: infusion rate change (units/kg/h) on aPTT, a 4-step nomogram (raise < 55 s, no change 55-90, lower 90-120, hold > 120); insulin: sliding-scale units on finger-stick glucose; potassium: KCl on serum K | heparin 209 events (21 patients); insulin 808 / 328; potassium 981 | heparin 0.23, insulin 0.58-0.70, potassium 0.48 | not run beyond potassium (pipeline check only) | heparin nomogram matches 81% of titrations, 61% at "no change", next aPTT after a median 7.4 h; insulin scales differ by patient and must be inferred (75-84% per-patient match); potassium is discretionary (half the draws below 3.5 get none) | - | **heparin promising** (needs full MIMIC-IV: about 137,000 titrations projected); insulin promising with caveats; potassium does not fit |
| `wc_injury` (new): workers' compensation, KY and MI (Meyer, Viscusi and Durbin 1995; R package `wooldridge`) | weekly benefit = min(2/3 wage, cap), cap raised in each state | 7,150 | 0.35 | little: the published sample drops middle earners, so low and high earners barely overlap in eta (35% KY, 21% MI) | log weeks: high earners +0.20 after the cap rise, low earners +0.01 (MVD's difference in differences) | - | weak: the design reduces to MVD's comparison |
| `medicare_wage_index` (new): FY 2016-2023 | low-wage-index boost = 0.5 x max(p25 - wage index, 0), FY 2020-24; reproduced 100% | 14,547 hospital-years | 0.71 | wide | log average hourly wage four years on: -0.015 to +0.019 at boosts of 1-3 points, same size as a placebo on FY 2018-19 | absorbed (r2 1.00) | weak: null, abstract dose |
| `medicare_ime` (new): FY 2005-2024 | IME = c x [(1 + residents per bed)^0.405 - 1]; reproduced 100% | 61,997 | 0.36 | low doses only | log cases noisy, high doses explode | -0.0006 (se 0.0002), r2 0.99 | does not stick: reference is a mass at r = 0 |
| `ma_chapter70` (new): FY 2016-2025 | aid above base per pupil = max(foundation gap, minimum aid $0-160); reproduced 83-100% by year, every miss a published overlay | 2,268 district-years | 0.90 (0.39 without last year's gap) | most bins up to $250 | MCAS ELA % met: +0.5 to +2.7 at $250 vs $30; unstable across seeds at $500+ | not rejected (r2 0.97) | weak: few large doses, eta opaque |
| `mi_proposal_a` (new): FY 2001-2024 | foundation-allowance increase above the basic increase (2x formula, catch-ups, equity payments); reproduced 99.4% | 11,349 district-years | 0.31 within year | only near the minimum (77% of district-years sit exactly at it) | change in current spending: negative, -50 to -100 $/pupil at small doses; test scores need a manual download (MI School Data disallows bots) | not rejected | weak |
| `cep_meals` (new): Texas school sites 2016-2026 | offered free-claiming share = 1{ISP >= 0.40, 0.25 from 2024-25} x min(1, 1.6 ISP) | 57,310 site-years | 0.63 | wide | lunch participation +0.010 to +0.035 at offered 0.64-0.85; adoption is chosen at group and cycle level, no jump at the threshold | -0.545 (se 0.050): rejects | weak |
| `snap_foodaps` (new): FoodAPS-1 public file, 2012-13 | SNAP benefit = maximum allotment - 0.3 x net income | 1,288 households | 0.34 | - | unstable | - | does not stick: public file cannot reproduce the benefit (15-22% in the recorded $50 bin) |

Partly built: `chile_sep` (Art. 16 tiers verified against the law text for 2008, 2011 and 2012; SIMCE school files and
covariates in hand). The score Q is blocked: datosabiertos.mineduc.cl and the other MINEDUC hosts did not answer
from this machine on 2026-10-28, so `load_dose()` raises FileNotFoundError and the registry skips it. Still down on
2026-10-29 from this machine and in the author's browser; the author put it on hold ("keep chile pending").

Figures and a short evaluation: `simulations/dose_schedule/dose_applications_eval.tex` (alpha, psi and U
for UI (Upjohn and CWBH), DSH, LCFF, taxi and Lending Club), made by `experiments/scripts/dose_schedule_figures.py`.

## Interpretability ranking (2026-11-12)

The author's test (criterion 7): does the dose make sense as a lever, and does eta have a
plain meaning? Settings that run but fail this test are not paper material.

| Setting | Dose | What eta means | Fit for a paper |
|---|---|---|---|
| UI, CWBH (and Upjohn) | weekly benefit as a share of the cap: the replacement rate and the cap are the policy | log best-quarter earnings relative to claimants of the same age, sex, race, education, family, industry, work history, state and quarter: pay level relative to similar workers | **best**: stable effects, alpha smooth in eta |
| Heparin (MIMIC) | change in the heparin rate set by the nomogram | aPTT relative to what the previous aPTT, the current rate and patient traits predict: how much more anticoagulated the patient is than expected | **strong if the full data are obtained**; eta partly includes lab noise |
| Taxi | the middle tip suggestion | fare beyond distance and time: mostly traffic delay | clean mechanics, trivial policy |
| Medicare DSH | add-on % of each payment | low-income patient share beyond size, teaching and location: safety-net intensity | readable, but the only continuous outcome is volume |
| LCFF | concentration grant $ per student | with the current X (race shares, last year's score) opaque; with a plain X (county, size, type, grades) the high-need share relative to similar LEAs in the county, but then R^2 falls to 0.25 and only high-need LEAs are supported (+1.7 to +3.5 points at $1,000, UPP 0.7-0.85) | trade-off between interpretability and support |
| Insulin (MIMIC) | sliding-scale units | glucose beyond what the last value and insulin predict | scales must be inferred |
| Lending Club | interest rate | Lending Club's information beyond the borrower data | local only |
| Others (wage index, IME, Chapter 70, Proposal A, CEP, SNAP, workers' comp) | abstract dose, chosen dose, or rule not reproduced | eta opaque or the score degenerate | no |

## Lessons so far

- **Transport distance is limited by sd(T).** A dose given at score q' reaches units at
  score q only through units with the same eta, i.e. units whose T differs by q' - q. With
  R^2 = 0.3-0.4 (E-Rate, Lending Club) only neighbouring doses are supported; with
  R^2 = 0.9 (taxi) every dose is.
- **The baseline in X carries identification.** Units at high doses have X outside the
  range of the reference units (long taxi trips), so the baseline must extrapolate: linear
  in X (Model 2) gives stable answers; a cubic in distance makes the high-dose taxi
  estimates explode.
- **Steps and several schedules make the transport restriction testable.** With one
  one-to-one schedule the modifier column is absorbed (taxi VTS: r2_absorbed 1.00).

## AUTHOR TO-DO (downloads Claude cannot do)

| Dataset | Why it matters | What to do |
|---|---|---|
| ~~CWBH UI microdata~~ | done 2026-10-29 (author); adapter `ui_cwbh` built 2026-11-02 | CWBH data use: the readme asks users to contact Bruce Meyer or Patricia Anderson for a formal agreement; decide whether to write before publishing |
| ~~Freddie Mac single-family loan-level data~~ | done 2026-10-29 (sample files 2008-2026, 5.5 GB) | screened 2026-11-02: does not stick (R^2 0.12) |
| Kentucky KEES scholarship (KYSTATS) | award rises with GPA and ACT; latent ability score | data request with an MOU at https://kystats.ky.gov/Reports/IndividualDataRequest (up to 4 months) |
| Texas ERC (Pell) | Pell award = max - EFC | proposal and fee (https://texaserc.utexas.edu) |
| HRRP FY2023 supplemental file | the cms.gov FY2023 page links the FY2024 ZIP by mistake | download the real FY2023 IPPS final-rule supplemental file by hand into `experiments/datasets/cms_hrrp/data/raw/supp/hrrp_fy2023.zip` |
| ESRD QIP minimum TPS for PY2020, 2021, 2023 (59, 56, 83, read from the data) | no CMS fact sheet for those years | optional: confirm in the ESRD PPS final rules |
| Medicare DSH financial outcomes | margins and uncompensated care | the HCRIS Hospital-2010 cost reports are public on cms.gov; say if a parser should be written |
| LCFF 2016-17 to 2018-19 (more years at c = 0.50) | a second schedule with more data | **No statewide file (checked in a browser, 2026-12-06).** Before 2019-20 CDE has the LCFF components only per LEA ("LCFF Funding Snapshot", one LEA at a time) or per county ("Web Exhibits"); the statewide "Funding Excel Files" are payment summaries without the UPP or the grants. 2018-19 (the first fully funded year) could be rebuilt from the static CALPADS unduplicated-count and enrollment files with the statutory rates; not done |
| SEDA district test scores (for Title I) | achievement outcomes | entering an e-mail at https://edopportunity.org/opportunity/data/ accepts a data use agreement; download district achievement CSVs into `experiments/datasets/title1/data/raw/seda/` |
| Chile SEP priority-student files (on hold, author 2026-10-29) | the score Q for `chile_sep` | when datosabiertos.mineduc.cl answers (it may need a Chilean IP), run `experiments.datasets.chile_sep.download`; else ask estadisticas@mineduc.cl, or decide whether Internet Archive copies of the official files are acceptable |
| Spain MCVL (UI with dependent-based caps) | large administrative UI data | institutional application (https://www.seg-social.es/descarga/es/120853); eligibility of non-EU institutions unclear |
| **MIMIC-IV full access** (for heparin, insulin) | the best medical setting: about 137,000 heparin titrations projected | PhysioNet account with institutional e-mail (https://physionet.org/register/); CITI "Data or Specimens Only Research" via the "Massachusetts Institute of Technology Affiliates" affiliation (https://physionet.org/about/citi-course/), upload the training report; apply for credentialing with your supervisor as reference (https://physionet.org/settings/credentialing/); sign the DUA (https://physionet.org/sign-dua/mimiciv/3.1/). PhysioNet warned of review delays on 2026-06-18. Steps and export SQL in `mimic_titration/README.md` |
| All of Us (statins) | LDL before and after statins, the 2026 guideline change (7.5% -> 3% risk) as a second schedule | confirm that U-M has a signed DURA (Confirm DURA tool at https://www.researchallofus.org/register/ or aoudurasupport@vumc.org); then register, verify identity, training, code of conduct; $300 initial credits |
| Michigan test scores (optional; Proposal A is weak) | outcome for `mi_proposal_a` | MI School Data disallows bots: download M-STEP grades 3-8 district files by hand (https://www.mischooldata.org/grades-3-8-state-testing-includes-psat-data-performance) into `mi_proposal_a/data/raw/mischooldata/` |
| Chapter 70 archive copies (optional) | FY 2016-22 spreadsheets came from the Internet Archive | say whether archive copies of the official DESE files are acceptable, or ask sfinance@doe.mass.edu |
| SNF Value-Based Purchasing facility files (FY 2019-2026) | budget-neutral incentive multiplier, logistic in the performance score; FY 2022-23 flat (readmission measure suppressed) as a second schedule; about 14,000 SNFs a year; outcome = readmission rate in the payment year (from the file two years later) | data.cms.gov answers 403 to scripts on provider-data. From a browser, on the "Nursing homes including rehab services" archived-data page of data.cms.gov, download one monthly archive zip per year for 2019-2025 (e.g. the June file) and the current "SNF VBP Facility-Level Dataset" CSV (dataset 284v-j9fz), into `experiments/datasets/snf_vbp/data/raw/`. **Downloaded 2026-12-06** by the author: the June snapshots 2019-2026 in `raw/archive/` (each holds that FY's facility file, FY 2019-2026) and `raw/FY_2027_SNF_VBP_Facility_Performance.csv` (13,163 facilities, 89 columns); adapter not built |
| Canada Child Benefit (Canadian Income Survey public use microdata, catalogue 72M0003X) | benefit by family net income, number and ages of children; the 2016 reform as a second schedule; outcome mother's employment | Statistics Canada's site runs a bot check that Claude does not pass. From a browser, download the CIS PUMF for several years on both sides of July 2016 (e.g. 2014-2019) into `experiments/datasets/ccb/data/raw/`. **2017-2019 downloaded 2026-12-06** (`raw/cis_pumf/`, fixed-width text plus PDF dictionaries). 2016 and earlier are sold only on DVD, so the 2016 reform is lost as a second schedule; 2020-2022 are online (the 2021 young-child supplement could be a second schedule, mixed with COVID benefits). Adapter not built |
| ARDSNet ALVEOLI (BioLINCC) | two randomized PEEP-FiO2 tables; outcome mortality; 549 patients | BioLINCC request (account, research plan, IRB approval or exemption, data use agreement) |
| DiaTrend (optional) | insulin pumps with the bolus calculator's suggested correction and the patient's settings (54 subjects); AZT1D failed for lack of these | Synapse account, the Certified User quiz and the data-use click-through (https://www.synapse.org/); expect manual overrides and automatic boluses to limit it |

## Scan of 2026-12-05: binary outcomes allowed (Claude)

The author allowed binary outcomes (2026-12-05), asked for "better data settings", then "Get
the data, and think of other potential data settings", with the steer: "I expect good data in
medical settings with actual doses of treatment, or in social sciences with different levels
of economic treatment." Two Sonnet subagents scanned (web only, no downloads); Claude ranked
the results. Details and URLs in the research log entry of the same date.

**Built (data only):** `aca_subsidy/`, the ACA premium tax credit. Dose: the applicable
percentage (share of income expected for the benchmark plan) by income relative to poverty;
schedules 2014-20, 2021-25 and 2026, table verified from the IRS Revenue Procedures. Outcome:
insured (binary). ACS 2014-19, 2021-24 and CPS ASEC 2021-26 on disk. R^2 of log income-to-poverty
on X in ACS 2018: 0.33 with work and occupation (UI CWBH 0.44).

**Social science, ranked:**

| Rank | Setting | Dose and rule | Outcome | Data | Main weakness |
|---|---|---|---|---|---|
| 1 | ACA premium subsidies | applicable percentage by income/poverty | insured | ACS, CPS (open) | income measured with error; employer-offer ineligibility unobserved; 2021 change coincides with pandemic Medicaid rules |
| 2 | CHIP premiums for children | monthly premium by family income/poverty, state x year schedules; $0 below the premium start | child insured (any coverage) | ACS (open); schedules from the KFF/Georgetown 50-state surveys | schedules listed only at selected incomes; ACS cannot separate CHIP from Medicaid |
| 3 | Canada Child Benefit | benefit by family net income (believed to be the prior year's; not verified), number and ages of children; 2016 reform as a second schedule | mother's employment; low-income status | Canadian Income Survey public files | reference dose unclear; labour-supply results disagree |
| 4 | State UI formulas in SIPP | weekly benefit by prior earnings, state x year | UI receipt, re-employment | SIPP (open) | few claimants; adds little to CWBH |

Dropped: TANF (the score is earnings, which the benefit changes), VA disability pay (the
rating reflects work capacity), Brazil FPM transfers (eta not nameable), German BAfoG (small
SOEP samples), Massachusetts CommCare (good data restricted), child-care copays (dose not in
survey data), Medicare Advantage rebate shares and Italian mayors' pay (weak). Paid family
leave: the brief's premise was wrong (California SB 83 lengthened leave; SB 951, effective
2025, raised the low-earner rate) and no public leave-taking data were found.

**ACA screen (same day):** support is good (R^2 0.51 on the CPS, coverage 78-97%), but the
additive baseline lets the income gradient of coverage into the dose effect (wrong sign), and with
a flexible income control only the 2021 change identifies the effect, which coincides with
pandemic Medicaid continuous enrollment: null and imprecise. Details in `aca_subsidy/README.md`.

**Medical, ranked** (Sonnet subagent, web only; nothing here is open data, every route needs an
application or credentialing; adherence to the protocol is not verified in any named dataset):

| Rank | Setting | Dose and protocol | Outcome | Access | Main weakness |
|---|---|---|---|---|---|
| 1 | Heparin and insulin nomograms in MIMIC-IV plus eICU-CRD (208 hospitals, 2014-15, over 200,000 admissions) | infusion rate by aPTT or glucose; hospitals as second schedules | aPTT or glucose in range (binary), next value (continuous) | one PhysioNet credentialing, separate DUAs | eICU drug rates need reconstruction from mL/h and concentration; hospital protocols not documented |
| 2 | Artemether-lumefantrine and other antimalarials by weight band (WWARN/IDDO pooled trials; AL dose study 14,327 patients) | tablets by weight band, so mg/kg is a sawtooth in weight; other drugs have other bands | day-7 lumefantrine level (continuous), PCR-adjusted failure (binary) | IDDO data access application (timeline, fee unknown) | dose flat within a band; reference is the lowest band, not zero; eta = weight beyond age and height (nutrition) is nameable |
| 3 | Carboplatin by the Calvert formula with GFR capped at 125 mL/min (NCTN trial archive, now via dbGaP) | AUC x (min(GFR, 125) + 25): a capped dose, like the UI cap | platelet nadir (continuous), grade 3-4 toxicity (binary) | dbGaP request (steps not verified) | cap often not recorded; few trials share one formula |
| 4 | ARDSNet ALVEOLI (BioLINCC), lower vs higher PEEP-FiO2 tables | PEEP from FiO2; two randomized tables | mortality, oxygenation | BioLINCC request | 549 patients; FiO2 is itself set by clinicians |
| 5 | Epoetin dosing by hemoglobin in dialysis (USRDS) | units per week by Hb | Hb, transfusion | free, DUA + IRB, US only | facility protocols vary and are not observed |

Also listed and weaker: Michigan anticoagulation registry (warfarin by INR; collaboration only),
AmsterdamUMCdb and SICdb, HALF-PINT and NICE-SUGAR insulin trials (availability not found),
BSA-capped chemotherapy in Vivli or Project Data Sphere (the cap is rarely a recorded variable),
neonatal dosing (no dataset found), WHO weight-band HIV dosing (no data route found).

## Quick-access tests and figures, 2026-12-05/06 (Claude)

The author: "i need data that does not take weeks. find more data", then "and test them";
"can you run these?" (CHIP, Canada Child Benefit, ARDSNet); then "try exhaustion as Y for UI.
Also give me figures for every setting you try, I want utility and the estimation of alpha,
and in the photos include Y, X, Q, \eta". Only data that could be fetched without an
application were tested; the rest are in the AUTHOR TO-DO table.

| Setting | Access | Dose and rule | Test | Verdict |
|---|---|---|---|---|
| `mips_qpp` (new): MIPS payment adjustments, performance years 2017-2024 | open static CSVs on data.cms.gov (rate-limited) | payment adjustment (% of Part B payments in year t + 2) on the final score; one schedule per year (threshold 3 to 75 points, cuts to 9%, bonus above 70-89) | with a spline in the score, cuts of 1-6% lower "still in MIPS at t + 2" by 2-15 points at scores 15-60, but only through 2020-21; without those years the cells are noise; bonuses null (`mips_qpp/README.md`) | weak |
| `chip_premiums` (new): CHIP / Medicaid premiums for children, 51 state schedules x 2015-19 | KFF / Georgetown tables (transcribed), ACS children | monthly family premium by income relative to poverty | with a spline in the score, insured flat; public coverage -3 to -4.5 points at $40 a month at 201-400% of poverty (`chip_premiums/README.md`) | partly sticks; cross-state identification only |
| `sfpark` (new): San Francisco demand-responsive meter rates, 2011-13 | open (SFMTA evaluation page) | rate change by band occupancy in the last period: +$0.25 at 80%+, 0 at 60-80, -$0.25 at 30-60, -$0.50 below 30 | the published rule reproduces at most 65-66% of the 64,908 block-hour rate changes; half of the bands at 30-60% got no change | does not fit: a fuzzy rule |
| `azt1d` (new): type 1 diabetes pumps and CGM, 25 subjects | open (Mendeley, CC BY 4.0) | correction insulin by glucose, target and sensitivity | within-subject correlation of correction with glucose 0.45-0.49 (manual) and 0.02 (automatic); settings for 2 of 25 subjects | does not fit |
| `snf_vbp` (new): SNF Value-Based Purchasing, payment years FY 2019-2025 | author's browser downloads (data.cms.gov blocks scripts) | multiplier (% of Medicare Part A) logistic in the readmission score, a new curve each year; FY 2022-23 flat at -0.8% (scores rebuilt; the formula reproduces every reported score) | spline in the score: readmissions and nurse staffing move by at most a few hundredths where the placebo (the year before) is clean; between, the placebo shows larger "effects" (`snf_vbp/README.md`) | null: the money does not detectably move readmissions or staffing |
| `ccb` (new): Canada Child Benefit, Canadian Income Survey 2017-19 | author's browser downloads (StatCan bot check) | benefit by family income, number and ages of children; dose = schedule at current income (correlation 0.95 with benefits received) | food insecurity: wrong sign, then a wide null with an income curve per number of children; the placebo (major earner's degree) fails in both (`ccb/README.md`) | not credible: composition drives both benefit and need |
| ARDSNet ALVEOLI | BioLINCC application | PEEP by FiO2, two randomized tables | not run | needs an application (to-do) |
| FEMA Individuals and Households Program | OpenFEMA (open) | repair award on verified loss, capped | field lists only | set aside: no outcome after the award |
| NFIP policies | OpenFEMA (open) | premium from the rate table | field lists only | set aside: no policy identifier, so no take-up or renewal outcome |
| Hospital Value-Based Purchasing | IPPS impact files on disk (`medicare_dsh`) | adjustment linear in the total performance score | not run | low priority: about +/-2% of base payments, like ESRD QIP (null) |

**UI exhaustion (CWBH, 2026-12-06).** New outcome `exhausted` (tier-1 benefits paid reach the
tier-1 entitlement; 33.4% of claims). Linear probability, main CWBH specification. Against the
cap, at the median eta: -24 points at 45% of the cap, -12 at 60%, -7 at 75%, -1 at 90%; larger
for higher eta at the same benefit. Utility, over claimants whose new benefit is supported:
every replacement rate cut to 60% lowers exhaustion by 10.8 points (rotations 9.8-11.4; 85% of
claimants supported); a budget-neutral lower cap with a higher rate (same predicted UI dollars)
raises it by 1.8-1.9 points at caps 0.84-0.88 (rate x1.30-1.57). Part of the effect is
mechanical: the entitlement is min(26 x WBA, a share of base-period earnings), so a lower
benefit lengthens potential weeks.

**Figures** (`experiments/scripts/dose_settings_figures.py`; PNG, PDF and the plotted numbers in
`simulations/dose_schedule/settings/`): `cwbh_exhausted`, `chip_insured`, `chip_public`,
`aca_insured`, `aca_marketplace`, `mips_present`, `mips_present_no2020_21`. Each shows
alpha_hat by eta at three doses, alpha_hat by dose at the eta quartiles, and the utility of a
one-parameter family, with a box defining Y, A, Q, X, eta and Z. The utility averages over the
units whose new dose is supported at their eta (from 2026-12-07: new and current dose both
supported; numbers below regenerated): the tensor fit is wild where no unit has that
(eta, dose) pair (CWBH weeks paid at eta = 1.2, a = 0.6: +210, -9 and +59 weeks in the three
rotations), and averaging over all units let one rotation drive the mean. Utility of "no
premium / no contribution / no adjustment" against today (percentage points, rotation range):
CHIP insured -0.01 (-0.06 to +0.02); CHIP public coverage +0.36 (+0.23 to +0.47), over all
children with a defined premium, 24% of whom pay one; ACA insured -0.9 (-8.3 to +3.4); ACA
marketplace +1.6 (-0.9 to +4.5); MIPS still in MIPS +0.8 (-1.5 to +2.7; 55% supported);
MIPS without 2020-21 +0.2 (-1.6 to +2.1; 52% supported). All of these are noise except CHIP public
coverage, whose effect changes sign with eta (positive below eta = -0.5), a sign of leakage.

**SNF VBP and Canada Child Benefit (2026-12-06).** The author: "build everything. Then, give me the results". Both built from the author's browser downloads, with figures (`snf_readmit`, `snf_readmit_pre`, `snf_staff`, `snf_staff_pre`, `snf_readmit_nospline`; `ccb_{food_insecure, housing_need, degree}` with `_bykids` variants and `ccb_food_insecure_nospline`). SNF VBP: the flat FY 2022-23 against the logistic years at the same score; where the placebo is clean (no program, or 1.5 times today's adjustments), readmissions change by -0.04 to +0.02 pp of a 20.4% rate and nurse staffing by -0.03 to +0.013 hours per resident day; for partial cuts the placebo shows +0.2 to +3.3 pp, so those cells are not credible. CCB: the degree placebo fails (+1.1 to +2.3 pp at 1.5 times the benefit); not credible with one cross-section a year.

**Placebos for DSH, LCFF and taxi (2026-12-07).** The author: "run placebos on DSH and LCFF", then "run the taxi placebo too". Details and tables in the three READMEs; figures `dsh_*`, `lcff_*` and `taxi_*` (`dose_settings_figures.py`). Medicare DSH has no year without the dose, so the placebo is ownership (government, for-profit) from each hospital's first CMS-2552-10 cost report, a trait related to the DPP that the payment cannot change in a few years. Without a spline in Q the placebos are 1-2 pp with every rotation on one side at one theta each (about 0.05 residual sd); removing DSH lowers Medicare cases by 6.3% (rotations 0.2-10.6%, 0.20 sd), and 6.0% with ownership in X; smaller changes (theta 0.5, 1.5) are the size of the leakage. With a spline in Q (only the 12% cap left) the for-profit placebo is -5.4 pp: not credible. LCFF: the placebo is the LEA's spring-2015 score (first Smarter Balanced year; LCFF about 38% phased in), on the 8,762 LEA-years that have one, with no earlier score in X on both sides. Removing the concentration grant "lowers" 2015 math by 2.3 points against 2.8 for the later scores, and 2015 ELA by 1.0 against 2.2: most of the math effect and half the ELA effect is leakage. With the 2015 score in X: -1.7 points (ELA and math); with the post-LCFF lag (2026-10-28): -0.9 and -1.1, which cannot be placebo-tested. Taxi: the placebo is the other vendor's (CMT) rides with the VTS schedule assigned (plus trip minutes and passenger count, fixed before the tip screen). At $3.75 (the $15 jump) the CMT placebo is +$0.04 (0.05 sd) against +$0.34 (0.32 sd) for VTS tips; at $5.50 it is +$0.32 (0.38 sd) against +$0.88 (0.83 sd), and trip minutes show -1.4 (-0.30 sd): the jump holds up, the higher doses are partly leakage. Passenger count passes. **Utility support rule changed** (all settings figures regenerated): the utility now averages over units whose new and current doses are both supported at their eta; before, only the new dose was checked, which in DSH let a few hospitals with an extrapolated gain at today's dose into the theta = 0 mean (+526 log points instead of -0.08). The earlier settings moved by under 1% (UI, SNF) or within their rotation ranges (CCB at theta = 0, ACA); their READMEs now quote the regenerated numbers.

**Next-job outcomes (UI, 2026-12-06).** The author asked whether exhaustion is bad and for a
next-job outcome. No UI data here measure job satisfaction; the CWBH files of LA, ID, MO and NM
end with the claim. Two sources give earnings after the claim: Upjohn's `earn_post` and the CWBH
Washington wage records (`WAwag.dta`, 1979-83, now used by `ui_cwbh.load_wa`; they also give
Washington a measured score, matching 91.6% of benefits instead of the proxy's 4.5% of interior
claims). Results (details and table in `ui_cwbh/README.md`): earnings in dollars fail a placebo
(the same model finds +$1,387 a quarter "from" a 60% benefit in the year before the claim), so
they are leakage; employment within a year (+10.4 pp at 60%, placebo -1.8) and recall to a recent
employer (+9.5 pp) pass; earnings relative to the score rise (+0.11 to +0.13 at 60%) in
Washington but not in the Upjohn data (+0.02). Figures: `upjohn_earn_post`,
`upjohn_rel_earn_post`, `cwbh_wa_{weeks_paid, earn_q1_3, earn_q5_8, earn_pre, rel_earn_q1_3,
rel_earn_q5_8, rel_earn_pre, employed_q1_4, employed_pre, recall_q1_4}`.

**Job quality (UI, 2026-12-10).** The author asked for outcomes that separate good employment
from underemployment. The Washington wage records give weeks worked by employer and quarter, so
a weekly wage (wages / weeks worked). Cutting every rate to 60% of today's: a full 13-week
quarter within a year +10.1 pp (mean 0.395; placebo before the claim +0.4, passes); re-employed
at >= 90% of the base-period weekly wage +13.6 pp (mean 0.442; placebo +2.7, same sign); log
weekly wage ratio to the base period +8.5 points among the re-employed (placebo +2.5, same sign;
conditional on re-employment). No sign that lower benefits push claimants into worse jobs; the
likely channel is recall to a recent employer, which keeps the wage. Table in `ui_cwbh/README.md`.

## Binary outcomes refitted with the logit (Claude, 2027-01-01)

The author: "refit all of them with logit. Check the binary file in the overleaf and use that. There
are two ways of defining the utility. Check the results for all of them", then "send out fable
subagents to confirm the work is correct and that it makes sense". Until now every binary dose
outcome was fitted with the linear model. `experiments/scripts/dose_logit.py` refits 27 settings with
the unpenalized logit of `manuscript/binary_outcome_vlbw.tex`, on the same folds and splines, and
reports the change in utility on the note's two scales: probability (the note's target) and log-odds.
Every number, with both support rules and bootstrap intervals, is in
`simulations/dose_schedule/settings/LOGIT_SUMMARY.md` (generated); figures `<setting>_logit.{png,pdf}`.

Main results (percentage points; 95%: rough cluster-bootstrap interval; "local": only units with at
least 25 fitting-fold neighbours at both doses):

| Setting and change | mean Y | linear | logit, probability | local rule | logit, log-odds |
|---|---:|---:|---:|---:|---:|
| UI, four states: benefits exhausted, rates at 60% | 0.336 | -10.8 | -9.4 (95% -10.2 to -8.6) | -9.5 | -0.54 |
| UI, Washington: employed in quarters 1-4, 60% | 0.775 | +10.4 | +6.8 (95% +3.8 to +8.7) | +5.3 | +0.67 |
| -- placebo, the year before | 0.916 | -1.8 | +0.9 (95% -1.5 to +1.8) | +0.4 | +0.12 |
| UI, Washington: a full quarter worked, 60% | 0.395 | +10.1 | +9.1 (95% +4.9 to +12.0) | +5.7 | +0.38 |
| -- placebo | 0.557 | +0.4 | +1.0 (95% -1.3 to +3.5) | +1.0 | +0.02 |
| UI, Washington: at least 90% of the old weekly wage, 60% | 0.442 | +13.6 | +11.4 (95% +8.5 to +14.1) | +8.7 | +0.59 |
| -- placebo | 0.673 | +2.7 | +2.5 (95% -0.2 to +4.6) | +1.8 | +0.13 |
| UI, Washington: back with a recent employer, 60% | 0.464 | +9.5 | +8.3 (95% +4.1 to +11.1) | +5.8 | +0.43 |
| Lending Club: charged off, interest rates at 80% | 0.123 | -1.2 | -2.0 (95% -2.6 to -1.3) | -2.1 | -0.25 |
| Canada Child Benefit: food insecure, no benefit | 0.145 | -1.6 | -1.1 (95% -4.1 to +7.5) | +1.2 | -0.13 |
| Medicare DSH: hospital gone in two years, no add-on | 0.027 | +1.9 | +1.5 (95% -0.2 to +5.6) | +1.7 | +0.62 |

What it changes:

- **The two scales agree in sign** wherever there is a usable answer. They differ in size by group: the
  same log-odds change is worth fewer points where the outcome is already near 0 or 1.
- **The logit removes impossible predictions.** Linear employment gains of +30 points at 40% of today's
  rates and +48 at 30%, with 78% already employed, become +13 and +17. It also removes the sign of the
  linear employment placebo, which came from the ceiling.
- **Washington: the sign is stable, the size is not.** At 60% of today's rates, 26% of the counted
  claimants would get a benefit below the 5th percentile of those observed, and they supply about half
  of each effect (3.3 of 6.8 points for employment). The quantile-cell support rule assigns such doses to
  its lowest cell, so "81% supported" does not mean the new dose is inside the data. The local rule cuts
  the effects by a fifth to over a third. Nothing should be quoted at 50% or below.
- **Correction to the job-quality note above:** the Washington placebos pass only on average. By decile
  of the score the full-time placebo runs from -6 to +5 points (logit) and the 90%-wage placebo from -4 to
  +11, as large as the effects there.
- **Budget-neutral schedules** (cap at 84% of today's, rates raised about 1.5 times to spend the same):
  exhaustion +2.0 points (rotations +1.7 to +2.2) in the four states; in Washington the placebos equal the
  effects (full quarter +2.4 against +2.7, 90% wage -2.5 against -3.1), so nothing can be said there.
- **No usable logit answer:** CCB housing need (income-tested, no events in the top half of incomes; 45%
  of units change by over 5 log-odds), DSH exit (1.3 events per parameter; predicts worse than the mean)
  and the DSH government placebo.
- **CCB food insecurity without the income spline** goes from +0.2 to -5.0 points: the logit puts the income
  gradient into the dose. With the spline neither model finds an effect.
- **ACA and MIPS** ranges span zero on every scale. **CHIP** premiums: insured -0.01 points; public coverage
  +0.17 (linear +0.36; local rule +0.09) without premiums.

Review by three Fable subagents (code against the note; recomputation with their own code; plausibility).
No blocking error; every recomputed number reproduces on the same split. They led to the local support
rule, the bootstrap intervals, the stricter reading of "clear" in the summary, the rank handling of
near-collinear columns, and the corrections above. The plausibility reviewer, from memory of the
literature, finds the exhaustion result believable but on the high side (elasticity about 1, part of it
mechanical because a lower benefit lengthens the entitlement) and the Washington sizes 3 to 10 times too
large. In UI the dose is a function of the score alone, so the effect is identified by functional form.

## Budget-neutral reshaping with a monotone schedule (Claude, 2027-01-01)

Author's goal (log, 2027-01-01): a schedule that improves on today's at today's spending, not a cut or a raise for everyone,
and nondecreasing in the score. First run on the four-state UI data, each dose within 20% of today's, evaluated on claimants
not used to choose the curve (95% intervals from 40 bootstrap draws).

| Curve | Weeks paid (mean 14.2) | Exhausted, pp (mean 33.6) | What it does |
|---|---|---|---|
| fewest exhaustions | -0.34 (-0.63 to -0.04) | -1.15 (-1.9 to -0.4) | 15-17% less below 0.67 of the cap's earnings, 11% more at 0.67-1 |
| same, lowest third not cut | -0.04 (-0.3 to +0.2) | +0.04 (-0.8 to +0.9) | nothing left |
| fewest weeks paid | -0.31 (-1.0 to +0.4) | -0.28 (-1.1 to +0.5) | also trims the cap, where the effect is an extrapolation |

So today's UI schedule is only beaten by moving money from the lowest earners to middle earners. Held-out states for the first
row, exhausted: ID -1.4, LA -1.7, MO -0.3, NM -0.2. Figure: `simulations/dose_schedule/reshape_ui_band0.2.png`; code:
`experiments/scripts/dose_reshape.py`.

**Without the 20% limit (2027-01-01, the author's choice; doses kept inside the data instead).** Exhausted -1.67 pp (-2.34 to -1.00), weeks -0.53; with the lowest third protected -0.04 pp (-0.61 to +0.53). The curve pays
about 35% of the cap at 0.49 to 0.58 of the cap's earnings (today 49 to 58%) and the full cap from 0.77. Spending 10% more gives +0.37 pp, 10% less -3.70; with no budget the best curve is a cut for 88% of claimants.
The budget search was corrected at the same time (log entry "UI schedule without the 20% limit"); with the 20% limit the rows above become -1.14 pp, -0.06 pp and, for the weeks-based curve, -0.31 weeks and -0.18 pp.
Figures: `simulations/dose_schedule/reshape_ui_noband.png` and `reshape_ui_noband_spending.png`.

**All settings, same spending, nondecreasing, doses inside the data (2027-01-02).** 33 setting-outcome pairs. Gains: UI in three data sets (fewer weeks, fewer exhausted, and +1.9 pp employed within a year in Washington, just
clear of zero), Lending Club (-1.2 pp charged off) and Texas school meals (+0.65 pp participation); the last two have no placebo. Upjohn earnings fail an earlier placebo check. No gain for taxi, nursing homes, CHIP, the teaching
add-on, Medicare Advantage and Title I; no other curve fits for MIPS, dialysis and Chapter 70; the rest cannot be told from zero. Table: `simulations/dose_schedule/reshape_all/RESHAPE_SUMMARY.md`; log entry of 2027-01-02.
