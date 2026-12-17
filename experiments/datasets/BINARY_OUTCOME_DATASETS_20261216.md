# Binary-outcome settings for the threshold estimator: third scan (2026-12-16)

Written by Claude at the author's request ("find more datasets with binary Y"). It adds to the
two scans in `BINARY_OUTCOME_DATASETS_20261111.md`; nothing listed there is repeated. The six
criteria are the same. **Update, same day: the author picked both 1 and 2.** Setting 2 is built and
has no interior optimum (`us_tracts_qct/README.md`). Setting 1 is built too, and its published
jumps do not hold: in all 86 million edits the color moves 0, 1.4 and 2.4 points at the three lines,
not 12, 22 and 7, and the estimator's error is larger than that (`wiki_ores/README.md`).
Setting 2 is not new to the project: `us_tracts_qct/` has waited for an author download since
2026-10-27, with subsidized units as a continuous outcome. New here are the yes/no outcome, the
cost that follows from the rule, and a first estimate from files in hand.

Sources: web pages and papers, three search subagents, HUD's and DOT's open-data services (field
names and counts only), and two quick checks on files already in the project. "Read" means read
in the source. "Not checked" means exactly that.

## Why a new scan

No binary setting in hand has a trustworthy interior optimum. At 1500 g it depends on constant
slopes, and the local jump is far below the global fit. In Chile the interior cutoff rests on
enrollment in the same year. (Later the same day: fitted only on scores near the line, the Chile same-year
result passes a false-line test and the birth-weight one does not; `FALSE_LINE_TEST_20261216.md`.) So this scan gave most weight to (a) a switch that is sharp in the
rule itself, (b) a published jump that is clearly nonzero, and (c) evidence that the effect
changes along the score.

## Ranked summary

| rank | setting | score and line | treatment | binary outcome | n | published jump | access | main risk |
|---|---|---|---|---|---|---|---|---|
| 1 | Wikipedia edits flagged as damaging | ORES probability that an edit is damaging, 0-1; three lines per language edition, set by the platform | a colored flag shown to patrollers | edit undone within 48 hours | 16.9 million edits within 0.03 of a line, 23 editions | 5.6 -> 17, 25 -> 47, 73 -> 80 percent at the three lines | Harvard Dataverse, CC0, no login; the author downloads | the file may hold only edits near the lines; columns not checked |
| 2 | Extra housing tax credit in poor neighborhoods (QCT) | share of households under 60 percent of area income, line 50 percent; since about 2002 also poverty rate, line 25 percent (either one) | 30 percent larger tax credit for a project in the tract | at least one subsidized project opens in the tract | 45,305 metropolitan tracts; about 8,200 within 10 points of the line; 9.6 percent of the study sample got a project in 1994-1999 | +0.06 projects per tract (SE 0.03), +6 units (SE 2.6) | project file and 2011-2015 poverty already in `us_tracts_lic/`; HUD's designation tables are an author download | few projects, so a noisy effect (first check here: +2.6 points, SE 0.95, on 4.5 percent); projects may only move between tracts |
| 3 | Pentagon contracts that must be advertised | contract value, $25,000 | public notice required | cost overrun; delay | about 86,000 contracts of $10,000-$40,000, 2015-2019 | +2 points overruns, +1.5 points delays | USAspending/FPDS and the old FedBizOpps files, public (not checked) | notice only goes from 30 to 50 percent; the value is set after the notice |
| 4 | Trucking companies put on alert | safety percentile, line 65 or 80 percent by category | alert: warning letter, investigation priority | a crash in the next 12-18 months | 32,821 carriers with an unsafe-driving score in the audit | none found | DOT open data, public | past months not posted; percentiles of freight carriers hidden since 2015 |
| 5 | Bondora consumer loans | expected loss, grade lines at 2, 3, 5.5, 9, 13, 18, 25 percent | worse grade, possibly a higher rate | default | not stated | none found | official file offline; IEEE DataPort copy needs a login | no evidence that the rate jumps at a grade line |

Recommended: build 1 first, 2 second (2 can start now, since half of its data is here). Keep 3 as a reserve. Do not start 4 or 5 without new
information.

## 1. Wikipedia edit flags

**Built 2026-12-16; see `wiki_ores/README.md`.** The jumps below are the paper's. The full data do not
show them; a labelling error in the paper's sample and its weights create the one at the "likely" line.

Source: TeBlunthuis, Hill and Halfaker (2021), "Effects of Algorithmic Flagging on Fairness",
[doi:10.1145/3449130](https://doi.org/10.1145/3449130), [arXiv:2006.03121](https://arxiv.org/abs/2006.03121) (read).
Data: [doi:10.7910/DVN/E0RYJ4](https://doi.org/10.7910/DVN/E0RYJ4).

- **Story.** A model scores each edit. Above a line, the edit is colored for volunteer patrollers
  ("maybe", "likely", "very likely damaging"). Patrollers then undo far more of the flagged edits.
  The question is where the flag should start, given that every flag uses patrollers' time.
- **Rule.** Flags "are applied if, and only if, a score from ORES exceeds a threshold". So the flag
  is sharp. It works only through patrollers who turn the filter on, which lowers the effect but
  does not make the treatment fuzzy. By default only the two higher flags are shown. The lines
  differ across editions and changed over time.
- **Jumps** (share of edits undone, just below -> just above): maybe 5.6 -> about 17 percent;
  likely about 25 -> about 47; very likely about 73 -> about 80. The gains are about 12, 22 and 7
  points: small at both ends, large in the middle.
- **Why an interior optimum is plausible.** With a cost of, say, 10 undone edits per 100 flags,
  flags pay in the middle and stop paying at low scores, where there is little to undo. This is
  read off three separate lines, not estimated.
- **Covariates.** Registered or not, has a user page, edition (read). Unregistered editors are 45,
  87 and 94 percent of edits near the three lines, so these explain part of the score. Account age,
  edit count, page type and edit size may or may not be in the file.
- **Eta.** What the text of the edit looks like, beyond what the editor's history predicts.
- **Manipulation.** None expected: the paper reports no density test, but editors do not see the score.
- **Harm.** The paper marks reverts that a third editor later undid. They are 0.5, 1.4 and 3.2
  percent of edits near the three lines, and a steady 3-4 percent of reverts. So wrongful reverts
  alone do not give an interior optimum; patrollers' time has to be the cost.
- **Files** (from the archive listing): `cutoff_revisions_2periods.csv.gz` in two parts, 4.6 GB;
  `cutoff_revisions_sample.csv`, 1.4 GB; `historical_thresholds.tab`; `threshold_strata_counts.tab`.
  The archive answers scripts with an empty page, so the author downloads in a browser.
- **First checks.** (1) Does the file cover the whole score range? The paper uses only edits within
  0.03 of a line. If that is all there is, only small moves of each line can be evaluated, although
  23 editions with different lines still show the effect at many score levels. (2) Which covariates,
  and R-squared of the score. (3) Sampling weights: the 1.4 GB file was sampled by outcome, so
  weights are required. (4) Bots that act on high scores could add a jump at the top line.

## 2. Extra tax credit in Qualified Census Tracts

**Built 2026-12-16; see `us_tracts_qct/README.md`.** With 2000 census poverty and credits awarded in
2003-2012, the jump is +3.9 points (SE 1.6) on 22 percent, and -0.8 (1.3) before the line existed. The
effect is about the same at all poverty rates, so the best line is always an end of the range.

Sources: Baum-Snow and Marion (2007 working paper; J. Public Economics 2009)
[pdf](https://economics.brown.edu/sites/default/files/papers/2007-5_paper.pdf); Census working paper
[CARRA 2016-02](https://www.census.gov/content/dam/Census/library/working-papers/2016/adrm/carra-wp-2016-02.pdf);
HUD notice [2025-19007](https://www.govinfo.gov/content/pkg/FR-2025-09-30/pdf/2025-19007.pdf) (all read in part).

- **Story.** Developers of low-income rental housing get a federal tax credit. In a "qualified"
  census tract the credit is 30 percent larger. The question is how poor a tract should be before
  it gets the larger credit.
- **Rule, 1990s.** Qualified if at least 50 percent of households are under 60 percent of the area
  median income. A cap of 20 percent of the metropolitan population removes a few tracts: 96
  percent of tracts above the line were qualified. Status was fixed for about ten years.
- **Rule, 2000s.** Also qualified at a poverty rate of 25 percent or more. This is an "either one"
  rule with two scores, the case of the two-score note. Near the income line the jump in status is
  then only a little over 40 points, because many tracts qualify through poverty.
- **Rule today.** Redone every year from tract median income and poverty in three census survey
  releases, two of three needed. The 2026 list has 14,539 tracts.
- **Jump.** 1994-1999: +0.064 projects per tract (SE 0.030) and +6.0 units (SE 2.6); 0.061 with all
  controls. In the 2000s: +0.12 projects (Census paper, 1 percent level). No study reports the
  yes/no outcome; the jump in "at least one project" should be a little below these numbers.
- **Along the score.** Projects per tract by share of eligible households: 0.07 (under 40 percent),
  0.11 (40-49), 0.15 (49-50), then 0.19 (50-51), 0.21 (51-60), 0.23 (above 60). How the effect itself
  changes is not reported.
- **The cost is not arbitrary.** The credit is paid per project. With value v and ordinary credit k
  per project, and p1, p0 the chance of a project with and without the bonus, a qualified tract is
  worth (v - 1.3k) p1 - (v - k) p0. The bonus pays where p1/p0 is large enough, so the line follows
  from v/k. In a logit with a constant effect, p1/p0 falls as p0 rises.
- **Covariates.** Race, education, rent, vacancy, building age, density, distance to the center, and
  the previous census. A high R-squared is expected, to be computed.
- **Eta.** Change in the tract since the last census, and survey sampling error.
- **First check, files in hand** (`experiments/scripts/qct_poverty_line_check.py`, no bootstrap).
  Score: 2011-2015 poverty, line 25 percent. Outcome: a project opened in 2017-2020.

  | sample, distance from the line | jump (SE), points | level just below | tracts |
  |---|---|---|---|
  | all tracts, 5 points | +2.61 (0.95) | 4.5 | 11,559 |
  | all tracts, 10 points | +1.32 (0.69) | 5.3 | 24,729 |
  | metropolitan, 5 points | +2.78 (1.08) | 4.3 | 8,860 |
  | metropolitan, 10 points | +1.54 (0.78) | 5.1 | 18,865 |
  | earlier projects, 2005-2012, all, 5 points | +1.22 (1.55) | 17.0 | 11,559 |
  | earlier projects, 2005-2012, metropolitan, 5 points | -0.67 (1.79) | 18.3 | 8,860 |

  R-squared of poverty on 2010 census counts: 0.72. Tracts per point of poverty fall smoothly
  through 25. **Read it with care.** The jump halves in the wider window. False lines at 15, 20 and
  35 give -0.6, +0.9 and -0.3, but 30 gives +2.6 (SE 1.5). And the share of 2017-2020 projects that
  HUD marks as in a qualified tract rises only from about 44 percent by 13 points (SE 8), because
  other years of poverty data and the income route also count. HUD's own tables would sharpen it.
- **Data.** HUD's project file is in hand (`us_tracts_lic/data/raw/lihtc_hud.csv`, 50,566
  projects, about 1,200-1,700 opened a year in 1995-2009; 4,078 without a usable year). 95 percent
  have a tract code, and 99 percent of those codes are 2010 census tracts. `huduser.gov` blocks scripts,
  so HUD's own tract tables (`qct_data_2025.xlsx`, all tracts) are an author download. For the
  1990s the score must be built from 1990 income tables and HUD area incomes.
- **Main risks.** (1) About one tract in ten gets a project, so with a t-value near 2 the local jump
  is fragile. (2) States hand out nearly all of a fixed credit total, so a project gained above the
  line may be a project lost elsewhere; the paper's model ignores that. (3) The goal can be
  disputed: more projects in poor tracts is not obviously good.
- **Next step.** With HUD's designation tables: the exact scores and flags by year, then the
  two-score either-rule. The 1990s rule is the cleaner fallback: one score, sharp, published numbers
  to reproduce.

## 3. Pentagon contracts above $25,000 (reserve)

Source: Carril, Gonzalez-Lira and Walker (2021 draft, read), "Competition under Incomplete Contracts
and the Design of Procurement Policies". Contracts expected to exceed $25,000 must be advertised.

- Just above the line: offers +0.4 (average 3.5), overruns +2 points, delays +1.5 points. The authors
  call bunching modest. So the treatment lowers prices and does harm, which makes a line meaningful.
- Against: advertising rises only from about 30 to 50 percent; the score is the final price, which
  advertising itself changes; the harm is concentrated in complex purchases (a covariate), and I
  found no estimate of how it changes with contract value; round amounts are likely to heap.

## 4. Trucking companies on alert (heavy build)

- Carriers at or above the 65th (unsafe driving, hours, crashes) or 80th percentile (maintenance and
  others) are prioritized. The agency sent 24,126 warning letters and made 20,213 investigations in
  fiscal 2012. In the audit, 12,172 of
  32,821 carriers with an unsafe-driving score were above the line, and 16,822 crashed within 18 months
  ([GAO-14-114](https://www.gao.gov/assets/d14114.pdf), read).
- The current month's measures, inspections and a crash file are open on `data.transportation.gov`.
  Percentiles would have to be recomputed, and past months rebuilt from inspections. Warning letters
  are not in the files listed. No study of the line was found.

## Checked on data already in the project, and rejected

| setting | check | result |
|---|---|---|
| Bank lending credit (CRA) for tracts under 80 percent of area income | first-lien home purchase loans per 100 owner-occupied homes, 2024 HMDA, local linear, 10 points each side, 13,288 tracts | -0.07 (SE 0.11) on a base of 4.0: no jump; same at 15 and 20 points |
| Chile, second class required above 45 pupils | public and voucher schools, grades 1-7, 2010-2013, 13,899 and 16,624 cells within 10 pupils | the share with two classes rises slowly from 40 to 52 pupils, jump 3.8 points (SE 1.7) in public schools; voucher schools pile up at 45 (1,718 cells against 1,203 at 44 and 737 at 47). Not sharp, and sorted |

The HMDA files here hold only loans that were made, so loan approval could not be tested.

## Read about and rejected

| setting | reason |
|---|---|
| HAMP mortgage modifications (Treasury public files, 813 MB) | principal reduction has no effect on default at its line (Ganong and Noel); the 31 percent line was studied on private bank data |
| X Community Notes, helpfulness 0.40 | posts with a public note are 32 percent more likely to be deleted, but deletion is not in the public file, the files need an account, and scores move over time |
| India rural roads (500, 1,000 people) and electrification (300) | a road rises only 21-22 points at the line; power only about 4 points; 10,000-18,000 villages |
| US bridges, sufficiency rating 50 and 80 | not a binding rule: states choose projects |
| Lead in drinking water, 15 ppb | few systems near the line; unclear whether the file holds the 90th percentile |
| HUD building inspection scores, 60/80/90 | changes only when the next inspection happens, so the outcome is seen at different times; almost no covariates |
| OSHA injury-rate targeting | inspection rises 23 points at the line, not sharp |
| College financial scores, 1.0 and 1.5 | one or two thousand schools a year |
| SEC $75 million float | bunching; float not in the bulk files |
| Airbnb Superhost 4.8 | the badge uses host data that the public files lack |
| Codeforces, Kaggle | outcome or rule not usable |
| Virginia speeding, 80 mph | speed and person ID not confirmed; officers choose the charge |
| Felony theft lines in NIBRS | values heap and bunch at the line |
| Italian works contracts | the open-data site refuses scripts; study not read in full |
| Chile teacher evaluation | no public file with scores found (one search) |

## Author downloads, if chosen

1. Wikipedia: from the Dataverse page, `cutoff_revisions_sample.csv` (1.4 GB),
   `historical_thresholds.tab` and `threshold_strata_counts.tab`, into
   `experiments/datasets/wiki_ores/data/raw/`. Leave the 4.6 GB pair until the sample is checked.
2. Tax credit: the QCT designation data spreadsheets from
   <https://www.huduser.gov/portal/datasets/qct.html>, as many years as are listed, into
   `experiments/datasets/us_tracts_qct/data/raw/` (steps in that folder's README).
