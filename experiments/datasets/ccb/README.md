# Canada Child Benefit: benefit by family income and children (Claude, 2026-12-06)

| Field | Value |
|---|---|
| **Q** | log(adjusted family net income of year t), floored at $1,000: census-family total income less child benefits, GST/HST credit, provincial tax credits, registered pension contributions, union dues, child care expenses and support paid |
| **Dose** | `A` = the CCB that the schedule sets at year t's income, in $1,000 a year (average of the two benefit years that overlap calendar year t). Reference `a_ref = 0`. `A_obs` = federal child benefits the family received in t (tax records) |
| **Rule class** | Per child: $6,400 under 6 and $5,400 aged 6-17 (July 2016-June 2018; then $6,496 / $5,481, and $6,639 / $5,602 from July 2019); reduced by 7, 13.5, 19, 23% (1, 2, 3, 4+ children) of income between $30,000 and $65,000 and by 3.2, 5.7, 8, 9.5% above (thresholds indexed from July 2018). Schedules differ by number and ages of children and by year |
| **X** | indicators of 1, 2, 3+ children under 6 and aged 6-17, lone parent, female lone parent, the major income earner's age group and education, province, size of area of residence, year |
| **Y** | `food_insecure` (household moderately or severely food insecure; reference years 2018-19), `housing_need` (core housing need, 2017-19), `degree` (placebo: major earner holds a university degree; education left out of X) |
| **n** | 28,610 census families with a child aged 0-17 (2017: 10,345; 2018: 10,470; 2019: 7,795); 18,265 with `food_insecure` |
| **Source** | Statistics Canada, Canadian Income Survey public-use microdata files 2017, 2018, 2019 (catalogue 72M0003X; author's browser downloads, 2026-12-06), in `data/raw/cis_pumf/` |

## Getting the data (author)

Statistics Canada's pages run a Cloudflare check. From a browser, on
https://www150.statcan.gc.ca/n1/pub/72m0003x/72m0003x2024001-eng.htm ("Reference period"):
the 2017, 2018 and 2019 zips, into `data/raw/cis_pumf/`; each is extracted to `x2017/` etc.
(English files only). 2020-2022 are on the same page. **2016 and earlier are sold only on
DVD** (catalogue 72M0003X2018001 etc.), so the July 2016 reform cannot be used as a second
schedule.

## The rule and its fit

- **Which income.** CRA pays the CCB from July to June on the adjusted family net income of
  the previous calendar year, so calendar year t's benefits come from the incomes of t-2
  (January-June) and t-1 (July-December). The survey has only year t's income. The dose is
  therefore the schedule applied to the current score; it matches benefits received
  (`A_obs`) with correlation 0.95 in each year and a median absolute gap of about $470 a
  year (`fidelity`: 54% within 10% or $300; 79% below $30,000 of income, where the benefit
  is flat).
- **Children's ages.** The survey's age groups split at 6 (0-5, 6-9, 10-15, 16-17) as of
  December 31, the same split as the schedule.
- **Weights.** The fits are unweighted.

## Caveats

- **Need and the benefit rise together.** At the same income, a family with more or
  younger children gets more benefit and also needs more. X enters additively, so any
  extra need of large families at low income (an interaction of composition and income)
  looks like a dose effect. The `_bykids` variants fit a separate income curve for each
  number of children, which leaves the under-6 / 6-17 split and the yearly indexation.
- **Food security is measured at the interview** early in t+1, over the previous 12 months.

## Results (Claude, 2026-12-06)

`python -m experiments.scripts.dose_settings_figures ccb_food_insecure ccb_housing_need
ccb_degree ccb_food_insecure_nospline ccb_food_insecure_bykids ccb_housing_need_bykids
ccb_degree_bykids`. Linear probability; folds by household; Q trimmed at its 1st and 99th
percentiles. R^2 of Q on X is 0.35-0.42.

Utility of multiplying every family's benefit by theta (theta = 1 today), in percentage points,
mean change among families whose new and current benefits are both supported (range over the
three role rotations; regenerated 2026-12-07 with that rule, before: the new benefit only):

| Outcome (mean) | Specification | theta = 0 (no CCB) | theta = 0.5 | theta = 1.5 |
|---|---|---|---|---|
| food insecure (14.5%) | spline in Q | -1.6 (-3.2, -0.2) | -1.0 (-1.2, -0.8) | +0.8 (-0.6, 2.7) |
| | spline in Q by number of children | -2.4 (-3.9, -1.5) | -0.4 (-1.8, 1.2) | -0.4 (-2.9, 2.9) |
| | no spline | +0.2 (-0.5, 1.5) | -1.1 (-1.3, -0.7) | +0.9 (-0.3, 2.4) |
| core housing need (8.5%) | spline in Q | -0.7 (-1.4, 0.6) | 0.0 (-0.5, 0.3) | -0.2 (-1.0, 0.7) |
| | by number of children | -1.9 (-3.5, 0.1) | -0.9 (-2.2, 0.1) | +0.3 (-0.8, 1.1) |
| **placebo**: university degree (36.8%) | spline in Q | -3.7 (-7.8, 0.4) | -1.7 (-3.1, -0.1) | **+1.1 (0.6, 1.5)** |
| | by number of children | -1.5 (-3.9, 0.2) | **-2.2 (-3.2, -1.3)** | **+2.3 (1.4, 3.1)** |

Supported shares: 42-47% at theta = 0, 81-84% at 0.5, 91-92% at 1.5.

**Reading: not credible in this data.** The placebo fails in both specifications: the model
finds that a larger benefit "raises" the chance that the major earner holds a degree. The
food-insecurity estimates have the wrong sign in the main specification (less benefit, less
food insecurity) and turn into a wide null when each number of children gets its own income
curve. With one cross-section a year and current income standing in for the income CRA uses,
the benefit differences at the same income are mostly differences in family composition,
which also change need. A credible version would need the 2016 reform (DVD-only files) or
linked tax data.

## Logit refit (Claude, 2027-01-01)

Removing the benefit: food insecure -1.1 pp (95% -4.1 to +7.5; linear -1.6), no effect found. Housing need has no
usable logit answer: the measure is income-tested, so no household in the top half of incomes is in need, and the
fitted log-odds diverge. Without the income spline food insecurity moves from +0.2 (linear) to -5.0 pp (logit),
which is the income gradient, not the benefit. Details: `../DOSE_SCHEDULE_DATASETS_20261028.md`, last section, and
`../simulations/dose_schedule/settings/LOGIT_SUMMARY.md`.
