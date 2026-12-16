# Qualified Census Tracts and the housing tax credit (built 2026-12-16)

A developer of low-income rental housing gets a 30 percent larger federal tax credit when the
building stands in a Qualified Census Tract. How poor should a tract be before it gets the bonus?

| Field | Value |
|---|---|
| **Q** | poverty rate of the tract, percent, 2000 census |
| **Threshold** | 25 (at or above) |
| **Treatment** | the 30 percent larger credit, for credits awarded in 2003-2012 |
| **Y** | 1 if at least one project in the tract was awarded credits in 2003-2012 |
| **X** | 2000 census: race, age, household type and size, renters, vacancy, density, metropolitan; a project awarded by 1994; census division. R-squared of Q on X: 0.76 |
| **n** | 61,713 tracts, 13 percent at or above the line; Y = 1 in 14.3 percent |
| **Placebo outcome** | credits awarded in 1995-2000, before the poverty line existed (law of December 2000) |
| **Second score** | share of households under 60 percent of area median income, line 50 (either line qualifies); rebuilt here in `extras["income_share"]`, close to HUD's but not the same |

## Files

    python -m experiments.datasets.us_tracts_qct.download      # 7 minutes, about 900 MB moved, 38 MB kept
    PYTHONPATH=. python -m experiments.scripts.qct_poverty_line --local
    PYTHONPATH=. python -m experiments.scripts.qct_poverty_line --model [--which placebo] [--pop all]

- Census 2000 Summary File 3 and the 2000-2010 tract crosswalk: `www2.census.gov`, public.
- HUD's project file: shared with `../us_tracts_lic/data/raw/lihtc_hud.csv`. Its tracts are 2010
  tracts. A project goes to the 2000 tract holding at least 90 percent of its tract's housing units;
  96 percent of projects with a tract code have one. 94 percent of 2000 tracts are covered.
- HUD's own designation tables would replace the rebuilt income share and give the true status.
  `huduser.gov` blocks scripts: save the **QCT designation data** spreadsheets from
  <https://www.huduser.gov/portal/datasets/qct.html> into `data/raw/`. They are not needed for the
  result below.

## What the data show (2026-12-16, no bootstrap)

**The rule is visible.** Share of projects that HUD marks as in a qualified tract, jump at 25 percent
poverty, 5 points on each side:

| credits awarded | all | tracts not near the income line (share under 45) |
|---|---|---|
| 1995-2000 (no poverty line yet) | +3 (SE 4) | +1 (4) |
| 2003-2007 | +47 (5) | +65 (6) |
| 2008-2012 | +30 (6) | +43 (8) |

**The bonus brings projects.** Jump in the chance of at least one project, percentage points:

| credits awarded | within 5 points | within 10 points | level just below |
|---|---|---|---|
| 2003-2012, all tracts | +3.6 (2.3) | +3.9 (1.6) | 22 |
| 2003-2012, income share under 45 | +4.1 (3.0) | +4.6 (2.2) | 18 |
| 1995-2000, all tracts | -1.1 (1.9) | -0.8 (1.3) | 15 |

False lines at 15, 20, 30, 35 and 40 give -1.3, +0.9, -1.2, +2.3 and +3.5 (SE 1.2 to 4.6). The number
of tracts falls smoothly through 25.

**There is no best line inside the range.** The credit is paid per project, so a treated tract is
worth theta * p1 - p0, with theta = (r - 1.3) / (r - 1) when a project is worth r times its ordinary
credit. A logit in each arm puts the effect near 4 to 5 points at every poverty rate from 15 to 35.
So the bonus is worth paying in all of these tracts or in none:

| project worth | all tracts near the line | income share under 45, split 1 | split 2 |
|---|---|---|---|
| 1.5 times its credit | 40 (end of the range) | 40 (end) | 40 (end) |
| 2 times | 40 (end) | 40 (end) | 40 (end) |
| 3 times | 15 (end) | 19 | 15 (end) |
| 5 times | 15 (end) | 15 (end) | 15 (end) |

The 19 is not a finding: its four rotations give 15, 40, 40 and 15. Freer covariate slopes fit held-out
tracts worse (deviance +19 to +89) and lead to the same answer. With shared slopes
the two answers trade places where a project is worth 2.5 to 2.8 times its credit.

**Limits.** The model uses tracts whose covariates predict 15 to 35 percent poverty (19,720; 8,889 with
income share under 45). This was set after a first run on all tracts, where only 2 percent of residuals
were usable in the second group; that run also ended at the ends of the range. Projects gained above
the line may be lost below it, since each state hands out a fixed total of credits.
