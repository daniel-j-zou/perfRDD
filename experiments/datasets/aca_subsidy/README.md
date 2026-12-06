# ACA premium subsidies as a dose schedule (Claude, 2026-12-05)

Requested by the author: "Get the data" (2026-12-05), after this setting was proposed for the
dose-schedule (Treatment Intensities) side track once binary outcomes were allowed. Data only
so far: no adapter, no runs.

| Field | Value |
|---|---|
| **Dose A** | the applicable percentage: the share of household income a household is expected to pay for the benchmark (second-lowest silver) marketplace plan. Set by law from income as a percent of the federal poverty line; rises linearly within income bands. Table by tax year: `applicable_percentage.csv` (sources there) |
| **Score Q** | log of household (tax-unit) income relative to the poverty guideline for the household size |
| **Schedules** | 2014-2020 (about 2% near poverty to about 9.5-9.9% at 300-400%; nothing above 400%); 2021-2025 (ARPA, extended by the IRA: 0% below 150%, 8.5% at most, no cutoff at 400%); 2026 (the original schedule again; not yet in any survey release) |
| **Outcome Y** | binary: insured; or covered by a subsidized marketplace plan (CPS `MRKS`) |
| **X (planned)** | age, sex, race and ethnicity, education, marital status, household size and children, citizenship, state, year; possibly weeks and hours worked, occupation, industry |
| **eta** | income relative to people with the same traits in the same state and year |
| **Reference dose** | to be decided: the cap (about 9.5% before 2021, 8.5% from 2021) |

## The schedule table

`applicable_percentage.csv`: one row per tax year (2014-2026) and income band (percent of the
poverty line), initial and final percentage (linear within the band), whether income at 400%
or more is eligible, the employer-coverage affordability percentage, and the source. Collected
by a Sonnet subagent from the IRS Revenue Procedures and IRC 36B (statute via Cornell LII);
Claude re-read 2020 (Rev. Proc. 2019-29) and 2026 (Rev. Proc. 2025-25) from the IRS PDFs and
they match. Notes:
- 2014 is the statutory table (no Rev. Proc. prints it).
- 2021 and 2023: Rev. Procs 2020-36 and 2022-34 printed indexed tables that ARPA (March 2021)
  and the IRA (August 2022) replaced with the 0-8.5% table; their affordability percentages
  stand.
- 2021-2025: indexing suspended and the 400% limit disregarded (IRC 36B(b)(3)(A)(iii),
  36B(c)(1)(E)); 2026 returns to the indexed table with the 400% limit.
- The poverty line is the HHS guideline published before open enrollment, so tax year t uses
  the guidelines of year t-1 (IRC 36B(d)(3)(B)). Eligibility starts at 100% of the poverty
  line; the rule that treated lawfully present immigrants below 100% as at 100% is repealed
  for tax years after 2025 (Pub. L. 119-21 sec. 71302, as shown by Cornell; not checked
  against the public law).

## Files

`python -m experiments.datasets.aca_subsidy.download` (log in `download.log`; `--check` lists
sizes). Everything under `data/raw/` is git-ignored.

| Folder | Source | Years | Size |
|---|---|---|---|
| `data/raw/acs/<year>/` | ACS 1-year PUMS, U.S. person (`csv_pus.zip`) and household (`csv_hus.zip`) files, with the data dictionary | 2014-2019, 2021-2024 (2020 has only the experimental release; 2025 not out on 2026-12-05) | about 0.85 GB a year |
| `data/raw/cps/<year>/` | CPS ASEC public-use CSVs (`asecpub<yy>csv.zip`: household, family, person, replicate weights), record layouts, full dictionary | survey years 2021-2026 = income and coverage years 2020-2025 | about 0.15 GB a year |

Survey years 2016-2020 of the CPS ASEC are already in `../cps_medicaid/data/raw/`.

robots.txt of www2.census.gov (2026-12-05) disallows only six named crawlers; no rule for
other agents. Files stay zipped and nothing in them is executed.

All 60 files were fetched on 2026-12-05 (8.9 GB; sizes match the server's and every zip
passes `unzip -t`).

## Variables found so far

- **CPS ASEC 2024 person file:** coverage in the calendar year `COV`, private `PRIV`, direct
  purchase `DIR`, marketplace `MRK`, subsidized marketplace `MRKS`, unsubsidized marketplace
  `MRKUN` (and `NOW_*` versions for coverage at the interview); Census tax-model fields
  `TAX_ID`, `FILESTAT`, `AGI`, `TAX_INC`, `EIT_CRED`, `CTC_CRD`, `ACTC_CRD`, so tax units and
  their adjusted gross income can be formed; family poverty cut `FPOVCUT`, income `FTOTVAL`.
- **ACS:** `HICOV` (insured), `HINS2` (direct purchase, which includes marketplace plans but
  does not separate them), `POVPIP` (income-to-poverty ratio, top-coded at 501), person and
  household traits, `PUMA` and state; no tax units and no subsidy question.

## Known issues

- Survey income is last year's (CPS: the calendar year; ACS: the past 12 months), not the
  projected tax-year income the credit uses; the ACS family is not the tax unit.
- People offered affordable employer coverage are not eligible; neither survey observes the
  offer.
- In Medicaid-expansion states adults up to 138% of poverty get Medicaid instead.
- The 2021 schedule change coincides with pandemic-era Medicaid continuous enrollment
  (2020-2023).
- In the CPS ASEC file already in hand (income years 2015-2019, adults 26-64, all states),
  log income-to-poverty on demographics, family, citizenship, state and year has R^2 0.245
  overall and 0.187 at 100-600% of poverty (0.321 and 0.226 with weeks and hours worked);
  transport would be local (UI CWBH: 0.44).
- ACS 2018 (adults 26-64, income-to-poverty top-coded at 501): R^2 of log income-to-poverty
  on demographics, household size, citizenship and state 0.202; with weeks and hours worked
  and employment status 0.316; with occupation and industry means added 0.333 (0.053 / 0.081 /
  0.099 within 139-400%). At 139-400%: insured 86.6%, direct purchase 13.3%, Medicaid 13.6%,
  employer 60.4%. Over all incomes sd of the predicted part is about half a log point, so
  transport may span about half of the sloped part of the schedule (133-400%, 1.1 log points);
  the coverage check by score bin is the real test.
