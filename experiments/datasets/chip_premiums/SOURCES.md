# Sources (KFF / Georgetown CCF annual 50-state surveys). Fetched 2026-12-05/06 with curl, robots.txt allows all.
Raw PDFs in data/raw/kff/ (git-ignored). Table numbers identified by title. Built by build_chip_premiums.py.

- 2015 children's eligibility: Jan 2015 "Modern Era Medicaid", Table 2 (Table 1 is adults), p.26. https://www.kff.org/wp-content/uploads/2015/10/8681-table-2.pdf (2015_t2.pdf), fetched 2026-12-05
- 2015 premiums: same report, Table 14 (Premiums and Enrollment Fees at Selected Income Levels), p.51. https://kff.org/wp-content/uploads/2015/01/8681-table-14.pdf (2015_t14.pdf), 2026-12-05. Table 13 (2015_t13.pdf) downloaded, not transcribed.
- 2016 eligibility: Jan 2016 report Table 1, p.26. https://www.kff.org/wp-content/uploads/2016/01/8824-table-1.pdf (2016_t1.pdf), 2026-12-05
- 2016 premiums: Table 16, p.58. https://www.kff.org/wp-content/uploads/2016/01/8825-table-16.pdf (2016_t16.pdf), 2026-12-05. Table 15 (2016_t15.pdf) not transcribed.
- 2017 eligibility: Jan 2017 report Table 1, p.22. https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility-as-of-Jan-2017-Table-1 (2017_t1.pdf), 2026-12-05. This file has no footnote page, so elig_notes is blank for 2017.
- 2017 premiums: Table 16, p.53. https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility-as-of-Jan-2017-Table-16 (2017_t16.pdf), 2026-12-05. Table 15 (2017_t15.pdf) not transcribed.
- 2018 eligibility: Jan 2018 report Table 1, p.24. https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility-as-of-Jan-2018-Table-1.pdf (2018_t1.pdf), 2026-12-06
- 2018 premiums: Table 15, p.55. https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility-as-of-Jan-2018-Table-15.pdf (2018_t15.pdf), 2026-12-06. Table 14 (2018_t14.pdf) not transcribed.
- 2019 eligibility: Jan 2019 report Table 1, p.30. https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility-as-of-Jan-2019-Table-1 (2019_t1.pdf), 2026-12-05
- 2019 premiums: Table 15, p.62. https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility-as-of-Jan-2019-Table-15 (2019_t15.pdf), 2026-12-05. Table 14 (2019_t14.pdf) not transcribed.
- 2020 eligibility: Jan 2020 report Table 1, pdf p.34 of full report. https://files.kff.org/attachment/Table-1-Medicaid-and-CHIP-Eligibility-as-of-Jan-2020.pdf (2020_t1.pdf), 2026-12-06
- 2020 premiums: Table 14, pdf p.64 of full report. https://files.kff.org/attachment/Table-14-Medicaid-and-CHIP-Eligibility-as-of-Jan-2020.pdf (2020_t14.pdf), 2026-12-06. Table 13 (2020_t13.pdf) not transcribed. Full report: https://files.kff.org/attachment/Report-Medicaid-and-CHIP-Eligibility,-Enrollment-and-Cost-Sharing-Policies-as-of-January-2020.pdf (2020_full.pdf)

Checked, no premium table, not transcribed:
- Jan 2021 report (2021_full.pdf): Table 1 eligibility only; no children's premium table.
- Jan 2022 report (2022_full.pdf): 18 tables, none on premiums.
- 2013 (May 2013, 8401.pdf = 2013may_report.pdf; Tables 1, 16, 17) and Nov 2013 "Getting into Gear" report and appendix tables (2013nov_appx.pdf): downloaded; no Jan 2014 premium table exists. Not transcribed.
- 2014_chip_brief.pdf: KFF May 2014 brief on separate CHIP benefits/cost sharing (2013 data); not an annual-survey table, not transcribed.

Column notes: medicaid_* = "Medicaid Funded" column as printed (2015 edition: Title XIX column, which is not comparable with later years for ages 6-18). chipfunded_* = CHIP-funded column as printed. chip_upper = "Upper Income Limit". Eligibility levels include the 5-point disregard (stated in Table note 1 of each edition). premium_raw keeps the printed cells; "a|b" or "a/b" = one child | two or more children (or family maximum), per footnotes. premium_N = first number in the cell. "--" states: 0 at incomes up to chip_upper, blank above.
