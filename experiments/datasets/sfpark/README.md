# SFpark demand-responsive meter pricing (Claude, 2026-12-05)

Requested by the author: "i need data that does not take weeks. find more data" and "and test
them" (2026-12-05). Screened as a dose-schedule setting; **verdict: the rate change is not a
known function of the published occupancy, so it does not fit a sharp dose schedule.**

| Field | Planned value |
|---|---|
| **Dose A** | change in the hourly meter rate at an adjustment round (dollars) |
| **Score Q** | occupancy of the block's time band in the period before the round |
| **Rule (published)** | occupancy 80% or more: +$0.25; 60-80%: no change; 30-60%: -$0.25; under 30%: -$0.50; floor $0.25 |
| **Second schedule** | control blocks (no adjustments), and blocks at the floor |
| **Outcome Y** | occupancy in the period after the round |

## Data

`python -m experiments.datasets.sfpark.download` fetches
`SFpark_ParkingSensorData_HourlyOccupancy_20112013.csv` (1.49 GB, from the SFMTA evaluation page;
see `download.py` for the URL and robots.txt check). 7,902,291 block-hour rows, 2011-04-01 to
2013-07-31; 708 pilot blocks and 110 control blocks in 10 districts. The hourly `RATE` is
filled for 39% of pilot rows (metered hours) and 0.6% of control rows. Occupancy used here:
general metered spaces, `GMP_OCCUPIED_TIME / (GMP_OCCUPIED_TIME + GMP_VACANT_TIME)`.

## Screen (scratch scripts, not kept)

- Rate changes cluster in 10 rounds, August 2011 to April 2013 (weekday changes on a
  Tuesday-Wednesday, weekend changes on the following Saturday).
- Within a block, day type (weekday or weekend) and time band (before 12, 12-15, 15-18, after 18)
  the change is the same for every hour in 99.7% of cases, so the bands are right.
- The published rule, with the $0.25 floor, reproduces the observed change for 59% of block-hour
  rounds when Q is the hour's occupancy in the whole previous period, 65% when Q is the band's
  occupancy, and at most 66% for windows of 28-56 days ending 0-14 days before the round.
  With band occupancy, half of the block-hours at 30-60% got no change (9,907 of 21,097), and
  4,210 of 15,624 at 80% or more got no change, mostly at rates of $2-3.50, far below the
  highest rate in the data ($7).
- So the dose is a noisy function of the published occupancy (a fuzzy design). Occupancy
  measured by the agency at decision time may differ from this release, and the rule appears
  to have been applied with discretion. Not pursued.
