# Taxi — NYC TLC 2009 default-tips RDD

> Removed from the tree on 2026-10-27 (cleanup; unused by current code): `hard_trim_existing_applications.py`, `taxi_utility_curve.py`, `taxi_bootstrap_30k.py` and the other screening-era taxi scripts cited below (the current application is `taxi_section6.py`). Restore with `git checkout eb99dcb -- <path>`.

| Field | Value |
|---|---|
| **Q** | `Fare_Amt` (taxi fare in dollars) |
| **Threshold** | 15.0 |
| **Treatment** | `1{Q >= 15}` — at $15 the Vendor (VTS) tip-suggestion system flips from fixed amounts ($2/$3/$4) to percentages (20%/25%/30%) |
| **X** | trip distance, passenger count, tolls, surcharge, hour-of-day, day-of-week |
| **Y** | `Tip_Amt` (tip in dollars) |
| **n** | ~1.5M trips per month after Vendor + credit-card filter |
| **Citation** | Haggag & Paci (2014), AEJ:Applied |
| **Source** | https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page |

## Building the dataset

```bash
# from the repo root
python -m experiments.datasets.taxi.download                  # 2009-01 only (~470 MB raw, 11 MB processed)
python -m experiments.datasets.taxi.download --months 1 2 3   # selected months
python -m experiments.datasets.taxi.download --months $(seq 1 12)   # full year (~5.5 GB raw)
```

The script downloads the public NYC TLC parquet files into `data/raw/`,
filters each month to `vendor_name == 'VTS'` + credit-card payments + valid
fare/tip ranges, and writes a single combined `data/processed/vts_credit.parquet`.

## Hard-trim utility pilot (unrestricted exploratory sample)

The shared exact-hard-trim runner currently uses a deterministic 30,000-trip
pilot subsample, `eps=0.1`, and the pilot-derived fixed nuisance support
`[-6, 11]`. Run it and then create the dollar-denominated taxi utility figure:

```bash
python -m experiments.scripts.hard_trim_existing_applications
python -m experiments.scripts.taxi_utility_curve --cost 0.20
```

The second command treats the cost as dollars per trip assigned the percentage
tip-suggestion regime. It plots estimated utility in cents per hard-trimmed trip,
relative to the observed $15 threshold, using a regularized full-sample fit. The
cost is illustrative rather than measured;
the pilot has point estimates only and is not yet a publication-ready analysis. It
does **not** apply the paper's no-toll/tax/surcharge, daytime, or standard-meter-grid
restrictions and is superseded for paper-facing work by the restricted sample below.

### Restricted-sample bootstrap

`adapter.load_haggag_paci()` applies the published main-RDD restrictions: Vendor
credit-card rides before November 2009, no tolls/taxes/surcharges, the published
daytime windows, standard-meter fare increments, and fares from $5 to $25. The
diagnostic bootstrap takes a locked 30,000-trip subsample after those restrictions
and fully re-estimates every nuisance and the utility argmax:

```bash
python -m experiments.scripts.taxi_bootstrap_30k --replications 199
```

This bootstrap targets expected driver tip revenue (`cost=0`). It resamples trips
independently because the public TLC file does not contain the anonymized driver and
car identifiers available to Haggag and Paci. Treat its intervals as a method and
numerical-stability diagnostic, not final clustered application inference. Verified
results and limitations are in `BOOTSTRAP_RESULTS.md`.

### CMT low-fare menu proxy

The companion CMT sample can be used to estimate an auxiliary low-fare contrast:
CMT's percentage-menu tips minus VTS's fixed-dollar-menu tips by fare cell,
adjusted for the published controls. This proxy is negative at low fares and
crosses zero near $12.8 in the January data, but it is not the causal VTS
`alpha(eta)` because vendor exchangeability is unverified. Run:

```bash
python -m experiments.scripts.taxi_low_fare_proxy
```

See `LOW_FARE_PROXY.md` for the specification, results, and identification
limits.

### Direct competitor prediction check

To test the fitted VTS decomposition itself, run
`python -m experiments.scripts.taxi_competitor_prediction_check`. This applies
the VTS fixed-menu and percentage-menu predictions to actual CMT percentage rides
below $15. The VTS fit reproduces its own observed regimes, but CMT tips remain
below the VTS-implied percentage prediction, so this confirms the local fit while
rejecting naive low-fare transport of the positive `alpha(eta)`. See
`DIRECT_COMPETITOR_CHECK.md`.

## Notes on the filter

- The Haggag & Paci paper uses 2009 data because it's the year all NYC
  yellow cabs were equipped with the TPEP credit-card system.
- Vendor (VTS) is the only one with the $15 threshold flip; Competitor (CMT)
  used percentage suggestions on both sides of $15. The main VTS loader drops
  CMT, while `python -m experiments.scripts.taxi_competitor_check` reads the
  local raw January parquet and uses CMT for a placebo validation. See
  `COMPETITOR_CHECK.md` for the result and identification limits.
- 2009 parquet has no `mta_tax` column (it was zero / not yet recorded);
  the column exists with all-NaN and is excluded from X.
- `Payment_Type` appears as both "Credit" and "CREDIT" in the raw data;
  the filter uppercases before matching.

## Dose-schedule placebos (2026-12-07)

The author asked for a taxi placebo ("run the taxi placebo too"). The dose model is the
`dose_schedule_apply.taxi` setting (Q = fare, A = the VTS middle suggestion: $3 below a $15
fare, 25% of the fare from $15; reference $3; linear X), run through
`python -m experiments.scripts.dose_settings_figures taxi_tip taxi_cmt_tip taxi_minutes taxi_passengers`
(figures in `simulations/dose_schedule/settings/`). `adapter.load_raw_frame(vendor)` rebuilds
the restricted January sample from the raw file with trip minutes; for VTS it is the same
541,318 rides as `load_haggag_paci()`.

- **Placebos.**
  - `cmt_tip`: the other vendor's 478,012 rides, with the VTS schedule they never saw assigned
    as A. Same outcome and fare structure, X standardized on the VTS sample. CMT's own screen
    suggested 15/20/25% of the fare at every fare, so its tips rise with the fare; the
    placebo asks whether the model turns that into an effect of VTS's schedule.
  - `minutes`: drop-off minus pickup, fixed before the tip screen. The 2009 timestamps are
    whole minutes and VTS's are poor: 6.7% of rides are 0 minutes or less or over 120
    (dropped), and 30% of the rest are shorter than the waiting time the meter charged.
    A weak test, but tightly tied to the fare (correlation 0.69).
  - `passengers`: entered at pickup; dropped from X and Z. Unrelated to the fare (0.001):
    an easy test.
- **Results.** alpha_hat(eta, a) against $3, averaged over the supported eta range at each
  dose (rotation range), and the utility of scaling the percentage above $15 by theta
  (theta = 0.4: $3 for everyone; 0.8: 20%; 1.2: 30%), dollars or minutes per ride. "sd" is
  the residual sd given X and a cubic in Q (tip $1.07, CMT tip $0.84, minutes 4.5).

  | Y | $3.75 | $4.50 | $5.50 | U(0.4) - U(1) | U(1.2) - U(1) |
  |---|---:|---:|---:|---:|---:|
  | VTS tip | +0.34 (0.26 to 0.44; 0.32 sd) | +0.51 (0.47 to 0.57; 0.48 sd) | +0.88 (0.78 to 0.98; 0.83 sd) | -0.046 | +0.037 |
  | **placebo** CMT tip | +0.04 (-0.06 to 0.13; 0.05 sd) | +0.11 (0.05 to 0.18; 0.13 sd) | +0.32 (0.25 to 0.39; 0.38 sd) | -0.011 | +0.018 |
  | **placebo** minutes | -0.19 (-0.49 to 0.16; -0.04 sd) | -0.75 (-0.92 to -0.58; -0.17 sd) | -1.38 (-1.69 to -1.13; -0.30 sd) | +0.087 | -0.048 |
  | **placebo** passengers | +0.00 (-0.14 to 0.12) | -0.03 (-0.09 to 0.03) | -0.03 (-0.12 to 0.05) | +0.002 | +0.000 |

- **Reading.**
  - **The jump at $15 passes.** At $3.75 the CMT and minutes placebos are 0.05 and 0.04 sd
    with rotation ranges around zero, against 0.32 sd for VTS tips. This is the Haggag-Paci
    contrast, and it holds up in the dose model.
  - **Higher doses are partly leakage.** At $5.50 (fares near $22) the CMT placebo is 0.38 sd
    against 0.83 for VTS, and minutes -0.30 sd, both with every rotation on one side. Tips
    and trip length curve in the fare in a way the additive baseline b(eta) + X'beta does
    not absorb, and the fit credits it to the 25% slope. Subtracting the CMT placebo leaves
    +$0.30 at $3.75 and +$0.57 at $5.50. CMT's fare-proportional default may make it overstate
    the leakage in VTS rides.
  - **Utility.** Dropping the percentage regime ($3 for everyone) lowers the mean tip by
    $0.046 a ride; the CMT placebo shows $0.011 (24%). Raising it to 30% adds $0.037
    (placebo $0.018, half).
  - Passenger count passes everywhere, as expected for a trait unrelated to the fare.
