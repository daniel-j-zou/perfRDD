"""SNF Value-Based Purchasing as a dose schedule (Claude, 2026-12-06).

Data (author's browser downloads, 2026-12-06; see README.md): the June snapshots 2019-2026 of the
data.cms.gov "Nursing homes including rehab services" archive (``data/raw/archive/``), each with
that fiscal year's SNF VBP facility file and the provider-information file, and the FY 2027 SNF
VBP facility file (``data/raw/FY_2027_SNF_VBP_Facility_Performance.csv``).

Unit: a skilled nursing facility (CCN) in payment year FY t (October t-1 to September t).

Score Q: the SNF VBP performance score (0-100) of FY t, from the 30-day all-cause readmission
measure (SNFRM) in the performance period (FY t-2; CY 2017 for FY 2019; April-December 2019 for
FY 2022): the larger of the achievement and improvement points. In FY 2022 and FY 2023 CMS
suppressed the measure, gave every facility a score of 0 and the same multiplier 0.992; for those
years Q is the score the published rule would have given (``would_be_score``, checked against the
reported scores of the other years).

Dose A: the incentive payment multiplier of FY t, as a percentage adjustment of Medicare Part A
payments, A = 100 (IPM - 1): about -2.0 to +3.1 in the logistic years, -0.8 for everyone in
FY 2022-23. Low-volume facilities (net-neutral multiplier, footnoted) are dropped.

Outcomes, by CCN:
- ``readmit``: risk-standardized readmission rate (%) in FY t itself, from the performance period
  of the FY t+2 file (FY 2019, 2021-2025; FY 2020 has none: the FY 2022 file used April-December
  2019).
- ``readmit_pre``: placebo, the rate in FY t-1 (before the FY t multipliers were announced), from
  the FY t+1 file (FY 2019-2020, 2022-2025).
- ``staff``: reported total nurse staffing hours per resident day in the June t snapshot (payroll
  data of a recent quarter); ``staff_pre``: the June t-1 snapshot (FY 2020 on).

X (from the June t provider file): log certified beds, ownership (for-profit, government; non-profit
the reference), in a hospital, continuing-care community, the baseline-period readmission rate of
the FY t file, state and year indicators.

    from experiments.datasets.snf_vbp import adapter
    d = adapter.load()
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Dose-schedule adapter, not an RDD sample: kept out of experiments._core.registry
# (list_datasets, iter_available, run_all). Import this module directly.
IN_REGISTRY = False

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
ARCH = RAW / "archive"
CACHE = HERE / "data" / "processed" / "snf_vbp.parquet"
SNAP = {2019: "2019-06-09", 2020: "2020-06-17", 2021: "2021-06-27", 2022: "2022-06-27", 2023: "2023-06-27",
        2024: "2024-06-26", 2025: "2025-06-25", 2026: "2026-06-24"}
# performance-period fiscal year of each program year's SNFRM (FY 2019: CY 2017; FY 2022: Apr-Dec 2019)
PERF_FY = {2019: 2017, 2020: 2018, 2021: 2019, 2022: None, 2023: 2021, 2024: 2022, 2025: 2023, 2026: 2024, 2027: 2025}
DOSE_YEARS = range(2019, 2026)          # FY 2026 on: a multi-measure score (not comparable)


def _col(df, pattern, required=True):
    hits = [c for c in df.columns if re.search(pattern, c, flags=re.I)]
    if not hits:
        if required:
            raise KeyError(f"{pattern!r} not in {list(df.columns)[:12]}...")
        return None
    return hits[0]


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[,$%]", "", regex=True).str.strip(), errors="coerce")


def _zip_csv(fy_snap, key):
    z = zipfile.ZipFile(ARCH / f"nursing-homes_{SNAP[fy_snap]}.zip")
    names = [n for n in z.namelist() if re.search(key, n.split("/")[-1], flags=re.I) and n.endswith(".csv")]
    if not names:
        raise FileNotFoundError(f"{key} in {SNAP[fy_snap]}")
    return pd.read_csv(z.open(names[0]), dtype=str, encoding="latin-1")


def vbp_file(fy):
    """One program year's facility file, standardized."""
    if fy == 2027:
        df = pd.read_csv(RAW / "FY_2027_SNF_VBP_Facility_Performance.csv", dtype=str, encoding="latin-1")
        agg = None
    else:
        df = _zip_csv(fy, r"vbp.*facility|facility.*vbp")
        agg = _zip_csv(fy, r"vbp.*aggregate|aggregate.*vbp")
    df.columns = [c.replace("\x96", "--").strip() for c in df.columns]
    perf = _col(df, r"^Performance Period:.*(Readmission Rate|SNFRM Measure Result)$")
    base = _col(df, r"^Baseline Period:.*(Readmission Rate|SNFRM Measure Result)$")
    out = pd.DataFrame({
        "ccn": df[_col(df, r"CCN")].str.strip().str.zfill(6), "fy": fy,
        "state": df[_col(df, r"^(Provider )?State$")].str.strip(),
        "score": _num(df[_col(df, r"^Performance Score$")]), "ipm": _num(df[_col(df, r"^Incentive Payment Multiplier$")]),
        "rsrr_perf": _num(df[perf]), "rsrr_base": _num(df[base]),
        "foot_score": (df[_col(df, r"^Footnote -- Performance Score$", required=False)].notna()
                       if _col(df, r"^Footnote -- Performance Score$", required=False) else False),
        # low volume (fewer than 25 eligible stays); FY 2023 footnotes every row with the suppression note
        "foot_perf": df[_col(df, "^Footnote -- " + re.escape(perf) + "$")].fillna("").str.contains("25 eligible"),
    })
    out = out.drop_duplicates("ccn")
    if agg is not None:
        a = agg.iloc[0]
        a.index = [i.replace("﻿", "").replace("ï»¿", "").strip() for i in a.index]
        out.attrs["AT"] = float(_num(pd.Series([a[[i for i in a.index if i.endswith("Achievement Threshold")][0]]]))[0])
        out.attrs["BM"] = float(_num(pd.Series([a[[i for i in a.index if i.endswith("Benchmark")][0]]]))[0])
    return out


def would_be_score(perf, base, AT, BM):
    """SNF VBP scoring (FY 2019 SNF PPS final rule) on the inverted rate 1 - RSRR: achievement
    10 [9 (p - AT)/(BM - AT) + 0.5] in [0, 100] (100 at or above BM, 0 below AT); improvement
    10 [10 (p - b)/(BM - b) - 0.5] in [0, 90] when p > b; the score is the larger of the two."""
    p, b = 1 - perf, 1 - base
    ach = np.where(p >= BM, 100.0, np.where(p < AT, 0.0, 10 * (9 * (p - AT) / (BM - AT) + 0.5)))
    with np.errstate(divide="ignore", invalid="ignore"):
        imp = np.where((p > b) & (p < BM), 10 * (10 * (p - b) / (BM - b) - 0.5), np.where(p >= BM, 90.0, 0.0))
    imp = np.where(np.isfinite(imp), np.clip(imp, 0, 90), 0.0)
    return np.maximum(ach, imp)


def provider(snap_year):
    df = _zip_csv(snap_year, r"ProviderInfo")
    beds = _col(df, r"^(BEDCERT|Number of Certified Beds)$")
    own = _col(df, r"^(OWNERSHIP|Ownership Type)$")
    hosp = _col(df, r"^(INHOSP|Provider Resides in Hospital)$")
    ccrc = _col(df, r"^(CCRC_FACIL|Continuing Care Retirement Community)$")
    staff = _col(df, r"^(TOTHRD|Reported Total Nurse Staffing Hours per Resident per Day)$")
    yes = lambda s: s.astype(str).str.strip().str.upper().isin(["Y", "YES", "TRUE", "1"]).astype(float)
    o = df[own].astype(str).str.lower()
    return pd.DataFrame({"ccn": df[_col(df, r"^(PROVNUM|Federal Provider Number|CMS Certification Number \(CCN\))$")]
                         .str.strip().str.zfill(6),
                         "beds": _num(df[beds]), "forprofit": o.str.contains("profit") & ~o.str.contains("non"),
                         "government": o.str.contains("government"), "inhosp": yes(df[hosp]), "ccrc": yes(df[ccrc]),
                         "staff": _num(df[staff])}).drop_duplicates("ccn")


def load(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pd.read_parquet(CACHE)
    files = {fy: vbp_file(fy) for fy in range(2019, 2028)}
    # rate by performance fiscal year (FY 2022's April-December 2019 period is left out)
    rate = {}
    for fy, f in files.items():
        if PERF_FY[fy] is not None:
            rate[PERF_FY[fy]] = f.set_index("ccn").rsrr_perf
    prov = {y: provider(y) for y in SNAP}
    rows = []
    for t in DOSE_YEARS:
        f = files[t].copy()
        if t in (2022, 2023):
            f["score_reported"] = f.score
            f["score"] = would_be_score(f.rsrr_perf, f.rsrr_base, f.attrs["AT"], f.attrs["BM"])
            low = f.foot_perf | f.rsrr_perf.isna() | (f.ipm != 0.992)
        else:
            f["score_reported"] = f.score
            low = f.foot_score | f.rsrr_perf.isna()
        f = f[~low & f.score.notna() & f.ipm.notna()].copy()
        f["A"] = 100 * (f.ipm - 1)
        f["readmit"] = 100 * f.ccn.map(rate[t]) if t in rate else np.nan
        f["readmit_pre"] = 100 * f.ccn.map(rate[t - 1]) if (t - 1) in rate else np.nan
        p = prov[t]
        f = f.merge(p, on="ccn", how="inner")
        f["staff_pre"] = f.ccn.map(prov[t - 1].set_index("ccn").staff) if (t - 1) in prov else np.nan
        f["base_rate"] = 100 * f.rsrr_base
        f["AT"], f["BM"] = files[t].attrs["AT"], files[t].attrs["BM"]
        rows.append(f)
    d = pd.concat(rows, ignore_index=True)
    d = d[d.beds > 0].reset_index(drop=True)
    d["log_beds"] = np.log(d.beds)
    for c in ("forprofit", "government"):
        d[c] = d[c].astype(float)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["foot_score", "foot_perf"]).to_parquet(CACHE)
    return pd.read_parquet(CACHE)


def design(d: pd.DataFrame):
    """X: log beds, for-profit, government, in a hospital, CCRC, baseline-period readmission rate,
    state and year indicators."""
    cols = ["log_beds", "forprofit", "government", "inhosp", "ccrc", "base_rate"]
    base = d.base_rate.fillna(d.base_rate.mean())
    blocks = [np.column_stack([d[c].to_numpy(float) if c != "base_rate" else base.to_numpy(float) for c in cols]),
              d.base_rate.isna().to_numpy(float)[:, None]]
    names = cols + ["base_rate_missing"]
    for tag, s in (("st", d.state.astype(str)), ("yr", d.fy.astype(str))):
        dm = pd.get_dummies(s, prefix=tag, drop_first=True).astype(float)
        blocks.append(dm.to_numpy())
        names += list(dm.columns)
    return np.column_stack(blocks), names
