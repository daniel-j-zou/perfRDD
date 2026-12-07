"""ACA premium tax credit as a dose schedule, CPS ASEC survey years 2019-2026 (Claude, 2026-12-05).

Coverage and income years t = 2018-2025: the original schedule in 2018-2020, the ARPA/IRA
schedule in 2021-2025 (``applicable_percentage.csv``).

Unit: an adult 26-64 who is not a tax dependent, outside Alaska and Hawaii (their poverty
guidelines differ), not on Medicare and without military or VA coverage.

Score: Q = log(income / poverty guideline), where income is the Census tax model's adjusted
gross income of the person's tax unit (``TAX_ID``; AGI sits on the head's record) when the unit
files, and the unit's total money income otherwise; the guideline is the HHS guideline of year
t - 1 for the unit's size (IRC 36B(d)(3)(B)). Q is clipped below at log(0.05).

Dose: the applicable percentage of year t at that income (percent of income expected for the
benchmark plan). Defined for 139% <= income/guideline (below, adults in expansion states get
Medicaid) and, in 2018-2020, below 400% (above, no credit); elsewhere ``A`` is NaN.

Outcomes: ``insured`` (any coverage in year t, ``COV``), ``marketplace`` (``MRK``),
``subsidized`` (``MRKS``).

    from experiments.datasets.aca_subsidy import adapter
    d = adapter.load()          # pandas DataFrame, one row per person-year (cached parquet)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Dose-schedule adapter, not an RDD sample: kept out of experiments._core.registry
# (list_datasets, iter_available, run_all). Import this module directly.
IN_REGISTRY = False

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
CACHE = HERE / "data" / "processed" / "cps_aca_2018_2025.parquet"
CPS_OLD = HERE.parent / "cps_medicaid" / "data" / "raw"
SURVEY_YEARS = range(2019, 2027)

# HHS poverty guidelines, 48 states and DC: first person, each additional person
# (https://aspe.hhs.gov/topics/poverty-economic-mobility/poverty-guidelines/prior-hhs-poverty-guidelines-federal-register-references, read 2026-12-05)
GUIDELINE = {2017: (12060, 4180), 2018: (12140, 4320), 2019: (12490, 4420), 2020: (12760, 4480),
             2021: (12880, 4540), 2022: (13590, 4720), 2023: (14580, 5140), 2024: (15060, 5380)}

PERSON = ["PH_SEQ", "PF_SEQ", "A_LINENO", "A_AGE", "A_SEX", "PRDTRACE", "PEHSPNON", "A_HGA", "A_MARITL",
          "PRCITSHP", "MARSUPWT", "WKSWORK", "HRSWK", "PEMLR", "A_MJOCC", "A_MJIND", "COV", "MRK", "MRKS",
          "PRIV", "GRP", "CAID", "MCARE", "MIL", "CHAMPVA", "VACARE", "TAX_ID", "AGI", "FILESTAT",
          "DEP_STAT", "PTOTVAL"]
FAMILY = ["FH_SEQ", "FFPOS", "FOWNU18"]


def _zip(year: int) -> Path:
    yy = year % 100
    p = (CPS_OLD / str(year) if year <= 2020 else RAW / "cps" / str(year)) / f"asecpub{yy}csv.zip"
    if not p.exists():
        raise FileNotFoundError(f"{p}: run python -m experiments.datasets.aca_subsidy.download")
    return p


def _read(year: int) -> pd.DataFrame:
    z = zipfile.ZipFile(_zip(year))
    name = {m.split("/")[-1][:5]: m for m in z.namelist()}
    with z.open(name["pppub"]) as f:
        per = pd.read_csv(f, usecols=PERSON)
    with z.open(name["hhpub"]) as f:
        hh = pd.read_csv(f, usecols=["H_SEQ", "GESTFIPS"])
    with z.open(name["ffpub"]) as f:
        fam = pd.read_csv(f, usecols=FAMILY)
    per = per.merge(hh, left_on="PH_SEQ", right_on="H_SEQ", how="left")
    per = per.merge(fam, left_on=["PH_SEQ", "PF_SEQ"], right_on=["FH_SEQ", "FFPOS"], how="left")
    t = year - 1
    unit = per.groupby(["PH_SEQ", "TAX_ID"])
    per["unit_size"] = unit.A_LINENO.transform("size")
    files = unit.FILESTAT.transform(lambda s: (s <= 5).any())
    agi = unit.AGI.transform("sum")
    money = unit.PTOTVAL.transform(lambda s: s.clip(lower=0).sum())
    per["unit_income"] = np.where(files, agi, money)
    first, add = GUIDELINE[t - 1]
    per["guideline"] = first + (per.unit_size - 1) * add
    per["year"] = t
    return per


def build(force: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not force:
        return pd.read_parquet(CACHE)
    d = pd.concat([_read(y) for y in SURVEY_YEARS], ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(CACHE, index=False)
    return d


def schedule() -> pd.DataFrame:
    return pd.read_csv(HERE / "applicable_percentage.csv")


def applicable_percentage(fpl_pct, year) -> np.ndarray:
    """Applicable percentage at income fpl_pct (% of the guideline) in tax year ``year``; NaN where
    no credit is defined (below 100%, or at 400% or more in years without the ARPA/IRA table)."""
    tab = schedule()
    fpl_pct, year = np.asarray(fpl_pct, float), np.asarray(year, int)
    out = np.full(fpl_pct.shape, np.nan)
    for y in np.unique(year):
        t = tab[tab.tax_year == y]
        m = year == y
        x = fpl_pct[m]
        a = np.full(x.shape, np.nan)
        for _, r in t.iterrows():
            hi = np.inf if r.fpl_hi == "inf" else float(r.fpl_hi)
            lo = float(r.fpl_lo)
            last = (hi == 400 and not r.eligible_above_400)        # 300-400% band includes 400
            inb = (x >= lo) & ((x <= hi) if last else (x < hi))
            frac = np.clip((x - lo) / ((hi if np.isfinite(hi) else lo + 1) - lo), 0, 1)
            a[inb] = (r.pct_initial + frac * (r.pct_final - r.pct_initial))[inb]
        out[m] = a
    return out


def load(lower: float = 139.0) -> pd.DataFrame:
    """Analysis frame: adults 26-64, covariates, score, dose and outcomes."""
    d = build()
    keep = (d.A_AGE.between(26, 64) & (d.DEP_STAT == 0) & ~d.GESTFIPS.isin([2, 15])
            & (d.MCARE != 1) & (d.MIL != 1) & (d.CHAMPVA != 1) & (d.VACARE != 1))
    d = d.loc[keep].copy()
    d["fpl_pct"] = 100.0 * d.unit_income / d.guideline
    d["Q"] = np.log(np.clip(d.fpl_pct / 100.0, 0.05, None))
    A = applicable_percentage(d.fpl_pct.to_numpy(), d.year.to_numpy())
    A[d.fpl_pct.to_numpy() < lower] = np.nan
    d["A"] = A
    d["arpa"] = (d.year >= 2021).astype(float)
    d["insured"] = (d.COV == 1).astype(float)
    d["marketplace"] = (d.MRK == 1).astype(float)
    d["subsidized"] = (d.MRKS == 1).astype(float)
    d["employer"] = (d.GRP == 1).astype(float)
    d["medicaid"] = (d.CAID == 1).astype(float)
    d["age"] = d.A_AGE.astype(float)
    d["age2"] = (d.age - 45.0) ** 2
    d["female"] = (d.A_SEX == 2).astype(float)
    d["hispanic"] = (d.PEHSPNON == 1).astype(float)
    d["black"] = (d.PRDTRACE == 2).astype(float)
    d["asian"] = (d.PRDTRACE == 4).astype(float)
    d["other_race"] = (~d.PRDTRACE.isin([1, 2, 4])).astype(float)
    d["lt_hs"] = (d.A_HGA < 39).astype(float)
    d["some_college"] = d.A_HGA.between(40, 42).astype(float)
    d["ba_plus"] = (d.A_HGA >= 43).astype(float)
    d["married"] = d.A_MARITL.between(1, 3).astype(float)
    d["n_children"] = d.FOWNU18.fillna(0).astype(float)
    d["unit_size_f"] = d.unit_size.astype(float)
    d["noncitizen"] = (d.PRCITSHP == 5).astype(float)
    d["weeks"] = d.WKSWORK.clip(lower=0).astype(float)
    d["hours"] = d.HRSWK.clip(lower=0).astype(float)
    d["no_work"] = (d.weeks == 0).astype(float)
    d["employed"] = d.PEMLR.isin([1, 2]).astype(float)
    d["unemployed"] = d.PEMLR.isin([3, 4]).astype(float)
    d["hh"] = d.year.astype(str) + "_" + d.PH_SEQ.astype(str)
    return d


BASE = ["age", "age2", "female", "hispanic", "black", "asian", "other_race", "lt_hs", "some_college",
        "ba_plus", "married", "n_children", "unit_size_f", "noncitizen"]
WORK = ["weeks", "hours", "no_work", "employed", "unemployed"]


def design(d: pd.DataFrame, work: bool = True, occupation: bool = True):
    """X: BASE (+ WORK) (+ major occupation and industry) + state and year indicators."""
    cols = list(BASE) + (list(WORK) if work else [])
    blocks = [d[cols].to_numpy(float)]
    names = list(cols)
    cats = [("st", d.GESTFIPS)] + ([("occ", d.A_MJOCC), ("ind", d.A_MJIND)] if occupation else []) + [("yr", d.year)]
    for tag, s in cats:
        dm = pd.get_dummies(s.astype(int), prefix=tag, drop_first=True).astype(float)
        blocks.append(dm.to_numpy())
        names += list(dm.columns)
    return np.column_stack(blocks), names
