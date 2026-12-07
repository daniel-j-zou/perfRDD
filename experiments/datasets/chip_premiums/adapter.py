"""CHIP and Medicaid premiums for children as a dose schedule, ACS 2014-2024 (Claude, 2026-12-05).

Requested by the author: "can you run these?" (2026-12-05), about the CHIP premium setting
(outcome: child insured) proposed in the dose-schedule scan of the same day.

Unit: a child aged 0-18 in a household (not group quarters), ACS 1-year PUMS survey years
2015-2019 (files in ``../aca_subsidy/data/raw/acs/``), the years with a premium table.

Score: Q = log(family income / poverty line), from ``POVPIP`` (income-to-poverty ratio x 100,
top-coded at 501), clipped below at log(0.05).

Dose: the monthly premium the child's state charged in survey year t at that income, from the
KFF / Georgetown 50-state survey tables as of January of year t (``chip_premiums.csv``; premiums
are listed at 151, 201, 251 and 301% of poverty). Built in ``load()`` once that table exists.

Outcomes: ``insured`` (any coverage, ``HICOV``), ``public`` (Medicaid, CHIP or other
means-tested coverage, ``HINS4``).

    from experiments.datasets.chip_premiums import adapter
    d = adapter.build()      # children with covariates (cached parquet), no dose yet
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
ACS = HERE.parent / "aca_subsidy" / "data" / "raw" / "acs"
CACHE = HERE / "data" / "processed" / "acs_children_2015_2019.parquet"
# survey years with a KFF premium table for January of the same year (editions 2015-2020; ACS 2020
# has only the experimental release)
YEARS = [2015, 2016, 2017, 2018, 2019]

PCOLS = ["SERIALNO", "SPORDER", "ST", "PUMA", "PWGTP", "AGEP", "SEX", "RAC1P", "HISP", "CIT", "HICOV",
         "HINS1", "HINS4", "POVPIP", "SCHL", "ESR", "WKHP"]
HCOLS = ["SERIALNO", "NPF", "NOC", "FPARC", "TYPE", "TYPEHUGQ"]


def _csvs(z: zipfile.ZipFile):
    return [m for m in z.namelist() if m.lower().endswith(".csv")]


def _read_year(year: int) -> pd.DataFrame:
    zp, zh = zipfile.ZipFile(ACS / str(year) / "csv_pus.zip"), zipfile.ZipFile(ACS / str(year) / "csv_hus.zip")
    parts = []
    for m in _csvs(zp):
        with zp.open(m) as f:
            p = pd.read_csv(f, usecols=lambda c: c in PCOLS or c == "STATE", dtype={"SERIALNO": str})
            p = p.rename(columns={"STATE": "ST"})          # renamed in 2023
        parts.append(p)
    p = pd.concat(parts, ignore_index=True)
    for c in PCOLS[1:]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    head = p[p.SPORDER == 1][["SERIALNO", "AGEP", "SEX", "SCHL", "ESR", "WKHP"]].add_prefix("h_").rename(columns={"h_SERIALNO": "SERIALNO"})
    kids = p[p.AGEP <= 18].drop(columns=["SCHL", "ESR", "WKHP"])
    hparts = []
    for m in _csvs(zh):
        with zh.open(m) as f:
            hparts.append(pd.read_csv(f, usecols=lambda c: c in HCOLS, dtype={"SERIALNO": str}))
    h = pd.concat(hparts, ignore_index=True)
    for c in h.columns[1:]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    gq = "TYPE" if "TYPE" in h else "TYPEHUGQ"
    h = h[h[gq] == 1].drop(columns=[c for c in ("TYPE", "TYPEHUGQ") if c in h])
    d = kids.merge(h, on="SERIALNO", how="inner").merge(head, on="SERIALNO", how="left")
    d["year"] = year
    return d


def build(force: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not force:
        return pd.read_parquet(CACHE)
    d = pd.concat([_read_year(y) for y in YEARS], ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(CACHE, index=False)
    return d


def frame() -> pd.DataFrame:
    """Children with score, outcomes and covariates (no dose)."""
    d = build()
    d = d[d.POVPIP.notna()].copy()
    d["fpl_pct"] = d.POVPIP.astype(float)
    d["Q"] = np.log(np.clip(d.fpl_pct / 100.0, 0.05, None))
    d["insured"] = (d.HICOV == 1).astype(float)
    d["public"] = (d.HINS4 == 1).astype(float)
    d["age"] = d.AGEP.astype(float)
    d["female"] = (d.SEX == 2).astype(float)
    d["hispanic"] = (d.HISP > 1).astype(float)
    d["black"] = (d.RAC1P == 2).astype(float)
    d["asian"] = (d.RAC1P == 6).astype(float)
    d["other_race"] = (~d.RAC1P.isin([1, 2, 6])).astype(float)
    d["noncitizen"] = (d.CIT == 5).astype(float)
    d["h_lt_hs"] = (d.h_SCHL < 16).astype(float)
    d["h_some_college"] = d.h_SCHL.between(18, 20).astype(float)
    d["h_ba_plus"] = (d.h_SCHL >= 21).astype(float)
    d["h_employed"] = d.h_ESR.isin([1, 2, 4, 5]).astype(float)
    d["h_unemployed"] = (d.h_ESR == 3).astype(float)
    d["h_hours"] = d.h_WKHP.fillna(0).astype(float)
    d["h_female"] = (d.h_SEX == 2).astype(float)
    d["h_age"] = d.h_AGEP.astype(float)
    d["npf"] = d.NPF.fillna(1).astype(float)
    d["noc"] = d.NOC.fillna(0).astype(float)
    d["hh"] = d.year.astype(str) + "_" + d.SERIALNO
    return d
