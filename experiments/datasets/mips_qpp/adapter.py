"""MIPS payment adjustments as a dose schedule (Claude, 2026-12-05).

Data: the CMS Quality Payment Program Experience public-use files (one row per TIN/NPI and
performance year), performance years 2017-2024 (``download.py``).

Unit: a clinician (NPI) in performance year t, on the row of the TIN with the most Medicare
allowed charges. Group reporters share their group's final score, so ``tin`` (a proxy for the
practice: practice size, state, Medicare patients and allowed charges, which the file reports at
the TIN level for group reporters) is the cluster; individual reporters are their own cluster.

Score: Q = MIPS final score of year t (0-100). Dose: the payment adjustment percentage that the
score sets for Medicare Part B payments in year t + 2 (as reported in the file). The schedule
changes every year (performance threshold 3, 15, 30, 45, 60, 75, 75, 75 points; maximum cut 4, 5,
7, 9, 9, 9, 9, 9 percent; exceptional-performance bonus above 70, 70, 75, 85, 85, 89 points in
2017-2022). Outcomes, from the year t + 2 file by NPI: ``present`` (still in the MIPS file),
``score_next`` (final score), ``apm_next`` (reports through a MIPS APM).

    from experiments.datasets.mips_qpp import adapter
    d = adapter.load()            # one row per clinician-year with a year t + 2 file
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Dose-schedule adapter, not an RDD sample: kept out of experiments._core.registry
# (list_datasets, iter_available, run_all). Import this module directly.
IN_REGISTRY = False

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
CACHE = HERE / "data" / "processed" / "mips_2017_2024.parquet"
YEARS = range(2017, 2025)

SHORT = {"participation type": "ptype", "practice size": "size", "clinician specialty": "specialty",
         "years in medicare": "years_medicare", "practice state or us territory": "state",
         "medicare patients": "patients", "allowed charges": "charges", "small practitioner": "small",
         "rural clinician": "rural", "hpsa clinician": "hpsa", "hospital-based clinician": "hospital_based",
         "non-patient facing": "npf", "facility-based": "facility_based", "ambulatory surgical center": "asc", "extreme hardship": "hardship",
         "final score": "score", "payment adjustment percentage": "adj"}
# names used from performance year 2022 on
SHORT.update({"participation option": "ptype", "small practice status": "small", "rural status": "rural",
              "health professional shortage area status": "hpsa", "ambulatory surgical center-based status": "asc",
              "hospital-based status": "hospital_based", "non-patient facing status": "npf",
              "facility-based status": "facility_based", "extreme uncontrollable circumstance (euc)": "hardship"})
APM = ["MIPS APM", "APM Entity"]
FLAGS = ["small", "rural", "hpsa", "hospital_based", "npf", "facility_based", "asc"]
BOOL = FLAGS + ["hardship"]
# performance threshold by year (zero adjustment); checked against the files for 2017-2021
THRESHOLD = {2017: 3, 2018: 15, 2019: 30, 2020: 45, 2021: 60, 2022: 75, 2023: 75, 2024: 75}


def _read(year: int) -> pd.DataFrame:
    f = RAW / f"puf_{year}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run python -m experiments.datasets.mips_qpp.download")
    d = pd.read_csv(f, usecols=lambda c: c.strip().lower() in SHORT or c.strip().lower() == "npi", low_memory=False)
    d.columns = d.columns.str.strip().str.lower()
    d = d.rename(columns=SHORT)
    for c in ("score", "adj", "patients", "charges", "years_medicare"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["size"] = pd.to_numeric(d["size"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    for c in BOOL:
        d[c] = d[c].astype(str).str.strip().str.lower().isin(["true", "1", "y", "yes"]).astype(float)
    d["ptype"] = d.ptype.astype(str).str.strip()
    d["year"] = year
    return d


def build(force: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not force:
        return pd.read_parquet(CACHE)
    d = pd.concat([_read(y) for y in YEARS if (RAW / f"puf_{y}.csv").exists()], ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(CACHE, index=False)
    return d


def npi_year(d: pd.DataFrame) -> pd.DataFrame:
    """One row per NPI and year: the TIN row with the most allowed charges."""
    return d.sort_values("charges", ascending=False).drop_duplicates(["npi", "year"])


def load(lag: int = 2, exclude_apm: bool = True, exclude_hardship: bool = True) -> pd.DataFrame:
    """Clinician-years with a year t + lag file. ``exclude_hardship`` drops rows flagged for extreme
    and uncontrollable circumstances whose score equals the year's threshold: every category
    was reweighted, so CMS set the score (and a zero adjustment) instead of measuring it."""
    d = npi_year(build())
    years = sorted(d.year.unique())
    nxt = d[["npi", "year", "score", "ptype"]].rename(columns={"score": "score_next", "ptype": "ptype_next"})
    nxt["year"] = nxt.year - lag
    out = d[d.year.isin([y for y in years if y + lag in years])].merge(nxt, on=["npi", "year"], how="left")
    out["present"] = out.score_next.notna().astype(float)
    out["apm_next"] = out.ptype_next.isin(APM).astype(float)
    if exclude_apm:
        out = out[out.ptype.isin(["Group", "Individual"])]
    if exclude_hardship:
        out = out[~((out.hardship == 1) & (out.score.round(2) == out.year.map(THRESHOLD)))]
    out = out[out.score.notna() & out.adj.notna()].copy()
    out["group"] = (out.ptype == "Group").astype(float)
    grp = out[["size", "state", "patients", "charges"]].astype(str).agg("|".join, axis=1)
    out["tin"] = np.where(out.group == 1, out.year.astype(str) + "|" + grp, "i" + out.npi.astype(str))
    out["log_patients"] = np.log1p(out.patients.clip(lower=0))
    out["log_charges"] = np.log1p(out.charges.clip(lower=0))
    out["log_size"] = np.log(out["size"].clip(lower=1).fillna(1))
    out["years_medicare"] = out.years_medicare.fillna(out.years_medicare.median())
    return out.reset_index(drop=True)


def design(d: pd.DataFrame, min_specialty: int = 1000):
    """X: log patients, log allowed charges, log practice size, years in Medicare, the flags, group
    reporting, and indicators of specialty (those with at least ``min_specialty`` rows), state and year."""
    cols = ["log_patients", "log_charges", "log_size", "years_medicare", "group"] + FLAGS
    blocks, names = [d[cols].to_numpy(float)], list(cols)
    spec = d.specialty.where(d.specialty.map(d.specialty.value_counts()) >= min_specialty, "other")
    for tag, s in (("sp", spec), ("st", d.state.astype(str)), ("yr", d.year.astype(str))):
        dm = pd.get_dummies(s, prefix=tag, drop_first=True).astype(float)
        blocks.append(dm.to_numpy())
        names += list(dm.columns)
    return np.column_stack(blocks), names
