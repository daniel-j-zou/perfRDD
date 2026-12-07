"""Canada Child Benefit as a dose schedule (Claude, 2026-12-06).

Data: Statistics Canada, Canadian Income Survey public-use microdata files (catalogue 72M0003X),
reference years 2017, 2018 and 2019 (author's browser downloads, 2026-12-06), in
``data/raw/cis_pumf/`` (fixed-width text, read with the Stata dictionaries). Income variables come
from tax records.

Unit: a census family with at least one child aged 0-17 at the end of the reference year t.

Benefit (CCB, from July 2016): each child under 6 gets m6 a year and each child 6-17 m17; the family
sum falls by r1(n) of adjusted family net income (AFNI) between t1 and t2 and by r2(n) above t2,
n the number of children (r1 = 7, 13.5, 19, 23%; r2 = 3.2, 5.7, 8, 9.5% for 1, 2, 3, 4+ children).
Benefit year July-June; (m6, m17, t1, t2) = (6,400, 5,400, 30,000, 65,000) to June 2018, then
(6,496, 5,481, 30,450, 66,000) and from July 2019 (6,639, 5,602, 31,120, 67,426).

Score Q: log(AFNI of year t), AFNI = census family total income minus the non-taxable transfers
(child benefits, GST/HST credit, provincial tax credits) and the main net-income deductions the
file has (registered pension contributions, union dues, child care expenses, support paid); floored
at $1,000.

Dose A: the CCB that year t's AFNI sets, in $1,000 a year, averaging the two benefit years that
overlap calendar year t (``ccb``). CRA pays it from the AFNI of t-2 (January-June) and t-1
(July-December), so A is the schedule applied to the current score: ``A_obs`` (the family's federal
child benefits received in t) differs where income changed (see ``fidelity``). Reference a = 0.

Outcomes:
- ``food_insecure``: household moderately or severely food insecure (HFSSM, last 12 months at the
  interview early in t+1); 2018 and 2019 only.
- ``housing_need``: household in core housing need (2017-2019).
- ``degree``: placebo, the major income earner holds a university degree (fixed long before).

X: numbers of children under 6 and 6-17 (indicators 0, 1, 2, 3+), lone parent, female lone parent,
age group and education of the major income earner, province, size of area of residence, year.

    from experiments.datasets.ccb import adapter
    d = adapter.load()
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Dose-schedule adapter, not an RDD sample: kept out of experiments._core.registry
# (list_datasets, iter_available, run_all). Import this module directly.
IN_REGISTRY = False

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw" / "cis_pumf"
CACHE = HERE / "data" / "processed" / "ccb_families.parquet"
YEARS = (2017, 2018, 2019)

PARAMS = {"2016": (6400, 5400, 30000, 65000), "2018": (6496, 5481, 30450, 66000), "2019": (6639, 5602, 31120, 67426)}
HALVES = {2017: ("2016", "2016"), 2018: ("2016", "2018"), 2019: ("2018", "2019")}   # Jan-Jun, Jul-Dec
R1 = np.array([0.0, 0.07, 0.135, 0.19, 0.23])
R2 = np.array([0.0, 0.032, 0.057, 0.08, 0.095])

PERSON = ["YEAR", "PUMFID", "PROV", "USZGAP", "AGEGP", "SEX", "HLEV2G", "CFID", "CFCOMP", "CFRMJIG", "CFMJIE",
          "CFTTINC", "CFCHTXB", "CFCHFED", "CFGSTXC", "CFPVTXC", "CFRPPC", "CFUDPD", "CFCCAR", "CFALIP",
          "CHNEED", "FSCHHLDM", "FWEIGHT"]
MONEY = ["CFTTINC", "CFCHTXB", "CFCHFED", "CFGSTXC", "CFPVTXC", "CFRPPC", "CFUDPD", "CFCCAR", "CFALIP"]


def _layout(year):
    dct = next((RAW / f"x{year}").rglob("*.dct"))
    spec = {}
    for line in dct.read_text(encoding="latin-1").splitlines():
        m = re.match(r"\s*(?:str|double|long|int|byte|float)?\s*([A-Z0-9_]+)\s+(\d+)\s*-\s*(\d+)", line)
        if m:
            spec[m.group(1)] = (int(m.group(2)) - 1, int(m.group(3)))
    return spec


def read_year(year):
    spec = _layout(year)
    cols = [c for c in PERSON if c in spec]
    data = next((RAW / f"x{year}").rglob("CIS*_PUMF.txt"))
    df = pd.read_fwf(data, colspecs=[spec[c] for c in cols], names=cols, dtype=str, header=None)
    for c in PERSON:
        if c not in df:
            df[c] = np.nan
    for c in MONEY:
        v = pd.to_numeric(df[c], errors="coerce")
        df[c] = v.where(v < 99999996)
    for c in ("AGEGP", "CFCOMP", "PROV", "USZGAP"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("SEX", "HLEV2G", "CFRMJIG", "CFMJIE", "CHNEED", "FSCHHLDM"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["YEAR"] = year
    return df


def ccb(afni, n6, n17, params):
    m6, m17, t1, t2 = params
    n = np.minimum(n6 + n17, 4)
    full = m6 * n6 + m17 * n17
    red = R1[n] * np.clip(afni - t1, 0, t2 - t1) + R2[n] * np.clip(afni - t2, 0, None)
    return np.maximum(full - red, 0.0)


def ccb_year(afni, n6, n17, year):
    h1, h2 = HALVES[year]
    return 0.5 * (ccb(afni, n6, n17, PARAMS[h1]) + ccb(afni, n6, n17, PARAMS[h2]))


def load(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pd.read_parquet(CACHE)
    fams = []
    for y in YEARS:
        p = read_year(y)
        p = p[p.CFID.notna()]
        kid = p.CFRMJIG == 3
        p["k6"] = (kid & (p.AGEGP == 1)).astype(int)
        p["k17"] = (kid & p.AGEGP.between(2, 4)).astype(int)
        key = ["PUMFID", "CFID"]
        g = p.groupby(key)
        f = g[["k6", "k17"]].sum()
        mie = p[p.CFMJIE == 1].drop_duplicates(key).set_index(key)
        f = f.join(mie[["YEAR", "PROV", "USZGAP", "AGEGP", "SEX", "HLEV2G", "CFCOMP", "CHNEED", "FSCHHLDM", "FWEIGHT"] + MONEY],
                   how="inner")
        f = f[(f.k6 + f.k17) > 0].reset_index()
        fams.append(f)
    d = pd.concat(fams, ignore_index=True)
    d = d.dropna(subset=MONEY).reset_index(drop=True)
    d["afni"] = (d.CFTTINC - d.CFCHTXB - d.CFGSTXC - d.CFPVTXC - d.CFRPPC - d.CFUDPD - d.CFCCAR - d.CFALIP)
    d["Q"] = np.log(np.maximum(d.afni, 1000.0))
    n6, n17 = d.k6.to_numpy(), d.k17.to_numpy()
    d["A"] = np.concatenate([ccb_year(d.afni.to_numpy()[m], n6[m], n17[m], y) for y in YEARS
                             for m in [d.YEAR.to_numpy() == y]]) / 1000.0
    # rows were concatenated by year in YEARS order, so the per-year blocks line up
    assert (np.diff(d.YEAR.to_numpy()) >= 0).all()
    d["A_obs"] = d.CFCHFED / 1000.0
    d["food_insecure"] = np.where(d.FSCHHLDM.isin([0, 1, 2, 3]), d.FSCHHLDM.isin([2, 3]).astype(float), np.nan)
    d["housing_need"] = np.where(d.CHNEED.isin([1, 2]), (d.CHNEED == 1).astype(float), np.nan)
    d["degree"] = np.where(d.HLEV2G.isin([1, 2, 3, 4]), (d.HLEV2G == 4).astype(float), np.nan)
    d["lone"] = d.CFCOMP.isin([6, 8]).astype(float)
    d["lone_f"] = (d.CFCOMP == 6).astype(float)
    d["hh"] = d.YEAR.astype(str) + "_" + d.PUMFID.astype(str)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(CACHE)
    return pd.read_parquet(CACHE)


def fidelity(d):
    """Share of families whose federal child benefits received in t are within 10% (or $300) of A."""
    gap = np.abs(d.A_obs - d.A)
    return float(np.mean(gap <= np.maximum(0.1 * d.A, 0.3)))


def design(d: pd.DataFrame, education=True):
    """X: indicators of 1, 2, 3+ children under 6 and 6-17, lone parent, female lone parent, and
    indicators of the major earner's age group and (``education``) education, province, size of
    area and year."""
    blocks = [d[["lone", "lone_f"]].to_numpy(float)]
    names = ["lone", "lone_f"]
    cats = [("k6", np.minimum(d.k6, 3).astype(str)), ("k17", np.minimum(d.k17, 3).astype(str)),
            ("age", d.AGEGP.astype(str)), ("prov", d.PROV.astype(str)), ("area", d.USZGAP.astype(str)),
            ("yr", d.YEAR.astype(str))]
    if education:
        cats.append(("ed", d.HLEV2G.astype(str)))
    for tag, s in cats:
        dm = pd.get_dummies(s, prefix=tag, drop_first=True).astype(float)
        blocks.append(dm.to_numpy())
        names += list(dm.columns)
    return np.column_stack(blocks), names
