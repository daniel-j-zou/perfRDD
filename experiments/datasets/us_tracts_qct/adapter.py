"""Qualified Census Tracts (QCT) and the housing tax credit, credits awarded in 2003-2012.

A developer of low-income rental housing gets a 30 percent larger federal tax credit when the
building stands in a Qualified Census Tract. From the 2003 list to the 2012 list a tract's
status came from the 2000 census:

    poverty rate >= 25%,  or  at least 50% of households under 60% of the area median income,

with a cap (qualified tracts may hold at most 20 percent of an area's population). The poverty
line was added by a law of December 2000; before that only the income line existed. So credits
awarded in 1995-2000 are a placebo for the poverty line.

Unit: census tract of the 2000 census (50 states and DC), kept when HUD's projects, coded to
      2010 tracts, can be assigned to it (the two sets of tracts agree on 90% of housing units).
Q   : poverty rate in 1999, percent (Census 2000, Summary File 3). ``load`` is the single score;
      ``extras["income_share"]`` is the second score, rebuilt here and only close to HUD's.
D   : 1{Q >= 25}. The real status is fuzzy: the income route also qualifies, the cap removes
      some tracts. See ``flag_by_poverty``.
Y   : 1 if at least one tax-credit project in the tract was awarded credits in 2003-2012.
X   : Census 2000 counts with no income or poverty content (race, age, household type and size,
      renters, vacancy, density), metropolitan status, a tax-credit project awarded by 1994, and
      census-division indicators. They come from the same one-in-six sample as Q.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments._core.sample import RDDSample
from experiments.datasets.us_tracts_qct.download import CROSSWALK, RAW, TRACTS

LIHTC = RAW.parents[2] / "us_tracts_lic" / "data" / "raw" / "lihtc_hud.csv"
PROCESSED = RAW.parent / "processed"
CACHE = PROCESSED / "us_tracts_qct.csv.gz"
POV_CUT, INC_CUT = 25.0, 50.0
MATCH = 90.0                       # percent of housing units two tracts must share
PERIODS = {"award_03_12": (2003, 2012), "award_03_07": (2003, 2007), "award_08_12": (2008, 2012),
           "award_95_00": (1995, 2000), "award_to_94": (1987, 1994)}
TOPS = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100, 125, 150, 200, np.inf]) * 1000.0
BASE_X = ["log_pop", "log_density", "urbanized", "urban_cluster", "age_under5", "age_5_17",
          "age_18_24", "age_45_64", "age_65plus", "hispanic", "nh_black", "nh_asian", "nh_other",
          "married_hh", "female_head_kids", "single_person_hh", "hh_size", "renter", "vacant",
          "metro", "award_to_94"]


DIVISIONS = {"new_england": "09 23 25 33 44 50", "mid_atlantic": "34 36 42",
             "east_north_central": "17 18 26 39 55", "west_north_central": "19 20 27 29 31 38 46",
             "south_atlantic": "10 11 12 13 24 37 45 51 54", "east_south_central": "01 21 28 47",
             "west_south_central": "05 22 40 48", "mountain": "04 08 16 30 32 35 49 56",
             "pacific": "02 06 15 41 53"}


def _sum(d: pd.DataFrame, table: str, cells) -> pd.Series:
    return d[[f"{table}{c:03d}" for c in cells]].sum(axis=1)


def _share(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b > 0)


def _median(counts: np.ndarray) -> np.ndarray:
    """Median from the income brackets, linear inside a bracket (top one open: 250k)."""
    lo = np.concatenate([[0.0], TOPS[:-1]])
    hi = np.where(np.isinf(TOPS), 250_000.0, TOPS)
    cum = np.cumsum(counts, axis=1)
    half = cum[:, -1:] / 2
    k = (cum < half).sum(axis=1)
    r = np.arange(len(counts))
    before = np.where(k > 0, cum[r, k - 1], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return lo[k] + (half[:, 0] - before) / counts[r, k] * (hi[k] - lo[k])


def _below(counts: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Share of households under ``limit``, linear inside a bracket."""
    lo = np.concatenate([[0.0], TOPS[:-1]])
    hi = np.where(np.isinf(TOPS), 250_000.0, TOPS)
    part = np.clip((limit[:, None] - lo) / (hi - lo), 0, 1)
    tot = counts.sum(axis=1)
    return (counts * part).sum(axis=1) / np.where(tot > 0, tot, np.nan)


def scores(d: pd.DataFrame) -> pd.DataFrame:
    """Poverty rate, and the share of households under 60% of the area median income. The area is
    the PMSA, else the MSA, else the rest of the state. HUD starts from its own income limits,
    which are not available here; this uses the census median family income of the area, scaled
    for household size as HUD scales its limits (4 persons = 1)."""
    area = np.where(~d.pmsa.isin(["9999", ""]), d.pmsa, np.where(~d.msacmsa.isin(["9999", ""]),
                                                                d.msacmsa, "r" + d.state))
    fam = d[[f"P076{c:03d}" for c in range(2, 18)]].to_numpy(float)
    by = pd.DataFrame(fam).groupby(area).sum()
    mfi = pd.Series(_median(by.to_numpy()), index=by.index)
    size = {1: ["P014010"], 2: ["P014003", "P014011"], 3: ["P014004", "P014012"],
            4: ["P014005", "P014013"], 5: ["P014006", "P014014"], 6: ["P014007", "P014015"],
            7: ["P014008", "P014016"]}
    scale = {1: .70, 2: .80, 3: .90, 4: 1.0, 5: 1.08, 6: 1.16, 7: 1.24}
    hh = d.P014001.where(d.P014001 > 0)
    adj = sum(scale[k] * d[c].sum(axis=1) for k, c in size.items()) / hh
    amfi = pd.Series(area).map(mfi).to_numpy(float)
    inc = d[[f"P052{c:03d}" for c in range(2, 18)]].to_numpy(float)
    return pd.DataFrame({
        "pov": 100 * _share(d.P087002, d.P087001), "area": area, "area_mfi": amfi,
        "income_share": 100 * _below(inc, 0.6 * amfi * adj.to_numpy(float)),
        "metro": (~pd.Series(area).str.startswith("r")).astype(float).to_numpy()})


def covariates(d: pd.DataFrame) -> pd.DataFrame:
    pop, hh, hu = d.P001001, d.P010001, d.H006001
    # P008: the cell of a female age group sits 39 cells after the male one
    age = lambda a, b: _share(_sum(d, "P008", [*range(a, b + 1), *range(a + 39, b + 40)]), d.P008001)  # noqa: E731
    persons = sum(k * d[c].sum(axis=1) for k, c in {
        1: ["P014010"], 2: ["P014003", "P014011"], 3: ["P014004", "P014012"],
        4: ["P014005", "P014013"], 5: ["P014006", "P014014"], 6: ["P014007", "P014015"],
        7.5: ["P014008", "P014016"]}.items())
    return pd.DataFrame({
        "log_pop": np.log1p(pop),
        "log_density": np.log1p(pop / (d.arealand.where(d.arealand > 0) / 1e6)),
        "urbanized": _share(d.P005003, d.P005001), "urban_cluster": _share(d.P005004, d.P005001),
        "age_under5": age(3, 7), "age_5_17": age(8, 20), "age_18_24": age(21, 25),
        "age_45_64": age(30, 34), "age_65plus": age(35, 40),
        "hispanic": _share(d.P007010, d.P007001), "nh_black": _share(d.P007004, d.P007001),
        "nh_asian": _share(d.P007006, d.P007001),
        "nh_other": _share(d.P007005 + d.P007007 + d.P007008 + d.P007009, d.P007001),
        "married_hh": _share(d.P010007, hh), "female_head_kids": _share(d.P010015, hh),
        "single_person_hh": _share(d.P010002, hh), "hh_size": _share(persons, d.P014001),
        "renter": _share(d.H007003, d.H007001), "vacant": _share(d.H006003, hu)})


def crosswalk() -> tuple:
    """2010 tract -> 2000 tract where one 2000 tract holds at least MATCH percent of the 2010
    tract's housing units, and the share of each 2000 tract covered by such 2010 tracts."""
    c = pd.read_csv(CROSSWALK, header=None, usecols=[3, 12, 27, 28, 29],
                    dtype={3: str, 12: str})
    c.columns = ["g00", "g10", "hu", "pct00", "pct10"]
    good = c[(c.pct10 >= MATCH) & (c.hu > 0)]
    return good.set_index("g10").g00, good.groupby("g00").pct00.sum()


def projects() -> pd.DataFrame:
    """HUD's projects with the 2010 tract code, the award year and the QCT flag (1 yes, 2 no)."""
    p = pd.read_csv(LIHTC, low_memory=False)
    num = [pd.to_numeric(p[c], errors="coerce") for c in ("STATE2KX", "CNTY2KX", "TRACT2KX")]
    ok = num[0].notna() & num[1].notna() & num[2].notna()
    code = (num[0] * 1e9 + num[1] * 1e6 + num[2])[ok].round().astype("int64")
    return p[ok].assign(g10=code.astype(str).str.zfill(11))


def build() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, dtype={"geoid": str, "state": str, "area": str})
    for f in (TRACTS, CROSSWALK, LIHTC):
        if not f.exists():
            raise FileNotFoundError(f"{f} missing. Run `python -m "
                                    "experiments.datasets.us_tracts_qct.download`.")
    d = pd.read_csv(TRACTS, dtype={k: str for k in ("sumlev", "geocomp", "logrecno", "state",
                                                    "county", "tract", "msacmsa", "pmsa")},
                    keep_default_na=False, na_values=[""])
    d[["msacmsa", "pmsa"]] = d[["msacmsa", "pmsa"]].fillna("9999")
    d["tract"] = d.tract.str.ljust(6, "0")
    # a tract split by a place or other part repeats only at other summary levels; 140 is unique
    out = pd.concat([pd.DataFrame({"geoid": d.state + d.county + d.tract, "state": d.state}),
                     scores(d), covariates(d)], axis=1)
    to00, cover = crosswalk()
    out["covered"] = out.geoid.map(cover).fillna(0.0)
    p = projects()
    p["g00"] = p.g10.map(to00)
    for name, (a, b) in PERIODS.items():
        out[name] = out.geoid.isin(p.g00[p.YR_ALLOC.between(a, b)]).astype(float)
    n = p[p.YR_ALLOC.between(2003, 2012)].groupby("g00").size()
    out["projects_03_12"] = out.geoid.map(n).fillna(0.0)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(CACHE, index=False)
    return out


def flag_by_poverty(years=(2003, 2012)) -> pd.DataFrame:
    """Projects awarded in ``years`` with HUD's own QCT flag and the tract's two scores."""
    to00, _ = crosswalk()
    p = projects()
    p = p[p.YR_ALLOC.between(*years) & p.QCT.isin([1, 2])]
    p = p.assign(geoid=p.g10.map(to00), qct=(p.QCT == 1).astype(float))
    return p[["geoid", "YR_ALLOC", "qct"]].merge(
        build()[["geoid", "pov", "income_share", "metro"]], on="geoid")


def _sample(y: str, metro_only: bool = False) -> RDDSample:
    df = build()
    keep = df.pov.notna() & df[BASE_X].notna().all(axis=1) & (df.covered >= MATCH)
    if metro_only:
        keep &= df.metro == 1
    df = df[keep]
    div = list(DIVISIONS)[1:]                      # New England is the base
    X = np.column_stack([df[BASE_X].to_numpy(float)]
                        + [df.state.isin(DIVISIONS[k].split()).to_numpy(float) for k in div])
    names = BASE_X + div
    if metro_only:
        k = [i for i, c in enumerate(names) if c != "metro"]
        X, names = X[:, k], [names[i] for i in k]
    return RDDSample(
        Q=df.pov.to_numpy(float), X=X, Y=df[y].to_numpy(float), threshold=POV_CUT,
        name=f"us_tracts_qct_{y}", feature_names=names,
        description=f"2000 census tracts; Q = poverty rate (%), line 25; Y = {y} (any project).",
        citation="Census 2000 Summary File 3; HUD LIHTC database; Census 2010 tract relationship file",
        treatment_rule=lambda q: (np.asarray(q, float).reshape(-1) >= POV_CUT).astype(int),
        extras={"geoid": df.geoid.to_numpy(), "area": df.area.to_numpy(),
                "income_share": df.income_share.to_numpy(float),
                "metro": df.metro.to_numpy(float), "state": df.state.to_numpy()})


def load() -> RDDSample:
    return _sample("award_03_12")


def load_placebo() -> RDDSample:
    """Credits awarded in 1995-2000, before the poverty line existed."""
    return _sample("award_95_00")
