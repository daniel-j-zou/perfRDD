"""What the Test button of the data page can test, and how each data set is loaded for it.

``ALL`` maps a source of the catalogue to its tests, one per outcome or sample. ``page_test.py
describe`` loads each and writes what the page needs (names, covariates, ranges, sizes) to
``datasets/catalog/tests.json``; ``page_test.py run`` loads one and estimates.

Rules, score signs and threshold ranges come from the scripts that made the recorded results
(``two_score_apply.py``, ``binary_outcome_routes.py``, ``taxi_section6.py``,
``dose_schedule_apply.py``, a data set's own ``dose_config.py``, ``aca_dose.py``, ``chip_dose.py``,
``mips_dose.py``, ``dose_settings_figures.py``), so a test with the default choices repeats them at the
same seed. On a few data sets the estimator had never been run; their settings are written here and say so.
``NOT_CONNECTED`` gives the reason for each data set that cannot be tested with the files here.

To add a data set, add an entry here and run ``python -m experiments.scripts.page_test describe ID``.
"""
from __future__ import annotations

import contextlib
import importlib
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "datasets"


def adapter(folder):
    return importlib.import_module(f"experiments.datasets.{folder}.adapter")


# ------------------------------------------------------------------ one score

def sample(folder, loader, keep=None, **kwargs):
    """Loader of (score, X, names, Y, threshold, extras) from a data set's own adapter."""
    def load():
        s = getattr(adapter(folder), loader)(**kwargs)
        q, X, Y = np.asarray(s.Q, float).reshape(-1), np.asarray(s.X, float), np.asarray(s.Y, float)
        ok = np.isfinite(q) & np.isfinite(Y) & np.isfinite(X).all(1)
        if keep is not None:
            ok &= keep(s, q, X)
        extras = {k: v[ok] for k, v in (s.extras or {}).items() if isinstance(v, np.ndarray) and v.shape[:1] == ok.shape}
        return q[ok], X[ok], list(s.feature_names), Y[ok], float(np.ravel(s.threshold)[0]), extras
    return load


def births(years, no_round=False):
    def load():
        V = adapter("vlbw")
        Q, X, Y, phi0, d = V.mirrored((500.0, 2500.0), V.YEARS if years == "pooled" else (2002,))
        ok = (d.weight.to_numpy(float) % 100) != 0 if no_round else np.ones(len(Q), bool)
        return -Q[ok], X[ok], list(V.X_COLS), Y[ok], -phi0, {}
    return load


def probation(outcome):
    """The students of ``gpa_four_role.py`` with its flexible covariates."""
    def load():
        from experiments.scripts import gpa_four_role as G
        from experiments.scripts import taxi_four_role as M
        df = G.load_frame()
        Y = G.outcome(df, outcome)
        df, Y = df.loc[np.isfinite(Y)], Y[np.isfinite(Y)]
        spline = M._bspline_cols(df["hsgrade_pct"].to_numpy(float), np.linspace(0.1, 0.9, 9))
        names = ([f"hsgradespline_{k}" for k in range(spline.shape[1])] + [f"credits_{k}" for k in ("3", "3.5", "4.5", "5", "5.5up")]
                 + [f"age_{a}" for a in (17, 18, 20, 21)] + [f"entry_{y}" for y in range(1997, 2004)]
                 + ["loc_campus1", "loc_campus2", "male", "bpl_north_america", "english"])
        X = np.column_stack([spline, G._indicators(df), df["hsgrade_pct"].to_numpy(float)])
        X, names = X, names + ["hsgrade_pct"]
        return df["dist_from_cut"].to_numpy(float), X, names, Y, G.DEPLOYED, {}
    return load


def rides(which):
    """The rides of ``taxi_section6.py``: score covariates of its main specification, unscaled."""
    def load():
        from experiments.scripts import taxi_four_role as M
        from experiments.scripts import taxi_section6 as S6
        cfg = S6.SAMPLES[which]
        df = M.load_frame(cfg["frame"])
        with mock.patch.object(M, "_standardize", lambda A: np.asarray(A, float)):
            X = M.score_covariates(df, "distlog", cfg["hours"])
        hours = range(7, 20) if cfg["hours"] == "day" else [h for h in range(24) if h != 6]
        late = list(hours)[:9] if cfg["hours"] == "day" else hours
        names = (["distance", "log_distance"] + [f"hour_{h}" for h in hours] + [f"day_{k}" for k in range(1, 7)]
                 + [f"weekendhour_{h}" for h in late] + ["group_ride"])
        if which == "allhours":
            X, names = np.column_stack([X, df["daytime"].to_numpy(float)]), names + ["daytime"]
        return df["Fare_Amt"].to_numpy(float), X, names, df["Tip_Amt"].to_numpy(float), 15.0, {}
    return load


def near_the_line(s, q, X):
    """Tracts whose income does not already give the bonus and whose covariates predict a poverty
    rate of 15 to 35 percent (``qct_poverty_line.py``)."""
    ok = s.extras["income_share"] < 45
    Z = np.column_stack((np.ones(ok.sum()), X[ok]))
    fit = Z @ np.linalg.lstsq(Z, q[ok], rcond=None)[0]
    ok[ok] = (fit >= 15) & (fit <= 35)
    return ok


def edits(wiki, line, most=3_000_000):
    """Edits of one Wikipedia edition from 20 February 2019, when its model last changed, through its own
    adapter. The large editions do not fit in memory, so one in every few edits is read, by edit number."""
    def load():
        import pandas as pd
        import pyarrow.parquet as pq
        ad = adapter("wiki_ores")
        file = pq.ParquetFile(ad.OUT / f"{wiki}.parquet")
        every = -(-file.metadata.num_rows // most)
        def read(path):
            parts = (file.read_row_group(k).to_pandas() for k in range(file.num_row_groups))
            return pd.concat([d[d.revision % every == 0] for d in parts], ignore_index=True)
        with mock.patch.object(ad.pd, "read_parquet", read):
            s = ad.load(wiki, line)
        ok = s.extras["time"] >= np.datetime64("2019-02-20")
        return s.Q[ok], s.X[ok], list(s.feature_names), s.Y[ok], 0.0, {"between": s.extras["between"][ok]}
    return load


def romania(outcome):
    """The survey of Pop-Eleches and Urquiola (2013), children by school threshold of their town
    (``data-AER-7.dta``). Scores exactly at a threshold are left out, as in the authors' code. No adapter
    exists; the covariates are the survey's family and home questions, the threshold and the year."""
    def load():
        import pandas as pd
        d = pd.read_stata(DATA / "pop_eleches/data/raw/data/data-AER-7.dta", convert_categoricals=False)
        d = d[(d.dzag != 0) & d[outcome].notna()].reset_index(drop=True)
        X = pd.DataFrame({"cutoff_level": d.zg, "n_schools": d.nusua})
        family = ["ch_sex", "ch_byear", "head_sex", "head_nat_romanian", "head_educ_primary", "head_educ_tertiary", "mom_byear", "mom_burban",
                  "mom_mar_married", "mom_employed", "con_centralheating", "con_hotwater"]
        for c in family:
            v = d[c].where(d[c].between(1900, 2000)) if c.endswith("byear") else d[c]
            X[c] = v.fillna(v.median())
            if v.isna().any() and c in ("mom_byear", "con_centralheating", "head_educ_primary"):       # asked together, missing together
                X[c + "_missing"] = v.isna().astype(float)
        for k in (2, 3):
            X[f"cutoff_{k}"] = (d.z == k).astype(float)
        for y in (6, 7):
            X[f"year_{y}"] = (d.Y == y).astype(float)
        X = X.loc[:, X.std() > 0]
        return d.dzag.to_numpy(float), X.to_numpy(float), list(X.columns), d[outcome].to_numpy(float), 0.0, {}
    return load


def one(key, label, load, score, outcome, goal, side, search, varies, **more):
    return dict(key=key, label=label, kind="one", load=load, scores=[score], outcome=outcome, goal=goal, side=side,
                search=search, varies=varies, **{"trim": 0.1, "seed": 1, "effect_only": [], "cluster": [], "design": "routes", **more})


def chile(loader, label, outcome, folder="chile_admission", search=(420.0, 520.0), varies=("nem", "ranking")):
    return one(loader.replace("load_", ""), label, sample(folder, loader), "Average of reading and math 1", outcome, "higher",
               "above", search, list(varies))


def build_one(spec, setup, req):
    from experiments.scripts import binary_outcome_routes as R
    from experiments.scripts import gpa_four_role as G
    from experiments.scripts import page_test as T
    from experiments.scripts import taxi_four_role as M
    raw, X, names, Y, cut, extras = spec["load"]()
    only = set(spec["effect_only"])
    use = [j for j in T.columns(names, setup["covariates"], req["covariates"]) if names[j] not in only]
    vary = T.columns(names, setup["covariates"], req["varies"], effect=True)
    use, vary = [j for j in use if X[:, j].std() > 0], [j for j in vary if X[:, j].std() > 0]
    P = T.Problem(setup, raw, X[:, use], Y, [names[j] for j in use], req["goal"],
                  T.cluster_of(SimpleNamespace(extras=extras), spec["cluster"]))
    sign = 1.0 if spec["side"] == "above" else -1.0
    taxi = spec["design"] == "taxi"
    to = (lambda v: M.boxcox(v, 0.5)) if taxi else (lambda v: sign * np.asarray(v, float))
    P.raw = (lambda s: float(M.inv_boxcox(s, 0.5))) if taxi else (lambda s: sign * float(s))
    P.dist, P.cut, P.sign = sign * (raw - cut), cut, sign
    effect = G._standardize(X[:, vary]) if vary else np.zeros((len(raw), 1))
    P.data = R.Data(to(raw), G._standardize(P.X), effect, P.gain, float(to(cut)))
    P.rows = extras[spec["within"]].astype(bool) if spec.get("within") else None
    policy = tuple(sorted(float(to(v)) for v in req["range"][0]))
    if taxi:
        from experiments.scripts import taxi_section6 as S6
        d = M.Data(P.data.Q, P.data.Z, P.data.X, P.gain, raw, 0.5)
        with mock.patch.object(M, "POLICY_DOLLARS", tuple(req["range"][0])):
            P.design = M.make_design(d, req["trim"], effect=True, tail=S6.TAIL, window_tail=S6.WINDOW_TAIL, window_estimated=True)
    else:
        P.design = R.make_design(P.data, req["trim"], policy)
    P.D = P.data.D
    if P.rows is not None:
        narrow_to(P)
    return P


def narrow_to(P):
    """With several thresholds on one score, the outcome is fitted on ``P.rows``, the units for which only
    this one changes the treatment. Keep the unexplained scores inside what those units cover."""
    from experiments.scripts import taxi_four_role as M
    A = M._xt(P.data.Z)
    eta = P.data.Q - A @ np.linalg.lstsq(A, P.data.Q, rcond=None)[0]
    D = P.data.D.astype(bool)
    low, high = eta[D & P.rows], eta[~D & P.rows]
    inside = lambda ends, tail: (max(ends[0], float(np.quantile(low, tail))), min(ends[1], float(np.quantile(high, 1 - tail))))
    P.design.J, P.design.window = inside(P.design.J, 0.0025), inside(P.design.window, 0.005)


# ------------------------------------------------------------------ two scores

def recorded(name, **swap):
    """(sample, current rule, signs, rule classes) of ``two_score_apply.py``. ``swap`` replaces the
    sample by another outcome of the same data set: {"folder", "loader", "args"}."""
    def load():
        from experiments.scripts import two_score_apply as A
        s, dep, signs, classes = A.DATASETS[name]()
        if swap:
            s = getattr(adapter(swap["folder"]), swap["loader"])(*swap.get("args", ()), **swap.get("kwargs", {}))
            s.Q, s.X, s.Y = np.asarray(s.Q, float), np.asarray(s.X, float), np.asarray(s.Y, float)
        return s, dep, signs, classes
    return load


def first_rule(folder, loader, kind, theta, signs, classes):
    """A two-score data set that ``two_score_apply.py`` does not have: the rule as its adapter states it,
    and the rule classes with the ranges searched."""
    def load():
        from experiments.methods.two_score import Rule
        s = getattr(adapter(folder), loader)()
        s.Q, s.X, s.Y = np.asarray(s.Q, float), np.asarray(s.X, float), np.asarray(s.Y, float)
        return s, Rule(kind, theta, signs=signs), signs, classes
    return load


def two(key, label, load, scores, outcome, goal="higher", index="", flip=False, cluster=(), **more):
    """``flip``: the recorded run reversed the outcome's sign, because lower is better."""
    return dict(key=key, label=label, kind="two", load=load, scores=list(scores), index=index, outcome=outcome, goal=goal,
                flip=flip, cluster=list(cluster), trim=0.05, seed=20261028, varies=[], **more)


def with_range(P, classes, wanted, default, main):
    """The rule classes with the thresholds searched over the chosen range (the main rule, and any
    rule on the same weighted score)."""
    if wanted == default:
        return classes
    turned = P.signs[0] == P.signs[1] == -1
    out = {}
    for key, spec in classes.items():
        if spec["kind"] == classes[main]["kind"]:
            if spec["kind"] == "halfplane":
                box = tuple(sorted(-v if turned else v for v in wanted[0]))
            else:
                box = tuple(tuple(sorted(s * v for v in r)) for s, r in zip(P.signs, wanted))
            spec = dict(spec, box=box)
        out[key] = spec
    return out


def build_two(spec, setup, req):
    from experiments.scripts import page_test as T
    s, dep, signs, classes = spec["load"]()
    names = list(s.feature_names)
    use = T.columns(names, setup["covariates"], req["covariates"])
    P = T.Problem(setup, s.Q, s.X[:, use], -s.Y if spec["flip"] else s.Y, [names[j] for j in use], req["goal"],
                  T.cluster_of(s, spec["cluster"]), deployed=dep, signs=signs, classes=classes, D=dep.treat(s.Q))
    default = [[r["lo"], r["hi"]] for r in setup["ranges"]]
    P.classes = with_range(P, classes, [list(r) for r in req["range"]], default, T.main_class(P)) if default else classes
    return P


# ------------------------------------------------------------------ a dose

def dose(key, label, name, folder, score, dose_name, unit, outcome, goal, outcome_arg=None, **more):
    """``name``: the setting in ``dose_schedule_apply.py``, or a function of the run's arguments that returns
    the same dictionary. That dictionary may also hold ``names`` and ``z_names`` (the covariate columns, and
    those the effect changes with), ``extra`` (more baseline columns), ``region`` (units evaluated),
    ``defined`` (units that have a dose) and ``display`` (score -> score as the page shows it).

    ``budget``: how the best curve under today's budget is set up (``page_test_budget.py``), or a text that says why
    there is none. ``kinks``: scores where today's schedule bends; ``groups``: the score groups of a dose with
    levels; ``scale``: the score on which a curve is linear, when it is not the one shown; ``time``: how long the
    dose is paid, so that spending is dose times time ("outcome", or a function of the sample). By
    default every unit counts once and the average dose stays what it is."""
    return dict(key=key, label=label, kind="dose", name=name, folder=folder, scores=[score], dose=dose_name, dose_unit=unit,
                outcome=outcome, goal=goal, arg=outcome_arg, seed=0, trim=None, **{"budget": {}, **more})


def weeks_cwbh(s, prob):
    """Weeks of benefits of the claims in the problem, for outcomes other than the weeks."""
    from experiments.scripts import dose_schedule_apply as A
    return claims(s, prob, A._cwbh_sample(s, "main")[0], s.extras["outcomes"]["weeks_paid"])


def weeks_upjohn(s, prob):
    with np.errstate(divide="ignore"):
        q = np.log(s.Q)
    keep = (q > np.quantile(q, 0.01)) & (q < np.quantile(q, 0.99)) & np.isfinite(s.extras["outcomes"]["earn_post"])
    return claims(s, prob, keep, s.extras["outcomes"]["weeks"])


def claims(s, prob, keep, weeks):
    if keep.sum() != len(prob.Q) or not np.allclose(np.log(s.Q[keep]), prob.Q) or not np.isfinite(weeks[keep]).all():
        raise ValueError("the weeks of benefits do not match the claims of the test")
    return weeks[keep].astype(float)


def saved(folder):
    """The setting recorded beside the data, in its ``dose_config.py``."""
    return lambda args: importlib.import_module(f"experiments.datasets.{folder}.dose_config").config(args)


PERCENT = lambda q: 100 * np.exp(q)                       # log(income / poverty line), shown as a percentage


def marketplace(args):
    from experiments.scripts import aca_dose as S
    d, prob, region = S.setup(args.outcome)
    return dict(prob=prob, cluster=d.hh.to_numpy(), levels=None, edges=np.log(S.EDGES_PCT / 100), n_bins=None, a_grid=S.A_GRID, region=region,
                extra=S.baseline_cols(prob, None, "q_spline"), defined=np.isfinite(d.A.to_numpy(float)), display=PERCENT, z_names=["age", "female", "ba_plus"])


def child_premiums(args):
    import pandas as pd
    from experiments.scripts import chip_dose as S
    from experiments.scripts.dose_settings_figures import q_spline
    d, prob, region = S.setup(args.outcome)
    A = d.A.to_numpy(float)
    top = np.unique(np.round(np.nanquantile(A[A > 0], [0.1, 0.25, 0.5, 0.75, 0.9]), 0))
    names = ["age", "female", "hispanic", "black", "asian", "other_race", "noncitizen", "h_lt_hs", "h_some_college", "h_ba_plus", "h_employed",
             "h_unemployed", "h_hours", "h_female", "h_age", "npf", "noc"]
    for tag, v in (("st", d.ST), ("yr", d.year)):
        names += [f"{tag}_{k}" for k in np.sort(v.astype(int).unique())[1:]]
    return dict(prob=prob, cluster=d.hh.to_numpy(), levels=None, edges=np.log(S.EDGES_PCT / 100), n_bins=None, a_grid=np.r_[0.0, top[top > 0]],
                region=region, extra=q_spline(prob), defined=np.isfinite(A), display=PERCENT, names=names, z_names=["age", "h_employed"])


def clinicians(args):
    from experiments.scripts import mips_dose as S
    d, prob = S.setup(args.outcome)
    grid = S.A_GRID[(S.A_GRID >= prob.a_lo) & (S.A_GRID <= prob.basis.a_bar)]
    return dict(prob=prob, cluster=d.tin.to_numpy(), levels=None, edges=S.EDGES, n_bins=None, a_grid=grid, extra=S.baseline_cols(prob, "q_spline"),
                z_names=["group", "small"])


def nursing_payments(args):
    from experiments.scripts import dose_settings_figures as F
    c = F.snf(args.outcome)
    return dict(prob=c["prob"], cluster=c["cluster"], extra=c["extra"], levels=None, n_bins=None, edges=np.array([0, 15, 30, 45, 60, 75, 100.001]),
                a_grid=np.array([-1.9, -1.4, -0.8, 0.0, 0.75, 1.5]), z_names=["forprofit", "log_beds"])


def child_benefit(args):
    from experiments.scripts import dose_settings_figures as F
    c = F.ccb(args.outcome)
    return dict(prob=c["prob"], cluster=c["cluster"], extra=c["extra"], levels=None, n_bins=None, display=lambda q: np.exp(q) / 1000,
                edges=np.log(np.array([1, 20, 35, 50, 65, 90, 120, 160, 400]) * 1000.0), a_grid=np.array([0, 2, 4, 6, 9, 12, 16.0]),
                z_names=["lone", None])                      # None: any child under 6, which is not a covariate by itself


def first_dose(folder, a_ref, a_grid, edges=None, l=3, a_lo=None, top=0.98, bottom=0.0, cluster=None, **kwargs):
    """A dose data set that was never estimated on the record, or whose setting was not kept: the
    defaults of ``dose_schedule_apply.py`` (a cubic spline in the dose, up to its 98th percentile)."""
    def make(args):
        from experiments.methods import dose_schedule as ds
        s = adapter(folder).load_dose(**kwargs, **({} if args.outcome is None else {"outcome": args.outcome}))
        A, names = s.extras["A"], list(s.feature_names)
        low = a_ref if a_lo is None else a_lo
        basis = ds.DoseBasis(a_ref, float(np.quantile(A, top)), l=l, a_lo=a_lo)
        keep = np.isfinite(s.Y) & (A >= np.quantile(A, bottom))
        z = [c for c in s.extras["Z_names"] if c in names]
        prob = ds.DoseProblem(s.Q[keep], s.X[keep], A[keep], s.Y[keep], s.X[keep][:, [names.index(c) for c in z]], basis, a_lo=low)
        return dict(prob=prob, cluster=None if cluster is None else s.extras[cluster][keep], levels=None, edges=edges, n_bins=8,
                    a_grid=np.asarray(a_grid, float), names=names, z_names=z)
    return make


def parking(args):
    """SFpark as its README plans it: the change in a block's hourly rate on its occupancy in the period
    before. The covariates are the block's district, rate, hour, day type and round."""
    import pandas as pd
    from experiments.methods import dose_schedule as ds
    d = pd.read_parquet(DATA / "sfpark/data/processed/unit_period.parquet")
    d = d[(d.AREA_TYPE == "Pilot") & d.Q.notna() & d.occ.notna() & d.dr.round(2).isin([-0.5, -0.25, 0.0, 0.25])].reset_index(drop=True)
    X = pd.DataFrame({"rate_before": d.rate_prev, "weekend": (d.DAY_TYPE != "weekday").astype(float)})
    parts = [X] + [pd.get_dummies(v, prefix=tag, drop_first=True).astype(float)
                   for tag, v in (("district", d.PM_DISTRICT_NAME), ("hour", (d.TIME_OF_DAY // 100).astype(int)), ("round", d.period.astype(int)))]
    X = pd.concat(parts, axis=1)
    levels = np.array([-0.5, -0.25, 0.25])
    prob = ds.DoseProblem(d.Q.to_numpy(float), X.to_numpy(float), d.dr.round(2).to_numpy(float), d.occ.to_numpy(float),
                          X[["rate_before", "weekend"]].to_numpy(float), ds.DoseBasis(0.0, 0.25, levels=levels), a_lo=-0.5)
    return dict(prob=prob, cluster=d.BLOCK_ID.to_numpy(), levels=levels, edges=np.array([0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.9, 1.0]), n_bins=None,
                a_grid=None, names=list(X.columns), z_names=["rate_before", "weekend"])


def load_dose(spec):
    """The recorded problem and the names of its covariate columns."""
    from experiments.scripts import dose_schedule_apply as A
    seen = {}
    ad = adapter(spec["folder"]) if (DATA / spec["folder"] / "adapter.py").exists() else SimpleNamespace()
    def spy(f):
        def inner(*a, **k):
            s = f(*a, **k)
            if hasattr(s, "feature_names"):
                seen.update(names=list(s.feature_names), sample=s)
            elif isinstance(s, tuple):                                 # ``design`` returns (columns, names)
                seen["names"] = list(s[1])
            return s
        return inner
    make = spec["name"] if callable(spec["name"]) else A.DATASETS[spec["name"]]
    spies = {f: spy(getattr(ad, f)) for f in ("load", "load_dose", "design") if hasattr(ad, f)}
    with mock.patch.multiple(ad, **spies) if spies else contextlib.nullcontext():
        cfg = make(SimpleNamespace(outcome=spec["arg"], x="linear", seed=0, cwbh_spec="main"))
    prob, names = cfg["prob"], cfg.get("names") or seen["names"]
    names = names + [f"design_{k}" for k in range(prob.X.shape[1] - len(names))]      # experiment arms and schedule groups
    time = spec["budget"].get("time") if isinstance(spec["budget"], dict) else None
    if time is not None:
        cfg = dict(cfg, time=time(seen["sample"], prob) if callable(time) else prob.Y, time_is_outcome=not callable(time))
    if "z_names" in cfg:
        return cfg, names, [None if c is None else names.index(c) for c in cfg["z_names"]]
    columns = {prob.X[:, j].tobytes(): j for j in reversed(range(prob.X.shape[1]))}
    return cfg, names, [columns.get(prob.Z[:, k].tobytes()) for k in range(prob.Z.shape[1])]


def build_dose(spec, setup, req):
    from dataclasses import replace
    from experiments.methods import dose_schedule as ds
    from experiments.scripts import page_test as T
    cfg, names, z = load_dose(spec)
    prob = cfg["prob"]
    use, vary = T.columns(names, setup["covariates"], req["covariates"]), T.columns(names, setup["covariates"], req["varies"], effect=True)
    Z, other = prob.Z, spec.get("apart", "state")
    if set(vary) != {j for j in z if j is not None} or (other in setup["varies"] and other not in req["varies"]):
        apart = [k for k, j in enumerate(z) if j is None] if other in req["varies"] else []
        Z = np.column_stack([prob.X[:, vary], prob.Z[:, apart]])
    cluster = None if cfg["cluster"] is None else np.asarray(cfg["cluster"])
    if cluster is not None:                              # the order of the ids decides the split, so numbers stay numbers
        cluster = np.unique(cluster.astype(str) if cluster.dtype == object else cluster, return_inverse=True)[1]
    P = T.Problem(setup, prob.Q, prob.X if len(use) == prob.X.shape[1] else prob.X[:, use], prob.Y, [names[j] for j in use], req["goal"], cluster)
    P.prob, P.cfg = replace(prob, X=P.X, Y=P.gain, Z=Z), cfg
    P.coarse = prob.basis.grid() if cfg["a_grid"] is None else cfg["a_grid"]
    low, high = float(np.min(P.coarse)), float(np.max(P.coarse))
    P.doses = np.asarray(P.coarse, float) if cfg["levels"] is not None else np.unique(np.r_[P.coarse, np.linspace(low, high, 41)])
    P.edges = cfg["edges"] if cfg["edges"] is not None else ds.bin_edges(prob.Q, cfg["n_bins"] or 10)
    P.budget = spec["budget"] if isinstance(spec["budget"], dict) else None
    return P


# ------------------------------------------------------------------ the tests

GRADES = ("Achievement", "Growth")
NEXT = "Next year's score"
PAES = ("Reading score", "Math 1 score")
AVERAGE = "Average of the two scores"
BEFORE = "Placebo: this outcome was fixed before the rule could act, so a jump here is a warning."
FIRST = "The estimator had not been run on this source before. The covariates and settings here are first choices. "
SPLINE = ("The outcome model includes a flexible function of the score, as in the recorded runs, so the effect comes only from differences between "
          "schedules at the same score. ")
WIKI = ("A random sample of the edits since 20 February 2019. The outcome is fitted on edits between the two neighbouring lines, where only this line changes the color. "
        "The recorded check found errors larger than the effect at false lines.")
PM25 = "About 400 counties, split four ways, so expect wide spreads. "
SUPPORT = "Here the treatment is being named for support: it goes to schools below the line. "
BENEFITS = "Total benefits stay what they are today: the weekly benefit times the weeks it is paid, including the change in weeks that the estimate predicts."
DIALYSIS = dict(groups=(-60, -40.5, -30.5, -25.5, -20.5, -18.5, -15.5, -13.5, -10.5, -8.5, -5.5, -3.5, -0.5, 1.5, 3.5, 5.5, 7.5, 9.5, 12.5, 14.5, 17.5, 19.5, 24.5, 29.5, 60))
CLAIMS = dict(kinks=(0.0,), scale=np.exp)                 # the benefit is linear in past earnings up to the cap
HOSPITAL = {"log_drug_op_chg": ("Drug charges (log)", "log outpatient drug charges, two years later"),
            "log_drug_cost": ("Drug cost (log)", "log cost of drugs, two years later"),
            "drug_share_op": ("Drug share of charges", "drug share of outpatient charges (%), two years later"),
            "op_margin": ("Operating margin", "operating margin (%), two years later"),
            "uc_share": ("Uncompensated care", "uncompensated care (% of expenses), two years later")}


def tests():
    hospital = dict(scores=("SSI patient share (%)", "Medicaid patient share (%)"), index=AVERAGE + " (half of SSI % + Medicaid %)", cluster=("unit_id",))
    dti = ("Debt-to-income ratio (%)",)
    loans = ["loan_amnt", "annual_inc", "delinq_2yrs", "open_acc", "pub_rec", "total_acc", "inq_last_6mths"]
    grams = "Birth weight (g)"
    lunch = dict(score="Family income / poverty line", side="below", search=(1.0, 3.0), varies=["age", "female", "hh_size"])
    meal = lambda loader, label, outcome, goal: one(loader.replace("load_", ""), label, sample("nhanes_lunch", loader), outcome=outcome, goal=goal, **lunch)
    return {
        "ca_dashboard": [
            two("ela", "English (ELA)", recorded("ca_dashboard_ela"), ("Status (points from the Very Low line)", "Change from last year (points)"),
                "next year's status, English (points from standard)", cluster=("cds",)),
            two("math", "Math", recorded("ca_dashboard_math"), ("Status (points from the Very Low line)", "Change from last year (points)"),
                "next year's status, math (points from standard)", cluster=("cds",))],
        "chile_top10": [two("univ_2024", "In university the same year", recorded("chile_top10"),
                            ("Average of reading and math 1", "School grade minus the class's top-10% line"), "in university in 2024")],
        "chile_two_score": [
            two("any_2025", "In any higher education a year later", recorded("chile_two_score"), PAES, "in higher education in 2025", index=AVERAGE),
            two("univ_2025", "In university a year later", recorded("chile_two_score_univ"), PAES, "in university in 2025", index=AVERAGE),
            two("univ_2024", "In university the same year", recorded("chile_2024_univ_same_year"), PAES, "in university in 2024", index=AVERAGE),
            two("cohort_2023", "2023 applicants, in university a year later", recorded("chile_2023_univ_next_year"), PAES, "in university in 2024", index=AVERAGE),
            two("cohort_2025", "2025 applicants, in university the same year", recorded("chile_2025_univ_same_year"), PAES, "in university in 2025", index=AVERAGE)],
        "cms_hacrp": [
            two("total", "Total score three years later", recorded("cms_hacrp"), ("Patient safety domain", "Infection domain"),
                "total score three years later (higher is worse)", "lower", "Total HAC score minus the cutoff", flip=True, cluster=("ccn",)),
            two("psi90", "Patient safety score three years later", recorded("cms_hacrp", folder="cms_hacrp", loader="load_two_score_psi90"),
                ("Patient safety domain", "Infection domain"), "patient safety score three years later (higher is worse)", "lower",
                "Total HAC score minus the cutoff", cluster=("ccn",))],
        "esrd_qip": [two("tps", "Total score two years later", recorded("esrd_qip"), ("Clinical score", "Reporting score"),
                         "total performance score two years later", index="Total performance score", cluster=("ccn",))],
        "fdic_capital": [
            two("loans", "Loan growth", recorded("fdic_capital"), ("Total risk-based capital (%)", "Leverage ratio (%)"),
                "loan growth over the next year (log)", cluster=("cert",)),
            two("fail", "Bank failure", recorded("fdic_capital", folder="fdic_capital", loader="load_two_score_fail"),
                ("Total risk-based capital (%)", "Leverage ratio (%)"), "failed within eight quarters", "lower", cluster=("cert",))],
        "fl_grades_2002": [
            two(key, label, recorded("fl_grades_2002", **swap), ("Status points", "Growth points"), outcome, goal,
                "Half of the grade points above the D minimum", cluster=("school_id",))
            for key, label, outcome, goal, swap in (
                ("points", "Percent of points next year", "next year's percent of possible points", "higher", {}),
                ("proficiency", "Reading and math proficiency next year", "next year's reading and math proficiency (%)", "higher",
                 dict(folder="fl_grades_2002", loader="load_two_score", args=("all", "y_rm"))),
                ("closed", "School closed next year", "not in next year's file", "lower",
                 dict(folder="fl_grades_2002", loader="load_two_score", args=("all", "y_closed"))))],
        "fl_school_grades": [two("bc", "B or better rather than C", recorded("fl_school_grades"), GRADES, "next year's percent of points",
                                 index="Percent of points", cluster=("school",))],
        "gainful_employment": [
            two("closed", "Program has no graduates later", recorded("gainful_employment"), ("Debt payment / annual earnings (%)", "Debt payment / discretionary income (%)"),
                "no graduates in 2019-20", cluster=("opeid6",)),
            two("fail", "The fail line (12% and 30%)", recorded("gainful_employment_fail"), ("Debt payment / annual earnings (%)", "Debt payment / discretionary income (%)"),
                "no graduates in 2019-20", cluster=("opeid6",))],
        "hospital_340b": [two(key, label, recorded("hospital_340b", **({} if key == "log_drug_op_chg" else dict(
            folder="hospital_340b", loader="load_two_score", args=("dsh",), kwargs={"outcome": key}))), outcome=outcome, **hospital)
            for key, (label, outcome) in HOSPITAL.items()],
        "in_school_grades": [
            two("df", "D or better rather than F", recorded("in_school_grades_df"), ("Performance", "Growth"), "next year's pass rate (%)", index=AVERAGE, cluster=("corp", "school")),
            two("bc", "B or better rather than C", recorded("in_school_grades_bc"), ("Performance", "Growth"), "next year's pass rate (%)", index=AVERAGE, cluster=("corp", "school"))],
        "la_school_grades": [two("bc", "B or better rather than C", recorded("la_school_grades"), ("Assessment index", "Progress index"),
                                 "next year's school performance score", index="School performance score")],
        "nc_ayp": [
            two("improvement", "Schools already in improvement, math", recorded("nc_ayp"), ("Reading margin (points)", "Math margin (points)"),
                "next year's math proficiency (%)", cluster=("school_id",)),
            two("improvement_reading", "Schools already in improvement, reading", recorded("nc_ayp", folder="nc_ayp", loader="load_two_score",
                kwargs={"years": tuple(range(2004, 2011)), "y_col": "y_read"}), ("Reading margin (points)", "Math margin (points)"),
                "next year's reading proficiency (%)", cluster=("school_id",)),
            two("all", "All schools, math", recorded("nc_ayp_all"), ("Reading margin (points)", "Math margin (points)"),
                "next year's math proficiency (%)", cluster=("school_id",))],
        "nc_school_grades": [
            two("bc", "B or better rather than C", recorded("nc_school_grades"), GRADES, "next year's performance score", index="Performance score", cluster=("agency_code",)),
            two("low", "Low-performing label", recorded("nc_low_performing"), ("Performance score", "Growth"), "next year's performance score", cluster=("agency_code",))],
        "nursing_homes": [
            two("inspection", "Next inspection", recorded("nursing_homes"), ("Nurse (RN) hours above the 5-star line", "Total nursing hours above the 5-star line"),
                "log(1 + next inspection score), higher is worse", "lower", flip=True, cluster=("provnum",)),
            two("residents", "Change in residents", recorded("nursing_homes", folder="nursing_homes", loader="load_two_score_residents"),
                ("Nurse (RN) hours above the 5-star line", "Total nursing hours above the 5-star line"), "change in residents (log)", cluster=("provnum",))],
        "nyc_progress_reports": [
            two("cd", "C or better rather than D or F", recorded("nyc_progress_reports"), ("Environment and performance (% of maximum)", "Progress (% of maximum)"),
                "next year's overall score", index="Overall score above the line", cluster=("dbn",)),
            two("ab", "A rather than B", recorded("nyc_progress_reports_ab"), ("Environment and performance (% of maximum)", "Progress (% of maximum)"),
                "next year's overall score", index="Overall score above the line", cluster=("dbn",))],
        "tx_index_2013": [two("index1", "Achievement index next year", recorded("tx_index_2013"),
                              ("Achievement or progress margin", "Gaps or readiness margin"), "next year's achievement index", cluster=("campus",))],
        "tx_school_ratings": [two("ab", "A rather than B", recorded("tx_school_ratings"), ("Achievement or progress score", "Closing the Gaps score"),
                                  "next overall score", index="Overall score", cluster=("campus",))],
        "us_tracts_ciia": [
            two("jobs", "Job growth 2022 to 2023", recorded("us_tracts_ciia"), ("Poverty rate (%)", "Unemployment / national rate"), "job growth 2022-23 (log)"),
            two("before", "Job growth 2021 to 2022 (placebo)", recorded("us_tracts_ciia", folder="us_tracts_ciia", loader="load_two_score", args=("dlog_jobs_21_22",)),
                ("Poverty rate (%)", "Unemployment / national rate"), "job growth 2021-22 (log)", note=BEFORE)],
        "us_tracts_lic": [
            two("jobs", "Job growth 2017 to 2019", recorded("us_tracts_lic"), ("Poverty rate (%)", "Family income / benchmark (%)"), "job growth 2017-19 (log)"),
            two("before", "Job growth 2015 to 2017 (placebo)", recorded("us_tracts_lic", folder="us_tracts_lic", loader="load_placebo"),
                ("Poverty rate (%)", "Family income / benchmark (%)"), "job growth 2015-17 (log)", note=BEFORE),
            two("housing", "Any tax-credit housing from 2019", recorded("us_tracts_lic", folder="us_tracts_lic", loader="load_lihtc"),
                ("Poverty rate (%)", "Family income / benchmark (%)"), "any tax-credit housing opened from 2019")],
        "wi_report_cards": [two("four", "Four stars or better", recorded("wi_report_cards"), GRADES, "next year's overall score",
                                index="Weighted score", cluster=("district", "school"),
                                note="The real weights and threshold differ by school. The dashed lines show the median school.")],

        "epa_pm25": [
            one(key, label, sample("epa_pm25", loader), score, "change in yearly PM2.5 (µg/m³)", "lower", "above", search, ["pm25_1999_2000", "log_pop"], note=FIRST + PM25, **more)
            for key, label, loader, score, search, more in (
                ("1997", "The 1997 standard", "load_1997", "Yearly PM2.5 minus the threshold (µg/m³)", (-4.0, 3.0), {}),
                ("2006", "The 2006 daily standard", "load_2006", "Daily PM2.5 minus the threshold (µg/m³)", (-10.0, 8.0), {}),
                ("2012", "The 2012 standard", "load_2012", "Yearly PM2.5 minus the threshold (µg/m³)", (-3.0, 2.0), {}),
                ("pooled", "All three standards", "load_pooled", "PM2.5 minus the threshold, as a share of the standard", (-0.25, 0.2), {"cluster": ["county_id"]}))]
        + [two("both", "The two 1997 standards together", first_rule("epa_pm25", "load_two_score", "either", (15.05, 65.5), (1, 1), {
                   "either": {"kind": "either", "box": ((10.0, 20.0), (35.0, 75.0))}, "both": {"kind": "both", "box": ((8.0, 18.0), (20.0, 60.0))}}),
               ("Yearly PM2.5 (µg/m³)", "Daily PM2.5 (µg/m³)"), "change in yearly PM2.5 (µg/m³)", "lower", note=FIRST + PM25)],
        "chile_teacher_scholarship": [
            one(key, label, sample("chile_teacher_scholarship", loader), "Average score minus the student's own threshold", outcome, "higher", "above", (-100.0, 80.0), ["nem", "ranking"],
                note=FIRST + "The threshold is 625, or 595 for recent graduates in the top 10% of a public or subsidized school.")
            for key, label, loader, outcome in (("ped_2024", "In an education program the same year", "load", "starts a university education program in 2024"),
                                                ("ped_2025", "In an education program a year later", "load_ped_2025", "in a university education program in 2025"))],
        "hrsa_hpsa": [
            one(key, label, sample("hrsa_hpsa", loader), "Shortage score (0 to 25)", outcome, "higher", "above", (8.5, 20.5), ["cty_pov_pct", "rural_share", "cty_log_pcp_per10k"],
                cluster=["counties"], note=FIRST + more)
            for key, label, loader, outcome, more in (
                ("sites_2026", "Approved clinics in October 2026", "load_sites_2026", "approved clinics per 10,000 residents", "The count includes clinics approved long before the scores, so most of it is not an effect."),
                ("before", "Clinicians in 2024 (before the scores)", "load", "program clinicians per 10,000 residents", BEFORE))],
        "il_school_designations": [
            one("support", "Comprehensive support, all schools", sample("il_school_designations", "load"), "School index minus the bottom-5% line", "next year's school index", "higher", "below", (-8.0, 20.0),
                ["pct_low_income", "log_enrollment"], cluster=["rcdts"], note=FIRST + SUPPORT),
            one("new", "Comprehensive support, schools not in it before", sample("il_school_designations", "load_not_in_support"), "School index minus the bottom-5% line", "next year's school index", "higher", "below",
                (-8.0, 20.0), ["pct_low_income", "log_enrollment"], cluster=["rcdts"], note=FIRST + SUPPORT),
            one("exemplary", "Exemplary label", sample("il_school_designations", "load_exemplary"), "School index minus the top-10% line", "next year's school index", "higher", "above", (-15.0, 8.0),
                ["pct_low_income", "log_enrollment"], cluster=["rcdts"], note=FIRST),
            two("high", "High schools: index or graduation rate", first_rule("il_school_designations", "load_two_score", "either", (1e-9, -66.6661), (-1, -1), {
                    "either": {"kind": "either", "box": ((-20.0, 10.0), (-85.0, -45.0))}, "both": {"kind": "both", "box": ((-50.0, 10.0), (-95.0, -45.0))}}),
                ("School index minus the bottom-5% line", "Graduation rate (%)"), "next year's school index", cluster=("rcdts",), note=FIRST + SUPPORT),
            two("parts", "Elementary schools: growth and other measures", first_rule("il_school_designations", "load_two_score_indicators", "halfplane", (0.5, 1e-6), (-1, -1), {
                    "fixed_weights": {"kind": "halfplane", "lam_fixed": 0.5, "box": (-20.0, 8.0)}, "weights": {"kind": "halfplane", "lam_range": (0.3, 0.7), "box": (-20.0, 8.0)}}),
                ("Growth score minus the line", "Other measures minus the line"), "next year's school index", index="School index minus the bottom-5% line", cluster=("rcdts",), note=FIRST + SUPPORT)],
        "pop_eleches": [
            one(key, label, romania(key), "Admission score minus the school's threshold", outcome, "higher", "above", (-0.8, 1.5), ["cutoff_level", "head_educ_tertiary", "ch_sex"],
                note="Survey children only; the exam files have no covariates. A first screen on 2026-08-31, on another copy of the survey, found a flat effect close to zero. The covariates and settings here are new choices.")
            for key, label, outcome in (("p_d_homework_help", "Parents help with homework", "parents help with homework"), ("p_tutoring", "Tutoring", "child had tutoring in the last year"),
                                        ("ch_rank_peers", "Rank in the class", "child's rank in the class, as the child sees it (1 to 7)"))],
        "wiki_ores": [
            one(f"{wiki[:2]}_{line}", f"{name}: the “{word}” line", edits(wiki, line), "Model score minus the line (log-odds)", "undone within 48 hours", "higher", "above", search,
                ["anonymous", "newcomer", "user_page"], within="between", note=WIKI)
            for wiki, name, line, word, search in (("enwiki", "English", "likely", "likely", (-1.5, 1.5)), ("enwiki", "English", "maybe", "maybe", (-1.5, 1.5)),
                                                   ("enwiki", "English", "very", "very likely", (-1.5, 0.4)), ("itwiki", "Italian", "likely", "likely", (-1.5, 0.8)))],
        "chile_admission": [
            chile("load_univ_2024", "In university the same year", "in university in 2024"),
            chile("load_any_2025", "In any higher education a year later", "in higher education in 2025"),
            chile("load_univ_2025", "In university a year later", "in university in 2025")],
        "chile_cae": [
            chile("load_paes", "In university the same year", "in university in 2024", "chile_cae", (465.0, 560.0), ("nem",)),
            chile("load_paes_univ_2025", "In university a year later", "in university in 2025", "chile_cae", (465.0, 560.0), ("nem",)),
            chile("load_paes_any_2025", "In any higher education a year later", "in higher education in 2025", "chile_cae", (465.0, 560.0), ("nem",))],
        "cps_medicaid": [
            one("medicaid", "Covered by Medicaid", sample("cps_medicaid", "load"), "Family income (% of the poverty line)", "on Medicaid", "higher", "below", (80.0, 220.0), ["age"]),
            one("uninsured", "Uninsured", sample("cps_medicaid", "load_uninsured"), "Family income (% of the poverty line)", "uninsured all year", "lower", "below", (80.0, 220.0), ["age"])],
        "gpa": [one(key, label, probation(key), "First-year GPA minus the probation line", outcome, goal, "below", (-0.6, 0.6), ["hsgrade_pct"],
                    effect_only=["hsgrade_pct"]) for key, label, outcome, goal in (
                        ("grad6", "Graduated within 6 years", "graduated within 6 years", "higher"),
                        ("return2", "Registered in year 2", "registered in the fall of year 2", "higher"),
                        ("stay", "Did not leave", "did not leave voluntarily", "higher"),
                        ("nextGPA", "Next GPA", "next GPA minus the probation line (students who continued)", "higher"))],
        "lending_club": [one("rate", "Interest rate", sample("lending_club", "load"), *dti, "interest rate (%)", "lower", "above", (10.0, 38.0), loans)],
        "lending_default": [one("paid", "Loan fully paid", sample("lending_default", "load"), *dti, "loan fully paid", "higher", "above", (10.0, 38.0), loans)],
        "lending_roi": [one("return", "Return to the lender", sample("lending_roi", "load"), *dti, "return per dollar lent", "higher", "above", (10.0, 38.0), loans)],
        "nhanes": [one("sbp", "Blood pressure", sample("nhanes", "load"), "HbA1c (%)", "systolic blood pressure (mmHg)", "lower", "above", (5.5, 8.5),
                       ["age", "sex", "race_eth", "bmi", "poverty_index"])],
        "nhanes_lunch": [meal("load_subsidized", "Gets a subsidized lunch", "gets a free or reduced-price lunch", "higher"),
                         meal("load_lunch_days", "Days with a school lunch", "school lunches per week", "higher"),
                         meal("load_bmi", "Body mass index", "body mass index", "lower")],
        "nyc_restaurants": [
            one("next", "Next inspection scores 14 or more", sample("nyc_restaurants", "load"), "Violation points", "14 or more points at the next inspection", "lower", "below",
                (5.0, 25.0), ["prior_score"], cluster=["camis"]),
            one("closed", "No later inspection (closed)", sample("nyc_restaurants", "load_exit"), "Violation points", "no inspection within 18 months", "lower", "below",
                (5.0, 25.0), ["prior_score"], cluster=["camis"])],
        "oulad": [one("later", "Later assignment scores", sample("oulad", "load_rich"), "First assignment score", "mean score on later assignments", "higher", "above",
                      (20.0, 80.0), ["num_of_prev_attempts", "studied_credits"])],
        "sba_7a": [one("chargeoff", "Loan charged off", sample("sba_7a", "load"), "Loan amount ($)", "loan charged off", "lower", "below", (100_000.0, 250_000.0), ["term_months"])],
        "taxi": [
            one("daytime", "Daytime rides", rides("daytime"), "Fare ($)", "tip ($)", "higher", "above", (6.0, 24.0), ["distance"], design="taxi", trim=0.05),
            one("allhours", "Rides at all hours", rides("allhours"), "Fare ($)", "tip ($)", "higher", "above", (6.0, 24.0), ["distance", "daytime"],
                design="taxi", trim=0.05, effect_only=["daytime"])],
        "us_tracts_qct": [
            one("projects", "Any project 2003 to 2012", sample("us_tracts_qct", "load", near_the_line), "Poverty rate (%)", "any tax-credit project, 2003-2012", "higher", "above",
                (15.0, 40.0), ["renter", "nh_black", "hispanic", "log_density", "vacant", "metro", "award_to_94"],
                note="Tracts where only poverty decides the bonus and where the covariates predict a poverty rate of 15 to 35%."),
            one("before", "Any project 1995 to 2000 (placebo)", sample("us_tracts_qct", "load_placebo", near_the_line), "Poverty rate (%)", "any tax-credit project, 1995-2000",
                "higher", "above", (15.0, 40.0), ["renter", "nh_black", "hispanic", "log_density", "vacant", "metro"], note=BEFORE)],
        "vlbw": [
            one("2002", "Births in 2002", births("2002"), grams, "died within a year", "lower", "below", (1200.0, 1800.0), ["gestat"]),
            one("pooled", "Births 1995 to 2002", births("pooled"), grams, "died within a year", "lower", "below", (1200.0, 1800.0), ["gestat"]),
            one("noround", "Births 1995 to 2002, no round weights", births("pooled", True), grams, "died within a year", "lower", "below", (1200.0, 1800.0), ["gestat"],
                note="Leaves out births recorded at a multiple of 100 g, which have higher mortality.")],

        "ca_lcff": [dose(s, label, "lcff", "ca_lcff", "Share of high-need pupils", "Concentration grant", "$ per pupil", f"next spring's {label.lower()} tests, % meeting the standard",
                         "higher", s, budget=dict(kinks=(0.55,))) for s, label in (("ela", "English"), ("math", "Math"))],
        "cms_esrd_qip": [
            dose("tps_t2", "Total score two years later", "esrd", "cms_esrd_qip", "Total performance score minus the minimum", "Payment cut", "%", "total performance score two years later", "higher", budget=DIALYSIS),
            dose("shr", "Hospitalizations", "esrd", "cms_esrd_qip", "Total performance score minus the minimum", "Payment cut", "%", "hospitalization rate (per 100 patient-years)", "lower", "shr", budget=DIALYSIS)],
        "erate": [dose("requested", "Spending requested next year", "erate", "erate", "Share of pupils eligible for free lunch (%)", "Discount", "%",
                       "next year's requested spending, log(1 + dollars)", "higher",
                       budget=dict(groups=(0, 1, 10, 20, 27.5, 35, 42.5, 50, 62.5, 75, 87.5, 100.001)))],
        "medicare_dsh": [dose("log_cases", "Medicare cases next year", "dsh", "medicare_dsh", "Low-income patient share (%)", "Payment add-on", "%", "log Medicare cases next year", "higher", budget=dict(kinks=(15.0, 20.2)))],
        "medicare_ma_benchmarks": [dose("dpen", "Change in enrollment", "ma", "medicare_ma_benchmarks", "Rank of the county's Medicare cost (0 to 100)", "Benchmark", "share of Medicare cost",
                                        "change in Medicare Advantage enrollment", "higher", budget=dict(groups=(0, 8, 16, 25, 33, 41, 50, 58, 66, 75, 83, 91, 100.001)))],
        "aca_subsidy": [dose(k, label, marketplace, "aca_subsidy", "Income (% of the poverty line)", "Share of income to pay", "% of income", outcome, "higher", k, note=SPLINE, budget=dict(kinks=tuple(np.log([2.0, 3.0, 4.0]))))
                        for k, label, outcome in (("insured", "Insured", "insured at any time in the year"),
                                                  ("marketplace", "Marketplace plan", "covered by a marketplace plan"))],
        "ccb": [dose(k, label, child_benefit, "ccb", "Family income ($1,000)", "Child benefit", "$1,000 a year", outcome, "lower", k, apart="under6", note=SPLINE + more)
                for k, label, outcome, more in (("food_insecure", "Food insecurity", "household is food insecure", ""),
                                                ("housing_need", "Housing need", "household is in core housing need", ""),
                                                ("degree", "University degree (placebo)", "main earner has a university degree", BEFORE))],
        "cep_meals": [dose(k, label, saved("cep_meals"), "cep_meals", "Pupils identified as low-income (share)", "Meals paid as free", "share of meals", outcome, "higher", k, budget=dict(kinks=(0.4, 0.625)))
                      for k, label, outcome in (("lunch", "Lunches", "lunches per pupil and school day"), ("breakfast", "Breakfasts", "breakfasts per pupil and school day"),
                                                ("meals", "Lunches and breakfasts", "meals per pupil and school day"))],
        "chip_premiums": [dose(k, label, child_premiums, "chip_premiums", "Family income (% of the poverty line)", "Premium", "$ a month", outcome, "higher", k, note=SPLINE)
                          for k, label, outcome in (("insured", "Child insured", "child has health insurance"), ("public", "Public coverage", "child has Medicaid or CHIP"))],
        "cms_hrrp": [dose("hf", "Heart-failure readmissions three years later", first_dose("cms_hrrp", 0.0, [0, 0.25, 0.5, 1, 1.5, 2], cluster="ccn"), "cms_hrrp",
                          "Excess heart-failure readmissions above the peer median", "Payment cut", "%", "excess readmission ratio three years later", "lower", budget=dict(kinks=(0.0,)),
                          note=FIRST + "The cut adds up six conditions, and the score is only one of them.")],
        "ma_chapter70": [dose(k, label, saved("ma_chapter70"), "ma_chapter70", "Foundation gap ($ per pupil)", "Aid increase", "$ per pupil", outcome, "higher", k, budget=dict(kinks=(0.0,)))
                         for k, label, outcome in (("ela", "English", "next spring's English tests, % meeting expectations"),
                                                   ("math", "Math", "next spring's math tests, % meeting expectations"))],
        "medicare_ime": [dose(k, label, saved("medicare_ime"), "medicare_ime", "Residents per 100 beds", "Payment add-on", "%", outcome, "higher", k)
                         for k, label, outcome in (("log_cases", "Medicare cases next year", "log Medicare cases next year"),
                                                   ("cmi_lead", "Case mix three years later", "case-mix index three years later"))],
        "medicare_wage_index": [dose(k, label, saved("medicare_wage_index"), "medicare_wage_index", "Wage index before the policy (points)", "Increase in the wage index", "points", outcome, "higher", k, budget=dict(kinks=(84.7,)))
                                for k, label, outcome in (("log_ahw", "Hospital wages", "log average hourly wage"),
                                                          ("dlog_ahw", "Growth of hospital wages", "growth of the average hourly wage over four years (log)"),
                                                          ("log_cases", "Medicare cases next year", "log Medicare cases next year"))],
        "mi_proposal_a": [dose(k, label, saved("mi_proposal_a"), "mi_proposal_a", "Allowance above the state minimum last year ($ per pupil)", "Extra increase", "$ per pupil", outcome, "higher", k)
                          for k, label, outcome in (("dcur", "Spending", "change in current spending ($ per pupil)"), ("dinst", "Spending on teaching", "change in spending on teaching ($ per pupil)"),
                                                    ("dcur_lead", "Spending over two years", "change in current spending over two years ($ per pupil)"),
                                                    ("dstrev", "State revenue", "change in state revenue ($ per pupil)"))],
        "mimic_titration": [dose("potassium", "Next potassium value", saved("mimic_titration"), "mimic_titration", "Potassium in the blood (mEq/L)", "Potassium given", "mEq", "next potassium value (mEq/L)", "higher",
                                 budget="There is no budget curve here: a patient's dose does not come out of a fixed total.",
                                 note="The data here are the public demonstration set of 100 patients. This shows that the test runs; it says nothing about the full data.")],
        "mips_qpp": [dose(k, label, clinicians, "mips_qpp", "Performance score", "Payment adjustment", "%", outcome, "higher", k, note=SPLINE + more)
                     for k, label, outcome, more in (("present", "Still in the program", "in the program two years later", ""),
                                                     ("score_next", "Score two years later", "performance score two years later", "Only clinicians still in the program."),
                                                     ("apm_next", "Joined an alternative payment model", "in an alternative payment model two years later", ""))],
        "sfpark": [dose("occupancy", "Occupancy after the change", parking, "sfpark", "Occupancy before the change (share)", "Change in the hourly rate", "$", "occupancy in the next period (share)", "lower",
                        budget="There is no budget curve here: the city sets prices to keep spaces free, not to raise a fixed amount.",
                        note=FIRST + "The published rule gives the actual change in only 56% of cases, so the rest may reflect the city's judgment, which this test ignores.")],
        "snap_foodaps": [dose(k, label, saved("snap_foodaps"), "snap_foodaps", "30% of net income / maximum benefit", "Benefit", "share of the maximum", outcome, "higher", k, budget=dict(kinks=(0.0, 1.0)))
                         for k, label, outcome in (("fah_food", "Food at home", "spending on food at home in a week ($)"),
                                                   ("total_food", "All food", "spending on all food in a week ($)"), ("fafh_paid", "Food away from home", "spending on food away from home in a week ($)"))],
        "snf_vbp": [dose(k, label, nursing_payments, "snf_vbp", "Performance score", "Payment adjustment", "%", outcome, goal, k, note=SPLINE + more)
                    for k, label, outcome, goal, more in (
                        ("readmit", "Readmissions", "readmission rate in the payment year (%)", "lower", ""),
                        ("readmit_pre", "Earlier readmissions (placebo)", "readmission rate before the payment (%)", "lower", BEFORE),
                        ("staff", "Nursing hours", "nursing hours per resident and day", "higher", ""),
                        ("staff_pre", "Earlier nursing hours (placebo)", "nursing hours per resident and day, before the payment", "higher", BEFORE))],
        "title1": [dose(k, label, first_dose("title1", 0.0, [0, 0.1, 0.2, 0.3, 0.5, 0.8], cluster="leaid", edges=np.array([0, 0.05, 0.1, 0.1558, 0.2211, 0.3016, 0.3824, 1.0])), "title1",
                        "Children in poverty (share)", "Formula weight", "weighted children per child", outcome, "higher", k, budget=dict(kinks=(0.1558, 0.2211, 0.3016, 0.3824)),
                        note="The setting of the one recorded estimate was not kept, so this is a new choice. The formula follows the actual Title I money only loosely.")
                   for k, label, outcome in (("cur_pp", "Spending", "current spending ($ per pupil)"), ("d_cur_pp", "Change in spending", "change in current spending from last year ($ per pupil)"),
                                             ("fedrev_pp", "Federal revenue", "federal revenue ($ per pupil)"))],
        "wc_injury": [dose("ldurat", "Weeks of benefits", first_dose("wc_injury", 150.0, [90, 120, 150, 200, 245, 320], a_lo=64.0, top=1.0, bottom=0.01, l=2), "wc_injury", "Weekly wage before the injury (log)",
                           "Weekly benefit", "$ of 1982", "weeks of benefits (log)", "lower", budget=dict(scale=np.exp),
                           note=FIRST + "The published data leave out middle earners, so low and high earners barely overlap. Effects are against $150 a week.")],
        "ui_cwbh": [
            dose("weeks_paid", "Weeks of benefits", "cwbh", "ui_cwbh", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "weeks of benefits paid", "lower",
                 budget=dict(CLAIMS, time="outcome")),
            dose("exhausted", "Benefits used up", "cwbh", "ui_cwbh", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "used up all weeks of benefits", "lower", "exhausted",
                 budget=dict(CLAIMS, time=weeks_cwbh)),
            dose("duration", "Length of the claim", "cwbh", "ui_cwbh", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "weeks from first to last claim", "lower", "duration",
                 budget=dict(CLAIMS, time=weeks_cwbh))],
        "ui_upjohn": [
            dose("weeks", "Weeks of benefits", "ui", "ui_upjohn", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "weeks of benefits paid", "lower",
                 budget=dict(CLAIMS, time="outcome")),
            dose("earn_post", "Earnings after the claim", "ui", "ui_upjohn", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "mean quarterly earnings after the claim ($)", "higher", "earn_post",
                 budget=dict(CLAIMS, time=weeks_upjohn))],
    }


ALL = tests()
# Sources with files on this computer that cannot be tested with them, and why (shown on the page).
NOT_CONNECTED = {
    "adams": "The package has only the authors' code and no data. The data belong to the state.",
    "azt1d": "The dose cannot be worked out from the glucose reading: the patients' own settings are known for 2 of 25 people.",
    "brazil_vlbw": "The public files of births and deaths cannot be linked exactly, so there is no outcome for a birth.",
    "cejst_tracts": "The scores, the rule and the covariates are here, but no outcome after the designation has been added.",
    "chile_sep": "The test scores are here, but not the score of the rule (each school's share of priority pupils): the ministry's site did not answer when it was tried.",
    "fjc_bankruptcy": "Only the table of state median incomes is here. The public court file has neither household size nor the means-test flag, so the rule cannot be applied.",
    "hmda": "The 2024 loan files of every state are here, but the combined file the test needs has not been built. That is waiting for your decision (on the task board).",
}
BUILD = {"one": build_one, "two": build_two, "dose": build_dose}


def find(source, key):
    return next(s for s in ALL[source] if s["key"] == key)


def build(source, setup, req):
    spec = find(source, setup["key"])
    return BUILD[spec["kind"]](spec, setup, req)


# ------------------------------------------------------------------ what the page shows

# Names of covariates in words. Whole names first, then the parts of a name between underscores.
NAMED = {
    "nem": "High-school grades (NEM)", "ranking": "Class rank score", "top10": "Top 10% of the class", "metro": "Metropolitan area",
    "years_since_grad": "Years since graduation", "itype": "Institution type", "ctrl": "Ownership", "hc_none": "No holding company",
    "hc_multibank": "Multi-bank holding company", "low_grade": "Lowest grade taught", "high_grade": "Highest grade taught", "nonregular": "Irregular track",
    "imd_band": "Area deprivation band", "gestat": "Weeks of gestation", "gestat2": "Weeks of gestation, squared", "livord": "Birth order",
    "mage": "Mother's age", "mage2": "Mother's age, squared", "fage": "Father's age", "wtgain": "Weight gained", "hsgradespline": "High-school grade (flexible)",
    "hsgrade_pct": "High-school grade", "loc_campus1": "Campus 1", "loc_campus2": "Campus 2", "credits": "First-year credits", "entry": "Year of entry",
    "bpl_north_america": "Born in North America", "english": "English speaker", "design": "Experiment arm and schedule group", "occ": "Occupation",
    "office": "Claims office", "ind": "Industry", "IL": "Illinois", "IL_dep_allow": "Dependants' allowance (Illinois)", "educ": "Years of schooling",
    "cred": "Credential level", "cip2": "Field of study", "casemix_rn_share": "Nurse share by patient mix", "lurban": "Large urban area", "own": "Ownership",
    "distance": "Trip distance", "log_distance": "Trip distance (log)", "hour": "Hour of day", "day": "Day of week", "weekendhour": "Hour of day on weekends",
    "group_ride": "Two or more passengers", "daytime": "Daytime", "dsh_pct": "Low-income patient share", "mcr_pct": "Medicare share", "mdh": "Medicare-dependent hospital",
    "sch": "Sole community hospital", "rrc": "Rural referral center", "resbed": "Residents per bed", "cmi": "Case-mix index", "rb_ratio": "Residents per bed",
    "st": "State", "under6": "Has a child under 6", "ssa_st": "State", "div": "Census division", "lea": "School district", "cesa": "Education service region", "naics": "Industry", "method": "Processing method",
    "opccr": "Operating cost-to-charge ratio", "is_mps": "Milwaukee public school", "collocated": "Shares its building", "term_code": "Loan term",
    "term_months": "Loan term (months)", "loan_amnt": "Loan amount", "annual_inc": "Annual income", "pub_rec": "Public records", "total_acc": "Credit accounts",
    "open_acc": "Open credit accounts", "inq_last_6mths": "Credit inquiries, last 6 months", "delinq_2yrs": "Late payments, last 2 years", "race_eth": "Race and ethnicity",
    "bmi": "Body mass index", "poverty_index": "Income / poverty line", "gender_M": "Male", "disability_Y": "Disability", "lt_hs": "No high-school diploma",
    "ba_plus": "College degree", "award_to_94": "Tax-credit project before 1995", "nh_black": "Black (%)", "nh_asian": "Asian (%)", "nh_other": "Other race (%)",
    "y_lag": "Last year's outcome", "y": "Last year's outcome", "pen_lag": "Enrollment last year", "lag_q": "Last year's score", "prior_score": "Score at the last inspection",
    "approval_fy": "Year of approval", "ffs_risk": "Medicare patients' health risk", "lat": "Latitude", "lon": "Longitude", "boro": "Borough", "cycle": "Survey cycle",
}
PARTS = {
    "frl": "free or reduced-price lunch", "econ": "low-income", "dis": "pupils", "ed": "low-income pupils", "eds": "low-income pupils", "sed": "low-income pupils",
    "ell": "English learners", "els": "English learners", "el": "English learners", "lep": "English learners", "eb": "English learners", "swd": "disabilities",
    "sped": "special education", "amind": "American Indian", "asian": "Asian", "black": "Black", "hispanic": "Hispanic", "filipino": "Filipino", "mexican": "Mexican",
    "hisp": "Hispanic", "multi": "two or more races", "multiracial": "two or more races", "pacisl": "Pacific Islander", "hh": "household", "hs": "high school",
    "ref": "parent", "adm": "pupils", "adc": "daily patients", "num": "number", "of": "of", "prebase": "earlier", "earn": "earnings", "emp": "employment",
    "ind": "industry", "disloc": "displaced", "teach": "teachers", "advdeg": "with an advanced degree", "nbpts": "board-certified teachers", "elem": "elementary",
    "corp": "district", "pop": "population", "gq": "group quarters", "inst": "institution", "noninst": "non-institutional", "tps": "total score", "prek": "pre-K",
    "ktv": "dialysis adequacy", "fy": "fiscal year", "py": "payment year", "hd": "hemodialysis", "pd": "home dialysis", "hai": "infection score", "psi90": "safety score",
    "sc": "securities", "bro": "brokered deposits", "dep": "deposits", "ncl": "overdue loans", "asset": "assets", "elig": "eligible people", "enroll": "pupils",
    "educ": "schooling", "edu": "schooling", "fam": "family", "title1": "Title I", "inexp": "inexperienced", "na": "not recorded", "chow": "change of owner", "12m": "last 12 months",
    "mid": "mid", "davita": "DaVita", "fresenius": "Fresenius", "c2015": "graduates 2015", "c2016": "graduates 2016", "esa": "education service agency", "m": "measure",
}
NAMED.update({
    "age2": "Age, squared", "pct_teach_0_3": "Teachers with 3 years or less (share)", "share_6_8": "Grades 6 to 8 (share)", "share_prek_2": "Pre-K to grade 2 (share)",
    "sh_re_l1": "Real-estate loans (share)", "sh_ci_l1": "Business loans (share)", "ada_k3_share": "Grades K to 3 (share)", "ada_46_share": "Grades 4 to 6 (share)",
    "ada_78_share": "Grades 7 to 8 (share)", "pct_lag": "Last year's outcome", "n_prebase_q": "Earlier quarters with earnings", "share65": "Patients over 65 (share)",
    "share85": "Patients over 85 (share)", "age_65plus": "Age 65 and over", "age_under5": "Age under 5", "cma_mean_before_first_due": "Quiz average before the first assignment",
    "cma_before_missing": "No quiz before the first assignment", "active_day_share_before_first_due": "Days online before the first assignment (share)",
    "log1p_clicks_before_first_due": "Clicks before the first assignment (log)", "missing_lag_earn": "Earnings last year not recorded", "zero_lag_earn": "No earnings last year",
    "log_bpw_ratio": "Earnings / highest quarter (log)", "log_bpw_ratio2": "Earnings / highest quarter (log), squared", "urban_floor_2004": "Urban payment floor in 2004",
    "has_grades3_8": "Has grades 3 to 8", "ccrc": "Retirement community", "csd": "School district", "k12": "Grades K to 12", "k8": "Grades K to 8",
    "pupil_teacher": "Pupils per teacher", "locale_city": "City", "locale_suburb": "Suburb", "locale_town": "Town", "locale_rural": "Rural area",
    "locale_missing": "Type of place (not recorded)", "n_children": "Number of children", "log_membership": "Pupils (log)", "membership_missing": "Pupils (not recorded)",
    "log_bills": "Medicare bills (log)", "title_i": "Title I", "lag_is_2019": "Last score is from 2019", "not_in_dfc": "Not in Dialysis Facility Compare",
})

# Names whose meaning depends on the source.
WORDS = {
    "aca_subsidy": {"lt_hs": "No high-school diploma", "unit_size_f": "Family size", "weeks": "Weeks worked", "hours": "Hours worked", "no_work": "Did not work", "yr": "Year"},
    "ccb": {"lone": "Single parent", "lone_f": "Single mother", **{f"{k}_{n}": f"{m} {w}" for k, w in (("k6", "under 6"), ("k17", "aged 6 to 17")) for n, m in ((1, "One child"), (2, "Two children"), (3, "Three or more children"))}, "age": "Main earner's age group", "prov": "Province",
            "area": "Size of the town", "yr_2019": "Year 2019", "ed": "Main earner's education"},
    "cep_meals": {"log_enr": "Pupils (log)", "mid": "Middle school", "high": "High school", "prek": "Has pre-K", "n_grades": "Number of grades", "alt_instr": "Alternative instruction",
                  "askted_missing": "School type (not recorded)", "fsmc": "Meals run by a company", "log_ce_enr": "Pupils in the district (log)", "log_ce_sites": "Schools in the district (log)",
                  "loo_isp": "Low-income share in the district's other schools", "esc": "Education service region"},
    "chip_premiums": {"h_lt_hs": "Parent: no high-school diploma", "h_some_college": "Parent: some college", "h_ba_plus": "Parent: college degree", "h_employed": "Parent: employed",
                      "h_unemployed": "Parent: unemployed", "h_hours": "Parent: hours worked", "h_female": "Parent: female", "h_age": "Parent: age", "npf": "People in the family",
                      "noc": "Children in the household", "yr": "Year"},
    "cms_hrrp": {"dual": "Low-income patient share", "peer": "Peer group of hospitals",
                 **{f"{k}_{c}": f"{w}: {v}" for c, w in (("ami", "Heart attack"), ("copd", "Lung disease"), ("hf", "Heart failure"), ("pneumonia", "Pneumonia"), ("cabg", "Bypass surgery"),
                                                         ("thatka", "Hip or knee surgery")) for k, v in (("log_n", "cases (log)"), ("w", "share of payments"))}},
    "epa_pm25": {"log_pop": "Population (log)", "covariates_missing": "Population (not recorded)", "manuf_share": "Jobs in manufacturing (share)", "manuf_missing": "Jobs in manufacturing (not recorded)",
                 "pm25_1999_2000": "PM2.5 in 1999 and 2000", "pm10_1996_1998": "PM10 in 1996 to 1998", "epa_region": "EPA region"},
    "hrsa_hpsa": {"nonmetro": "Outside metropolitan areas", "type": "Type of shortage area", "pop": "Population group served", "metro_unknown": "Metropolitan (not recorded)", "comp_csd": "Made of county subdivisions",
                  "comp_county": "Made of whole counties", "log_n_components": "Number of parts (log)", "log_desig_pop": "Population (log)", "years_designated": "Years since first designated",
                  "border": "On the Mexican border", "log_n_counties": "Number of counties (log)", "cty_log_pop": "County: population (log)", "cty_log_density": "County: density (log)",
                  "cty_pov_pct": "County: in poverty (%)", "cty_pct65": "County: over 65 (%)", "cty_log_pcp_per10k": "County: doctors per 10,000 (log)",
                  "cty_log_np_per10k": "County: nurse practitioners per 10,000 (log)", "cty_log_pa_per10k": "County: physician assistants per 10,000 (log)", "cty_rucc": "County: rural code",
                  "cty_log_income": "County: income (log)", "cty_uninsured_pct": "County: uninsured (%)"},
    "il_school_designations": {"pct_iep": "Special education (share)", "chicago_ps": "Chicago public school", "hs_band": "Rated as a high school", "school_middle": "Middle school",
                               "school_high": "High school", "district_log_n_schools": "Schools in the district (log)", "mobility": "Pupils who change school (share)"},
    "ma_chapter70": {"share_lowinc": "Low-income pupils (share)", "share_k5": "Grades K to 5 (share)", "share_912": "Grades 9 to 12 (share)", "regional": "Regional district", "Q_lag": "Last year's score"},
    "medicare_ime": {"dpp": "Low-income patient share", "wageindex": "Wage index", "reg": "Region"},
    "medicare_wage_index": {"log_ahw_lag": "Hourly wage last year (log)", "dlog_ahw_lag": "Wage growth last year", "dlog_ahw_lag_na": "Wage growth last year (not recorded)",
                            "dpp": "Low-income patient share", "reclass": "Moved to another wage area", "rural103": "Treated as rural on request", "reg": "Region"},
    "mi_proposal_a": {"log_memb": "Pupils (log)", "log_lr": "Local revenue per pupil (log)", "pov_rate": "Children in poverty (share)", "fed_share": "Federal revenue (share)",
                      "title1_pp": "Title I money per pupil ($1,000)", "log_memb_miss": "Pupils (not recorded)", "pov_rate_miss": "Children in poverty (not recorded)",
                      "fed_share_miss": "Federal revenue (not recorded)", "share": "Pupils by race (not recorded)", **{f"fy{y}": f"Fiscal year {y}" for y in range(2001, 2026)}},
    "mimic_titration": {"prev_value": "Last value", "prev_value_na": "Last value (not recorded)", "prev_gap_h": "Hours since the last value", "prev_gap_h_na": "Hours since the last value (not recorded)",
                        "prev_dose": "Last dose", "maint_k_24h": "Potassium by drip, last 24 hours", "unit": "Hospital unit"},
    "mips_qpp": {"log_patients": "Medicare patients (log)", "log_charges": "Medicare charges (log)", "log_size": "Clinicians in the practice (log)", "years_medicare": "Years in Medicare",
                 "group": "Reports as a group", "small": "Small practice", "hpsa": "Shortage area", "npf": "Sees few patients in person", "facility_based": "Works in a facility",
                 "asc": "Surgery center", "sp": "Specialty", "yr": "Year"},
    "pop_eleches": {"cutoff_level": "Score of the school's threshold", "n_schools": "Schools in the town", "ch_sex": "Child's sex", "ch_byear": "Child's year of birth", "head_sex": "Household head: sex",
                    "head_nat_romanian": "Household head: Romanian", "head_educ_primary": "Household head: primary school only", "head_educ_tertiary": "Household head: university",
                    "mom_byear": "Mother's year of birth", "mom_burban": "Mother born in a city", "mom_mar_married": "Mother married", "mom_employed": "Mother works",
                    "con_centralheating": "Central heating", "con_hotwater": "Hot water", "cutoff_2": "Second threshold in the town", "cutoff_3": "Third threshold in the town",
                    "year_6": "Entry year 6", "year_7": "Entry year 7"},
    "sfpark": {"rate_before": "Hourly rate before", "round": "Round of price changes"},
    "snap_foodaps": {"size": "People in the household", "n_elderly": "Elderly members", "n_disabled": "Disabled members", "n_employed": "Employed members", "n_looking": "Members looking for work",
                     "n_earners": "Members with earnings", "n_unemp": "Members with unemployment benefits", "n_transfer": "Members with transfers", "n_retdis": "Members with retirement or disability income",
                     "n_invest": "Members with investment income", "n_other": "Members with other income", "n_wic": "Members on WIC", "n_school_lunch": "Children with school lunch",
                     "n_school_bkfst": "Children with school breakfast", "pr_age": "Main respondent: age", "pr_age2": "Main respondent: age, squared", "pr": "Main respondent: other traits",
                     "wic_hh": "Could receive WIC", "nonmetro": "Outside metropolitan areas", "subsidized": "Subsidized housing"},
    "snf_vbp": {"forprofit": "For profit", "inhosp": "Inside a hospital", "base_rate": "Readmission rate in the base year", "yr": "Year"},
    "title1": {"log_cur_pp_lag": "Spending per pupil last year (log)", "locale": "Type of place", "schlev_elem": "Elementary district", "schlev_sec": "High-school district", "yr_2017": "Year 2017", "yr_2018": "Year 2018",
               "yr_2019": "Year 2019"},
    "wc_injury": {"hosp": "Hospital stay", "upextr": "Arm or hand", "lowextr": "Leg or foot", "lowback": "Lower back", "occdis": "Occupational disease", "mi": "Michigan", "afchnge": "After the increase",
                  "ind_1.0": "Manufacturing", "ind_2.0": "Construction", "ind_3.0": "Other industry", "inj": "Type of injury"},
    "wiki_ores": {"anonymous": "Editor not logged in", "newcomer": "New editor", "user_page": "Edit on a user page", "page_rank": "Age of the page (rank)", "title_length": "Title length (log)",
                  "title_digit": "Digit in the title", "hour_sin": "Hour of day (sine)", "hour_cos": "Hour of day (cosine)"},
}


def plain_name(name, source=None):
    """A covariate's name in words, with what was done to it in brackets: "log_beds", "Beds (log)"."""
    if name in WORDS.get(source, {}):
        return WORDS[source][name]
    if name in NAMED:
        return NAMED[name]
    words, notes = name.split("_"), []
    for mark, note in (("log", "log"), ("log1p", "log"), ("pct", "share"), ("share", "share"), ("sh", "share"), ("lag", "last year"), ("lag1", "last year"),
                       ("l1", "last year"), ("lag2", "two years ago"), ("missing", "not recorded")):
        if mark in words and len(words) > 1:
            words.remove(mark)
            notes.append(note)
    if words[0] == "age" and len(words) == 3 and words[1].isdigit():
        return f"Age {words[1]} to {words[2]}"
    text = " ".join(PARTS.get(w, w) for w in words)
    return text[:1].upper() + text[1:] + (f" ({', '.join(notes)})" if notes else "")


def rounded(x):
    return 0.0 if abs(x) < 1e-12 else float(f"{x:.6g}")


def with_effect_columns(groups, recorded):
    """The names of the groups the recorded run let the effect change with, marking the columns it used."""
    for g in groups:
        part = [c for c in g["columns"] if c in recorded]
        if part and part != g["columns"]:
            g["effect_columns"] = part
    return [g["name"] for g in groups if set(g["columns"]) & set(recorded)]


def budget_words(spec):
    """What the page says about the budget of a dose test."""
    if not isinstance(spec["budget"], dict):
        return {"no_budget": spec["budget"]}
    dose = spec["dose"][0].lower() + spec["dose"][1:]
    return {"budget": BENEFITS if spec["budget"].get("time") else f"The average {dose} stays what it is today, with every unit counted once."}


def describe(source, key, grouped):
    """The page's description of one test, from the data. Nothing is estimated."""
    from experiments.scripts import page_test as T
    spec = find(source, key)
    row = {k: spec[k] for k in ("key", "label", "kind", "scores", "outcome", "goal", "index", "side", "dose", "dose_unit", "note") if spec.get(k)}
    ranges = []
    if spec["kind"] == "one":
        raw, X, names, Y, cut, extras = spec["load"]()
        groups = grouped(names, X)
        treated = np.mean((raw >= cut) if spec["side"] == "above" else (raw <= cut))
        low, high = np.quantile(raw, [0.001, 0.999])
        ranges = [{"label": spec["scores"][0], "now": rounded(cut), "lo": spec["search"][0], "hi": spec["search"][1], "min": rounded(low), "max": rounded(high)}]
        varies = with_effect_columns(groups, spec["varies"])
        for g in groups:
            if set(g["columns"]) <= set(spec["effect_only"]):
                g["only_effect"] = True
    elif spec["kind"] == "two":
        s, dep, signs, classes = spec["load"]()
        X, Y = s.X, (-s.Y if spec["flip"] else s.Y)
        groups, varies, treated = grouped(list(s.feature_names), X), [], dep.treat(s.Q).mean()
        P = SimpleNamespace(setup=row, deployed=dep, signs=signs, classes=classes)
        main = T.main_class(P)
        Z = s.Q * np.asarray(signs, float)
        for k, d in enumerate(T.dims(P, main, classes[main])):
            spec_ = classes[main]
            if spec_["kind"] == "halfplane":
                v = spec_["lam_fixed"] * s.Q[:, 0] + (1 - spec_["lam_fixed"]) * s.Q[:, 1]
            else:
                v = s.Q[:, k]
            low, high = np.quantile(v, [0.001, 0.999])
            ranges.append({"label": d["label"], "now": rounded(d["now"]), "lo": d["lo"], "hi": d["hi"],
                           "min": rounded(min(low, d["lo"])), "max": rounded(max(high, d["hi"]))})
        del Z
    else:
        cfg, names, z = load_dose(spec)
        prob = cfg["prob"]
        X, Y, treated = prob.X, prob.Y, None
        groups = grouped(names, X)
        varies = with_effect_columns(groups, [names[j] for j in z if j is not None])
        if any(j is None for j in z):
            groups.append({"name": spec.get("apart", "state"), "columns": [], "only_effect": True})
            varies.append(spec.get("apart", "state"))
        row.update(budget_words(spec))
    for g in groups:
        g["label"] = plain_name(g["name"], source)
    Y = np.asarray(Y, float)
    binary = bool(np.isin(Y, (0, 1)).all())
    row.update(n=int(len(Y)), treated=None if treated is None else rounded(treated), mean=rounded(Y.mean()), sd=rounded(Y.std()), binary=binary,
               covariates=groups, varies=varies, ranges=ranges, models=["logit", "linear"] if binary else ["linear"],
               trim=spec["trim"], seed=spec["seed"])
    return row
