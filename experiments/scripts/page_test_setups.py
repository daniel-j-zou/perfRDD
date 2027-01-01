"""What the Test button of the data page can test, and how each data set is loaded for it.

``ALL`` maps a source of the catalogue to its tests, one per outcome or sample. ``page_test.py
describe`` loads each and writes what the page needs (names, covariates, ranges, sizes) to
``datasets/catalog/tests.json``; ``page_test.py run`` loads one and estimates.

Rules, score signs and threshold ranges come from the scripts that made the recorded results
(``two_score_apply.py``, ``binary_outcome_routes.py``, ``taxi_section6.py``,
``dose_schedule_apply.py``), so a test with the default choices repeats them at the same seed.

To add a data set, add an entry here and run ``python -m experiments.scripts.page_test describe ID``.
"""
from __future__ import annotations

import importlib
import re
from types import SimpleNamespace
from unittest import mock

import numpy as np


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
    policy = tuple(sorted(float(to(v)) for v in req["range"][0]))
    if taxi:
        from experiments.scripts import taxi_section6 as S6
        d = M.Data(P.data.Q, P.data.Z, P.data.X, P.gain, raw, 0.5)
        with mock.patch.object(M, "POLICY_DOLLARS", tuple(req["range"][0])):
            P.design = M.make_design(d, req["trim"], effect=True, tail=S6.TAIL, window_tail=S6.WINDOW_TAIL, window_estimated=True)
    else:
        P.design = R.make_design(P.data, req["trim"], policy)
    P.D = P.data.D
    return P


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

def dose(key, label, name, folder, score, dose_name, unit, outcome, goal, outcome_arg=None, show=5):
    return dict(key=key, label=label, kind="dose", name=name, folder=folder, scores=[score], dose=dose_name, dose_unit=unit,
                outcome=outcome, goal=goal, arg=outcome_arg, show=show, seed=0, trim=None)


def load_dose(spec):
    """The problem of ``dose_schedule_apply.py`` and the names of its covariate columns."""
    from experiments.scripts import dose_schedule_apply as A
    seen, ad = {}, adapter(spec["folder"])
    def spy(f):
        def inner(*a, **k):
            s = f(*a, **k)
            seen["names"] = list(s.feature_names)
            return s
        return inner
    with mock.patch.multiple(ad, **{f: spy(getattr(ad, f)) for f in ("load", "load_dose") if hasattr(ad, f)}):
        cfg = A.DATASETS[spec["name"]](SimpleNamespace(outcome=spec["arg"], x="linear", seed=0, cwbh_spec="main"))
    prob, names = cfg["prob"], seen["names"]
    names = names + [f"design_{k}" for k in range(prob.X.shape[1] - len(names))]      # experiment arms and schedule groups
    columns = {prob.X[:, j].tobytes(): j for j in reversed(range(prob.X.shape[1]))}
    return cfg, names, [columns.get(prob.Z[:, k].tobytes()) for k in range(prob.Z.shape[1])]


def build_dose(spec, setup, req):
    from dataclasses import replace
    from experiments.methods import dose_schedule as ds
    from experiments.scripts import page_test as T
    cfg, names, z = load_dose(spec)
    prob = cfg["prob"]
    use, vary = T.columns(names, setup["covariates"], req["covariates"]), T.columns(names, setup["covariates"], req["varies"], effect=True)
    Z = prob.Z
    if set(vary) != {j for j in z if j is not None} or ("state" in setup["varies"] and "state" not in req["varies"]):
        apart = [k for k, j in enumerate(z) if j is None] if "state" in req["varies"] else []
        Z = np.column_stack([prob.X[:, vary], prob.Z[:, apart]])
    P = T.Problem(setup, prob.Q, prob.X[:, use], prob.Y, [names[j] for j in use], req["goal"],
                  None if cfg["cluster"] is None else np.unique(np.asarray(cfg["cluster"]).astype(str), return_inverse=True)[1])
    P.prob, P.cfg = replace(prob, X=P.X, Y=P.gain, Z=Z), cfg
    P.coarse = prob.basis.grid() if cfg["a_grid"] is None else cfg["a_grid"]
    low, high = float(np.min(P.coarse)), float(np.max(P.coarse))
    P.doses = np.asarray(P.coarse, float) if cfg["levels"] is not None else np.unique(np.r_[P.coarse, np.linspace(low, high, 41)])
    P.edges = cfg["edges"] if cfg["edges"] is not None else ds.bin_edges(prob.Q, cfg["n_bins"] or 10)
    return P


# ------------------------------------------------------------------ the tests

GRADES = ("Achievement", "Growth")
NEXT = "Next year's score"
PAES = ("Reading score", "Math 1 score")
AVERAGE = "Average of the two scores"
BEFORE = "Placebo: this outcome was fixed before the rule could act, so a jump here is a warning."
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
                         "higher", s) for s, label in (("ela", "English"), ("math", "Math"))],
        "cms_esrd_qip": [
            dose("tps_t2", "Total score two years later", "esrd", "cms_esrd_qip", "Total performance score minus the minimum", "Payment cut", "%", "total performance score two years later", "higher"),
            dose("shr", "Hospitalizations", "esrd", "cms_esrd_qip", "Total performance score minus the minimum", "Payment cut", "%", "hospitalization rate (per 100 patient-years)", "lower", "shr")],
        "erate": [dose("requested", "Spending requested next year", "erate", "erate", "Share of pupils eligible for free lunch (%)", "Discount", "%",
                       "next year's requested spending, log(1 + dollars)", "higher")],
        "medicare_dsh": [dose("log_cases", "Medicare cases next year", "dsh", "medicare_dsh", "Low-income patient share (%)", "Payment add-on", "%", "log Medicare cases next year", "higher")],
        "medicare_ma_benchmarks": [dose("dpen", "Change in enrollment", "ma", "medicare_ma_benchmarks", "Rank of the county's Medicare cost (0 to 100)", "Benchmark", "share of Medicare cost",
                                        "change in Medicare Advantage enrollment", "higher")],
        "ui_cwbh": [
            dose("weeks_paid", "Weeks of benefits", "cwbh", "ui_cwbh", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "weeks of benefits paid", "lower"),
            dose("duration", "Length of the claim", "cwbh", "ui_cwbh", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "weeks from first to last claim", "lower", "duration")],
        "ui_upjohn": [
            dose("weeks", "Weeks of benefits", "ui", "ui_upjohn", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "weeks of benefits paid", "lower"),
            dose("earn_post", "Earnings after the claim", "ui", "ui_upjohn", "Past earnings (log, 0 = where the benefit reaches its cap)", "Weekly benefit", "share of the cap", "mean quarterly earnings after the claim ($)", "higher", "earn_post")],
    }


ALL = tests()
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
    "st": "State", "ssa_st": "State", "div": "Census division", "lea": "School district", "cesa": "Education service region", "naics": "Industry", "method": "Processing method",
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


def plain_name(name):
    """A covariate's name in words, with what was done to it in brackets: "log_beds", "Beds (log)"."""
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
            groups.append({"name": "state", "columns": [], "only_effect": True})
            varies.append("state")
    for g in groups:
        g["label"] = plain_name(g["name"])
    Y = np.asarray(Y, float)
    binary = bool(np.isin(Y, (0, 1)).all())
    row.update(n=int(len(Y)), treated=None if treated is None else rounded(treated), mean=rounded(Y.mean()), sd=rounded(Y.std()), binary=binary,
               covariates=groups, varies=varies, ranges=ranges, models=["linear"] if spec["kind"] == "dose" or not binary else ["logit", "linear"],
               trim=spec["trim"], seed=spec["seed"])
    return row
