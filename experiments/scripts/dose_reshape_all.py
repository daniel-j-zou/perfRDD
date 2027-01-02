"""Budget-neutral, monotone reshaping of the dose schedule in every dose setting (Claude, 2027-01-01).

Author, 2027-01-01: "I want the schedule monotonicity. What about without this 20% thing?", then "run on
all the potential data sets". The problem and the search are those of ``dose_reshape`` (UI, four states):
among nondecreasing curves inside the data that spend what today's schedule spends, the one with the best
mean outcome. This module adds what differs by setting.

Curve. The dose of unit i is  min(r_i b(u_i), cap_i),  b nondecreasing and linear between knots of u.

    by score   u = the score, r = the unit's rate, cap = its cap, and b is the schedule itself (UI, taxi,
               Medicare DSH, LCFF)
    by dose    u = today's dose, r = 1: everyone now at dose a moves to b(a). Used where several schedules are
               in force (states, years, family types) or the dose has steps; b nondecreasing keeps every
               schedule monotone in the direction it has today. Units at the same dose today move together.

Today's schedule is always one of the curves. Spending is sum_i w_i weeks_i(a_i) a_i for UI (weeks respond) and
sum_i w_i a_i elsewhere, with w the quantity the dose is paid on, where the data have it (``SPECS``). Outcome
means use the weights w_y (units count equally unless a unit is a group of people).

Evaluation as in ``dose_reshape``: choose on one half of the clusters, evaluate with the fits and units of the
other half, both ways, over random splits; intervals from a cluster bootstrap. Where a setting has a placebo
outcome, the curve chosen for the real outcome is also evaluated on the placebo, where it should do nothing.
Large files: each split uses a random MAXN units (whole clusters).

    python -m experiments.scripts.dose_reshape_all NAME [--splits N] [--boot B] [--first S] [--tag T] [--pooled]
    python -m experiments.scripts.dose_reshape_all --merge
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from experiments.methods import dose_schedule as ds
from experiments.scripts import dose_logit as dl
from experiments.scripts import dose_reshape as dr
from experiments.scripts import dose_schedule_apply as app
from experiments.scripts import dose_settings_figures as dsf

KNOTS, LEVELS, TOL, MIN_SUPPORT = 13, 32, 0.001, 0.9
MAXN = 240_000            # units per split
MAX_TABLE, MAX_EVAL = 10_000, 60_000     # units per rotation in the search tables and in the evaluation
SMALL, SMALL_RULE = 5_000, dict(m=10, eta_sd=0.5, dose_range=0.10)      # wider windows for small files
CELLS = 20                # cells per window half-width in ``neighbours``
TOL_STEPS = 0.02          # tolerance of the budget for step doses, which cannot be moved by small amounts
OUT = dsf.FIG.parent / "reshape_all"


@dataclass
class Setting:
    prob: ds.DoseProblem
    label: str
    sign: float                                # +1: a lower outcome is better; -1: a higher one
    cluster: Optional[np.ndarray] = None
    extra: Optional[np.ndarray] = None
    u: Optional[np.ndarray] = None             # by score; None: by dose
    b0: Optional[callable] = None              # today's schedule on u
    rate: Optional[np.ndarray] = None
    cap: Optional[np.ndarray] = None
    breaks: tuple = ()                         # points where today's schedule jumps
    levels: Optional[np.ndarray] = None        # doses of a step schedule
    weeks: Optional[np.ndarray] = None         # quantity that responds to the dose (UI)
    w_cost: Optional[np.ndarray] = None
    w_y: Optional[np.ndarray] = None
    linear: bool = False                       # linear model although the outcome is binary
    unit: str = ""
    scale: float = 1.0
    placebo: tuple = ()
    budget: str = "the mean dose"
    note: str = ""
    binary: bool = field(init=False)

    def __post_init__(self):
        p, n = self.prob, len(self.prob.Q)
        ok = p.in_range
        self.binary = set(np.unique(p.Y[ok])) <= {0.0, 1.0} and not self.linear
        self.lo, self.hi = float(p.a_lo), float(p.basis.a_bar)
        if self.levels is not None:
            self.levels = np.sort(np.unique(self.levels))
            self.lo, self.hi = float(self.levels[0]), float(self.levels[-1])
        if self.u is None:
            self.u, self.b0 = p.A, lambda u: u
        self.cluster = np.arange(n) if self.cluster is None else np.unique(self.cluster, return_inverse=True)[1]
        self.rate = np.ones(n) if self.rate is None else self.rate
        self.cap = np.full(n, self.hi) if self.cap is None else np.minimum(self.cap, self.hi)
        for k in ("w_cost", "w_y"):
            w = getattr(self, k)
            w = np.ones(n) if w is None else np.minimum(w, np.quantile(w[ok], 0.99))
            setattr(self, k, w / w[ok].mean())
        gap = np.abs(self.dose(self.b0(self.u), slice(None)) - p.A)[ok]
        self.misfit = float(gap.max() / (self.hi - self.lo))
        self.b_lo = self.lo if np.allclose(self.rate, 1) else self.lo / self.rate[ok].min()
        self.b_hi = max(self.hi / self.rate[ok].max(), float(self.b0(self.u[ok]).max()))

    def dose(self, b, i):
        a = np.clip(np.minimum(self.rate[i] * b, self.cap[i]), self.lo, self.hi)
        return a if self.levels is None else self.levels[np.abs(a[:, None] - self.levels[None, :]).argmin(1)]

    def knots(self):
        u = self.u[self.prob.in_range]
        if self.levels is not None:
            return self.levels[np.isin(self.levels, np.unique(u))]
        v, m = np.unique(u, return_counts=True)
        mass = v[m > 0.05 * len(u)]                                  # values many units share: a knot each, quantiles of the rest
        rest = u[~np.isin(u, mass)]
        k = np.r_[mass, np.quantile(rest if len(rest) else u, np.linspace(0, 1, max(KNOTS - len(mass), 3)))]
        k = np.unique(np.r_[u.min(), k, u.max()])
        for c in self.breaks:
            k = np.append(k, [c - 1e-6 * (k[-1] - k[0]), c])
        k = np.unique(k)
        keep = np.r_[True, np.diff(k) > 0.01 * (k[-1] - k[0])] | np.isin(k, np.r_[list(self.breaks), mass, k[-1]])
        for c in self.breaks:
            keep |= np.isclose(k, c - 1e-6 * (k[-1] - k[0]), rtol=0, atol=1e-9 * (k[-1] - k[0]))
        return k[keep]

    def grid(self, kn):
        if self.levels is not None:
            return np.tile(self.levels, (len(kn), 1))
        g = np.tile(np.linspace(self.b_lo, self.b_hi, LEVELS), (len(kn), 1))
        t = self.b0(kn)
        g[np.arange(len(kn)), np.abs(g - t[:, None]).argmin(1)] = t
        return g


# --------------------------------------------------------------------------- settings
def _base(cfg):
    return dict(prob=cfg["prob"], cluster=cfg["cluster"], extra=cfg["extra"])


def _ui(name, sign, unit, scale, placebo=()):
    def make():
        if name in ("cwbh_exhausted", "cwbh_weeks"):
            D = dr.load()
            prob = ds.DoseProblem(D["Q"], D["X"], D["A"], D["exhausted" if name == "cwbh_exhausted" else "weeks"], D["Z"], D["basis"], a_lo=D["a_lo"])
            base, weeks = dict(prob=prob, cluster=D["cluster"]), D["weeks"]
        elif name.startswith("upjohn"):
            if name == "upjohn_weeks":
                c = app.ui(argparse.Namespace(outcome="weeks"))
                base, weeks = dict(prob=c["prob"]), c["prob"].Y
            else:
                base = _base(dsf.upjohn_earn())
                from experiments.datasets.ui_upjohn import adapter as ad
                s = ad.load_dose()
                with np.errstate(divide="ignore"):
                    lq = np.log(s.Q)
                keep = (lq > np.quantile(lq, 0.01)) & (lq < np.quantile(lq, 0.99)) & np.isfinite(s.extras["outcomes"]["earn_post"])
                assert np.allclose(lq[keep], base["prob"].Q)
                weeks = s.extras["outcomes"]["weeks"][keep]
        else:
            from experiments.datasets.ui_cwbh import adapter as ad
            base = _base(dsf.cwbh_wa(name[len("cwbh_wa_"):]))
            s = ad.load_wa(name[len("cwbh_wa_"):])
            keep, _ = app._cwbh_sample(s, "main")
            assert np.allclose(np.log(s.Q)[keep], base["prob"].Q)
            weeks = s.extras["outcomes"]["weeks_paid"][keep]
        p = base["prob"]
        x = np.where(p.A < 1, p.A, np.maximum(np.exp(p.Q), 1.0))       # the formula's benefit / cap before the cap
        return dict(base, u=x, b0=lambda u: np.clip(u, p.a_lo, 1.0), breaks=(1.0,), weeks=weeks, sign=sign, unit=unit,
                    scale=scale, placebo=placebo, budget="UI dollars: predicted weeks x weekly benefit")
    return make


def _plain(make_cfg, sign, unit, scale=1.0, **kw):
    """By-dose settings whose configuration comes from dose_settings_figures."""
    def make():
        return dict(_base(make_cfg()), sign=sign, unit=unit, scale=scale, **kw)
    return make


def _taxi(outcome, sign, unit, placebo=()):
    def make():
        b = _base(dsf.taxi(outcome))
        return dict(b, u=b["prob"].Q, b0=lambda u: np.where(u >= 15, 0.25 * u, 3.0), breaks=(15.0,), sign=sign, unit=unit,
                    placebo=placebo, budget="the average suggested tip (a suggestion costs nothing)")
    return make


def _dsh(outcome, sign, unit, scale, placebo=(), linear=False):
    def make():
        from experiments.datasets.medicare_dsh import adapter as ad
        if outcome == "exit":
            c = dl.dsh_exit()
            s = ad.load_dose(outcome="exit")
            keep = np.ones(len(s.Q), bool)
            if len(c["prob"].Q) != len(s.Q):
                keep = np.isin(s.extras["unit_id"], ad.control_type().index.to_numpy())
        else:
            c, s = dsf.dsh(outcome), ad.load_dose(outcome=outcome)
            keep = np.isin(s.extras["unit_id"], ad.control_type().index.to_numpy())
        p, fn = c["prob"], s.feature_names
        assert np.allclose(s.Q[keep], p.Q)
        X = s.X[keep]
        w = np.exp(X[:, fn.index("log_cases_lag")]) * X[:, [i for i, f in enumerate(fn) if f in ("cmi", "case_mix", "casemix")][0]]
        cap = np.where(s.extras["capped_class"][keep] == 1, 12.0, np.inf)
        return dict(_base(c), u=p.Q, b0=lambda u: ad.formula(u, False, 1.0), breaks=(15.0, 20.2), cap=cap, w_cost=w, sign=sign, unit=unit,
                    scale=scale, placebo=placebo, linear=linear,
                    budget="add-on % x Medicare cases two years earlier x case mix; small hospitals keep their 12% cap")
    return make


def _lcff(outcome, sign, placebo=()):
    def make():
        from experiments.datasets.ca_lcff import adapter as ad
        c = dsf.lcff(outcome)
        s = ad.load_dose(outcome.split("_")[0])
        keep = np.isfinite(s.extras["df"][f"pct_met_{outcome.split('_')[0]}_2015"].to_numpy(float))
        p = c["prob"]
        assert np.allclose(s.Q[keep], p.Q)
        cap = s.extras["cap"][keep]
        u = np.minimum(p.Q, np.where(np.isfinite(cap), cap, 1.0))
        fy = s.extras["fy"][keep]
        r = np.ones(len(u))
        for y in np.unique(fy):
            m = (fy == y) & (u > 0.56)
            r[fy == y] = np.median(p.A[m] / (u[m] - 0.55))
        ada = s.extras["ada"][keep]
        return dict(_base(c), u=u, b0=lambda v: np.maximum(v - 0.55, 0.0), breaks=(0.55,), rate=r, w_cost=ada, w_y=ada, sign=sign,
                    unit="points", placebo=placebo, budget="grant per student x students; the mean outcome is per student")
    return make


def _applied(name, sign, unit, scale=1.0, outcome=None, weight=None, **kw):
    """Settings of dose_schedule_apply, by dose."""
    def make():
        c = app.DATASETS[name](argparse.Namespace(outcome=outcome, x="linear", seed=0))
        p, lev = c["prob"], c["levels"]
        lev = None if lev is None else np.sort(np.append(lev, p.basis.a_ref))
        out = dict(prob=p, cluster=c["cluster"], levels=lev, sign=sign, unit=unit, scale=scale, **kw)
        if weight is not None:
            out.update(weight(p))
        return out
    return make


def _adapter(name, sign, unit, scale=1.0, cluster="unit_id", weight=None, **kw):
    """Settings screened earlier with a generic loader: dose, reference and modifiers from the adapter; by dose."""
    def make():
        import importlib
        ad = importlib.import_module(f"experiments.datasets.{name}.adapter")
        s = ad.load_dose()
        e, fn = s.extras, list(s.feature_names)
        A = np.asarray(e["A"], float)
        ref = float(np.quantile(A, 0.5)) if e["a_ref"] is None else float(e["a_ref"])
        a_lo = min(ref, float(np.quantile(A, 0.002)))
        a_bar = float(np.quantile(A, 0.98))
        Z = s.X[:, [fn.index(c) for c in e["Z_names"]]].astype(float)
        ok = np.isfinite(s.Y) & np.isfinite(A) & np.isfinite(s.Q) & np.isfinite(s.X).all(1)
        prob = ds.DoseProblem(s.Q[ok], s.X[ok], A[ok], s.Y[ok], (Z - Z.mean(0))[ok], ds.DoseBasis(ref, a_bar, l=3, a_lo=a_lo), a_lo=a_lo)
        w = None if weight is None else np.nan_to_num(np.asarray(e[weight], float)[ok])
        return dict(prob=prob, cluster=None if cluster is None else e[cluster][ok], sign=sign, unit=unit, scale=scale, w_cost=w, w_y=w, **kw)
    return make


def _amount(p):
    return dict(w_cost=np.exp(p.X[:, 9]))          # log loan amount is the 10th covariate of dose_schedule_apply.lending


def _mips():
    c = dsf.mips()
    from experiments.scripts import mips_dose as md
    names = md.ad.design(md.ad.load())[1]
    j = [i for i, n in enumerate(names) if "allowed" in n or "charge" in n][0]
    return dict(_base(c), w_cost=np.exp(c["prob"].X[:, j]))


PP, LOG = "pp", "%"
SPECS = {
    "cwbh_exhausted": ("UI, four states: benefits exhausted", _ui("cwbh_exhausted", +1, PP, 100.0)),
    "cwbh_weeks": ("UI, four states: weeks paid", _ui("cwbh_weeks", +1, "weeks", 1.0)),
    "cwbh_wa_weeks_paid": ("UI, Washington: weeks paid", _ui("cwbh_wa_weeks_paid", +1, "weeks", 1.0)),
    "cwbh_wa_employed_q1_4": ("UI, Washington: employed within a year", _ui("cwbh_wa_employed_q1_4", -1, PP, 100.0, ("cwbh_wa_employed_pre",))),
    "cwbh_wa_wage90_q1_4": ("UI, Washington: job at 90%+ of the old wage", _ui("cwbh_wa_wage90_q1_4", -1, PP, 100.0, ("cwbh_wa_wage90_pre",))),
    "cwbh_wa_fulltime_q1_4": ("UI, Washington: a full quarter of work", _ui("cwbh_wa_fulltime_q1_4", -1, PP, 100.0, ("cwbh_wa_fulltime_pre",))),
    "upjohn_weeks": ("UI, WA and IL experiments: weeks paid", _ui("upjohn_weeks", +1, "weeks", 1.0)),
    "upjohn_earn": ("UI, WA and IL experiments: quarterly earnings after the claim", _ui("upjohn_earn", -1, "$", 1.0)),
    "taxi_tip": ("Taxi: tip", _taxi("tip", -1, "$", ("taxi_cmt_tip", "taxi_minutes"))),
    "dsh_log_cases": ("Medicare DSH: Medicare cases next year", _dsh("log_cases", -1, LOG, 100.0, ("dsh_gov", "dsh_forprofit"))),
    "dsh_exit": ("Medicare DSH: hospital gone in two years", _dsh("exit", +1, PP, 100.0, linear=True)),
    "lcff_ela": ("California school grant: % meeting English standard", _lcff("ela", -1, ("lcff_ela_2015",))),
    "lcff_math": ("California school grant: % meeting math standard", _lcff("math", -1, ("lcff_math_2015",))),
    "snf_readmit": ("Nursing homes, Medicare bonus: readmissions", _plain(lambda: dsf.snf("readmit"), +1, "pp", placebo=("snf_readmit_pre",),
                                                                         budget="the mean adjustment (% of Medicare payments)")),
    "snf_staff": ("Nursing homes, Medicare bonus: nurse hours", _plain(lambda: dsf.snf("staff"), -1, "hours", placebo=("snf_staff_pre",),
                                                                      budget="the mean adjustment (% of Medicare payments)")),
    "ccb_food_insecure": ("Canada Child Benefit: food insecure", _plain(lambda: dsf.ccb("food_insecure"), +1, PP, 100.0, placebo=("ccb_degree",),
                                                                       budget="benefit dollars")),
    "ccb_housing_need": ("Canada Child Benefit: core housing need", _plain(lambda: dsf.ccb("housing_need"), +1, PP, 100.0, placebo=("ccb_degree",),
                                                                          linear=True, budget="benefit dollars")),
    "chip_insured": ("CHIP premiums: child insured", _plain(lambda: dsf.chip("insured"), -1, PP, 100.0, budget="the mean premium")),
    "chip_public": ("CHIP premiums: child on public coverage", _plain(lambda: dsf.chip("public"), -1, PP, 100.0, budget="the mean premium")),
    "aca_insured": ("ACA premium credit: insured", lambda: _aca("insured")),
    "aca_marketplace": ("ACA premium credit: marketplace plan", lambda: _aca("marketplace")),
    "mips_present": ("MIPS, doctors' Medicare pay: still in the program", lambda: dict(
        _mips(), sign=-1, unit=PP, scale=100.0, budget="adjustment % x allowed charges")),
    "lending": ("Lending Club: loan charged off", _applied("lending", +1, PP, 100.0, weight=_amount, budget="interest rate x loan amount")),
    "erate": ("E-Rate discounts: dollars requested next year", _applied("erate", -1, LOG, 100.0, budget="the mean discount")),
    "esrd": ("Dialysis centers, Medicare cuts: quality score two years on", _applied("esrd", -1, "points", budget="the mean cut")),
    "ma": ("Medicare Advantage benchmarks: change in enrollment share", _applied("ma", -1, "pp", budget="the mean benchmark %")),
    "title1": ("Title I weights: school spending per pupil", _adapter("title1", -1, "$", cluster="leaid", budget="the mean weight per child")),
    "wage_index": ("Medicare wage-index boost: hospital wages", _adapter("medicare_wage_index", -1, LOG, 100.0, budget="the mean boost")),
    "ime": ("Medicare teaching add-on: Medicare cases", _adapter("medicare_ime", -1, LOG, 100.0, budget="the mean add-on")),
    "chapter70": ("Massachusetts school aid: % meeting English standard", _adapter("ma_chapter70", -1, "points", cluster="lea_id", weight="enr",
                                                                                 budget="aid per pupil x pupils")),
    "proposal_a": ("Michigan school aid: change in spending per pupil", _adapter("mi_proposal_a", -1, "$", cluster="district_id", weight="membership",
                                                                               budget="aid per pupil x pupils")),
    "cep_meals": ("Free school meals, Texas: lunch participation", _adapter("cep_meals", -1, PP, 100.0, cluster="ce_id", weight="enrollment",
                                                                          budget="free-claiming share x pupils")),
    "wc_injury": ("Workers' compensation, KY and MI: weeks of benefits", _adapter("wc_injury", +1, LOG, 100.0, cluster=None, budget="the mean weekly benefit")),
}
PLACEBOS = {
    "cwbh_wa_employed_pre": _ui("cwbh_wa_employed_pre", -1, PP, 100.0), "cwbh_wa_wage90_pre": _ui("cwbh_wa_wage90_pre", -1, PP, 100.0),
    "cwbh_wa_fulltime_pre": _ui("cwbh_wa_fulltime_pre", -1, PP, 100.0), "taxi_cmt_tip": _taxi("cmt_tip", -1, "$"),
    "taxi_minutes": _taxi("minutes", -1, "min"), "dsh_gov": _dsh("gov", -1, PP, 100.0), "dsh_forprofit": _dsh("forprofit", -1, PP, 100.0),
    "lcff_ela_2015": _lcff("ela_2015", -1), "lcff_math_2015": _lcff("math_2015", -1),
    "snf_readmit_pre": _plain(lambda: dsf.snf("readmit_pre"), +1, "pp"), "snf_staff_pre": _plain(lambda: dsf.snf("staff_pre"), -1, "hours"),
    "ccb_degree": _plain(lambda: dsf.ccb("degree"), -1, PP, 100.0),
}


def _aca(outcome):
    c = dsf.aca(outcome)
    return dict(_base(c), w_cost=np.exp(np.minimum(c["prob"].Q, np.log(10.0))), sign=-1, unit=PP, scale=100.0,
                budget="expected premium payment: % of income x income")


def load(name):
    if name in PLACEBOS:
        return Setting(label=name, **PLACEBOS[name]())
    label, make = SPECS[name]
    return Setting(label=label, **make())


# --------------------------------------------------------------------------- estimation
def neighbours(q, fits, e, r):
    """Support of evaluation units e at new doses: at least m fitting-fold units within a window in eta and dose (the
    local rule of dose_logit._local), and in addition at least m / 5 of them on each side of the new dose and on
    each side of the unit's eta (units at the dose itself count on both sides). Without the second part a dose inside a
    gap passes because of a mass at the edge of the gap (Texas meals: 3% is close to the many schools at 0%, and no
    school is between 0 and 64%), and the spline is arbitrary there. Counted on a grid of cells CELLS to a window
    half-width; doses that many units share are kept apart from their neighbours by exact ranks. Below SMALL
    fitting-fold units: SMALL_RULE."""
    _, eta, _, fi = fits[r]
    f = np.where(fi & q.in_range)[0]
    rule = dl.LOCAL if len(f) >= SMALL else SMALL_RULE
    lo, hi = np.quantile(q.A[f], [0.01, 0.99])
    se, sa = rule["eta_sd"] * eta[f].std(), rule["dose_range"] * (hi - lo)
    doses = np.sort(q.A[f])
    cuts = np.unique(doses[:: max(1, len(doses) // 2000)])             # dose cells: up to 2,000 ranks of the observed doses
    cuts = np.unique(np.r_[doses[0], cuts, doses[-1]])
    x = eta[f] / se
    c = 1.0 / CELLS
    x0 = x.min() - 2
    nx, ny = int((x.max() + 2 - x0) / c) + 2, len(cuts)
    H = np.bincount(((x - x0) / c).astype(int) * ny + np.searchsorted(cuts, q.A[f], side="right") - 1, minlength=nx * ny).reshape(nx, ny)
    C = np.pad(H.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ex = (eta[e] / se - x0) / c
    tiny = 1e-9 * (hi - lo)

    def near(a, i=slice(None)):
        mid = np.clip(np.floor(ex[i]).astype(int), 0, nx - 1)
        el, eh = np.clip(mid - CELLS, 0, nx), np.clip(mid + CELLS + 1, 0, nx)
        al, ah = np.searchsorted(cuts, a - sa - tiny, side="left"), np.searchsorted(cuts, a + sa + tiny, side="right")
        below, above = np.searchsorted(cuts, a + tiny, side="right"), np.searchsorted(cuts, a - tiny, side="left")

        def count(x1, x2, y1, y2):
            return C[x2, y2] - C[x1, y2] - C[x2, y1] + C[x1, y1]
        part = rule["m"] / 5
        return ((count(el, eh, al, ah) >= rule["m"]) & (count(el, eh, al, below) >= part) & (count(el, eh, above, ah) >= part)
                & (count(el, mid + 1, al, ah) >= part) & (count(mid, eh, al, ah) >= part))
    return near


def half_fits(S, idx, seed):
    """As dose_reshape.half_fits: per rotation the evaluation units and the fits."""
    p = S.prob
    X, Z = p.X[idx], p.Z[idx]
    X, Z = X[:, X.std(0) > 0], Z[:, Z.std(0) > 0]
    ex = None if S.extra is None else S.extra[idx]
    q = ds.DoseProblem(p.Q[idx], X, p.A[idx], p.Y[idx], Z, p.basis, a_lo=p.a_lo)
    cl = S.cluster[idx]
    fits, _, _ = dsf.fits_for(q, cl, ex, seed=seed, link="logit" if S.binary else "identity", extra_se=False)
    fw = None
    if S.weeks is not None:
        qw = ds.DoseProblem(q.Q, X, q.A, S.weeks[idx], Z, p.basis, a_lo=p.a_lo)
        fw, _, _ = dsf.fits_for(qw, cl, ex, seed=seed, extra_se=False)
    rng, out = np.random.default_rng(seed), []
    for r in range(3):
        fit, eta, ev, _ = fits[r]
        e = np.where(ev & q.in_range)[0]
        if len(e) > MAX_EVAL:
            e = np.sort(rng.choice(e, MAX_EVAL, replace=False))
        near = neighbours(q, fits, e, r)
        g = idx[e]
        R = dict(g=g, u=S.u[g], A=q.A[e], eta=eta[e], X=X[e], Z=Z[e], ex=None if ex is None else ex[e], near=near, ok0=near(q.A[e]),
                 fit=fit, wy=S.w_y[g] / S.w_y[g].mean(), wc=S.w_cost[g] / S.w_cost[g].mean(),
                 table=np.arange(len(e)) if len(e) <= MAX_TABLE else np.sort(rng.choice(len(e), MAX_TABLE, replace=False)))
        if fw is not None:
            R.update(fw=fw[r][0], weeks=S.weeks[g], g0=ds.gain(fw[r][0], eta[e], Z[e], q.A[e], p.basis.a_ref))
        out.append(R)
    return out


def respond(S, R, b, i=slice(None)):
    """Predicted changes for units i of one rotation at curve values b: (signed loss, spending, supported)."""
    a = S.dose(b, R["g"][i])
    ok = R["near"](a, i) & R["ok0"][i]
    ex = None if R["ex"] is None else R["ex"][i]
    dy = ds.effect(R["fit"], R["eta"][i], R["X"][i], R["Z"][i], a, R["A"][i], S.prob.basis.a_ref, ex)[0]
    dy = np.where(ok, S.sign * S.scale * dy, 0.0) * R["wy"][i]
    if "fw" in R:
        dw = np.where(ok, ds.gain(R["fw"], R["eta"][i], R["Z"][i], a, S.prob.basis.a_ref) - R["g0"][i], 0.0)
        dc = np.maximum(R["weeks"][i] + dw, 0.0) * a - R["weeks"][i] * R["A"][i]
    else:
        dc = a - R["A"][i]
    return dy, dc * R["wc"][i], ok


def spending(R):
    """Scale of today's spending: the mean of |w a| (x weeks)."""
    return float(np.mean(np.abs(R["wc"] * R["A"] * (R["weeks"] if "fw" in R else 1.0))))


def tables(S, half, kn, grid):
    """(loss, spending, supported share) per segment and pair of heights; see dose_reshape.tables."""
    n_seg, G = len(kn) - 1, grid.shape[1]
    T = np.zeros((3, n_seg, G, G))
    for R in half:
        tab = R["table"]
        u = R["u"][tab]
        seg = np.clip(np.searchsorted(kn, u, side="right") - 1, 0, n_seg - 1)
        fine = grid[0] if S.levels is not None else np.linspace(S.b_lo, S.b_hi, 41)
        for s in range(n_seg):
            i = tab[seg == s]
            if not len(i):
                T[2, s] += 1.0 / len(half)
                continue
            t = np.clip((R["u"][i] - kn[s]) / (kn[s + 1] - kn[s]), 0, 1)
            F = np.array([respond(S, R, np.full(len(i), b), i) for b in fine], float)            # (fine, 3, n_s)
            b = grid[s][:, None, None] * (1 - t) + grid[s + 1][None, :, None] * t                 # (G, G, n_s)
            j = np.clip(np.searchsorted(fine, b, side="right") - 1, 0, len(fine) - 2)
            w = np.clip((b - fine[j]) / (fine[j + 1] - fine[j]), 0, 1)
            col = np.arange(len(i))
            for o, m in enumerate((len(tab), len(tab), max(R["ok0"][i].sum(), 1))):
                T[o, s] += (((1 - w) * F[j, o, col] + w * F[j + 1, o, col]).sum(-1)) / m / len(half)
    return T


def choose(S, half, kn):
    """{"same": best curve at today's spending, "any": best curve at any spending}, both nondecreasing and inside the data."""
    grid = S.grid(kn)
    T = tables(S, half, kn, grid)
    j = np.abs(grid - S.b0(kn)[:, None]).argmin(1)
    ok = T[2] >= MIN_SUPPORT
    ok[np.arange(len(kn) - 1), j[:-1], j[1:]] = True
    loss = np.where(ok, T[0], np.inf)
    now = np.mean([spending(R) for R in half])
    h = dr.choose(loss, T[1], grid, 0.0, (TOL if S.levels is None else TOL_STEPS) * now)
    return {"same": S.b0(kn) if h is None else h, "any": dr.best_curve(loss, T[1], grid, 0.0)[0]}


COLUMNS = ("outcome", "spending", "supported", "raised", "cut", "supported_moved")


def evaluate(S, half, kn, h):
    """Mean change in the outcome (its own sign), in spending (share of today's), and shares, over the rotations."""
    out = []
    for R in half:
        b = np.interp(R["u"], kn, h)
        dy, dc, ok = respond(S, R, b)
        move = (S.dose(b, R["g"]) - R["A"]) / (S.hi - S.lo)
        m = np.abs(move) > 0.005
        out.append([S.sign * dy.mean(), dc.mean() / spending(R), ok.mean(), (move > 0.005).mean(), (move < -0.005).mean(),
                    ok[m].mean() if m.any() else 1.0])
    return np.mean(out, 0).tolist()


def sides(S, P, rng):
    """One random half per cluster for the setting and, independently, for each of its placebos."""
    return [rng.integers(0, 2, x.cluster.max() + 1)[x.cluster] for x in [S] + P]


def sample(S, rng, boot):
    """Row numbers of one split: all rows, or a bootstrap draw of clusters, or a random subset of clusters if larger than MAXN."""
    n, m = len(S.u), S.cluster.max() + 1
    order = np.argsort(S.cluster, kind="stable")
    start = np.searchsorted(S.cluster[order], np.arange(m + 1))
    take = m if n <= MAXN else int(m * MAXN / n)
    if not boot and take == m:
        return np.arange(n)
    pick = rng.integers(0, m, take) if boot else rng.choice(m, take, replace=False)
    size = start[pick + 1] - start[pick]
    return order[np.repeat(start[pick] - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum())]


def one_split(S, P, kn, seed, boot=False):
    """Choose on each half, evaluate on the other; the curves are also evaluated on the placebos."""
    rng = np.random.default_rng(seed + 5000 * boot)
    idx = [sample(x, rng, boot) for x in [S] + P]
    side = sides(S, P, rng)
    halves = [[half_fits(x, i[sd[i] == s], seed) for s in (0, 1)] for x, i, sd in zip([S] + P, idx, side)]
    out = {"same": [], "any": []}
    for a, b in ((0, 1), (1, 0)):
        for rule, h in choose(S, halves[0][a], kn).items():
            out[rule].append(dict(h=h.tolist(), own=evaluate(S, halves[0][a], kn, h), other=evaluate(S, halves[0][b], kn, h),
                                  placebo=[evaluate(x, hv[b], kn, h)[0] for x, hv in zip(P, halves[1:])]))
    return out


def run(name, splits, boot, first, tag, pool):
    S = load(name)
    P = [load(k) for k in S.placebo]
    kn = S.knots()
    ok = S.prob.in_range
    sd = [float(np.sqrt(np.average((x.prob.Y[x.prob.in_range] - np.average(x.prob.Y[x.prob.in_range], weights=x.w_y[x.prob.in_range])) ** 2,
                                   weights=x.w_y[x.prob.in_range]))) * x.scale for x in [S] + P]
    rec = dict(name=name, label=S.label, unit=S.unit, sign=S.sign, scale=S.scale, n=int(ok.sum()), clusters=int(len(np.unique(S.cluster[ok]))), knots=kn.tolist(),
               today=S.b0(kn).tolist(), by="dose" if S.b0(kn) is kn or np.allclose(S.b0(kn), kn) and S.u is S.prob.A else "score",
               mean=float(np.average(S.prob.Y[ok], weights=S.w_y[ok])) * S.scale, sd=sd[0], placebos=list(S.placebo), placebo_sd=sd[1:],
               model="logit" if S.binary else "linear", budget=S.budget, misfit=S.misfit, columns=COLUMNS,
               subsampled=bool(len(S.u) > MAXN))
    print({k: v for k, v in rec.items() if k not in ("knots", "today")}, flush=True)
    rec["splits"] = [one_split(S, P, kn, s) for s in range(first, first + splits)]
    rec["boot"] = [one_split(S, P, kn, s, boot=True) for s in range(first, first + boot)]
    if pool:
        full = half_fits(S, sample(S, np.random.default_rng(0), False), 0)
        rec["pooled"] = {rule: dict(h=h.tolist(), own=evaluate(S, full, kn, h)) for rule, h in choose(S, full, kn).items()}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(OUT / f"part_{name}_{tag}.json", "w"), default=float)
    for rule in ("same", "any"):
        for part in ("splits", "boot"):
            if rec[part]:
                print(part, rule, "own", np.round(np.mean([[x["own"] for x in s[rule]] for s in rec[part]], (0, 1)), 4).tolist(), "other",
                      np.round(np.mean([[x["other"] for x in s[rule]] for s in rec[part]], (0, 1)), 4).tolist(), "placebo",
                      np.round(np.mean([[x["placebo"] for x in s[rule]] for s in rec[part]], (0, 1)), 4).tolist(), flush=True)
    return rec


# --------------------------------------------------------------------------- results
def merge():
    """Join the part files into <name>.json, one file per setting; returns {name: record} in the order of SPECS."""
    out = {}
    for name in SPECS:
        parts = [json.load(open(f)) for f in sorted(OUT.glob(f"part_{name}_*.json")) if not f.stem.endswith("_smoke")]
        if parts:
            rec = parts[0]
            for r in parts[1:]:
                assert np.allclose(r["knots"], rec["knots"]), name
                rec["splits"] += r["splits"]
                rec["boot"] += r["boot"]
                if "pooled" in r:
                    rec["pooled"] = r["pooled"]
            json.dump(rec, open(OUT / f"{name}.json", "w"), default=float)
        elif (OUT / f"{name}.json").exists():
            rec = json.load(open(OUT / f"{name}.json"))
        else:
            continue
        out[name] = rec
    return out


def numbers(rec, rule):
    """Change on the half not used to choose the curve, its 95% interval, and the same for the placebos."""
    def mean(part, key):
        return np.array([np.mean([x[key] for x in s[rule]], 0) for s in rec[part]])
    o, b = mean("splits", "other"), mean("boot", "other")
    sd = b[:, 0].std(ddof=1)
    out = dict(change=o[:, 0].mean(), sd=sd, lo=o[:, 0].mean() - 1.96 * sd, hi=o[:, 0].mean() + 1.96 * sd, own=mean("splits", "own")[:, 0].mean(),
               spending=o[:, 1].mean(), raised=o[:, 3].mean(), cut=o[:, 4].mean(), supported=o[:, 2].mean(), supported_moved=o[:, 5].mean(),
               stuck=float(np.mean([[x["other"][3] + x["other"][4] < 0.01 for x in s[rule]] for s in rec["splits"]])))
    if rec["placebos"]:
        p, pb = mean("splits", "placebo").mean(0), mean("boot", "placebo").std(0, ddof=1)
        out["placebo"] = [(k, a, a - 1.96 * c, a + 1.96 * c) for k, a, c in zip(rec["placebos"], p, pb)]
    return out


LEAKS = {"upjohn_earn": "not credible: the same model finds a gain of this kind in earnings before the claim (log, 2026-12-06)"}


def verdict(rec, r):
    """Better: the interval excludes zero on the good side. Placebo: a placebo interval excludes zero too, or its size in
    its own standard deviations is at least half the effect's. LEAKS: an earlier placebo check failed. An interval wider than
    the outcome's own standard deviation on each side means that some fits are wild."""
    if rec["name"] in LEAKS:
        return LEAKS[rec["name"]]
    if 1.96 * r["sd"] > rec["sd"]:
        return "no answer: some fits are wild"
    if r["stuck"] > 0.5:
        return "no other curve fits the budget and the data"
    s = rec["sign"]
    if not (s * r["lo"] < 0 and s * r["hi"] < 0):
        return "worse" if s * r["lo"] > 0 and s * r["hi"] > 0 else "no clear gain"
    bad = [k for (k, a, lo, hi), sd in zip(r.get("placebo", []), rec["placebo_sd"]) if lo * hi > 0 or abs(a) / sd >= 0.5 * abs(r["change"]) / rec["sd"]]
    return "better, but the placebo moves too" if bad else "better" if rec["placebos"] else "better (no placebo available)"


def summary(recs):
    row = lambda *c: "| " + " | ".join(str(x) for x in c) + " |"
    num = lambda v, u: f"{v:+.2f}" if abs(v) < 100 else f"{v:+,.0f}"
    ci = lambda a, lo, hi, u="": f"{num(a, u)} ({num(lo, u)} to {num(hi, u)})"
    t = ["# Budget-neutral, monotone reshaping in every dose setting (generated by `dose_reshape_all.py --merge`)", "",
         "Best nondecreasing curve inside the data, chosen on half of the clusters and evaluated on the other half; rough 95% intervals",
         "(1.96 bootstrap sd). \"Aim\" is the direction that counts as better. \"sd\" is the outcome's standard deviation.", "",
         "## At today's spending", "",
         row("Setting", "Aim", "Units", "Mean (sd)", "Change", "On the half that chose it", "Largest gain the interval allows", "Raised / cut", "Placebo", "Result"), row(*["---"] * 10)]
    for k, rec in recs.items():
        r = numbers(rec, "same")
        most = max(-rec["sign"] * r["lo"], -rec["sign"] * r["hi"], 0.0)
        t.append(row(rec["label"], "lower" if rec["sign"] > 0 else "higher", f"{rec['n']:,}", f"{rec['mean']:.4g} ({rec['sd']:.3g}) {rec['unit']}",
                     ci(r["change"], r["lo"], r["hi"]), num(r["own"], ""), f"{most:,.3g} ({most / rec['sd']:.3f} sd)",
                     f"{100 * r['raised']:.0f}% / {100 * r['cut']:.0f}%", "; ".join(f"{p[0].split('_', 1)[1]} {ci(*p[1:])}" for p in r.get("placebo", [])) or "none", verdict(rec, r)))
    t += ["", "## With spending free", "", row("Setting", "Aim", "Change", "Spending", "Raised / cut", "Placebo"), row(*["---"] * 6)]
    for k, rec in recs.items():
        r = numbers(rec, "any")
        t.append(row(rec["label"], "lower" if rec["sign"] > 0 else "higher", ci(r["change"], r["lo"], r["hi"]), f"{100 * r['spending']:+.0f}%",
                     f"{100 * r['raised']:.0f}% / {100 * r['cut']:.0f}%",
                     "; ".join(f"{p[0].split('_', 1)[1]} {ci(*p[1:])}" for p in r.get("placebo", [])) or "none"))
    t += ["", "## What is held fixed", "", row("Setting", "Curve drawn on", "Model", "\"Same spending\" means", "Splits / draws", "Random subset per split"), row(*["---"] * 6)]
    for k, rec in recs.items():
        t.append(row(rec["label"], "the score" if rec["by"] == "score" else "today's dose", rec["model"], rec["budget"],
                     f"{len(rec['splits'])} / {len(rec['boot'])}", "yes" if rec["subsampled"] else "no"))
    (OUT / "RESHAPE_SUMMARY.md").write_text("\n".join(t) + "\n")
    return t


def figures(recs):
    """forest: gains in standard deviations of the outcome, with the placebos; curves: today's and the chosen schedules."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context(dsf.RC):
        n = len(recs)
        fig, ax = plt.subplots(figsize=(7.6, 0.3 * n + 1.2))
        lim = 0.3
        for i, (k, rec) in enumerate(recs.items()):
            r = numbers(rec, "same")
            c = -rec["sign"] / rec["sd"]
            if abs(c) * 1.96 * r["sd"] > 1:
                ax.text(0.01, -i, "some fits are wild: no answer", fontsize=7.5, va="center")
                continue
            ax.errorbar(c * r["change"], -i, xerr=abs(c) * 1.96 * r["sd"], color=dsf.BLUE, marker="o", ms=5, capsize=2.5, lw=1.2, label="outcome" if i == 0 else None)
            if k in LEAKS:
                ax.text(c * r["change"] + abs(c) * 1.96 * r["sd"] + 0.01, -i, "fails a placebo check", fontsize=7.5, va="center")
            for side in (-1, 1):
                if side * c * r["change"] + abs(c) * 1.96 * r["sd"] > lim:
                    ax.plot(side * lim, -i, marker=">" if side > 0 else "<", ms=5, color=dsf.BLUE, clip_on=False)
            for j, (p, sd) in enumerate(zip(r.get("placebo", []), rec["placebo_sd"])):
                ax.errorbar(-rec["sign"] * p[1] / sd, -i - 0.28 - 0.18 * j, xerr=(p[3] - p[2]) / 2 / sd, color=dsf.ORANGE, marker="^", ms=4, capsize=2, lw=0.9,
                            label="placebo" if not any(x.get_label() == "placebo" for x in ax.containers) else None)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(yticks=-np.arange(n), ylim=(-n + 0.2, 0.7), xlim=(-lim, lim))
        ax.set_xlabel("gain at today's spending, in sd of the outcome (right is better)", fontsize=9)
        ax.set_yticklabels([rec["label"] for rec in recs.values()], fontsize=8.5)
        ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"reshape_all_gains.{ext}", dpi=200)
        plt.close(fig)
        cols = 5
        rows = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(2.35 * cols, 2.05 * rows), squeeze=False)
        for a in axs.flat[n:]:
            a.axis("off")
        for a, (k, rec) in zip(axs.flat, recs.items()):
            kn = np.array(rec["knots"])
            a.plot(kn, rec["today"], color="black", lw=1.4, label="today")
            a.plot(kn, rec["pooled"]["same"]["h"], color=dsf.BLUE, lw=1.4, label="best, same spending")
            a.plot(kn, rec["pooled"]["any"]["h"], color=dsf.ORANGE, lw=1.1, ls="--", label="best, any spending")
            a.set_title("\n".join(dsf.textwrap.wrap(rec["label"].replace("$", "\\$"), 30)), fontsize=8)
            a.tick_params(labelsize=7)
            a.set_xlabel("score" if rec["by"] == "score" else "today's dose", fontsize=7.5)
        fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", fontsize=9)
        fig.supylabel("dose (school grant: share above the line)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / rows))
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"reshape_all_curves.{ext}", dpi=170)
        plt.close(fig)


def main():
    import sys
    if "--merge" in sys.argv:
        recs = merge()
        print("\n".join(summary(recs)))
        return figures(recs)
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=sorted(SPECS))
    p.add_argument("--splits", type=int, default=0)
    p.add_argument("--boot", type=int, default=0)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--tag", default="a")
    p.add_argument("--pooled", action="store_true")
    a = p.parse_args()
    run(a.name, a.splits, a.boot, a.first, a.tag, a.pooled)


if __name__ == "__main__":
    main()
