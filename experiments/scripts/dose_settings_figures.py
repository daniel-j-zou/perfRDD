"""Figures for the dose-schedule settings tried in the data round of 2026-12-05/06 (Claude, 2026-12-06).

Requested by the author (2026-12-06): "try exhaustion as Y for UI. Also give me figures for every
setting you try, I want utility and the estimation of alpha, and in the photos include Y, X, Q, eta".

One figure per setting and outcome. Binary outcomes, linear probability fits, shown in percentage
points. Panels:

  A. alpha_hat(eta, a) + (a - a_ref) mean(Z'tau_hat): the effect of dose a against the reference
     dose, for units with latent part eta, at three doses. Lines average the three role rotations,
     bands span them. Solid where eta lies inside the 2.5-97.5% eta range of the units given a dose
     near a; dashed outside (extrapolation).
  B. The same surface against the dose, at the quartiles of eta.
  C. Utility: the change in the mean outcome when today's schedule is replaced by a member of a
     one-parameter family, averaged over each rotation's evaluation fold (band: rotations), among
     the units whose new and current doses are both supported at their eta (from 2026-12-07; before,
     the new dose only). Grey, right axis: that share.
  D. (UI only) the budget-neutral family: cap kappa, rate set so that predicted UI dollars paid
     (weeks paid x weekly benefit, with the weeks response from the weeks-paid fit) stay at today's.

A box under the panels defines Y, A, Q, X, eta, Z and the family. Where the setting's screen used
a spline in Q as extra baseline columns ("q_spline"), the figures do too: the dose effect then
comes only from differences between schedules at the same score.

    python -m experiments.scripts.dose_settings_figures cwbh_exhausted aca_insured chip_insured ...

Figures (PNG and PDF) and the plotted numbers (JSON) go to
experiments/datasets/simulations/dose_schedule/settings/.
"""
from __future__ import annotations

import argparse
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.methods import dose_schedule as ds  # noqa: E402
from experiments.scripts import dose_schedule_apply as app  # noqa: E402
from experiments.scripts.dose_schedule_figures import FIG as FIG0  # noqa: E402
from experiments.scripts.dose_schedule_redesign import solve_budget  # noqa: E402

FIG = FIG0 / "settings"
BLUE, ORANGE, GREEN = "#1f5f9e", "#d95f02", "#1b9e77"
DOSE_COLORS = [BLUE, ORANGE, GREEN]
ETA_COLORS = ["#3d3c38", "#7a7873", "#b4b2ab"]
GREY = "#8a8984"
RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "pdf.fonttype": 42, "font.size": 10.5,
      "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
      "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
      "axes.unicode_minus": False}


# --------------------------------------------------------------------------- estimation
def fits_for(prob, cluster, extra=None, seed=0, link="identity", extra_se=True):
    """Per rotation: (fit, eta, evaluation mask, fit mask), as in ds.estimate. link="logit": a binary
    outcome fitted with the logit of the GLM note (see dose_logit.py)."""
    fold = ds.make_folds(len(prob.Y), seed, cluster)
    n_fit = (prob.in_range & (fold == 1)).sum()
    K, k = max(3, int(round(n_fit ** 0.2))), max(3, int(round(n_fit ** (1 / 7))))
    out = []
    for r0, r1, r2 in ds.ROTATIONS:
        _, eta, _ = ds.first_stage(prob.Q, prob.X, fold == r0)
        out.append((ds.outcome_fit(prob, eta, fold == r1, K, k, extra_cols=extra, link=link, extra_se=extra_se), eta, fold == r2, fold == r1))
    return out, K, k


def surface(prob, fits, e, a):
    """(3, len) array: f_hat(e, a) + (a - a_ref) mean(Z'tau_hat) for each rotation."""
    a_ref = prob.basis.a_ref
    out = []
    for fit, eta, ev, _ in fits:
        m = ev & prob.in_range
        zbar = float(np.mean(prob.Z[m] @ fit.tau)) if prob.Z.shape[1] else 0.0
        out.append(fit.f(e, a) + (np.asarray(a, float) - a_ref) * zbar)
    return np.array(out)


def supported(eta_fit, A_fit, eta_eval, a_new, n_cells=20, probs=(0.025, 0.975)):
    """Per unit: is the new dose in a dose cell whose fit-fold units have eta ranges covering the
    unit's eta (the unit-level version of ds.support_share)."""
    edges = np.unique(np.quantile(A_fit, np.linspace(0, 1, n_cells + 1)))
    lo, hi = np.full(len(edges) - 1, np.nan), np.full(len(edges) - 1, np.nan)
    cell = np.clip(np.searchsorted(edges, A_fit, side="right") - 1, 0, len(edges) - 2)
    for j in range(len(edges) - 1):
        m = cell == j
        if m.sum() >= 30:
            lo[j], hi[j] = np.quantile(eta_fit[m], probs)
    cn = np.clip(np.searchsorted(edges, a_new, side="right") - 1, 0, len(edges) - 2)
    return (eta_eval >= lo[cn]) & (eta_eval <= hi[cn])


SUPPORT_RULE = "both"     # "both" (from 2026-12-07): today's and the new dose supported; "new": the new dose only


def utility(prob, fits, dose_fn, thetas):
    """Change in the mean outcome from today's doses to dose_fn(theta, idx), per rotation, among the
    evaluation units whose new dose and today's dose are both supported at their eta (elsewhere the
    fitted surface is an extrapolation and can be wild); also the supported share and the all-unit
    mean (for the record). Figures made before 2026-12-07 checked the new dose only (SUPPORT_RULE
    "new"); in Medicare DSH that let a few hospitals with an extrapolated gain at today's dose into
    the theta = 0 mean (rotation mean +526 log points instead of -0.08)."""
    a_ref = prob.basis.a_ref
    vals, sup, allm = (np.full((3, len(thetas)), np.nan) for _ in range(3))
    for r, (fit, eta, ev, fi) in enumerate(fits):
        e = np.where(ev & prob.in_range)[0]
        f = np.where(fi & prob.in_range)[0]
        g0 = ds.gain(fit, eta[e], prob.Z[e], prob.A[e], a_ref)
        ok0 = supported(eta[f], prob.A[f], eta[e], prob.A[e]) if SUPPORT_RULE == "both" else True
        for j, th in enumerate(thetas):
            a1 = dose_fn(th, e)
            dg = ds.gain(fit, eta[e], prob.Z[e], a1, a_ref) - g0
            ok = supported(eta[f], prob.A[f], eta[e], a1) & ok0
            vals[r, j], sup[r, j], allm[r, j] = np.mean(dg[ok]), ok.mean(), np.mean(dg)
    return vals, sup, allm


# --------------------------------------------------------------------------- settings
def q_spline(prob):
    lo, hi = np.quantile(prob.Q[prob.in_range], [0.005, 0.995])
    return ds.bspline(prob.Q, lo, hi, 8)[:, 1:]


def cwbh_exhausted():
    from experiments.datasets.ui_cwbh import adapter as ad
    cfg = app.cwbh(argparse.Namespace(x="linear", outcome="exhausted", seed=0))
    prob, cluster = cfg["prob"], cfg["cluster"]
    floor = prob.a_lo
    # weeks paid for the same claims, for the budget of panel D
    s = ad.load_dose(outcome="exhausted")
    keep, _ = app._cwbh_sample(s, "main")
    d = ad.dose_frame()
    d = d[np.isfinite(d.exhausted)].reset_index(drop=True)
    assert len(d) == len(s.Q) and np.allclose((d.s / d.s_cap).to_numpy(), s.Q)
    weeks = d.weeks_paid.to_numpy(float)[keep]
    prob_w = ds.DoseProblem(prob.Q, prob.X, prob.A, weeks, prob.Z, prob.basis, a_lo=prob.a_lo)
    x = np.exp(prob.Q)

    def budget_neutral(fits):
        fits_w, _, _ = fits_for(prob_w, cluster)
        kappas = np.round(np.arange(0.84, 1.001, 0.02), 3)   # below ~0.84 no rate spends the budget
        U, sup, th = (np.full((3, len(kappas)), np.nan) for _ in range(3))
        for r in range(3):
            fit_e, eta, ev, fi = fits[r]
            fit_w = fits_w[r][0]
            assert np.allclose(fits_w[r][1], eta)
            idx = np.where(ev & prob.in_range)[0]
            fidx = np.where(fi & prob.in_range)[0]
            A0 = np.clip(x[idx], floor, 1.0)
            gw0 = ds.gain(fit_w, eta[idx], prob.Z[idx], A0, 1.0)
            ge0 = ds.gain(fit_e, eta[idx], prob.Z[idx], A0, 1.0)
            w0 = weeks[idx]
            cost0 = np.mean(w0 * A0)
            for j, kap in enumerate(kappas):
                def cost(t):          # weeks response where the new dose is supported, today's weeks elsewhere
                    a1 = np.clip(t * x[idx], floor, kap)
                    ok = supported(eta[fidx], prob.A[fidx], eta[idx], a1)
                    return np.mean((w0 + ok * (ds.gain(fit_w, eta[idx], prob.Z[idx], a1, 1.0) - gw0)) * a1)
                t = solve_budget(cost, cost0, 0.5, 3.0)
                if np.isnan(t):
                    continue
                a1 = np.clip(t * x[idx], floor, kap)
                ok = supported(eta[fidx], prob.A[fidx], eta[idx], a1)
                th[r, j] = t
                U[r, j] = np.mean((ds.gain(fit_e, eta[idx], prob.Z[idx], a1, 1.0) - ge0)[ok])
                sup[r, j] = ok.mean()
        labels = [f"{k:.2f}\n$\\times${t:.2f}" if np.isfinite(t) else f"{k:.2f}" for k, t in zip(kappas, np.nanmean(th, 0))]
        return dict(thetas=kappas, vals=U, sup=sup, theta0=1.0, ticklabels=labels, budget_param=np.nanmean(th, 0).tolist(),
                    xlabel="cap $\\kappa$ / today's cap, and the rate multiplier\nthat keeps predicted UI dollars at today's",
                    title="D. Utility, budget-neutral")

    return dict(
        title="UI benefits (CWBH: LA, ID, MO, NM claims, 1976-83): Y = exhausted tier-1 benefits",
        prob=prob, cluster=cluster, extra=None, band=lambda a: 0.05 * (prob.A.max() - prob.A.min()),
        doses=[0.45, 0.6, 0.75], dose_fmt=lambda a: f"$a$ = {a:.0%} of the cap", a_grid=np.round(np.arange(0.3, 1.0001, 0.025), 3),
        dose_xlabel="dose $a$ = weekly benefit / cap", ylab="exhaustion vs. the cap (pp)", scale=100.0,
        families=[dict(fn=lambda th, e: np.clip(th * x[e], floor, 1.0), thetas=np.linspace(0.6, 1.0, 9), theta0=1.0,
                       xlabel="replacement rate $\\theta$ / today's (cap fixed)", title="C. Utility, no budget")],
        budget=budget_neutral,
        defs=[("Y", "1 if the claimant drew the whole tier-1 entitlement (tier-1 benefits paid $\\geq$ entitlement $-$ \\$1); mean "),
              ("A", "weekly benefit / state maximum $=\\min(e^Q, 1)$ (the schedule of the claim's state and period); reference $a = 1$ (the cap)"),
              ("Q", "log(high-quarter earnings / the earnings at which the cap starts to bind)"),
              ("X", "age, age$^2$, education, dependents, household size, sex, race, expects recall, base-period / high-quarter earnings, "
                    "weeks worked, industry, state $\\times$ quarter-of-claim cells"),
              ("\\eta", "$Q - X'\\hat\\gamma$: earnings relative to claimants with the same $X$ (latent ability)"),
              ("Z", "age, sex, education, state (modify the linear dose term)"),
              ("U", "C: every replacement rate scaled by $\\theta$; D: lower cap $\\kappa$ with a higher rate, same predicted UI dollars. "
                    "Part of the effect is mechanical: entitlement $=\\min(26\\times$WBA, a share of base-period earnings), so a lower "
                    "benefit lengthens potential weeks for many claimants")])


def chip(outcome):
    from experiments.scripts import chip_dose as cd
    d, prob, region = cd.setup(outcome)
    a_bar = prob.basis.a_bar
    A = prob.A
    ylab = {"insured": "insured vs. no premium (pp)", "public": "public coverage vs. no premium (pp)"}[outcome]
    ydef = {"insured": "1 if the child has any health coverage (ACS HICOV); mean ",
            "public": "1 if the child has Medicaid, CHIP or other means-tested coverage (ACS HINS4); mean "}[outcome]
    return dict(
        title=f"CHIP / Medicaid premiums for children (ACS 2015-19, 51 state schedules): Y = {'child insured' if outcome == 'insured' else 'public coverage'}",
        prob=prob, cluster=d.hh.to_numpy(), extra=q_spline(prob), band=lambda a: max(2.0, 0.1 * a),
        doses=[11.0, 20.0, 40.0], dose_fmt=lambda a: f"\\${a:g} a month", a_grid=np.linspace(0.0, a_bar, 31),
        dose_xlabel="dose $a$ = monthly family premium (\\$)", ylab=ylab, scale=100.0,
        families=[dict(fn=lambda th, e: np.clip(th * A[e], 0.0, a_bar), thetas=np.linspace(0.0, 1.5, 13), theta0=1.0,
                       xlabel="every premium scaled by $\\theta$ (0: no premiums)", title="C. Utility")],
        defs=[("Y", ydef),
              ("A", "monthly family premium for the child's Medicaid/CHIP at the family's income, state and year (KFF tables; "
                    "step between 151, 201, 251, 301% of poverty; \\$0 below 151% and in the 21 states without premiums); reference \\$0"),
              ("Q", "log(family income / poverty line)"),
              ("X", "child's age, sex, race and ethnicity, citizenship; householder's education, employment, hours, sex, age; "
                    "family size, number of children; state and year indicators; plus a spline in $Q$ (the effect comes from "
                    "comparing states' schedules at the same income)"),
              ("\\eta", "$Q - X'\\hat\\gamma$: family income relative to families with the same $X$"),
              ("Z", "child's age, householder employed"),
              ("U", "every premium multiplied by $\\theta$ ($\\theta = 1$ today); children with a defined premium")])


def mips(drop=()):
    from experiments.scripts import mips_dose as md
    d, prob = md.setup("present", drop_years=drop)
    a_lo, a_bar = prob.a_lo, prob.basis.a_bar
    A = prob.A
    years = ", ".join(str(y) for y in sorted(d.year.unique()))
    return dict(
        title=f"MIPS payment adjustments (performance years {years}): Y = still in MIPS two years later",
        prob=prob, cluster=d.tin.to_numpy(), extra=md.baseline_cols(prob, "q_spline"), band=lambda a: 0.25,
        doses=[-4.0, -1.0, 1.75], dose_fmt=lambda a: f"$a$ = {a:+g}%", a_grid=np.linspace(a_lo, a_bar, 41),
        dose_xlabel="dose $a$ = payment adjustment (% of Part B payments)", ylab="present vs. no adjustment (pp)", scale=100.0,
        families=[dict(fn=lambda th, e: np.clip(th * A[e], a_lo, a_bar), thetas=np.linspace(0.0, 1.5, 13), theta0=1.0,
                       xlabel="every adjustment scaled by $\\theta$ (0: none)", title="C. Utility")],
        defs=[("Y", "1 if the clinician (NPI) is in the MIPS file of year $t+2$; mean "),
              ("A", "payment adjustment in year $t+2$ (% of Part B payments) from the final score, by the year's schedule "
                    "(threshold 3 to 75 points, cuts to $-9$%, budget-neutral bonus); reference $a = 0$"),
              ("Q", "MIPS final score (0-100) in performance year $t$"),
              ("X", "log patients, log allowed charges, log practice size, years in Medicare, group reporting, small, rural, "
                    "HPSA, hospital-based, non-patient-facing, facility-based, ASC; specialty, state and year indicators; "
                    "plus a spline in $Q$ (the effect comes from the year-to-year change of schedule)"),
              ("\\eta", "$Q - X'\\hat\\gamma$: score relative to clinicians with the same practice traits"),
              ("Z", "group reporting, small practice"),
              ("U", "every adjustment multiplied by $\\theta$ ($\\theta = 1$ today), kept inside the observed range")])


def aca(outcome):
    from experiments.scripts import aca_dose as acd
    d, prob, region = acd.setup(outcome)
    a_bar = prob.basis.a_bar
    A = prob.A
    ylab = {"insured": "insured vs. 8.5% (pp)", "marketplace": "marketplace coverage vs. 8.5% (pp)"}[outcome]
    ydef = {"insured": "1 if insured at any time in the year (CPS ASEC); mean ",
            "marketplace": "1 if covered by a marketplace plan (CPS ASEC); mean "}[outcome]
    return dict(
        title=f"ACA premium tax credit (CPS ASEC, coverage years 2018-25): Y = {'insured' if outcome == 'insured' else 'marketplace coverage'}",
        prob=prob, cluster=d.hh.to_numpy(), extra=q_spline(prob), band=lambda a: 0.25,
        doses=[2.0, 4.0, 6.0], dose_fmt=lambda a: f"$a$ = {a:g}% of income", a_grid=np.linspace(0.0, a_bar, 31),
        dose_xlabel="dose $a$ = applicable percentage (% of income)", ylab=ylab, scale=100.0,
        families=[dict(fn=lambda th, e: np.clip(th * A[e], 0.0, a_bar), thetas=np.round(np.arange(0.0, 1.1501, 0.1), 2), theta0=1.0,
                       xlabel="every applicable percentage scaled by $\\theta$", title="C. Utility")],
        defs=[("Y", ydef),
              ("A", "applicable percentage: the share of income expected for the benchmark plan (ACA schedule 2018-20, "
                    "ARPA/IRA schedule 2021-25); undefined below 139% and, before 2021, at 400% or more; reference 8.5%"),
              ("Q", "log(tax-unit income / HHS poverty guideline)"),
              ("X", "age, age$^2$, sex, race and ethnicity, education, married, children, tax-unit size, citizenship, weeks and "
                    "hours worked, employment status, major occupation and industry, state and year indicators; plus a spline "
                    "in $Q$ (the effect comes from the 2021 change of schedule)"),
              ("\\eta", "$Q - X'\\hat\\gamma$: income relative to adults with the same $X$"),
              ("Z", "age, female, bachelor's degree"),
              ("U", "every applicable percentage multiplied by $\\theta$ ($\\theta = 1$ today); adults with a defined dose")])


def _rate_family(x, floor):
    return dict(fn=lambda th, e: np.clip(th * x[e], floor, 1.0), thetas=np.linspace(0.6, 1.0, 9), theta0=1.0,
                xlabel="replacement rate $\\theta$ / today's (cap fixed)", title="C. Utility, no budget")


def _winsor(Y, mask, groups, p=0.995):
    """Set values above the p-quantile (within each group, over mask) to that quantile."""
    Y = Y.copy()
    for g in np.unique(groups):
        m = groups == g
        Y[m] = np.minimum(Y[m], np.quantile(Y[mask & m], p))
    return Y


EARN_NOTE = "top 0.5% set to the 99.5th percentile"
WKW_NOTE = "values below the 0.5th and above the 99.5th percentile set to those percentiles"
WA_Y = {
    "weeks_paid": dict(label="weeks of UI paid", scale=1.0, unit="weeks", ylab="weeks paid vs. the cap", mean_fmt="{:.2f}",
                       ydef="weeks of UI paid in the benefit year (all tiers); mean "),
    "earn_q1_3": dict(label="earnings in quarters 1-3 after the claim", scale=1.0, unit="\\$", mean_fmt="\\${:,.0f}",
                      ylab="earnings a quarter vs. the cap", winsor=True,
                      ydef=f"mean covered earnings a quarter in quarters 1-3 after the quarter the benefit year began "
                           f"(1984 \\$, state wage records; {EARN_NOTE}); mean "),
    "earn_q5_8": dict(label="earnings in quarters 5-8 after the claim (second year)", scale=1.0, unit="\\$",
                      mean_fmt="\\${:,.0f}", ylab="earnings a quarter vs. the cap", winsor=True,
                      ydef=f"mean covered earnings a quarter in quarters 5-8 after the quarter the benefit year began "
                           f"(1984 \\$, state wage records; {EARN_NOTE}); benefit years 1980Q2-1981; mean "),
    "employed_q1_4": dict(label="any earnings within a year", scale=100.0, unit="pp", ylab="any earnings vs. the cap",
                          ydef="1 if any covered earnings in quarters 1-4 after the benefit-year quarter; mean "),
    "earn_pre": dict(label="PLACEBO: earnings in the year before the base period", scale=1.0, unit="\\$",
                     mean_fmt="\\${:,.0f}", ylab="pre-claim earnings vs. the cap", winsor=True,
                     ydef=f"placebo, before the claim: mean covered earnings a quarter in quarters 6-9 before the "
                          f"benefit-year quarter (1984 \\$; {EARN_NOTE}); benefit years 1981-83; mean "),
    "employed_pre": dict(label="PLACEBO: any earnings in the year before the base period", scale=100.0, unit="pp",
                         ylab="any pre-claim earnings vs. the cap",
                         ydef="placebo, before the claim: 1 if any covered earnings in quarters 6-9 before the benefit-year "
                              "quarter; benefit years 1981-83; mean "),
    "rel_earn_pre": dict(label="PLACEBO: earnings in the year before the base period / score", scale=1.0, unit="ratio",
                         ylab="pre-claim earnings / score vs. the cap", winsor=True,
                         ydef=f"placebo, before the claim: earn\\_pre / $e^Q \\times$ the cap kink (the score $s$; "
                              f"{EARN_NOTE}); mean "),
    "rel_earn_q1_3": dict(label="earnings in quarters 1-3 after the claim / score", scale=1.0, unit="ratio",
                          ylab="earnings / score vs. the cap", winsor=True,
                          ydef=f"mean covered earnings a quarter in quarters 1-3 after the benefit-year quarter / the score "
                               f"$s$ (average of the two highest base-period quarters; both 1984 \\$; {EARN_NOTE}); mean "),
    "rel_earn_q5_8": dict(label="earnings in quarters 5-8 after the claim / score", scale=1.0, unit="ratio",
                          ylab="earnings / score vs. the cap", winsor=True,
                          ydef=f"mean covered earnings a quarter in quarters 5-8 after the benefit-year quarter / the score "
                               f"$s$ (both 1984 \\$; {EARN_NOTE}); benefit years 1980Q2-1981; mean "),
    "recall_q1_4": dict(label="back with a recent employer within a year", scale=1.0e2, unit="pp",
                        ylab="recalled vs. the cap",
                        ydef="1 if covered earnings in quarters 1-4 after the benefit-year quarter come from an employer "
                             "that paid the claimant in that quarter or the one before (wage records; employer id); mean "),
    # job quality (2026-12-10): weekly wage = covered wages / weeks worked (wage records), 1984 $
    "ln_wkw_q1_4": dict(label="weekly wage in quarters 1-4 after the claim vs. the base period (re-employed only)",
                        scale=100.0, unit="%", ylab="log weekly wage change (x100) vs. the cap", winsor="both",
                        ydef=f"100 x log(weekly wage in quarters 1-4 after the benefit-year quarter / base-period weekly "
                             f"wage), weekly wage = wages / weeks worked; claimants with earnings in quarters 1-4 only; "
                             f"{WKW_NOTE}; mean "),
    "ln_wkw_q5_8": dict(label="weekly wage in quarters 5-8 after the claim vs. the base period (re-employed only)",
                        scale=100.0, unit="%", ylab="log weekly wage change (x100) vs. the cap", winsor="both",
                        ydef=f"100 x log(weekly wage in quarters 5-8 after the benefit-year quarter / base-period weekly "
                             f"wage); claimants with earnings in quarters 5-8 only; benefit years 1980Q2-1981; "
                             f"{WKW_NOTE}; mean "),
    "ln_wkw_pre": dict(label="PLACEBO: weekly wage in the year before the base period vs. the base period",
                       scale=100.0, unit="%", ylab="pre-claim log weekly wage change (x100) vs. the cap", winsor="both",
                       ydef=f"placebo, before the claim: 100 x log(weekly wage in quarters 6-9 before the benefit-year "
                            f"quarter / base-period weekly wage); benefit years 1981-83; {WKW_NOTE}; mean "),
    "wage90_q1_4": dict(label="re-employed within a year at 90% or more of the previous weekly wage", scale=100.0,
                        unit="pp", ylab="re-employed at $\\geq$ 90% of the old wage vs. the cap",
                        ydef="1 if earnings in quarters 1-4 after the benefit-year quarter at a weekly wage (wages / weeks "
                             "worked) of at least 90% of the base-period weekly wage; 0 otherwise, including no "
                             "earnings; mean "),
    "wage90_pre": dict(label="PLACEBO: weekly wage in the year before the base period at 90% or more of the base period's",
                       scale=100.0, unit="pp", ylab="pre-claim wage $\\geq$ 90% of base vs. the cap",
                       ydef="placebo, before the claim: 1 if the weekly wage in quarters 6-9 before the benefit-year "
                            "quarter is at least 90% of the base-period weekly wage; 0 otherwise, including no "
                            "earnings; benefit years 1981-83; mean "),
    "fulltime_q1_4": dict(label="a full quarter of work (13 weeks) within a year", scale=100.0, unit="pp",
                          ylab="full quarter worked vs. the cap",
                          ydef="1 if at least one of quarters 1-4 after the benefit-year quarter has 13 weeks worked "
                               "(summed over employers; wage records); mean "),
    "fulltime_pre": dict(label="PLACEBO: a full quarter of work in the year before the base period", scale=100.0,
                         unit="pp", ylab="pre-claim full quarter vs. the cap",
                         ydef="placebo, before the claim: 1 if at least one of quarters 6-9 before the benefit-year "
                              "quarter has 13 weeks worked; benefit years 1981-83; mean "),
}


def cwbh_wa(outcome):
    """CWBH Washington claims with the score and the outcome from the state wage records (adapter.load_wa)."""
    from experiments.datasets.ui_cwbh import adapter as ad
    spec = WA_Y[outcome]
    s = ad.load_wa(outcome)
    keep, A = app._cwbh_sample(s, "main")
    fn = s.feature_names
    Z = s.X[:, [fn.index(c) for c in ("age", "male", "educ")]]
    if spec.get("winsor") == "both":
        Y = np.clip(s.Y, *np.quantile(s.Y[keep], [0.005, 0.995]))
    else:
        Y = _winsor(s.Y, keep, np.zeros(len(s.Y))) if spec.get("winsor") else s.Y
    lq = np.log(s.Q)
    a_lo = float(np.floor(100 * A[keep].min()) / 100)
    prob = ds.DoseProblem(lq[keep], s.X[keep], A[keep], Y[keep], Z[keep], ds.DoseBasis(1.0, 1.0, l=3, a_lo=a_lo), a_lo=a_lo)
    x = np.exp(prob.Q)
    return dict(
        title=f"UI benefits (CWBH Washington claims 1980-83; score and Y from the state wage records): Y = {spec['label']}",
        prob=prob, cluster=s.extras["claim_id"][keep], extra=None, band=lambda a: 0.05 * (prob.A.max() - prob.A.min()),
        doses=[0.45, 0.6, 0.75], dose_fmt=lambda a: f"$a$ = {a:.0%} of the cap", a_grid=np.round(np.arange(0.3, 1.0001, 0.025), 3),
        dose_xlabel="dose $a$ = weekly benefit / cap", ylab=spec["ylab"], scale=spec["scale"], unit=spec["unit"],
        mean_fmt=spec.get("mean_fmt", "{:.3f}"), families=[_rate_family(x, a_lo)],
        defs=[("Y", spec["ydef"]),
              ("A", "weekly benefit / WA maximum $=\\min(e^Q, 1)$ (the schedule of the claim's period; nearest dollar, "
                    "down from July 1983); reference $a = 1$ (the cap)"),
              ("Q", "log(average of the two highest base-period quarters in the wage records / the earnings at which the cap "
                    "starts to bind); the formula reproduces 92% of reported benefits, off-formula claims dropped"),
              ("X", "age, age$^2$, education, dependents, household size, sex, race, expects recall, base-period / high-quarter "
                    "earnings, weeks worked, industry, quarter-of-claim cells"),
              ("\\eta", "$Q - X'\\hat\\gamma$: earnings relative to claimants with the same $X$"),
              ("Z", "age, sex, education (modify the linear dose term)"),
              ("U", "every replacement rate scaled by $\\theta$, cap fixed")])


def upjohn_earn(relative=False):
    """Upjohn WA 1988 and IL 1984 claimants (as dose_schedule_apply.ui), Y = earn_post (relative=True: / the score
    in dollars), winsorized by state."""
    import pandas as pd
    from experiments.datasets.ui_upjohn import adapter as ad
    s = ad.load_dose()
    fn = s.feature_names
    arms = pd.get_dummies(pd.Series(s.extras["bonus_arm"])).drop(columns=["WA_C"]).to_numpy(float)
    grp = pd.get_dummies(pd.Series(s.extras["group"])).iloc[:, 1:].to_numpy(float)
    X = np.column_stack([s.X, arms, grp])
    Y = s.extras["outcomes"]["earn_post"]
    if relative:
        Y = Y / s.extras["score_dollars"]
    with np.errstate(divide="ignore"):
        lq = np.log(s.Q)
    keep = (lq > np.quantile(lq, 0.01)) & (lq < np.quantile(lq, 0.99)) & np.isfinite(Y)
    Y = _winsor(np.where(np.isfinite(Y), Y, 0.0), keep, s.extras["state"])
    Z = s.X[:, [fn.index(c) for c in ("age", "male", "educ")]]
    prob = ds.DoseProblem(lq[keep], X[keep], s.extras["A"][keep], Y[keep], Z[keep],
                          ds.DoseBasis(1.0, 1.0, l=3, a_lo=0.24), a_lo=0.24)
    x = np.where(prob.A < 1, prob.A, np.exp(prob.Q))     # the uncapped formula for claimants at the cap
    return dict(
        title="UI benefits (Upjohn experiments: Washington 1988, Illinois 1984): Y = earnings after the claim"
              + (" / score" if relative else ""),
        prob=prob, cluster=None, extra=None, band=lambda a: 0.05 * (prob.A.max() - prob.A.min()),
        doses=[0.45, 0.6, 0.75], dose_fmt=lambda a: f"$a$ = {a:.0%} of the cap", a_grid=np.round(np.arange(0.3, 1.0001, 0.025), 3),
        dose_xlabel="dose $a$ = weekly benefit / cap", ylab="earnings" + (" / score" if relative else " a quarter")
        + " vs. the cap", scale=1.0, unit="ratio" if relative else "\\$",
        mean_fmt="{:.3f}" if relative else "\\${:,.0f}", families=[_rate_family(x, 0.24)],
        defs=[("Y", f"mean covered earnings a quarter in the three quarters after the claim quarter (nominal \\$: IL 1984, "
                    f"WA 1988)" + (" / the score $s$ (average of the two highest base-period quarters)" if relative else "")
                    + f"; {EARN_NOTE} in each state; mean "),
              ("A", "weekly benefit / the group's maximum (WA two 1988 schedules; IL with and without dependents); "
                    "reference $a = 1$ (the cap)"),
              ("Q", "log(average of the two highest base-period quarters / the earnings at which the cap starts to bind)"),
              ("X", "age, sex, race, log lag-quarter earnings, claim month, IL indicators; WA only: education, earnings before "
                    "the base year, dislocation flags, industry, occupation, Job Service office; bonus arms, schedule groups"),
              ("\\eta", "$Q - X'\\hat\\gamma$: earnings relative to claimants with the same $X$"),
              ("Z", "age, sex, education (modify the linear dose term)"),
              ("U", "every replacement rate scaled by $\\theta$, cap fixed")])


SNF_Y = {
    "readmit": dict(label="readmission rate in the payment year", unit="pp", ylab="readmission rate vs. no adjustment",
                    mean_fmt="{:.2f}%", ydef="risk-standardized 30-day readmission rate (%) of the facility's Medicare stays in "
                                             "payment year FY $t$ (SNFRM; from the FY $t+2$ file; FY 2019, 2021-25); mean "),
    "readmit_pre": dict(label="PLACEBO: readmission rate in the year before", unit="pp",
                        ylab="readmission rate in FY $t-1$ vs. no adjustment", mean_fmt="{:.2f}%",
                        ydef="placebo: the same rate in FY $t-1$, before the FY $t$ multipliers were announced (FY 2019-20, "
                             "2022-25); mean "),
    "staff": dict(label="nurse staffing in the payment year", unit="hours", ylab="nurse hours per resident day vs. no adjustment",
                  mean_fmt="{:.2f}", winsor=True,
                  ydef="reported total nurse staffing hours per resident day (payroll data) in the June $t$ snapshot; top 0.5% "
                       "set to the 99.5th percentile; mean "),
    "staff_pre": dict(label="PLACEBO: nurse staffing a year earlier", unit="hours",
                      ylab="nurse hours a year earlier vs. no adjustment", mean_fmt="{:.2f}", winsor=True,
                      ydef="placebo: the same, in the June $t-1$ snapshot (FY 2020-25); top 0.5% set to the 99.5th percentile; mean "),
}


def snf(outcome, spline=True):
    """SNF VBP (experiments.datasets.snf_vbp.adapter): Q = performance score, A = 100 (IPM - 1), FY 2019-25."""
    from experiments.datasets.snf_vbp import adapter as ad
    spec = SNF_Y[outcome]
    d = ad.load()
    d = d[d[outcome].notna()].reset_index(drop=True)
    X, _ = ad.design(d)
    Y = d[outcome].to_numpy(float)
    if spec.get("winsor"):
        Y = _winsor(Y, np.ones(len(Y), bool), d.fy.to_numpy())
    A = d.A.to_numpy(float)
    Z = d[["forprofit", "log_beds"]].to_numpy(float)
    Z = Z - Z.mean(0)
    a_lo, a_bar = float(np.floor(10 * A.min()) / 10), float(np.quantile(A, 0.999))
    prob = ds.DoseProblem(d.score.to_numpy(float), X, A, Y, Z, ds.DoseBasis(0.0, a_bar, l=3, a_lo=a_lo), a_lo=a_lo)
    years = ", ".join(str(y) for y in sorted(d.fy.unique()))
    return dict(
        title=f"SNF value-based purchasing (Medicare, payment years FY {years}): Y = {spec['label']}",
        prob=prob, cluster=d.ccn.to_numpy(), extra=ds.bspline(prob.Q, 0.0, 100.0, 8)[:, 1:] if spline else None,
        band=lambda a: 0.25, doses=[-1.9, -0.8, 1.5], dose_fmt=lambda a: f"$a$ = {a:+g}%",
        a_grid=np.round(np.linspace(a_lo, a_bar, 41), 3),
        dose_xlabel="dose $a$ = payment adjustment (% of Medicare Part A)", ylab=spec["ylab"], scale=1.0, unit=spec["unit"],
        mean_fmt=spec["mean_fmt"],
        families=[dict(fn=lambda th, e: np.clip(th * A[e], a_lo, a_bar), thetas=np.linspace(0.0, 1.5, 13), theta0=1.0,
                       xlabel="every adjustment scaled by $\\theta$ (0: none)", title="C. Utility")],
        defs=[("Y", spec["ydef"]),
              ("A", "incentive payment multiplier $-$ 1, in % of the facility's Medicare Part A payments in FY $t$: 2% withheld, "
                    "about 60% paid back through a logistic function of the score (a different curve each year); FY 2022-23: "
                    "measure suppressed, $-0.8$% for everyone; reference $a = 0$"),
              ("Q", "SNF VBP performance score (0-100) from the readmission rate two years earlier (achievement or improvement "
                    "points); FY 2022-23: the score the rule would have given (the formula reproduces every reported score)"),
              ("X", "log certified beds, for-profit, government, in a hospital, continuing-care community, baseline-period "
                    "readmission rate, state and year indicators"
                    + ("; plus a spline in $Q$ (the effect comes from the differences between years' schedules at the same "
                       "score, mainly the flat FY 2022-23)" if spline else "")),
              ("\\eta", "$Q - X'\\hat\\gamma$: score relative to facilities with the same $X$"),
              ("Z", "for-profit, log beds (modify the linear dose term)"),
              ("U", "every adjustment multiplied by $\\theta$ ($\\theta = 1$ today), kept inside the observed range")])


CCB_Y = {
    "food_insecure": dict(label="household food insecure", ylab="food insecure vs. no benefit",
                          ydef="1 if the household is moderately or severely food insecure (HFSSM, last 12 months, asked "
                               "early in $t+1$); reference years 2018-19; mean "),
    "housing_need": dict(label="household in core housing need", ylab="core housing need vs. no benefit",
                         ydef="1 if the household is in core housing need (CMHC: dwelling unaffordable, crowded or in need "
                              "of major repair, and no acceptable local alternative); mean "),
    "degree": dict(label="PLACEBO: major earner has a university degree", ylab="degree vs. no benefit",
                   ydef="placebo, fixed long before: 1 if the family's major income earner holds a university degree "
                        "(education left out of $X$); mean "),
}


def ccb(outcome, spline=True, by_kids=False):
    """Canada Child Benefit, Canadian Income Survey 2017-19 (experiments.datasets.ccb.adapter).
    by_kids: a separate spline in Q for each number of children (1, 2, 3+), so the effect comes only from
    the under-6 / 6-17 split at the same number of children and income, and from the yearly indexation."""
    from experiments.datasets.ccb import adapter as ad
    spec = CCB_Y[outcome]
    d = ad.load()
    d = d[d[outcome].notna()].reset_index(drop=True)
    q = d.Q.to_numpy(float)
    lo, hi = np.quantile(q, [0.01, 0.99])
    d = d[(q > lo) & (q < hi)].reset_index(drop=True)
    X, _ = ad.design(d, education=(outcome != "degree"))
    A = d.A.to_numpy(float)
    Z = np.column_stack([d.lone.to_numpy(float), (d.k6 > 0).to_numpy(float)])
    Z = Z - Z.mean(0)
    a_bar = float(np.quantile(A, 0.995))
    prob = ds.DoseProblem(d.Q.to_numpy(float), X, A, d[outcome].to_numpy(float), Z, ds.DoseBasis(0.0, a_bar, l=3), a_lo=0.0)
    years = "-".join(str(y) for y in (d.YEAR.min(), d.YEAR.max()))
    extra = q_spline(prob) if spline else None
    if by_kids:
        nk = np.minimum(d.k6 + d.k17, 3).to_numpy()
        extra = np.column_stack([extra] + [extra * (nk == g)[:, None] for g in (2, 3)])
    return dict(
        title=f"Canada Child Benefit (Canadian Income Survey {years}, families with children): Y = {spec['label']}",
        prob=prob, cluster=d.hh.to_numpy(), extra=extra,
        band=lambda a: max(0.5, 0.1 * a), doses=[2.0, 6.0, 12.0], dose_fmt=lambda a: f"\\${a:g}k a year",
        a_grid=np.round(np.linspace(0.0, a_bar, 31), 3), dose_xlabel="dose $a$ = CCB (\\$1,000 a year)",
        ylab=spec["ylab"] + " (pp)", scale=100.0,
        families=[dict(fn=lambda th, e: np.clip(th * A[e], 0.0, a_bar), thetas=np.linspace(0.0, 1.5, 13), theta0=1.0,
                       xlabel="every benefit scaled by $\\theta$ (0: none)", title="C. Utility")],
        defs=[("Y", spec["ydef"]),
              ("A", "CCB the schedule sets at year $t$'s income (\\$1,000 a year): \\$6.4-6.6k per child under 6, \\$5.4-5.6k "
                    "per child 6-17, reduced by 7-23% of income between \\$30k and \\$65k and 3.2-9.5% above (rates by number of "
                    "children); CRA pays from income 1-2 years earlier (correlation with benefits received 0.95); reference 0"),
              ("Q", "log(adjusted family net income in year $t$): total income less non-taxable transfers and the main deductions"),
              ("X", "numbers of children under 6 and 6-17, lone parent (and female), major earner's age group"
                    + ("" if outcome == "degree" else " and education") + ", province, size of area, year"
                    + ("; plus a spline in $Q$ for each number of children (1, 2, 3+): the effect comes only from the "
                       "under-6 / 6-17 split and the yearly indexation" if by_kids else
                       "; plus a spline in $Q$ (the effect comes from the different schedules of families of different "
                       "composition at the same income)" if spline else "")),
              ("\\eta", "$Q - X'\\hat\\gamma$: income relative to families with the same $X$"),
              ("Z", "lone parent, a child under 6 (modify the linear dose term)"),
              ("U", "every family's benefit multiplied by $\\theta$ ($\\theta = 1$ today); unweighted")])


DSH_Y = {
    "log_cases": dict(label="log Medicare cases in FY $t+1$", unit="%", scale=100.0, ylab="Medicare cases vs. no DSH",
                      mean_fmt="{:.2f}", ydef="log Medicare discharges in FY $t+1$ (MedPAR counts in the FY $t+3$ "
                                            "Impact File); mean "),
    "gov": dict(label="PLACEBO: government-owned", unit="pp", scale=100.0, ylab="government-owned vs. no DSH",
                mean_fmt="{:.3f}", ydef="placebo, a trait the payment cannot change in a few years: 1 if the hospital's "
                                        "first CMS-2552-10 cost report (periods from May 2010) gives a government type "
                                        "of control (codes 7-13); mean "),
    "forprofit": dict(label="PLACEBO: for-profit", unit="pp", scale=100.0, ylab="for-profit vs. no DSH",
                      mean_fmt="{:.3f}", ydef="placebo, a trait the payment cannot change in a few years: 1 if the "
                                              "hospital's first CMS-2552-10 cost report gives a proprietary type of "
                                              "control (codes 3-6); mean "),
}


def dsh(outcome, spline=False, own=False):
    """Medicare DSH, FY 2008-13 (as dose_schedule_apply.dsh), on the hospitals with a HCRIS type of control
    (the placebos' sample: 18,913 of 19,061 hospital-years). own: add government and for-profit indicators to X."""
    import pandas as pd
    from experiments.datasets.medicare_dsh import adapter as ad
    spec = DSH_Y[outcome]
    s = ad.load_dose(outcome=outcome)
    e, fn = s.extras, s.feature_names
    ctrl = ad.control_type()
    keep = np.isin(e["unit_id"], ctrl.index.to_numpy())
    A, X = e["A"][keep], s.X[keep]
    if own:
        c = pd.Series(e["unit_id"][keep]).map(ctrl).to_numpy()
        X = np.column_stack([X, (c >= 7).astype(float), ((c >= 3) & (c <= 6)).astype(float)])
    Z = X[:, [fn.index(c) for c in e["Z_names"] if c in fn]]
    Z = Z - Z.mean(0)
    a_bar = float(np.quantile(A, 0.98))
    prob = ds.DoseProblem(s.Q[keep], X, A, s.Y[keep], Z, ds.DoseBasis(0.0, a_bar, l=3), a_lo=0.0)
    return dict(
        title=f"Medicare DSH (IPPS hospitals, FY 2008-13): Y = {spec['label']}" + ("" if spline else ", no spline in $Q$")
              + (", ownership in $X$" if own else ""),
        prob=prob, cluster=e["unit_id"][keep], extra=q_spline(prob) if spline else None,
        band=lambda a: max(0.5, 0.1 * a), doses=[2.5, 6.0, 12.0], dose_fmt=lambda a: f"$a$ = {a:g}%",
        a_grid=np.round(np.linspace(0.0, a_bar, 31), 3), dose_xlabel="dose $a$ = operating DSH adjustment (% of DRG payment)",
        ylab=spec["ylab"], scale=spec["scale"], unit=spec["unit"], mean_fmt=spec["mean_fmt"],
        families=[dict(fn=lambda th, i: np.clip(th * A[i], 0.0, a_bar), thetas=np.linspace(0.0, 1.5, 13), theta0=1.0,
                       xlabel="every DSH adjustment scaled by $\\theta$ (0: none)", title="C. Utility")],
        defs=[("Y", spec["ydef"]),
              ("A", "operating DSH adjustment (% of the DRG payment) from 42 CFR 412.106: 0 below DPP 15%, "
                    "2.5% + 0.65(DPP $-$ 15) to 20.2%, 5.88% + 0.825(DPP $-$ 20.2) above; 12% cap for small urban and "
                    "most rural hospitals; reference 0"),
              ("Q", "disproportionate patient percentage (DPP, %): Medicare SSI days share + Medicaid days share"),
              ("X", "log beds, occupancy, residents per bed, case-mix index, Medicare share, log Medicare cases two "
                    "years earlier, wage index, cost-to-charge ratio; rural, large urban, RRC, SCH, MDH, teaching; FY "
                    "and state indicators" + ("; government and for-profit ownership" if own else "")
                    + ("; plus a spline in $Q$ (the effect then comes only from the 12% cap "
                                             "of the small and rural hospitals)" if spline else "")),
              ("\\eta", "$Q - X'\\hat\\gamma$: DPP relative to hospitals with the same $X$"),
              ("Z", "log beds, residents per bed, case-mix index, rural (modify the linear dose term)"),
              ("U", "every hospital's adjustment multiplied by $\\theta$ ($\\theta = 1$ today), kept inside the observed range")])


LCFF_Y = {
    "ela": dict(label="ELA, % meeting the standard in spring of $t+1$", ylab="% meeting ELA standard vs. no grant",
                ydef="CAASPP English language arts, % of tested students meeting or exceeding the standard (all "
                     "grades) in spring of fiscal year $t+1$; mean "),
    "ela_2015": dict(label="PLACEBO: ELA, % meeting the standard in spring 2015", ylab="% meeting ELA standard in 2015",
                     ydef="placebo: the same score in spring 2015, the first Smarter Balanced year (LCFF's second "
                          "year, when about 38% of the gap between prior funding and the LCFF target had been closed); mean "),
    "math": dict(label="math, % meeting the standard in spring of $t+1$", ylab="% meeting math standard vs. no grant",
                 ydef="CAASPP mathematics, % of tested students meeting or exceeding the standard (all grades) in "
                      "spring of fiscal year $t+1$; mean "),
    "math_2015": dict(label="PLACEBO: math, % meeting the standard in spring 2015", ylab="% meeting math standard in 2015",
                      ydef="placebo: the same score in spring 2015, the first Smarter Balanced year (LCFF's second "
                           "year, when about 38% of the gap between prior funding and the LCFF target had been closed); mean "),
}
LCFF_CONTROL = {"lag": "the latest earlier score (2019 or $t-1$, after LCFF began)", "none": "no earlier score",
                "2015": "the spring-2015 score"}


def lcff(outcome, control="none", spline=False):
    """California LCFF concentration grant, fiscal years 2021-25 (as dose_schedule_apply.lcff), on the LEAs with a
    spring-2015 score. control: which earlier score enters X and Z: "lag" (the post-LCFF lagged score of
    dose_schedule_apply.lcff), "none", or "2015" (the spring-2015 score)."""
    from experiments.datasets.ca_lcff import adapter as ad
    spec = LCFF_Y[outcome]
    subject = outcome.split("_")[0]
    s = ad.load_dose(subject)
    d, fn = s.extras["df"], list(s.feature_names)
    y15 = d[f"pct_met_{subject}_2015"].to_numpy(float)
    keep = np.isfinite(y15)
    X, names = s.X, fn
    if control != "lag":
        cols = [j for j, c in enumerate(fn) if c not in ("y_lag", "y_lag_missing", "lag_is_2019")]
        X, names = X[:, cols], [fn[j] for j in cols]
    if control == "2015":
        X, names = np.column_stack([X, np.where(keep, y15, 0.0)]), names + ["y_2015"]
    X = X[keep]
    sd = X.std(0) > 0
    X, names = X[:, sd], [c for c, k in zip(names, sd) if k]
    zn = [c for c in ("charter", "log_enroll", "share_hispanic", "share_swd", "y_lag", "y_2015") if c in names]
    Z = X[:, [names.index(c) for c in zn]]
    Z = Z - Z.mean(0)
    A = s.extras["A"][keep]
    Y = (y15 if outcome.endswith("_2015") else s.Y)[keep]
    a_bar = float(np.quantile(A, 0.98))
    prob = ds.DoseProblem(s.Q[keep], X, A, Y, Z, ds.DoseBasis(0.0, a_bar, l=3), a_lo=0.0)
    lea = s.extras["lea_id"][keep]
    return dict(
        title=(f"California LCFF concentration grant (LEAs, fiscal years 2021-25): Y = {spec['label']}; earlier "
               f"score in $X$: {control}" + ("; spline in $Q$" if spline else "")),
        prob=prob, cluster=lea, extra=q_spline(prob) if spline else None,
        band=lambda a: max(100.0, 0.1 * a), doses=[500.0, 1000.0, 2000.0], dose_fmt=lambda a: f"\\${a:,.0f} per ADA",
        a_grid=np.round(np.linspace(0.0, a_bar, 31), 1), dose_xlabel="dose $a$ = concentration grant (\\$ per ADA)",
        ylab=spec["ylab"], scale=1.0, unit="pp", mean_fmt="{:.1f}",
        families=[dict(fn=lambda th, i: np.clip(th * A[i], 0.0, a_bar), thetas=np.linspace(0.0, 1.5, 13), theta0=1.0,
                       xlabel="every concentration grant scaled by $\\theta$ (0: none)", title="C. Utility")],
        defs=[("Y", spec["ydef"]),
              ("A", "concentration grant per ADA at the year's grades 4-6 base rate: $c_t\\, r_t \\max(\\min(Q, "
                    "{\\rm cap}) - 0.55, 0)$, $c_t$ = 0.50 (2020-21) or 0.65; a charter's UPP capped at its "
                    "district's; reference 0"),
              ("Q", "unduplicated pupil percentage (low-income, English learner, foster; three-year average)"),
              ("X", "charter, log enrollment, race/ethnicity and disability shares, grade-span ADA shares, district "
                    f"type, virtual and county-authorized charter, location, county and year indicators; earlier score: "
                    f"{LCFF_CONTROL[control]}" + ("; plus a spline in $Q$ (the effect then comes from the "
                                                 "differences between years' rates and the charter caps)" if spline else "")),
              ("\\eta", "$Q - X'\\hat\\gamma$: UPP relative to LEAs with the same $X$"),
              ("Z", "charter, log enrollment, Hispanic and disability shares" + {"lag": ", earlier score",
                    "2015": ", 2015 score", "none": ""}[control] + " (modify the linear dose term)"),
              ("U", "every LEA's concentration grant multiplied by $\\theta$ ($\\theta = 1$ today), kept inside the "
                    "observed range")])


TAXI_Y = {
    "tip": dict(label="tip (VTS rides)", unit="\\$", ylab="tip vs. \\$3 suggested", mean_fmt="\\${:.2f}",
                ydef="tip in dollars, VTS credit-card rides; mean "),
    "cmt_tip": dict(label="PLACEBO: tip on CMT rides, VTS's schedule assigned", unit="\\$", ylab="CMT tip vs. \\$3 (fake)",
                    mean_fmt="\\${:.2f}", ydef="placebo: tip in dollars on the other vendor's (CMT) rides, whose screen "
                                              "suggested 15/20/25% of the fare at every fare; $A$ is the VTS schedule they "
                                              "never saw; mean "),
    "minutes": dict(label="PLACEBO: trip minutes (VTS rides)", unit="min", ylab="trip minutes vs. \\$3 suggested",
                    mean_fmt="{:.1f}", ydef="placebo, fixed before the tip screen: drop-off minus pickup in whole minutes "
                                            "(VTS clocks are poor: rides with 0 or less or over 120 minutes, 6.7%, dropped); mean "),
    "passengers": dict(label="PLACEBO: passengers (VTS rides)", unit="passengers", ylab="passengers vs. \\$3 suggested",
                       mean_fmt="{:.2f}", ydef="placebo, entered by the driver at pickup: number of passengers "
                                               "(dropped from $X$ and $Z$); mean "),
}


def taxi(outcome):
    """NYC taxi, January 2009, the Haggag-Paci restricted sample (as dose_schedule_apply.taxi, linear X): the VTS
    middle tip suggestion, $3 below a $15 fare and 25% of the fare above. Placebos: CMT rides with the VTS schedule
    assigned, and two VTS ride attributes fixed before the tip screen."""
    from experiments.datasets.taxi import adapter as ad
    spec = TAXI_Y[outcome]
    vts = ad.load_haggag_paci()
    mean, scale = (np.asarray(vts.extras[k]) for k in ("control_standardization_means", "control_standardization_scales"))
    f = ad.load_raw_frame("CMT" if outcome == "cmt_tip" else "VTS")
    if outcome == "minutes":
        f = f[f.minutes.notna()].reset_index(drop=True)
    X = (f[ad.PAPER_X_COLS].to_numpy(float) - mean) / scale
    Y = {"tip": f.Tip_Amt, "cmt_tip": f.Tip_Amt, "minutes": f.minutes, "passengers": f.Passenger_Count}[outcome].to_numpy(float)
    Z = X[:, [1, 2]]                               # passenger count, hour of day
    if outcome == "passengers":
        X, Z = X[:, [0, 2, 3]], X[:, [2]]
    Q = f.Fare_Amt.to_numpy(float)
    A = np.where(Q >= 15, 0.25 * Q, 3.0)
    prob = ds.DoseProblem(Q, X, A, Y, Z, ds.DoseBasis(3.0, 6.25, l=3), a_lo=3.0)
    return dict(
        title=f"NYC taxi tip suggestions (January 2009, Haggag-Paci sample): Y = {spec['label']}",
        prob=prob, cluster=None, extra=None, band=lambda a: 0.25, doses=[3.75, 4.5, 5.5],
        dose_fmt=lambda a: f"\\${a:.2f} suggested", a_grid=np.round(np.arange(3.0, 6.2501, 0.25), 2),
        dose_xlabel="dose $a$ = middle tip suggestion (\\$)", ylab=spec["ylab"], scale=1.0, unit=spec["unit"],
        mean_fmt=spec["mean_fmt"],
        families=[dict(fn=lambda th, i: np.where(Q[i] >= 15, np.clip(th * 0.25 * Q[i], 3.0, 6.25), 3.0),
                       thetas=np.round(np.arange(0.4, 1.2001, 0.1), 2), theta0=1.0,
                       xlabel="suggestion above \\$15 = $\\theta \\times$ 25% of the fare\n(0.4: \\$3 for everyone; 0.8: 20%)",
                       title="C. Utility")],
        defs=[("Y", spec["ydef"]),
              ("A", "middle tip suggestion on the VTS screen: \\$3 below a \\$15 fare, 25% of the fare from \\$15 "
                    "(\\$3.75-6.25); reference \\$3"),
              ("Q", "fare (\\$5-25, standard meter: \\$2.50 + \\$0.40 per 1/5 mile or 2 minutes slow)"),
              ("X", ("trip distance, hour of day, day of week" if outcome == "passengers" else
                     "trip distance, passengers, hour of day, day of week") + " (standardized on the VTS sample), linear"),
              ("\\eta", "$Q - X'\\hat\\gamma$: fare beyond distance and time of day (mostly time in slow traffic)"),
              ("Z", "hour of day" + ("" if outcome == "passengers" else ", passengers") + " (modify the linear dose term)"),
              ("U", "the percentage above \\$15 multiplied by $\\theta$ ($\\theta = 1$ today), kept inside \\$3-6.25")])


SETTINGS = {"cwbh_exhausted": cwbh_exhausted,
            **{f"snf_{k}": (lambda k=k: snf(k)) for k in SNF_Y},
            "snf_readmit_nospline": lambda: snf("readmit", spline=False),
            **{f"ccb_{k}": (lambda k=k: ccb(k)) for k in CCB_Y},
            "ccb_food_insecure_nospline": lambda: ccb("food_insecure", spline=False),
            **{f"ccb_{k}_bykids": (lambda k=k: ccb(k, by_kids=True)) for k in CCB_Y},
            **{f"dsh_{k}": (lambda k=k: dsh(k)) for k in DSH_Y},
            **{f"dsh_{k}_spline": (lambda k=k: dsh(k, spline=True)) for k in DSH_Y},
            "dsh_log_cases_own": lambda: dsh("log_cases", own=True),
            **{f"lcff_{k}": (lambda k=k: lcff(k)) for k in LCFF_Y},
            **{f"lcff_{k}_spline": (lambda k=k: lcff(k, spline=True)) for k in LCFF_Y},
            "lcff_ela_lag": lambda: lcff("ela", control="lag"), "lcff_ela_ctrl2015": lambda: lcff("ela", control="2015"),
            "lcff_math_lag": lambda: lcff("math", control="lag"), "lcff_math_ctrl2015": lambda: lcff("math", control="2015"),
            **{f"taxi_{k}": (lambda k=k: taxi(k)) for k in TAXI_Y},
            "upjohn_earn_post": upjohn_earn, "upjohn_rel_earn_post": lambda: upjohn_earn(True),
            **{f"cwbh_wa_{k}": (lambda k=k: cwbh_wa(k)) for k in WA_Y},
            "chip_insured": lambda: chip("insured"), "chip_public": lambda: chip("public"),
            "mips_present": lambda: mips(), "mips_present_no2020_21": lambda: mips((2020, 2021)),
            "aca_insured": lambda: aca("insured"), "aca_marketplace": lambda: aca("marketplace")}


# --------------------------------------------------------------------------- figure
def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=10.5)


def _ylim(ax, lo, hi):
    pad = 0.1 * (hi - lo + 1e-12)
    ax.set_ylim(lo - pad, hi + pad)


def wrap_math(text, width):
    """textwrap.wrap that never breaks inside $...$ (an escaped \\$ is a literal dollar)."""
    t = text.replace("\\$", "\x01")
    parts = t.split("$")
    for i in range(1, len(parts), 2):
        parts[i] = parts[i].replace(" ", "\x00")
    out = textwrap.wrap("$".join(parts), width=width)
    return [w.replace("\x00", " ").replace("\x01", "\\$") for w in out]


def figure(name, cfg):
    prob, sc = cfg["prob"], cfg["scale"]
    unit = cfg.get("unit", "pp")
    a_ref = prob.basis.a_ref
    fits, K, k = fits_for(prob, cfg["cluster"], cfg["extra"])
    _, eta_all, _ = ds.first_stage(prob.Q, prob.X, np.ones(len(prob.Q), bool))
    inr = prob.in_range
    e_grid = np.linspace(*np.quantile(eta_all[inr], [0.025, 0.975]), 200)

    def eta_range(a):
        near = inr & (np.abs(prob.A - a) <= cfg["band"](a))
        return np.quantile(eta_all[near], [0.025, 0.975]) if near.sum() > 30 else (np.nan, np.nan)

    record = {"name": name, "title": cfg["title"], "n": int(len(prob.Y)), "n_in_range": int(inr.sum()),
              "mean_Y": float(prob.Y[inr].mean()), "R2_Q_on_X": float(1 - np.var(eta_all) / np.var(prob.Q)),
              "K": K, "k": k, "a_ref": a_ref, "support_rule": SUPPORT_RULE, "panels": {}}
    fams = list(cfg["families"])
    n_panels = 2 + len(fams) + (1 if cfg.get("budget") else 0)
    fig = plt.figure(figsize=(3.9 * n_panels + 0.4, 6.0))
    gs = fig.add_gridspec(2, n_panels, height_ratios=[3.0, 1.6], hspace=0.6, wspace=0.62)

    # A. effect against eta at three doses
    ax = fig.add_subplot(gs[0, 0])
    lo_y, hi_y = 0.0, 0.0
    rec = []
    for c, a in zip(DOSE_COLORS, cfg["doses"]):
        e_lo, e_hi = eta_range(a)
        inside = (e_grid >= e_lo) & (e_grid <= e_hi)
        cur = sc * surface(prob, fits, e_grid, np.full(len(e_grid), a))
        m = cur.mean(0)
        if inside.any():
            ax.fill_between(e_grid[inside], cur.min(0)[inside], cur.max(0)[inside], color=c, alpha=0.18, lw=0)
            lo_y, hi_y = min(lo_y, cur.min(0)[inside].min()), max(hi_y, cur.max(0)[inside].max())
        ax.plot(e_grid[inside], m[inside], color=c, lw=1.8, label=cfg["dose_fmt"](a))
        ax.plot(e_grid, np.where(inside, np.nan, m), color=c, ls="--", lw=1.0)
        rec.append({"a": a, "eta_supported": [float(e_lo), float(e_hi)], "eta": e_grid[::10].tolist(),
                    "mean": m[::10].tolist(), "min": cur.min(0)[::10].tolist(), "max": cur.max(0)[::10].tolist()})
    record["panels"]["A"] = rec
    ax.axhline(0, color=GREY, lw=0.7)
    _ylim(ax, lo_y, hi_y)
    ax.set_xlabel("latent part $\\eta$ of the score $Q$")
    ax.set_ylabel(f"$\\hat\\alpha(\\eta, a)$ ({unit})\n{cfg['ylab']}", fontsize=9.5)
    ax.legend(frameon=False, loc="best", handlelength=1.5)
    _title(ax, "A. $\\hat\\alpha$ by $\\eta$ (dashed: unsupported)")

    # B. effect against the dose at the quartiles of eta
    ax = fig.add_subplot(gs[0, 1])
    grid = cfg["a_grid"]
    rng = np.array([eta_range(a) for a in grid])
    lo_y, hi_y = 0.0, 0.0
    rec = []
    for c, q in zip(ETA_COLORS, (0.25, 0.5, 0.75)):
        e = float(np.quantile(eta_all[inr], q))
        cur = sc * surface(prob, fits, np.full(len(grid), e), grid)
        m = cur.mean(0)
        inside = (rng[:, 0] <= e) & (e <= rng[:, 1])
        if inside.any():
            ax.fill_between(grid[inside], cur.min(0)[inside], cur.max(0)[inside], color=c, alpha=0.18, lw=0)
            lo_y, hi_y = min(lo_y, cur.min(0)[inside].min()), max(hi_y, cur.max(0)[inside].max())
        ax.plot(grid[inside], m[inside], "o-", color=c, lw=1.6, ms=2.5, label=f"$\\eta$ = {e:+.2f} ({q:.0%} quantile)")
        ax.plot(grid, np.where(inside, np.nan, m), color=c, ls="--", lw=1.0)
        rec.append({"eta": e, "quantile": q, "a": grid.tolist(), "mean": m.tolist(), "min": cur.min(0).tolist(),
                    "max": cur.max(0).tolist(), "supported": inside.tolist()})
    record["panels"]["B"] = rec
    ax.axhline(0, color=GREY, lw=0.7)
    ax.axvline(a_ref, color=GREY, lw=0.7, ls=":")
    _ylim(ax, lo_y, hi_y)
    ax.set_xlabel(cfg["dose_xlabel"])
    ax.set_ylabel(f"$\\hat\\alpha(\\eta, a)$ ({unit})\n{cfg['ylab']}", fontsize=9.5)
    ax.legend(frameon=False, loc="lower right", handlelength=1.5, fontsize=8.5)
    _title(ax, "B. $\\hat\\alpha$ by dose (dotted: reference)")

    # C (and D). utility
    ucurves = []
    for f in fams:
        vals, sup, allm = utility(prob, fits, f["fn"], f["thetas"])
        ucurves.append(dict(f, vals=vals, sup=sup, all_units=allm))
    if cfg.get("budget"):
        ucurves.append(cfg["budget"](fits))
    for j, u in enumerate(ucurves):
        ax = fig.add_subplot(gs[0, 2 + j])
        th, vals, sup = np.asarray(u["thetas"], float), sc * u["vals"], u["sup"]
        j0 = int(np.argmin(np.abs(th - u["theta0"])))
        vals = vals - vals[:, [j0]]
        ok = np.isfinite(vals).all(0)
        ax.fill_between(th[ok], vals.min(0)[ok], vals.max(0)[ok], color=BLUE, alpha=0.18, lw=0)
        ax.plot(th[ok], vals.mean(0)[ok], "o-", color=BLUE, lw=1.8, ms=3)
        ax.axhline(0, color=GREY, lw=0.7)
        ax.axvline(u["theta0"], color=GREY, lw=0.7, ls=":")
        ax.set_ylabel(f"$U(\\theta) - U$(today) ({unit})\nmean $Y$ of supported units", fontsize=9.5)
        ax.set_xlabel(u["xlabel"])
        if "ticklabels" in u:
            ax.set_xticks(th)
            ax.set_xticklabels([t if i % 2 == 0 else "" for i, t in enumerate(u["ticklabels"])], fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(th[ok], sup.mean(0)[ok], color=GREY, lw=1.1, ls="--")
        ax2.set_ylim(0, 1.02)
        ax2.spines["right"].set_visible(True)
        ax2.tick_params(axis="y", colors=GREY, labelsize=8.5)
        ax2.set_ylabel("supported share (dashed)", color=GREY, fontsize=8.5)
        _title(ax, u["title"] + " (dotted: today)")
        record["panels"][u["title"][0]] = {"x": th.tolist(), "mean": vals.mean(0).tolist(), "min": vals.min(0).tolist(),
                                           "max": vals.max(0).tolist(), "supported": sup.mean(0).tolist(),
                                           "budget_param": u.get("budget_param"),
                                           "all_units_mean": None if u.get("all_units") is None else
                                           (sc * (u["all_units"] - u["all_units"][:, [j0]])).mean(0).tolist()}
        print(f"  {u['title']}: x, mean (pp), rotation min, max, supported share")
        for t, m_, lo_, hi_, s_ in zip(th, vals.mean(0), vals.min(0), vals.max(0), sup.mean(0)):
            print(f"    {t:7.3f} {m_:8.3f} {lo_:8.3f} {hi_:8.3f} {s_:6.3f}", flush=True)

    # definitions
    axt = fig.add_subplot(gs[1, :])
    axt.axis("off")
    width = int(44 * n_panels)
    lines = []
    for sym, text in cfg["defs"]:
        if sym == "Y":
            text = text + cfg.get("mean_fmt", "{:.3f}").format(record["mean_Y"]) + f"; units with a defined dose: {record['n_in_range']:,}"
        if sym == "\\eta":
            text = text + f"; $R^2$ of $Q$ on $X$ = {record['R2_Q_on_X']:.2f}"
        wrapped = wrap_math(text, width)
        lines.append(f"${sym}$:  " + wrapped[0])
        lines += ["        " + w for w in wrapped[1:]]
    axt.text(0.0, 1.0, "\n".join(lines), transform=axt.transAxes, va="top", ha="left", fontsize=9, linespacing=1.35)
    fig.suptitle(cfg["title"], x=0.01, y=1.035, ha="left", fontsize=11.5)
    fig.text(0.01, 0.99, "Model: $E\\{Y(a) \\mid X, \\eta\\} = b(\\eta) + X'\\beta + \\alpha(\\eta, a) + (a - a_{\\rm ref}) Z'\\tau$,"
             "  $Q = X'\\gamma + \\eta$,  $A = s(Q)$.  Lines: mean of 3 role rotations; bands: their range. "
             "Utility: mean change among units whose new and current doses are supported at their $\\eta$.",
             ha="left", fontsize=9, color="#3d3c38")
    return fig, record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=sorted(SETTINGS))
    a = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        print("==", name, flush=True)
        with plt.rc_context(RC):
            fig, rec = figure(name, SETTINGS[name]())
            fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
            fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        json.dump(rec, open(FIG / f"{name}.json", "w"), indent=1, default=float)
        print("wrote", FIG / f"{name}.png", flush=True)


if __name__ == "__main__":
    main()
