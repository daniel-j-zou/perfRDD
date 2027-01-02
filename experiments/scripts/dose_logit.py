"""Dose settings with a binary outcome, refitted with the logit of the GLM note.

Model (manuscript ``binary_outcome_vlbw.tex``, with the treatment state d replaced by a dose):
Y(a) given (X, eta) is Bernoulli with mean F{u(a, X, eta)}, F logistic,
u = b(eta) + X'beta + alpha(eta, a) + (a - a_ref) Z'tau, fitted by unpenalized maximum likelihood
(``dose_schedule.outcome_fit(link="logit")``) on the same folds, splines and covariates as the
linear fits of ``dose_settings_figures.py``. The utility of a change of schedule is reported on the
note's two scales, as a change from today's schedule and without a cost:

- probability scale (the note's target): mean of F{u(a_new)} - F{u(a_today)}, in percentage points;
- log-odds scale: mean of u(a_new) - u(a_today).

The means are over the evaluation units themselves, each with its own (X_i, eta_i), whose new and
current doses are both supported at their eta (SUPPORT_RULE "both"); the linear probability fit is
computed beside them on the same units. No cost, as in the linear figures.

Where a cell of (eta, dose) has no events or only events, the likelihood pushes its log-odds towards
infinity. F caps the effect of that on the probability scale; the log-odds mean has no such cap, so
it is recorded a second time with every unit's change limited to +-5 (``logodds_cap5``; 5 log-odds
multiply the odds by 148), with the median and the share of units beyond 5.

The size of an effect at doses far below today's depends on which units count as supported. The rule
of the linear figures compares a unit's eta with the range of eta in a quantile cell of the dose, and
the end cells can be wide. So the utilities are recorded a second time under a local rule (``U_local``):
at least 25 units of the fitting fold within 0.25 sd of the unit's eta and 5% of the dose range of the
dose, for both today's dose and the new one.

Also recorded: the convergence of the fits, the out-of-fold Brier score of both models, the share
of evaluation units whose linear prediction leaves [0, 1], and the same utilities for other
splits into folds (``--seeds``).

    python -m experiments.scripts.dose_logit cwbh_wa_fulltime_q1_4 ccb_food_insecure --seeds 5
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from experiments.methods import dose_schedule as ds
from experiments.scripts import dose_schedule_apply as app
from experiments.scripts import dose_settings_figures as dsf
from experiments.scripts.dose_schedule_redesign import solve_budget

WA = ("employed_q1_4", "recall_q1_4", "wage90_q1_4", "fulltime_q1_4", "employed_pre", "wage90_pre", "fulltime_pre")
UI_THETAS = np.round(np.arange(0.3, 1.0001, 0.05), 3)
SCALES = ("lpm", "prob", "logodds", "logodds_cap5")
RECORDED = SCALES + ("logodds_median", "share_beyond_5")
CAP = 5.0
LOCAL = dict(m=25, eta_sd=0.25, dose_range=0.05)


def lending_default():
    """Lending Club 36-month loans, 2009-2013 (as dose_schedule_apply.lending), Y = charged off."""
    c = app.lending(argparse.Namespace(outcome=None))
    prob = c["prob"]
    A = prob.A
    return dict(
        title="Lending Club 36-month loans issued 2009-2013: Y = charged off", prob=prob,
        cluster=np.arange(len(A)), extra=None, band=lambda a: 0.5, doses=[9.0, 15.0, 18.0],
        dose_fmt=lambda a: f"$a$ = {a:g}%", a_grid=np.linspace(6.0, 22.0, 33), dose_xlabel="dose $a$ = interest rate (%)",
        ylab="charged off vs. 12%",
        families=[dict(fn=lambda th, e: np.clip(th * A[e], 6.0, 22.0), thetas=np.round(np.arange(0.7, 1.3001, 0.05), 3), theta0=1.0,
                       xlabel="every interest rate scaled by $\\theta$", title="Utility")],
        defs=[("Y", "1 if the loan was charged off, 0 if fully paid; mean "),
              ("A", "interest rate (%), set by the sub-grade and the issue month's rate table; reference 12%"),
              ("Q", "sub-grade rank (A1 = 1, ..., G5 = 35)"),
              ("X", "log income, debt-to-income, delinquencies, inquiries, accounts, utilization, public records, log revolving "
                    "balance, log amount, employment length, credit history, home ownership, purpose, verification, issue quarter"),
              ("\\eta", "$Q - X'\\hat\\gamma$: Lending Club's information beyond the borrower data"),
              ("Z", "log income, debt-to-income"), ("U", "every interest rate multiplied by $\\theta$, kept inside 6-22%")])


def dsh_exit():
    """Medicare DSH, Y = hospital absent from the FY t+2 Impact File. All hospitals: the restriction of
    dose_settings_figures.dsh to hospitals with a cost report from May 2010 would select on exit."""
    from experiments.datasets.medicare_dsh import adapter as ad
    c = dsf.dsh("gov")
    s = ad.load_dose(outcome="exit")
    e, fn = s.extras, s.feature_names
    A = e["A"]
    Z = s.X[:, [fn.index(z) for z in e["Z_names"] if z in fn]]
    a_bar = float(np.quantile(A, 0.98))
    prob = ds.DoseProblem(s.Q, s.X, A, s.Y, Z - Z.mean(0), ds.DoseBasis(0.0, a_bar, l=3), a_lo=0.0)
    defs = [("Y", "1 if the hospital is absent from the FY $t+2$ Impact File (closure, conversion or a new CCN); mean ")] + c["defs"][1:]
    return dict(c, title="Medicare DSH (IPPS hospitals, FY 2008-13): Y = hospital gone two years later", prob=prob,
                cluster=e["unit_id"], ylab="gone vs. no DSH", a_grid=np.round(np.linspace(0.0, a_bar, 31), 3), defs=defs,
                families=[dict(c["families"][0], fn=lambda th, i: np.clip(th * A[i], 0.0, a_bar))])


def ui_budget(prob, weeks, x):
    """Inputs of ``budget_rates``: weeks paid, the uncapped benefit / cap, and the caps to try."""
    return dict(weeks=weeks, x=x, kappas=np.round(np.arange(0.84, 1.001, 0.02), 3))


def config(name):
    if name == "lending_default":
        return lending_default()
    if name == "dsh_exit":
        return dsh_exit()
    cfg = dsf.SETTINGS[name]()
    if name.startswith("cwbh"):
        prob = cfg["prob"]
        x = np.exp(prob.Q)
        fam = dict(cfg["families"][0], thetas=UI_THETAS)
        cfg = dict(cfg, families=[fam])
        from experiments.datasets.ui_cwbh import adapter as ad
        if name == "cwbh_exhausted":
            s = ad.load_dose(outcome="exhausted")
            d = ad.dose_frame()
            d = d[np.isfinite(d.exhausted)].reset_index(drop=True)
            assert len(d) == len(s.Q) and np.allclose((d.s / d.s_cap).to_numpy(), s.Q)
            w = d.weeks_paid.to_numpy(float)
        else:
            s = ad.load_wa(name[len("cwbh_wa_"):])
            w = s.extras["outcomes"]["weeks_paid"]
        keep, _ = app._cwbh_sample(s, "main")
        assert np.allclose(np.log(s.Q)[keep], prob.Q) and np.isfinite(w[keep]).all()
        cfg["budget_ui"] = ui_budget(prob, w[keep], x)
    return cfg


def _local(prob, fits, e, r):
    """Support by neighbours: at least LOCAL["m"] fitting-fold units near (eta, dose); see the module notes."""
    fit, eta, ev, fi = fits[r]
    f = np.where(fi & prob.in_range)[0]
    lo, hi = np.quantile(prob.A[f], [0.01, 0.99])
    se, sa = LOCAL["eta_sd"] * eta[f].std(), LOCAL["dose_range"] * (hi - lo)
    tree = cKDTree(np.column_stack([eta[f] / se, prob.A[f] / sa]))

    def near(a, i=slice(None)):
        """Support at doses a of the evaluation units e[i] (all of them by default)."""
        return tree.query(np.column_stack([eta[e][i] / se, a / sa]), k=[LOCAL["m"]], p=np.inf,
                          distance_upper_bound=1.0)[0][:, 0] <= 1.0
    return near


def _cells(prob, fits, e, r):
    fit, eta, ev, fi = fits[r]
    f = np.where(fi & prob.in_range)[0]
    return lambda a: dsf.supported(eta[f], prob.A[f], eta[e], a)


def utilities(prob, lin, log, extra, dose_fn, thetas, support=_cells):
    """{scale: (3, T)} changes from today's doses, and the supported share (3, T). Units count when both
    today's and the new dose are supported, by ``support`` (_cells: the rule of the linear figures)."""
    a_ref = prob.basis.a_ref
    U = {k: np.full((3, len(thetas)), np.nan) for k in RECORDED}
    sup = np.full((3, len(thetas)), np.nan)
    for r in range(3):
        _, eta, ev, _ = lin[r]
        e = np.where(ev & prob.in_range)[0]
        ok_at = support(prob, lin, e, r)
        ok0 = ok_at(prob.A[e])
        ex = None if extra is None else extra[e]
        for j, th in enumerate(thetas):
            a1 = dose_fn(th, e, r) if dose_fn.__code__.co_argcount == 3 else dose_fn(th, e)
            if a1 is None:
                continue
            ok = ok_at(a1) & ok0
            arg = (eta[e], prob.X[e], prob.Z[e], a1, prob.A[e], a_ref, ex)
            U["lpm"][r, j] = ds.effect(lin[r][0], *arg)[0][ok].mean()
            p, l = ds.effect(log[r][0], *arg)
            U["prob"][r, j], U["logodds"][r, j] = p[ok].mean(), l[ok].mean()
            U["logodds_cap5"][r, j], U["logodds_median"][r, j] = np.clip(l[ok], -CAP, CAP).mean(), np.median(l[ok])
            U["share_beyond_5"][r, j] = np.mean(np.abs(l[ok]) > CAP)
            sup[r, j] = ok.mean()
    return U, sup


def budget_rates(prob, b, cluster, seed):
    """(3, K) rate multipliers that keep predicted spending at today's at each cap: the mean over all
    evaluation units of weeks paid x benefit / cap. Weeks paid come from a linear dose model on the same
    claims; a unit whose two doses are not both supported keeps its observed weeks. (The budget-neutral
    panel of the linear figures asked for support of the new dose only, so its rates differ slightly.)"""
    pw = ds.DoseProblem(prob.Q, prob.X, prob.A, b["weeks"], prob.Z, prob.basis, a_lo=prob.a_lo)
    fw, _, _ = dsf.fits_for(pw, cluster, seed=seed)
    t = np.full((3, len(b["kappas"])), np.nan)
    for r in range(3):
        fit, eta, ev, _ = fw[r]
        e = np.where(ev & prob.in_range)[0]
        ok_at = _cells(prob, fw, e, r)
        ok0, x, w0 = ok_at(prob.A[e]), b["x"][e], b["weeks"][e]
        g0 = ds.gain(fit, eta[e], prob.Z[e], prob.A[e], 1.0)
        c0 = np.mean(w0 * prob.A[e])
        for j, kap in enumerate(b["kappas"]):
            def cost(m):
                a1 = np.clip(m * x, prob.a_lo, kap)
                return np.mean((w0 + (ok_at(a1) & ok0) * (ds.gain(fit, eta[e], prob.Z[e], a1, 1.0) - g0)) * a1)
            t[r, j] = solve_budget(cost, c0, 0.5, 3.0, iters=25)
    return t


def quality(prob, lin, log, extra):
    """Out-of-fold Brier scores, and predictions outside [0, 1], at today's doses (units whose dose is supported)."""
    out = []
    for r in range(3):
        _, eta, ev, fi = lin[r]
        # an indicator that is all zeros in the fitting fold has no estimate; least squares can return any number for it
        seen = np.any(prob.X[fi & prob.in_range] != 0, axis=0)
        e = np.where(ev & prob.in_range)[0]
        e = e[_cells(prob, lin, e, r)(prob.A[e])]
        ex = None if extra is None else extra[e]
        res = []
        for fit in (lin[r][0], log[r][0]):
            res.append(fit.reference_index(eta[e], prob.X[e] * seen, ex) + ds.gain(fit, eta[e], prob.Z[e], prob.A[e], prob.basis.a_ref))
        y = prob.Y[e]
        out.append([np.mean((y - res[0]) ** 2), np.mean((y - expit(res[1])) ** 2), np.mean((res[0] < 0) | (res[0] > 1)),
                    np.mean((y - y.mean()) ** 2)])
    m = np.mean(out, 0)
    return dict(brier_lpm=m[0], brier_logit=m[1], share_lpm_outside_01=m[2], brier_constant=m[3])


def run(name, seeds=1, draw=True):
    cfg = config(name)
    prob, extra, cl = cfg["prob"], cfg["extra"], cfg["cluster"]
    y = prob.Y[prob.in_range]
    assert set(np.unique(y)) <= {0.0, 1.0}, name
    fam = cfg["families"][0]
    rec = {"name": name, "title": cfg["title"], "n_in_range": int(prob.in_range.sum()), "mean_Y": float(y.mean()),
           "theta": list(map(float, fam["thetas"])), "theta0": fam["theta0"], "support_rule": "both", "local_rule": LOCAL, "seeds": []}
    for seed in range(seeds):
        lin, K, k = dsf.fits_for(prob, cl, extra, seed=seed, extra_se=False)
        log, _, _ = dsf.fits_for(prob, cl, extra, seed=seed, link="logit")
        for a, b in zip(lin, log):
            assert np.array_equal(a[1], b[1])
        U, sup = utilities(prob, lin, log, extra, fam["fn"], fam["thetas"])
        Ul, sl = utilities(prob, lin, log, extra, fam["fn"], fam["thetas"], support=_local)
        row = {"seed": seed, "U": {s: U[s].tolist() for s in RECORDED}, "supported": sup.tolist(),
               "U_local": {s: Ul[s].tolist() for s in RECORDED}, "supported_local": sl.tolist(),
               "fits": [f[0].info for f in log]}
        if "budget_ui" in cfg:
            b = cfg["budget_ui"]
            t = budget_rates(prob, b, cl, seed)
            kap = b["kappas"]

            def dose(j, e, r):
                return None if np.isnan(t[r, j]) else np.clip(t[r, j] * b["x"][e], prob.a_lo, kap[j])
            Ub, sb = utilities(prob, lin, log, extra, dose, np.arange(len(kap)))
            row["budget"] = {"kappa": kap.tolist(), "rate": t.tolist(), "U": {s: Ub[s].tolist() for s in RECORDED}, "supported": sb.tolist()}
        if seed == 0:
            rec.update(K=K, k=k, quality=quality(prob, lin, log, extra))
            if draw:
                with plt.rc_context(dsf.RC):
                    fig = figure(name, cfg, rec, row, log)
                    fig.savefig(dsf.FIG / f"{name}_logit.png", dpi=170, bbox_inches="tight")
                    fig.savefig(dsf.FIG / f"{name}_logit.pdf", bbox_inches="tight")
                plt.close(fig)
        rec["seeds"].append(row)
    json.dump(rec, open(dsf.FIG / f"{name}_logit.json", "w"), indent=1, default=float)
    report(rec)
    return rec


def report(rec):
    row = rec["seeds"][0]
    q = rec["quality"]
    print(f"\n== {rec['name']}: n {rec['n_in_range']:,}, mean Y {rec['mean_Y']:.4f}; converged {[f['converged'] for f in row['fits']]}, "
          f"separated {[f['separated'] for f in row['fits']]}; Brier linear {q['brier_lpm']:.5f} logit {q['brier_logit']:.5f} "
          f"constant {q['brier_constant']:.5f}; "
          f"linear outside [0,1] {q['share_lpm_outside_01']:.3f}")
    blocks = [("theta", rec["theta"], row["U"], row["supported"])]
    if "budget" in row:
        b = row["budget"]
        blocks.append(("kappa", b["kappa"], b["U"], b["supported"]))
    for lab, xs, U, sup in blocks:
        print(f"  {lab:>6s} {'linear, pp':>24s} {'logit, pp':>24s} {'logit, log-odds':>27s} {'log-odds, capped at 5':>27s}  beyond 5  supported")
        for j, x in enumerate(xs):
            c = []
            for s, m in zip(SCALES, (100, 100, 1, 1)):
                v = m * np.array(U[s])[:, j]
                c.append(f"{v.mean():+7.3f} ({v.min():+7.3f},{v.max():+7.3f})")
            print(f"  {x:6.2f} " + " ".join(c) + f"   {np.mean(np.array(U['share_beyond_5'])[:, j]):6.4f}   {np.mean(np.array(sup)[:, j]):.2f}", flush=True)


def figure(name, cfg, rec, row, log):
    """A, B: alpha on the log-odds scale; C: utility on the probability scale, logit and linear;
    D: utility on the log-odds scale (unit changes capped at +-5); E, F (UI): the budget-neutral family on both scales."""
    prob = cfg["prob"]
    _, eta_all, _ = ds.first_stage(prob.Q, prob.X, np.ones(len(prob.Q), bool))
    inr = prob.in_range
    grid_e = np.linspace(*np.quantile(eta_all[inr], [0.025, 0.975]), 200)
    r2 = 1 - np.var(eta_all) / np.var(prob.Q)

    def eta_range(a):
        near = inr & (np.abs(prob.A - a) <= cfg["band"](a))
        return np.quantile(eta_all[near], [0.025, 0.975]) if near.sum() > 30 else (np.nan, np.nan)

    b = row.get("budget")
    n_p = 6 if b else 4
    fig = plt.figure(figsize=(4.4 * n_p + 0.4, 6.0))
    gs = fig.add_gridspec(2, n_p, height_ratios=[3.0, 1.6], hspace=0.6, wspace=0.85, left=0.03, right=0.98)

    def band(ax, x, cur, inside, color, label, marker=""):
        m = cur.mean(0)
        ax.fill_between(x[inside], cur.min(0)[inside], cur.max(0)[inside], color=color, alpha=0.18, lw=0)
        ax.plot(x[inside], m[inside], marker + "-", color=color, lw=1.8, ms=2.5, label=label)
        ax.plot(x, np.where(inside, np.nan, m), color=color, ls="--", lw=1.0)
        return (cur.min(0)[inside].min(), cur.max(0)[inside].max()) if inside.any() else (0.0, 0.0)

    ax = fig.add_subplot(gs[0, 0])
    lims = [(0.0, 0.0)]
    for c, a in zip(dsf.DOSE_COLORS, cfg["doses"]):
        lo, hi = eta_range(a)
        lims.append(band(ax, grid_e, dsf.surface(prob, log, grid_e, np.full(len(grid_e), a)), (grid_e >= lo) & (grid_e <= hi), c,
                         cfg["dose_fmt"](a)))
    dsf._ylim(ax, max(-6.0, min(v[0] for v in lims)), min(6.0, max(v[1] for v in lims)))   # separated fits run to +-thousands
    ax.set_xlabel("latent part $\\eta$ of the score $Q$")
    ax.set_ylabel("$\\hat\\alpha(\\eta, a)$ (log-odds)")
    ax.legend(frameon=False, loc="best", handlelength=1.5)
    dsf._title(ax, "A. $\\hat\\alpha$ by $\\eta$, at the mean $Z$ (dashed: unsupported)")

    ax = fig.add_subplot(gs[0, 1])
    g = np.asarray(cfg["a_grid"], float)
    rng = np.array([eta_range(a) for a in g])
    lims = [(0.0, 0.0)]
    for c, q in zip(dsf.ETA_COLORS, (0.25, 0.5, 0.75)):
        e = float(np.quantile(eta_all[inr], q))
        lims.append(band(ax, g, dsf.surface(prob, log, np.full(len(g), e), g), (rng[:, 0] <= e) & (e <= rng[:, 1]), c,
                         f"$\\eta$ = {e:+.2f} ({q:.0%} quantile)", "o"))
    dsf._ylim(ax, max(-6.0, min(v[0] for v in lims)), min(6.0, max(v[1] for v in lims)))   # separated fits run to +-thousands
    ax.axvline(prob.basis.a_ref, color=dsf.GREY, lw=0.7, ls=":")
    ax.set_xlabel(cfg["dose_xlabel"])
    ax.set_ylabel("$\\hat\\alpha(\\eta, a)$ (log-odds)")
    ax.legend(frameon=False, loc="best", handlelength=1.5, fontsize=8.5)
    dsf._title(ax, "B. $\\hat\\alpha$ by dose, at the mean $Z$ (dotted: reference)")

    def upanel(j, x, U, sup, scale, xlabel, title, x0, local=None):
        ax = fig.add_subplot(gs[0, j])
        x = np.asarray(x, float)
        curves = [("prob", dsf.BLUE, "logit"), ("lpm", dsf.DOSE_COLORS[1], "linear model")] if scale == "prob" else \
            [("logodds_cap5", dsf.BLUE, "logit")]
        far = np.mean(np.array(U["share_beyond_5"], float), 0) > DIVERGES
        for s, c, lab in curves:
            v = np.array(U[s], float) * (100 if scale == "prob" else 1)
            ok = np.isfinite(v).all(0)
            if s != "lpm" and (ok & far).any():
                ax.plot(x[ok & far], v.mean(0)[ok & far], "o", mfc="white", mec=c, ms=5, zorder=5)
            ax.fill_between(x[ok], v.min(0)[ok], v.max(0)[ok], color=c, alpha=0.18 if s != "lpm" else 0.10, lw=0)
            ax.plot(x[ok], v.mean(0)[ok], "o-" if s != "lpm" else "--", color=c, lw=1.8, ms=3, label=lab)
        if local is not None:
            v = np.array(local["prob" if scale == "prob" else "logodds_cap5"], float) * (100 if scale == "prob" else 1)
            ax.plot(x, v.mean(0), "-", color="#3d3c38", lw=1.1, label="logit, local support rule")
            if scale != "prob":
                ax.legend(frameon=False, loc="best", handlelength=1.8, fontsize=8.5)
        ax.axhline(0, color=dsf.GREY, lw=0.7)
        ax.axvline(x0, color=dsf.GREY, lw=0.7, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("$U - U$(today) " + ("(pp)" if scale == "prob" else "(log-odds)"))
        if scale == "prob":
            ax.legend(frameon=False, loc="best", handlelength=1.8, fontsize=8.5)
        ax2 = ax.twinx()
        ax2.plot(x, np.mean(sup, 0), color=dsf.GREY, lw=1.1, ls=":")
        ax2.set_ylim(0, 1.02)
        ax2.tick_params(axis="y", colors=dsf.GREY, labelsize=8.5)
        ax2.set_ylabel("supported share (dotted)", color=dsf.GREY, fontsize=8.5)
        if scale == "logodds":
            ax.set_ylabel("$U - U$(today) (log-odds)\neach unit's change capped at $\\pm 5$", fontsize=9.5)
        dsf._title(ax, title)

    fam = cfg["families"][0]
    upanel(2, fam["thetas"], row["U"], row["supported"], "prob", fam["xlabel"], "C. Utility, probability scale", fam["theta0"], row["U_local"])
    upanel(3, fam["thetas"], row["U"], row["supported"], "logodds", fam["xlabel"], "D. Utility, log-odds scale", fam["theta0"], row["U_local"])
    if b:
        t84 = np.array(b["rate"], float)[:, 0]
        xl = ("cap $\\kappa$ / today's cap (rate set by the budget:\n"
              f"$\\times${np.nanmin(t84):.2f} to {np.nanmax(t84):.2f} at $\\kappa$ = {b['kappa'][0]:g}, by rotation)")
        upanel(4, b["kappa"], b["U"], b["supported"], "prob", xl, "E. Budget-neutral, probability", 1.0)
        upanel(5, b["kappa"], b["U"], b["supported"], "logodds", xl, "F. Budget-neutral, log-odds", 1.0)

    axt = fig.add_subplot(gs[1, :])
    axt.axis("off")
    lines = []
    for sym, text in cfg["defs"]:
        if sym == "Y":
            text += f"{rec['mean_Y']:.3f}; units with a defined dose: {rec['n_in_range']:,}"
        if sym == "\\eta":
            text += f"; $R^2$ of $Q$ on $X$ = {r2:.2f}"
        w = dsf.wrap_math(text, int(44 * n_p))
        lines += [f"${sym}$:  " + w[0]] + ["        " + t for t in w[1:]]
    axt.text(0.0, 1.0, "\n".join(lines), transform=axt.transAxes, va="top", ha="left", fontsize=9, linespacing=1.35)
    fig.suptitle(cfg["title"], x=0.01, y=1.065, ha="left", fontsize=11.5)
    fig.text(0.01, 0.99, "Model: logit $P\\{Y(a) = 1 \\mid X, \\eta\\} = b(\\eta) + X'\\beta + \\alpha(\\eta, a) + (a - a_{\\rm ref}) Z'\\tau$,"
             "  $Q = X'\\gamma + \\eta$,  $A = s(Q)$.  Lines: mean of 3 role rotations; bands: their range. "
             "Utility: units whose new and current doses are supported at their $\\eta$.\nHollow points: more than "
             f"{DIVERGES:.0%} of units change by over 5 log-odds (events or non-events missing there).", ha="left", fontsize=9, color="#3d3c38")
    return fig


# The change of schedule quoted for each family of settings: (prefix, theta, what it does).
HEADLINE = (("cwbh", 0.6, "every replacement rate at 60% of today's"), ("ccb", 0.0, "no benefit"), ("chip", 0.0, "no premium"),
            ("mips", 0.0, "no payment adjustment"), ("aca", 0.0, "no expected contribution"), ("dsh", 0.0, "no DSH add-on"),
            ("lending", 0.8, "every interest rate at 80% of today's"))
DIVERGES = 0.05      # above this share of units with a change beyond 5 log-odds, the setting has no usable logit answer


def headline(r_or_name, thetas):
    name = r_or_name
    th, what = next((t, w) for q, t, w in HEADLINE if name.startswith(q))
    j = int(np.argmin(np.abs(np.array(thetas, float) - th)))
    assert abs(thetas[j] - th) < 1e-9, name
    return j, th, what


def bootstrap(name, B):
    """Sampling error of the headline utilities: resample clusters with replacement, draw a new split into
    folds (copies of a cluster share a fold) and repeat the whole procedure -> <name>_logit_boot.json.
    Copies make the local support rule a little easier to meet."""
    cfg = config(name)
    prob, extra = cfg["prob"], cfg["extra"]
    fam = cfg["families"][0]
    j, th, _ = headline(name, fam["thetas"])
    _, cl = np.unique(cfg["cluster"], return_inverse=True)
    order, start = np.argsort(cl, kind="stable"), np.searchsorted(np.sort(cl), np.arange(cl.max() + 2))
    draws = {}
    for b in range(B):
        rng = np.random.default_rng(1000 + b)
        pick = rng.integers(0, cl.max() + 1, cl.max() + 1)
        idx = np.concatenate([order[start[c]:start[c + 1]] for c in pick])
        p = ds.DoseProblem(prob.Q[idx], prob.X[idx], prob.A[idx], prob.Y[idx], prob.Z[idx], prob.basis, a_lo=prob.a_lo)
        ex = None if extra is None else extra[idx]
        lin, _, _ = dsf.fits_for(p, cl[idx], ex, seed=1000 + b, extra_se=False)
        log, _, _ = dsf.fits_for(p, cl[idx], ex, seed=1000 + b, link="logit")
        for key, rule in (("U", _cells), ("U_local", _local)):
            U, _ = utilities(p, lin, log, ex, lambda t, i: fam["fn"](t, idx[i]), np.array([th]), support=rule)
            for s in ("lpm", "prob", "logodds_cap5"):
                draws.setdefault(key, {}).setdefault(s, []).append(float(U[s].mean()))
    json.dump({"name": name, "theta": th, "B": B, "draws": draws}, open(dsf.FIG / f"{name}_logit_boot.json", "w"), indent=1)
    print(name, "bootstrap sd:", {k: {s: round(float(np.std(v, ddof=1)), 4) for s, v in d.items()} for k, d in draws.items()})


def _boot(name):
    f = dsf.FIG / f"{name}_logit_boot.json"
    return json.load(open(f))["draws"] if f.exists() else None


def verdict(r, j):
    """What the record says about the sign of the change at theta index j.

    no usable logit answer: more than DIVERGES of the units change by over 5 log-odds, or the logit
    predicts the evaluation folds no better than their mean. clear: the linear fit and both logit scales
    have one and the same sign in every rotation of the first split and in the mean of every split, the local
    support rule gives that sign too, and the bootstrap intervals under both rules exclude zero (`no sampling
    error`: no bootstrap was run). models
    differ: linear and logit are each stable over rotations and splits, with opposite signs. unclear:
    anything else. It is about the sign only, not the size and not whether the design is credible."""
    row, q = r["seeds"][0], r["quality"]
    if np.mean(np.array(row["U"]["share_beyond_5"], float)[:, j]) > DIVERGES:
        return "no usable logit answer (diverges)"
    if q["brier_logit"] >= q["brier_constant"]:
        return "no usable logit answer (predicts no better than the mean)"

    def sign(s):
        v = list(np.array(row["U"][s], float)[:, j]) + [np.mean(np.array(x["U"][s], float)[:, j]) for x in r["seeds"]]
        return 1 if min(v) > 0 else -1 if max(v) < 0 else 0
    a, b, c = sign("lpm"), sign("prob"), sign("logodds_cap5")
    loc = [np.sign(np.mean(np.array(row["U_local"][s], float)[:, j])) for s in ("lpm", "prob", "logodds_cap5")]
    if a and a == b == c and all(v == a for v in loc):
        boot = _boot(r["name"])
        if boot is None:
            return "clear (no sampling error)"
        q = [np.quantile(v, [0.025, 0.975]) for d in boot.values() for v in d.values()]
        return "clear" if all(np.sign(lo) == np.sign(hi) == a for lo, hi in q) else "unclear"
    return "models differ" if a * b < 0 else "unclear"


def summary():
    """Markdown table of every saved record at its headline change of schedule -> settings/LOGIT_SUMMARY.md."""
    rows = ["# Binary dose settings: linear fit against the logit, on both utility scales", "",
            "Generated by `python -m experiments.scripts.dose_logit --summary` from the `*_logit.json` records here; do not edit.",
            "Change in utility from today's schedule, no cost. Cells: mean of the 3 role rotations (their range) for the first random",
            "split; `splits` is the range of that mean over the random splits. These ranges are not confidence intervals; `95%` is a",
            "rough one, the percentile interval of 40 to 100 cluster-bootstrap repeats of the whole procedure (`--boot`), where computed.", "",
            f"- `log-odds, capped`: each unit's change limited to +-5. `>5`: the share of units at that limit.",
            f"- `local`: the logit, probability scale, counting only units with at least {LOCAL['m']} fitting-fold neighbours (within",
            f"  {LOCAL['eta_sd']:g} sd of eta and {LOCAL['dose_range']:.0%} of the dose range) at both doses; `supported` is the share under the main and the local rule.",
            "- `Brier`: out-of-fold mean squared error of the linear fit / the logit / the mean of Y.",
            "- `events/par`: the rarer outcome's count over the rank of the design, smallest of the 3 fits. `sep.`: fits (of 3) that are",
            "  separated, so some fitted probabilities are 0 or 1 and their log-odds arbitrary.",
            "- `sign`: " + " ".join(verdict.__doc__.split("\n\n")[1].split()).replace("DIVERGES", f"{DIVERGES:.0%}"), "",
            "| setting | change | n | mean Y | linear, pp | logit, pp | splits | local | log-odds, capped | splits | >5 | supported | Brier | events/par | sep. | sign |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(dsf.FIG.glob("*_logit.json")):
        r = json.load(open(f))
        j, th, what = headline(r["name"], r["theta"])
        boot = _boot(r["name"])

        def ci(s, m, d, key="U"):
            return "" if boot is None else "; 95% {:+.{d}f} to {:+.{d}f}".format(*(m * np.quantile(boot[key][s], [0.025, 0.975])), d=d)
        row, q = r["seeds"][0], r["quality"]

        def cell(s, m, d, key="U"):
            v = m * np.array(row[key][s], float)[:, j]
            return f"{v.mean():+.{d}f} ({v.min():+.{d}f}, {v.max():+.{d}f})"

        def splits(s, m, d):
            v = [m * np.mean(np.array(x["U"][s], float)[:, j]) for x in r["seeds"]]
            return "one split" if len(v) == 1 else f"{min(v):+.{d}f} to {max(v):+.{d}f} ({len(v)})"
        far = np.mean(np.array(row["U"]["share_beyond_5"], float)[:, j])
        share = [np.mean(np.array(row[k], float)[:, j]) for k in ("supported", "supported_local")]
        rows.append(f"| {r['name']} | {what} | {r['n_in_range']:,} | {r['mean_Y']:.3f} | {cell('lpm', 100, 2)}{ci('lpm', 100, 2)} | {cell('prob', 100, 2)}{ci('prob', 100, 2)} | "
                    f"{splits('prob', 100, 2)} | {cell('prob', 100, 2, 'U_local')}{ci('prob', 100, 2, 'U_local')} | {cell('logodds_cap5', 1, 3)}{ci('logodds_cap5', 1, 3)} | {splits('logodds_cap5', 1, 3)} | "
                    f"{far:.1%} | {share[0]:.0%} / {share[1]:.0%} | {q['brier_lpm']:.4f} / {q['brier_logit']:.4f} / {q['brier_constant']:.4f} | "
                    f"{min(x['events'] / x['rank'] for x in row['fits']):.1f} | {sum(x['separated'] for x in row['fits'])} | {verdict(r, j)} |")
    (dsf.FIG / "LOGIT_SUMMARY.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--boot", type=int, default=0, help="only draw this many cluster-bootstrap samples of the headline utilities")
    p.add_argument("--summary", action="store_true", help="write the comparison table from the saved records")
    p.add_argument("--seeds", type=int, default=1, help="number of random splits into folds; the figure uses the first")
    a = p.parse_args()
    for name in a.names:
        bootstrap(name, a.boot) if a.boot else run(name, a.seeds)
    if a.summary:
        summary()


if __name__ == "__main__":
    main()
