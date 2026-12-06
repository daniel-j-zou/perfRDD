"""ACA premium tax credit as a dose schedule: support and first estimates (Claude, 2026-12-05).

Data: ``experiments.datasets.aca_subsidy.adapter`` (CPS ASEC, coverage years 2018-2025).
Score Q = log(tax-unit income / HHS guideline); dose A = applicable percentage (percent of
income expected for the benchmark plan); reference a_ref = 8.5 (the ARPA/IRA cap, held by
everyone at 400% or more in 2021-2025). Outcome: insured (default) or marketplace coverage,
fitted as a linear probability model (the logit version of the GLM note is not built here).

Estimator as in ``methods/dose_schedule.estimate`` with one change: the first stage (OLS of Q
on X) uses every adult of its fold, including those without a defined dose (income below 139%,
or at 400% or more in 2018-2020), so the dose window does not truncate it; the outcome fit uses
units with a defined dose; psi_hat(q, a) averages over every evaluation-fold adult with income
at 139-600% of the guideline.

    python -m experiments.scripts.aca_dose [--outcome insured|marketplace|subsidized] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.datasets.aca_subsidy import adapter as ad
from experiments.methods import dose_schedule as ds

OUT = Path(__file__).resolve().parents[1] / "runs" / "dose_schedule"
EDGES_PCT = np.array([139, 175, 200, 250, 300, 350, 400, 500, 600.0])
A_GRID = np.array([0.0, 2.0, 4.0, 6.0, 8.5, 9.5])
A_REF = 8.5


def setup(outcome="insured", work=True, occupation=True):
    d = ad.load()
    X, names = ad.design(d, work=work, occupation=occupation)
    A = d.A.to_numpy(float)
    A_fill = np.where(np.isfinite(A), A, -1.0)                  # -1: outside the fitted range
    Z = d[["age", "female", "ba_plus"]].to_numpy(float)
    Z = Z - Z.mean(0)
    basis = ds.DoseBasis(A_REF, 9.86, l=4, a_lo=0.0)
    prob = ds.DoseProblem(d.Q.to_numpy(float), X, A_fill, d[outcome].to_numpy(float), Z, basis, a_lo=0.0)
    region = ((d.fpl_pct >= EDGES_PCT[0]) & (d.fpl_pct < EDGES_PCT[-1])).to_numpy()
    return d, prob, region


def baseline_cols(prob, T, kind):
    """Extra baseline columns: none ("x"), a spline in the fitted score T ("t_spline"), or a spline in
    the score Q itself ("q_spline"; the dose effect is then identified only by the change of schedule)."""
    if kind == "x":
        return None
    v = T if kind == "t_spline" else prob.Q
    lo, hi = np.quantile(v[prob.in_range], [0.005, 0.995])
    return ds.bspline(v, lo, hi, 8)[:, 1:]


def estimate(prob, region, cluster, seed=0, K=None, k=None, extra=None):
    n = len(prob.Y)
    fold = ds.make_folds(n, seed, cluster)
    n_fit = (prob.in_range & (fold == 1)).sum()
    K = K or max(3, int(round(n_fit ** 0.2)))
    k = k or max(3, int(round(n_fit ** (1 / 7))))
    edges = np.log(EDGES_PCT / 100.0)
    out = []
    for r0, r1, r2 in ds.ROTATIONS:
        _, eta, _ = ds.first_stage(prob.Q, prob.X, fold == r0)
        fit = ds.outcome_fit(prob, eta, fold == r1, K, k, extra_cols=extra)
        ev = (fold == r2) & region
        psi, cnt = ds.psi_bins(fit, eta[ev], prob.Z[ev], prob.Q[ev], edges, A_GRID, A_REF)
        out.append(psi)
    psi = np.mean(out, axis=0)
    return psi, np.array(out), edges, K, k


def coverage(eta, A, Q, region, edges, band=0.25, probs=(0.025, 0.975)):
    """Share of each score bin's adults (139-600%) whose eta lies in the eta range of adults given dose a."""
    b = np.clip(np.searchsorted(edges, Q[region], side="right") - 1, 0, len(edges) - 2)
    er = eta[region]
    cov = np.zeros((len(edges) - 1, len(A_GRID)))
    for j, a in enumerate(A_GRID):
        m = np.isfinite(A) & (np.abs(A - a) <= band)
        if m.sum() < 30:
            continue
        lo, hi = np.quantile(eta[m], probs)
        inside = (er >= lo) & (er <= hi)
        cov[:, j] = np.bincount(b, weights=inside, minlength=len(edges) - 1) / np.maximum(np.bincount(b, minlength=len(edges) - 1), 1)
    return cov


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outcome", default="insured", choices=["insured", "marketplace", "subsidized"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_occupation", action="store_true")
    p.add_argument("--baseline", default="x", choices=["x", "t_spline", "q_spline"])
    a = p.parse_args()
    d, prob, region = setup(a.outcome, occupation=not a.no_occupation)
    cluster = d.hh.to_numpy()
    gam, eta_all, T = ds.first_stage(prob.Q, prob.X, np.ones(len(prob.Q), bool))
    r2 = 1 - np.var(eta_all) / np.var(prob.Q)
    psi, psi_rot, edges, K, k = estimate(prob, region, cluster, seed=a.seed,
                                         extra=baseline_cols(prob, T, a.baseline))
    j0 = int(np.argmin(np.abs(A_GRID - A_REF)))
    eff = psi - psi[:, [j0]]
    sd = (psi_rot - psi_rot[:, :, [j0]]).std(0)
    A = d.A.to_numpy(float)
    cov = coverage(eta_all, A, prob.Q, region, edges)
    print(f"== ACA dose schedule, Y = {a.outcome} (linear probability), baseline {a.baseline}; n = {len(prob.Q)}, "
          f"fitted (dose defined) = {int(prob.in_range.sum())}, region 139-600% = {int(region.sum())}")
    print(f"R2(Q on X) = {r2:.3f}, sd(eta) = {eta_all.std():.3f}, sd(T) = {T.std():.3f}; K = {K}, k = {k}; "
          f"mean Y in region = {prob.Y[region].mean():.3f}")
    bq = np.clip(np.searchsorted(edges, prob.Q, side="right") - 1, 0, len(edges) - 2)
    print("doses observed by bin (defined-dose adults): schedule, n, dose range")
    for i in range(len(edges) - 1):
        m = (bq == i) & region & np.isfinite(A)
        parts = []
        for s, lab in ((0, "2018-20"), (1, "2021-25")):
            mm = m & (d.arpa.to_numpy() == s)
            if mm.sum():
                parts.append(f"{lab}: n={mm.sum():6d} A {np.nanmin(A[mm]):4.2f}-{np.nanmax(A[mm]):4.2f}")
            else:
                parts.append(f"{lab}: none")
        print(f"  {EDGES_PCT[i]:4.0f}-{EDGES_PCT[i+1]:4.0f}%  " + " | ".join(parts))
    print(f"effect on {a.outcome} vs a = {A_REF} (percentage points): estimate (rotation sd, coverage)")
    print("income bin    " + " ".join("%19s" % f"a={x:g}" for x in A_GRID))
    for i in range(len(edges) - 1):
        cells = ["%6.2f(%4.2f,%3.0f%%)" % (100 * e, 100 * v, 100 * c) for e, v, c in zip(eff[i], sd[i], cov[i])]
        print(f"{EDGES_PCT[i]:4.0f}-{EDGES_PCT[i+1]:4.0f}%   " + " ".join("%19s" % c for c in cells))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"aca_{a.outcome}" + ("" if a.baseline == "x" else f"_{a.baseline}") + ("_noocc" if a.no_occupation else "") + (f"_seed{a.seed}" if a.seed else "")
    json.dump({"outcome": a.outcome, "baseline": a.baseline, "edges_pct": EDGES_PCT.tolist(), "a_grid": A_GRID.tolist(), "a_ref": A_REF,
               "effect": eff.tolist(), "rotation_sd": sd.tolist(), "coverage": cov.tolist(), "R2": r2,
               "K": K, "k": k, "n": int(len(prob.Q)), "n_fit": int(prob.in_range.sum()), "n_region": int(region.sum())},
              open(OUT / f"{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
