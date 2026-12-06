"""MIPS payment adjustments as a dose schedule: support and first estimates (Claude, 2026-12-05).

Data: ``experiments.datasets.mips_qpp.adapter`` (QPP Experience public-use files). Score Q = MIPS
final score in performance year t; dose A = payment adjustment (%) applied in year t + 2;
reference a_ref = 0 (no adjustment). One schedule per performance year. Outcomes from the year
t + 2 file: ``present`` (still in MIPS), ``score_next``, ``apm_next``; binary outcomes are fitted
as linear probability models.

Estimator as in ``methods/dose_schedule.estimate``: first stage (OLS of Q on X) on one fold,
outcome fit on another, psi_hat(q, a) averaged over the third, three rotations; folds by practice.
``--baseline q_spline`` adds a spline in Q to the outcome fit, so the dose effect is identified
only by the differences between the years' schedules at the same score.

    python -m experiments.scripts.mips_dose [--outcome present|score_next|apm_next] [--baseline x|q_spline]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.datasets.mips_qpp import adapter as ad
from experiments.methods import dose_schedule as ds

OUT = Path(__file__).resolve().parents[1] / "runs" / "dose_schedule"
EDGES = np.array([0, 15, 30, 45, 60, 75, 85, 95, 100.001])
A_GRID = np.array([-9.0, -6.0, -4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 1.75])
A_REF = 0.0


def setup(outcome="present", drop_years=()):
    d = ad.load()
    if drop_years:
        d = d[~d.year.isin(drop_years)].reset_index(drop=True)
    if outcome == "score_next":
        d = d[d.present == 1].reset_index(drop=True)
    X, names = ad.design(d)
    A = d.adj.to_numpy(float)
    Z = d[["group", "small"]].to_numpy(float)
    Z = Z - Z.mean(0)
    a_lo, a_hi = float(np.floor(A.min())), float(np.quantile(A, 0.999))
    basis = ds.DoseBasis(A_REF, a_hi, l=4, a_lo=a_lo)
    prob = ds.DoseProblem(d.score.to_numpy(float), X, A, d[outcome].to_numpy(float), Z, basis, a_lo=a_lo)
    return d, prob


def baseline_cols(prob, kind):
    if kind == "x":
        return None
    return ds.bspline(prob.Q, 0.0, 100.0, 8)[:, 1:]


def estimate(prob, cluster, seed=0, extra=None):
    fold = ds.make_folds(len(prob.Y), seed, cluster)
    n_fit = (prob.in_range & (fold == 1)).sum()
    K = max(3, int(round(n_fit ** 0.2)))
    k = max(3, int(round(n_fit ** (1 / 7))))
    grid = A_GRID[(A_GRID >= prob.a_lo) & (A_GRID <= prob.basis.a_bar)]
    out = []
    for r0, r1, r2 in ds.ROTATIONS:
        _, eta, _ = ds.first_stage(prob.Q, prob.X, fold == r0)
        fit = ds.outcome_fit(prob, eta, fold == r1, K, k, extra_cols=extra)
        ev = fold == r2
        psi, _ = ds.psi_bins(fit, eta[ev], prob.Z[ev], prob.Q[ev], EDGES, grid, A_REF)
        out.append(psi)
    return np.mean(out, axis=0), np.array(out), grid, K, k


def coverage(eta, A, Q, grid, band=0.25, probs=(0.025, 0.975)):
    b = np.clip(np.searchsorted(EDGES, Q, side="right") - 1, 0, len(EDGES) - 2)
    nb = len(EDGES) - 1
    cov = np.zeros((nb, len(grid)))
    for j, a in enumerate(grid):
        m = np.abs(A - a) <= band
        if m.sum() < 30:
            continue
        lo, hi = np.quantile(eta[m], probs)
        inside = (eta >= lo) & (eta <= hi)
        cov[:, j] = np.bincount(b, weights=inside, minlength=nb) / np.maximum(np.bincount(b, minlength=nb), 1)
    return cov


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outcome", default="present", choices=["present", "score_next", "apm_next"])
    p.add_argument("--baseline", default="x", choices=["x", "q_spline"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop_years", type=int, nargs="*", default=[], help="performance years to leave out")
    a = p.parse_args()
    d, prob = setup(a.outcome, a.drop_years)
    cluster = d.tin.to_numpy()
    _, eta_all, T = ds.first_stage(prob.Q, prob.X, np.ones(len(prob.Q), bool))
    r2 = 1 - np.var(eta_all) / np.var(prob.Q)
    psi, psi_rot, grid, K, k = estimate(prob, cluster, a.seed, baseline_cols(prob, a.baseline))
    j0 = int(np.argmin(np.abs(grid - A_REF)))
    eff = psi - psi[:, [j0]]
    sd = (psi_rot - psi_rot[:, :, [j0]]).std(0)
    cov = coverage(eta_all, prob.A, prob.Q, grid)
    print(f"== MIPS dose schedule, Y = {a.outcome}, baseline {a.baseline}; n = {len(prob.Q)}, practices = {len(np.unique(cluster))}, "
          f"years {sorted(d.year.unique())}; dose range [{prob.a_lo}, {prob.basis.a_bar:.2f}]")
    print(f"R2(Q on X) = {r2:.3f}, sd(eta) = {eta_all.std():.2f}, sd(T) = {T.std():.2f}; K = {K}, k = {k}; mean Y = {prob.Y.mean():.3f}")
    b = np.clip(np.searchsorted(EDGES, prob.Q, side="right") - 1, 0, len(EDGES) - 2)
    print("dose by score bin and year (median, n):")
    for i in range(len(EDGES) - 1):
        cells = []
        for y in sorted(d.year.unique()):
            m = (b == i) & (d.year.to_numpy() == y)
            cells.append(f"{y}: {np.median(prob.A[m]):5.2f} ({m.sum():6d})" if m.sum() else f"{y}: -")
        print(f"  {EDGES[i]:3.0f}-{min(EDGES[i + 1], 100):3.0f}  " + " | ".join(cells))
    print("cells with coverage below 80% are not reported (they extrapolate)")
    print(f"effect on {a.outcome} vs a = {A_REF} ({'points' if a.outcome == 'score_next' else 'percentage points'}): estimate (rotation sd, coverage)")
    print("score bin  " + " ".join("%19s" % f"a={x:g}" for x in grid))
    scale = 1.0 if a.outcome == "score_next" else 100.0
    n_at = np.array([(np.abs(prob.A - x) <= 0.25).sum() for x in grid])
    print("units with a dose within 0.25 of a: " + " ".join("%19s" % f"{v:d}" for v in n_at))
    for i in range(len(EDGES) - 1):
        cells = ["%6.2f(%4.2f,%3.0f%%)" % (scale * e, scale * v, 100 * c) if c >= 0.8 else "%19s" % "(cov<80%)"
                 for e, v, c in zip(eff[i], sd[i], cov[i])]
        print(f"{EDGES[i]:3.0f}-{min(EDGES[i + 1], 100):3.0f}    " + " ".join("%19s" % c for c in cells))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (f"mips_{a.outcome}" + ("" if a.baseline == "x" else f"_{a.baseline}") + (f"_seed{a.seed}" if a.seed else "")
           + ("_drop" + "_".join(map(str, a.drop_years)) if a.drop_years else ""))
    json.dump({"outcome": a.outcome, "baseline": a.baseline, "edges": EDGES.tolist(), "a_grid": grid.tolist(), "a_ref": A_REF,
               "effect": eff.tolist(), "rotation_sd": sd.tolist(), "coverage": cov.tolist(), "R2": r2, "K": K, "k": k,
               "n": int(len(prob.Q)), "years": [int(y) for y in sorted(d.year.unique())]},
              open(OUT / f"{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
