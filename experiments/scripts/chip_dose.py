"""CHIP / Medicaid premiums for children as a dose schedule: support and first estimates (Claude, 2026-12-05).

Data: ``experiments.datasets.chip_premiums.adapter`` (ACS children 0-18) and
``chip_premiums.csv`` (KFF / Georgetown tables: premiums at 151, 201, 251, 301% of poverty and
children's income limits, by state and January edition). Score Q = log(family income /
poverty line); dose A = monthly family premium (dollars) at the family's income, read as a step
between the published incomes (0 below 151%); undefined above the state's upper limit for
children. Reference a_ref = 0. Outcome: child insured (or public coverage), linear probability.
One schedule per state x year, so with ``--baseline q_spline`` (a spline in Q) the dose effect
is identified by differences between state-year schedules at the same income.

    python -m experiments.scripts.chip_dose [--outcome insured|public] [--baseline x|q_spline]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets.chip_premiums import adapter as ad
from experiments.methods import dose_schedule as ds

OUT = Path(__file__).resolve().parents[1] / "runs" / "dose_schedule"
EDGES_PCT = np.array([100, 133, 151, 175, 201, 251, 301, 351, 401.0])
A_REF = 0.0
FIPS = {1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA", 15: "HI",
        16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI",
        27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC",
        38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT",
        50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY"}
POINTS = [151, 201, 251, 301]


def assign_dose(d: pd.DataFrame, sched: pd.DataFrame) -> np.ndarray:
    """Monthly family premium at the family's income (step between the published incomes; 0 below
    151%); NaN without a schedule row, above the state's upper limit, or where the premium is blank.
    Per-child amounts are multiplied by the number of children (capped by any family maximum);
    annual and quarterly amounts are divided by 12 and 3."""
    s = sched.copy()
    for c in ["chip_upper", "family_max"] + [f"premium_{p}" for p in POINTS]:
        s[c] = pd.to_numeric(s.get(c), errors="coerce")
    unit = s.get("premium_unit", pd.Series("", index=s.index)).astype(str).str.lower()
    s["per_child"], s["div"] = unit.str.contains("child"), np.where(unit.str.contains("annual|year"), 12.0, np.where(unit.str.contains("quarter"), 3.0, 1.0))
    m = d[["year", "fpl_pct", "noc"]].assign(state=d.ST.map(FIPS)).merge(
        s[["year", "state", "chip_upper", "family_max", "per_child", "div"] + [f"premium_{p}" for p in POINTS]],
        on=["year", "state"], how="left")
    x = m.fpl_pct.to_numpy()
    prem = np.full(len(m), np.nan)
    for p in POINTS:
        prem = np.where(x >= p, m[f"premium_{p}"].to_numpy(), prem)
    prem = np.where(m.per_child.fillna(False).to_numpy(), prem * np.maximum(m.noc.to_numpy(), 1), prem)
    prem = np.where(np.isfinite(m.family_max.to_numpy()), np.minimum(prem, m.family_max.to_numpy()), prem)
    prem = prem / m["div"].to_numpy()
    prem = np.where(x < POINTS[0], 0.0, prem)
    prem = np.where(np.isfinite(m.chip_upper.to_numpy()) & (x <= m.chip_upper.to_numpy()), prem, np.nan)
    return prem


def setup(outcome="insured"):
    d = ad.frame()
    sched = pd.read_csv(ad.HERE / "chip_premiums.csv")
    d = d[d.year.isin(sched.year.unique())].reset_index(drop=True)
    d["A"] = assign_dose(d, sched)
    cols = ["age", "female", "hispanic", "black", "asian", "other_race", "noncitizen", "h_lt_hs", "h_some_college",
            "h_ba_plus", "h_employed", "h_unemployed", "h_hours", "h_female", "h_age", "npf", "noc"]
    blocks = [d[cols].to_numpy(float)]
    for tag, s in (("st", d.ST), ("yr", d.year)):
        blocks.append(pd.get_dummies(s.astype(int), prefix=tag, drop_first=True).astype(float).to_numpy())
    X = np.column_stack(blocks)
    A = d.A.to_numpy(float)
    a_hi = float(np.nanquantile(A, 0.995))
    A_fill = np.where(np.isfinite(A), A, -1.0)
    Z = d[["age", "h_employed"]].to_numpy(float)
    Z = Z - Z.mean(0)
    basis = ds.DoseBasis(A_REF, a_hi, l=3)
    prob = ds.DoseProblem(d.Q.to_numpy(float), X, A_fill, d[outcome].to_numpy(float), Z, basis, a_lo=0.0)
    region = ((d.fpl_pct >= EDGES_PCT[0]) & (d.fpl_pct < EDGES_PCT[-1])).to_numpy()
    return d, prob, region


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outcome", default="insured", choices=["insured", "public"])
    p.add_argument("--baseline", default="x", choices=["x", "q_spline"])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    d, prob, region = setup(a.outcome)
    A = d.A.to_numpy(float)
    grid = np.unique(np.round(np.nanquantile(A[A > 0], [0.1, 0.25, 0.5, 0.75, 0.9]), 0))
    grid = np.concatenate([[0.0], grid[grid > 0]])
    extra = None
    if a.baseline == "q_spline":
        lo, hi = np.quantile(prob.Q[prob.in_range], [0.005, 0.995])
        extra = ds.bspline(prob.Q, lo, hi, 8)[:, 1:]
    cluster = d.hh.to_numpy()
    fold = ds.make_folds(len(prob.Y), a.seed, cluster)
    n_fit = (prob.in_range & (fold == 1)).sum()
    K, k = max(3, int(round(n_fit ** 0.2))), max(3, int(round(n_fit ** (1 / 7))))
    edges = np.log(EDGES_PCT / 100.0)
    out = []
    for r0, r1, r2 in ds.ROTATIONS:
        _, eta, _ = ds.first_stage(prob.Q, prob.X, fold == r0)
        fit = ds.outcome_fit(prob, eta, fold == r1, K, k, extra_cols=extra)
        ev = (fold == r2) & region
        psi, _ = ds.psi_bins(fit, eta[ev], prob.Z[ev], prob.Q[ev], edges, grid, A_REF)
        out.append(psi)
    psi_rot = np.array(out)
    psi = psi_rot.mean(0)
    eff, sd = psi - psi[:, [0]], (psi_rot - psi_rot[:, :, [0]]).std(0)
    _, eta_all, T = ds.first_stage(prob.Q, prob.X, np.ones(len(prob.Q), bool))
    r2 = 1 - np.var(eta_all) / np.var(prob.Q)
    b = np.clip(np.searchsorted(edges, prob.Q[region], side="right") - 1, 0, len(edges) - 2)
    er = eta_all[region]
    cov = np.zeros((len(edges) - 1, len(grid)))
    for j, g in enumerate(grid):
        m = np.isfinite(A) & (np.abs(A - g) <= max(2.0, 0.1 * g))
        if m.sum() >= 30:
            lo, hi = np.quantile(eta_all[m], [0.025, 0.975])
            cov[:, j] = np.bincount(b, weights=(er >= lo) & (er <= hi), minlength=len(edges) - 1) / np.maximum(np.bincount(b, minlength=len(edges) - 1), 1)
    print(f"== CHIP dose schedule, Y = {a.outcome}, baseline {a.baseline}; n = {len(prob.Q)}, dose defined = {int(np.isfinite(A).sum())}, "
          f"premium > 0 = {int((A > 0).sum())}, region 100-400% = {int(region.sum())}, state-years = {d.groupby(['ST', 'year']).ngroups}")
    print(f"R2(Q on X) = {r2:.3f}, sd(eta) = {eta_all.std():.3f}; K = {K}, k = {k}; mean Y in region = {prob.Y[region].mean():.3f}")
    bq = np.clip(np.searchsorted(edges, prob.Q, side="right") - 1, 0, len(edges) - 2)
    print("dose by income bin (children with a defined dose): share with premium > 0, quartiles of positive premiums")
    for i in range(len(edges) - 1):
        m = (bq == i) & np.isfinite(A)
        pos = m & (A > 0)
        q = np.percentile(A[pos], [25, 50, 75]).round(0) if pos.sum() else "-"
        print(f"  {EDGES_PCT[i]:4.0f}-{EDGES_PCT[i + 1]:4.0f}%  n={m.sum():7d}  share>0={pos.sum() / max(m.sum(), 1):.2f}  {q}")
    print(f"effect on {a.outcome} vs $0 (percentage points): estimate (rotation sd, coverage); cells below 80% coverage not shown")
    print("income bin   " + " ".join("%18s" % f"${g:g}/mo" for g in grid))
    for i in range(len(edges) - 1):
        cells = ["%6.2f(%4.2f,%3.0f%%)" % (100 * e, 100 * v, 100 * c) if c >= 0.8 else "%18s" % "(cov<80%)" for e, v, c in zip(eff[i], sd[i], cov[i])]
        print(f"{EDGES_PCT[i]:4.0f}-{EDGES_PCT[i + 1]:4.0f}%   " + " ".join("%18s" % c for c in cells))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"chip_{a.outcome}" + ("" if a.baseline == "x" else f"_{a.baseline}")
    json.dump({"outcome": a.outcome, "baseline": a.baseline, "edges_pct": EDGES_PCT.tolist(), "a_grid": grid.tolist(), "effect": eff.tolist(),
               "rotation_sd": sd.tolist(), "coverage": cov.tolist(), "R2": r2, "n": int(len(prob.Q))}, open(OUT / f"{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
