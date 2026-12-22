"""Replay of online threshold rules on a PopQA pool (online_settings.tex, Section 4.1).

Units are drawn from the pool with replacement; a rule sees X, Q and Y(D) only; regret is
measured against the pool's exact utility U(phi) = mean{(Y1 - Y0 - c) 1(Q > phi)} on a grid of
97 thresholds (the 2nd to 98th percentiles of Q), so it is the same on either score scale.

Rules:
  EG       epoch-greedy of online_regret.tex with its pairwise estimator, last epoch only,
           psi(eta) = (1, eta, eta^2); unsmoothed (indicator in place of Lambda)
  EG-pool  the same, re-estimated from all epochs so far
  --split sets how both divide their sample: random halves (default); order, the first half in
  order of arrival for the regressions and the second for the pairs (the pooled rule of
  online_regret.tex since 2026-12-22); 2fold, odd and even units, roles swapped and criteria averaged
  fixed    the starting threshold kept; treat-all
Start: the median of Q (--start sets another percentile); first epoch 250 units, doubling;
100 runs per horizon.

First stage (author, 2026-12-06, "so only include text score then"): settings + text score on
log(Q + 0.05), from popqa_covariates.py; --covariates and --scale give the other variants of
the pilot comparison.

Usage:
  python popqa_replay.py rows_pilot.jsonl cov_pilot.npz [--c 0.05] [--covariates text]
                         [--scale log] [--split random] [--sizes 2000 8000 32000 128000] [--reps 100]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from popqa_covariates import COVARIATE_SETS, design, read_jsonl, score_scale  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rows")
ap.add_argument("cov", help="covariate file from popqa_covariates.py for the same units")
ap.add_argument("--c", type=float, default=0.05)
ap.add_argument("--covariates", default="text", choices=COVARIATE_SETS)
ap.add_argument("--scale", default="log", choices=("log", "raw"))
ap.add_argument("--sizes", type=int, nargs="*", default=[2000, 8000, 32000, 128000])
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--start", type=float, default=50, help="start at this percentile of Q (default 50, the median)")
ap.add_argument("--split", default="random", choices=("random", "order", "2fold"))
args = ap.parse_args()
c = args.c
R = read_jsonl(args.rows)
Q = score_scale([r["Q"] for r in R], args.scale)   # monotone: same thresholds, D and U
Y0 = np.array([r["Y0"] for r in R], float); Y1 = np.array([r["Y1"] for r in R], float)
X = design(R, dict(np.load(args.cov)), args.covariates)
_Z = np.column_stack([np.ones(len(R)), X]); _e = Q - _Z @ np.linalg.lstsq(_Z, Q, rcond=None)[0]
print(f"first stage: {args.covariates} on the {args.scale} score; {X.shape[1]} covariates, "
      f"R2 = {1 - _e.var() / Q.var():.4f}")
n_pool = len(Q)
W = Y1 - Y0 - c
grid = np.quantile(Q, np.linspace(0.02, 0.98, 97))
Ug = np.array([np.mean(W * (Q > p)) for p in grid])
k_star = int(np.argmax(Ug)); U_star = Ug[k_star]
psi = lambda s: np.column_stack([np.ones_like(s), s, s ** 2])


def estimate(idx, D, Y, rng):
    m = len(idx)
    if args.split == "2fold":
        odd, even = np.arange(0, m, 2), np.arange(1, m, 2)
        return int(np.argmax(criterion(idx, D, Y, odd, even) + criterion(idx, D, Y, even, odd)))
    perm = np.arange(m) if args.split == "order" else rng.permutation(m)
    return int(np.argmax(criterion(idx, D, Y, perm[: m // 2], perm[m // 2:])))


def criterion(idx, D, Y, I1, I2):
    """Pairwise estimate of U on the grid: regressions on I1, pairs on I2."""
    m = len(idx)
    Xt = np.column_stack([np.ones(m), X[idx]])
    g = np.linalg.lstsq(Xt[I1], Q[idx][I1], rcond=None)[0]
    eh = Q[idx] - Xt @ g
    P = psi(eh)
    z = np.column_stack([P, X[idx], D[:, None] * P, D[:, None] * X[idx]])
    th = np.linalg.lstsq(z[I1], Y[I1], rcond=None)[0]
    p, d = P.shape[1], X.shape[1]
    ta, b2 = th[p + d: 2 * p + d], th[2 * p + d:]
    a = P[I2] @ ta - c                      # tau-hat(x, eta_i) = a_i + x'b2
    T = Xt[I2] @ g; bx = X[idx][I2] @ b2
    o = np.argsort(T); Ts = T[o]
    sufF = np.arange(len(Ts), 0, -1)        # number of j with T_j >= Ts[k]
    sufG = np.cumsum(bx[o][::-1])[::-1]
    m2 = len(I2)
    q = np.argsort(eh[I2]); es, a = eh[I2][q], a[q]      # sorted, so that the searches run in order
    vals = np.empty(len(grid))
    for k, phi in enumerate(grid):
        pos = np.searchsorted(Ts, phi - es, side="right")
        F = np.where(pos < m2, sufF[np.minimum(pos, m2 - 1)], 0)
        G = np.where(pos < m2, sufG[np.minimum(pos, m2 - 1)], 0.0)
        vals[k] = np.sum(a * F + G)
    return vals / m2 ** 2


def run_eg(N, n1, k1, pooled, rng):
    reg, k, used, ks = 0.0, k1, 0, []
    allidx, allD, allY = [], [], []
    n = n1
    while used < N:
        nk = min(n, N - used)
        idx = rng.integers(n_pool, size=nk)
        D = (Q[idx] > grid[k]).astype(float)
        Y = np.where(D == 1, Y1[idx], Y0[idx])
        reg += nk * (U_star - Ug[k]); used += nk; ks.append(k)
        if pooled:
            allidx.append(idx); allD.append(D); allY.append(Y)
            k = estimate(np.concatenate(allidx), np.concatenate(allD), np.concatenate(allY), rng)
        else:
            k = estimate(idx, D, Y, rng)
        n *= 2
    return reg, ks



if __name__ == "__main__":
    k1 = int(np.argmin(np.abs(grid - np.quantile(Q, args.start / 100))))   # start: the median treats the less sure half
    print(f"c = {c}; pool: {n_pool} units. phi* = {grid[k_star]:.4f} (Q percentile "
          f"{100 * np.mean(Q <= grid[k_star]):.0f}), U* = {U_star:.4f}; treat all: U = {np.mean(W):.4f}; "
          f"start phi_1 = Q percentile {args.start:g} = {grid[k1]:.4f}, U = {Ug[k1]:.4f}")
    print("U on the grid at percentiles 2,10,20,...,90,98:",
          " ".join(f"{Ug[j]:.4f}" for j in [0, 8, 18, 28, 38, 48, 58, 68, 78, 88, 96]))
    for pdep in [17, 50, 80]:
        kd = int(np.argmin(np.abs(grid - np.quantile(Q, pdep / 100))))
        D = (Q > grid[kd]).astype(float); Y = np.where(D == 1, Y1, Y0)
        ks = [estimate(np.arange(n_pool), D, Y, np.random.default_rng(s_)) for s_ in range(20)]
        kk = int(np.median(ks))
        print(f"deployed at pct {pdep}: estimate picks pct {100 * np.mean(Q <= grid[kk]):.0f} (U {Ug[kk]:.4f}); "
              f"split-to-split range pct {100 * np.mean(Q <= grid[min(ks)]):.0f}-{100 * np.mean(Q <= grid[max(ks)]):.0f}")
    reps, n1 = args.reps, 250
    for N in args.sizes:
        out = {}
        for name, pooled in [("EG", False), ("EG-pool", True)]:
            rs, fk = [], []
            for r in range(reps):
                reg, ks = run_eg(N, n1, k1, pooled, np.random.default_rng([r, N, pooled]))
                rs.append(reg); fk.append(ks[-1])
            fk = np.array(fk)
            out[name] = (np.mean(rs), np.std(rs) / np.sqrt(reps), np.median(np.abs(grid[fk] - grid[k_star])),
                         np.mean(Ug[fk]))
        line = f"N={N:6d}: " + "; ".join(f"{k} regret {v[0]:.1f} (se {v[1]:.1f}), last-epoch U {v[3]:.4f}"
                                        for k, v in out.items())
        line += f"; keep phi_1 {N * (U_star - Ug[k1]):.1f}; treat all {N * (U_star - np.mean(W)):.1f}"
        print(line, flush=True)
