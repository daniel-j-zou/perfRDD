"""Rate of the threshold estimate when the spread of eta depends on X (Section 7 remark).

Rerun of the unsaved check of 2026-12-15 (research log, "p_eps need not be a density"),
asked for by the author in the weekly reviews of 2026-12-22 and 2026-12-28. The first
scripts were not kept, so the design below is this script's own; it follows the
Appendix 7 family of the paper (``location_scale/hetero.py``, design (a), spread factor
1.48).

Design.  X1 ~ N(0, 1), X2 = +-1/2, T = X1 + X2 / 2, zeta ~ N(0, 1) independent of X,
s(X) = exp(k (0.4 X1 + 0.2 X2)) with k = 0.2791, eta = s(X) zeta, Q = T + eta, deployed
threshold phi0 = 1.  The effect has mean alpha(zeta) + X'beta2 given (X, zeta), with
alpha(e) = 0.4 e - 0.35 + 0.1 tanh(2 e), beta2 = (0.3, 0), cost 0.  The supported units
are those with zeta in [l0, u0], the eps and 1 - eps quantiles of (phi0 - T) / s(X),
eps = 0.05.  Phi = [-0.2, 2.2].  ``--k 0`` gives the paper's model (X independent of eta).

Target.  phi* maximizes U(phi) = E[(alpha(zeta) + X'beta2) 1{l0 <= zeta <= u0} 1{Q > phi}]
over Phi (quadrature over X and zeta).

What is known.  alpha, beta2, gamma, s and the window are known, as in the first check:
the only thing estimated is the distribution of the data, so the two estimators differ
in how they average, and in nothing else.  Write w_i = alpha(zeta_i) + X_i'beta2 and
I_i = 1{l0 <= zeta_i <= u0}.

* ``step``: the maximizer of U_n(phi) = (1/n) sum_i w_i I_i 1{Q_i > phi}.  It uses no
  relation between X and eta at all.  U_n is a step function of phi, and its maximizer
  is expected to have error of order n^(-1/3) (Kim and Pollard, 1990).
* ``ls``: the location-scale version.  Since zeta is independent of X, every zeta_i can
  be paired with every X_j:
  U_n(phi) = (1/n^2) sum_i sum_j {alpha(zeta_i) + X_j'beta2} I_i 1{T_j + s_j zeta_i > phi}.
  This is a U-statistic, smooth in phi up to jumps of order n^(-2), and its maximizer is
  expected to have error of order n^(-1/2).  It is computed on a grid of width 1e-4 on
  Phi (pair sums by bin), far below the sampling error at every n used here.

The output gives, for each n, the bias, standard deviation and RMSE of each estimator,
RMSE times n^(1/3) and n^(1/2), and the slope of log RMSE on log n over the n used.

Run (from code/):
    python -m experiments.scripts.ds_rate_no_independence --target
    python -m experiments.scripts.ds_rate_no_independence --workers 8
"""
from __future__ import annotations

import argparse
import json
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "runs" / "ds_rate_no_independence"
SEED = 20261229
PHI0, EPS = 1.0, 0.05
POLICY = (-0.2, 2.2)
BETA2 = np.array([0.3, 0.0])
K148 = 0.2791
BIN = 1e-4
N_STEP = (1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000)
N_LS = (1000, 2000, 4000, 8000, 16000, 32000)


def alpha(e):
    return 0.4 * e - 0.35 + 0.1 * np.tanh(2.0 * e)


def scale(X1, X2, k):
    return np.exp(k * (0.4 * X1 + 0.2 * X2))


# ------------------------------------------------------------ population

class Pop:
    """Quadrature over X (fine X1 grid times the two X2 values) and zeta."""

    def __init__(self, k: float, m: int = 8001, lim: float = 8.5):
        x1 = np.linspace(-lim, lim, m)
        w1 = norm.pdf(x1)
        w1 /= w1.sum()
        self.X1 = np.concatenate([x1, x1])
        self.X2 = np.concatenate([np.full(m, -0.5), np.full(m, 0.5)])
        self.w = np.concatenate([w1, w1]) * 0.5
        self.T = self.X1 + 0.5 * self.X2
        self.s = scale(self.X1, self.X2, k)
        self.xb = BETA2[0] * self.X1 + BETA2[1] * self.X2
        r = (PHI0 - self.T) / self.s
        o = np.argsort(r)
        cw = np.cumsum(self.w[o])
        self.l0 = float(np.interp(EPS, cw, r[o]))
        self.u0 = float(np.interp(1.0 - EPS, cw, r[o]))
        e = np.linspace(-12.0, 12.0, 480_001)
        f = 0.1 * np.tanh(2.0 * e) * norm.pdf(e)
        self._e = e
        self._tanh = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * (e[1] - e[0]))])

    def A(self, e):
        """int_{-inf}^e alpha(u) dPhi(u)."""
        return -0.4 * norm.pdf(e) - 0.35 * norm.cdf(e) + np.interp(e, self._e, self._tanh)

    def U(self, phi: float) -> float:
        lo = np.clip((phi - self.T) / self.s, self.l0, self.u0)
        val = self.A(self.u0) - self.A(lo) + self.xb * (norm.cdf(self.u0) - norm.cdf(lo))
        return float(np.sum(self.w * val))

    def dU(self, phi: float) -> float:
        """U'(phi) = -E[{alpha(c) + X'beta2} f(c) / s 1{l0 < c < u0}], c = (phi - T) / s."""
        c = (phi - self.T) / self.s
        inside = (c > self.l0) & (c < self.u0)
        return float(-np.sum(self.w * inside * (alpha(c) + self.xb) * norm.pdf(c) / self.s))

    def target(self) -> dict:
        grid = np.linspace(POLICY[0], POLICY[1], 481)
        d = np.array([self.dU(x) for x in grid])
        zeros = [float(optimize.brentq(self.dU, grid[i], grid[i + 1], xtol=1e-12))
                 for i in np.nonzero(np.sign(d[1:]) != np.sign(d[:-1]))[0]]
        u = np.array([self.U(x) for x in grid])
        k = int(np.argmax(u))
        res = optimize.minimize_scalar(lambda x: -self.U(x), method="bounded",
                                       bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 480)]),
                                       options={"xatol": 1e-11})
        phi = float(res.x)
        h = 1e-4
        return {"phi_star": phi, "U_star": self.U(phi), "U_phi0": self.U(PHI0),
                "l0": self.l0, "u0": self.u0, "zeros_of_dU": zeros,
                "H": (self.dU(phi + h) - self.dU(phi - h)) / (2 * h),
                "supported_share": float(norm.cdf(self.u0) - norm.cdf(self.l0))}


# ------------------------------------------------------------ estimators

def draw(n: int, k: float, seed):
    rng = np.random.default_rng(seed)
    X1 = rng.standard_normal(n)
    X2 = rng.integers(0, 2, n) - 0.5
    zeta = rng.standard_normal(n)
    return X1, X2, zeta


def step_estimate(Q, w) -> float:
    """Maximizer of sum_i w_i 1{Q_i > phi} over Phi: the midpoint of the maximizing
    interval between neighboring scores (or between a score and an end of Phi)."""
    inside = (Q > POLICY[0]) & (Q <= POLICY[1])
    base = float(w[Q > POLICY[1]].sum())
    q, ww = Q[inside], w[inside]
    o = np.argsort(-q)
    q, ww = q[o], ww[o]
    vals = base + np.concatenate([[0.0], np.cumsum(ww)])   # vals[j]: phi in [q_j, q_{j-1})
    j = int(np.argmax(vals))
    hi = POLICY[1] if j == 0 else q[j - 1]
    lo = POLICY[0] if j == len(q) else q[j]
    return 0.5 * (lo + hi)


def ls_estimate(T, s, xb, zeta, a, keep) -> float:
    """Maximizer over the grid of the pair sum; bin b holds pairs with
    T_j + s_j zeta_i in (lo + b BIN, lo + (b + 1) BIN]."""
    nb = int(round((POLICY[1] - POLICY[0]) / BIN))
    chunk = max(8, 2_000_000 // len(T))
    hist = np.zeros(nb + 2)
    zi, ai = zeta[keep], a[keep]
    for c in range(0, len(zi), chunk):
        z, al = zi[c:c + chunk, None], ai[c:c + chunk, None]
        q = T[None, :] + s[None, :] * z
        b = np.ceil((q - POLICY[0]) / BIN).astype(np.int64)
        np.clip(b, 0, nb + 1, out=b)
        hist += np.bincount(b.ravel(), weights=(al + xb[None, :]).ravel(), minlength=nb + 2)
    # value at the grid point lo + m BIN: pairs in bins m + 1, ..., nb + 1
    tail = np.cumsum(hist[::-1])[::-1]
    vals = np.concatenate([tail[1:], [0.0]])[:nb + 1]
    best = np.nonzero(vals >= vals.max() - 1e-9 * max(1.0, abs(vals.max())))[0]
    return POLICY[0] + BIN * 0.5 * (best[0] + best[-1])


def replicate(task) -> dict:
    n, rep, k, l0, u0, do_ls = task
    t0 = time.perf_counter()
    X1, X2, zeta = draw(n, k, [SEED, n, rep])
    T = X1 + 0.5 * X2
    s = scale(X1, X2, k)
    xb = BETA2[0] * X1 + BETA2[1] * X2
    keep = (zeta >= l0) & (zeta <= u0)
    a = alpha(zeta)
    out = {"n": n, "rep": rep, "k": k,
           "step": step_estimate(T + s * zeta, (a + xb) * keep)}
    if do_ls:
        out["ls"] = ls_estimate(T, s, xb, zeta, a, keep)
    out["seconds"] = time.perf_counter() - t0
    return out


# ------------------------------------------------------------ summary

def summarize(rows, phi_star: float) -> dict:
    out = {}
    for est in ("step", "ls"):
        cells = {}
        for n in sorted({r["n"] for r in rows if est in r}):
            err = np.array([r[est] for r in rows if r["n"] == n and est in r]) - phi_star
            rmse = float(np.sqrt(np.mean(err ** 2)))
            cells[str(n)] = {"reps": len(err), "bias": float(err.mean()),
                             "sd": float(err.std(ddof=1)), "rmse": rmse,
                             "rmse_n13": rmse * n ** (1 / 3), "rmse_n12": rmse * n ** 0.5,
                             "mad_n13": float(np.median(np.abs(err))) * n ** (1 / 3),
                             "mad_n12": float(np.median(np.abs(err))) * n ** 0.5}
        ns = np.array([int(n) for n in cells], float)
        if len(ns) >= 2:
            slope = float(np.polyfit(np.log(ns), np.log([c["rmse"] for c in cells.values()]), 1)[0])
        else:
            slope = float("nan")
        out[est] = {"cells": cells, "slope_log_rmse_on_log_n": slope}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=float, default=K148, help="spread parameter; 0 = independence")
    ap.add_argument("--n-step", type=int, nargs="+", default=list(N_STEP))
    ap.add_argument("--n-ls", type=int, nargs="*", default=list(N_LS))
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target", action="store_true", help="print the population target only")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    tgt = Pop(args.k).target()
    print(json.dumps({"k": args.k, **tgt}, indent=1), flush=True)
    if len(tgt["zeros_of_dU"]) != 1:
        print("warning: U' does not have exactly one zero on Phi", flush=True)
    if args.target:
        return
    path = args.out / "rows.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    rows = [r for r in rows if r["k"] == args.k]
    done = {(r["n"], r["rep"]) for r in rows}
    ns = sorted(set(args.n_step) | set(args.n_ls), reverse=True)
    tasks = [(n, r, args.k, tgt["l0"], tgt["u0"], n in args.n_ls) for n in ns
             for r in range(args.reps) if (n, r) not in done]
    if tasks:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(args.workers) as pool, path.open("a") as fh:
            futures = [pool.submit(replicate, t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                rows.append(row)
                if i % 250 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}, {time.perf_counter() - t0:.0f}s", flush=True)
    rows = [r for r in rows if r["rep"] < args.reps]
    summary = {"settings": {"k": args.k, "reps": args.reps, "seed": SEED, "bin": BIN,
                            "policy": list(POLICY), "eps": EPS, "phi0": PHI0},
               "target": tgt, **summarize(rows, tgt["phi_star"]),
               "cpu_seconds": float(sum(r["seconds"] for r in rows))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("| estimator | n | bias | sd | RMSE | RMSE n^(1/3) | RMSE n^(1/2) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for est in ("step", "ls"):
        for n, c in summary[est]["cells"].items():
            print(f"| {est} | {int(n):,} | {c['bias']:+.4f} | {c['sd']:.4f} | {c['rmse']:.4f} "
                  f"| {c['rmse_n13']:.3f} | {c['rmse_n12']:.3f} |")
        print(f"| {est} | slope of log RMSE on log n | {summary[est]['slope_log_rmse_on_log_n']:.3f} | | | | |")


if __name__ == "__main__":
    main()
