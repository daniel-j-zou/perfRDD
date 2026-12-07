"""Gain over the deployed threshold, truth vs the eta-model estimate, on the 20,000-unit pool:
the settings on raw Q (before) and the adopted first stage, settings + text score on
log(Q + 0.05) (rows), for three deployed thresholds (columns). All units, no split.

Usage: python popqa_pool_figure.py rows_pool.jsonl cov_pool.npz outdir [c]
  (cov_pool.npz from popqa_covariates.py rows_pilot.jsonl cov_pool.npz --apply rows_pool.jsonl)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, BLUE_D = "#1f5f9e", "#0d3560"
RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "pdf.fonttype": 42, "font.size": 10.5,
      "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
      "legend.fontsize": 9.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3}
plt.rcParams.update(RC)
CM = 1 / 2.54

R = [json.loads(l) for l in open(sys.argv[1])]
cov = np.load(sys.argv[2])
outdir = sys.argv[3]
c = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
Q = np.array([r["Q"] for r in R])
Y0 = np.array([r["Y0"] for r in R], float)
Y1 = np.array([r["Y1"] for r in R], float)
n = len(Q)
WC = Y1 - Y0 - c
grid_p = np.arange(1, 100)
gq = np.quantile(Q, grid_p / 100)
U = np.array([np.mean(WC * (Q > p)) for p in gq])
k_star = int(np.argmax(U))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from popqa_covariates import design  # noqa: E402
S = design(R, None, "settings")
X_text = design(R, dict(cov), "text")

MODELS = [("settings, raw $Q$", Q, S),
          (r"settings + text score," "\n" r"$\log(Q+0.05)$", np.log(Q + 0.05), X_text)]
psi = lambda s: np.column_stack([np.ones_like(s), s, s ** 2])


def u_hat(Qs, X, p_dep):
    """U-hat on the percentile grid from data observed under D = 1{Q > p_dep-th pct}."""
    grid = np.quantile(Qs, grid_p / 100)
    Xt = np.column_stack([np.ones(n), X])
    g = np.linalg.lstsq(Xt, Qs, rcond=None)[0]
    T = Xt @ g
    eta = Qs - T
    D = (Q > np.quantile(Q, p_dep / 100)).astype(float)
    Y = np.where(D == 1, Y1, Y0)
    P = psi(eta)
    Z = np.column_stack([P, X, D[:, None] * P, D[:, None] * X])
    th = np.linalg.lstsq(Z, Y, rcond=None)[0]
    p, d = P.shape[1], X.shape[1]
    ta, b2 = th[p + d: 2 * p + d], th[2 * p + d:]
    a = P @ ta - c
    o = np.argsort(T)
    Ts = T[o]
    sufG = np.append(np.cumsum((X @ b2)[o][::-1])[::-1], 0.0)
    out = np.empty(len(grid))
    for k, phi in enumerate(grid):
        pos = np.searchsorted(Ts, phi - eta, side="right")
        out[k] = np.sum(a * (n - pos) + sufG[pos]) / n ** 2
    return out, 1 - eta.var() / Qs.var()


deps = [25, 50, 80]
fig, ax = plt.subplots(2, 3, figsize=(16 * CM, 10 * CM), constrained_layout=True,
                       sharex=True, sharey=True)
for i, (name, Qs, X) in enumerate(MODELS):
    for j, p in enumerate(deps):
        Uh, r2 = u_hat(Qs, X, p)
        kd = int(np.argmin(np.abs(grid_p - p)))
        kh = int(np.argmax(Uh))
        a = ax[i, j]
        a.axhline(0, color="0.5", lw=0.6)
        a.axvline(p, color="0.35", lw=0.7, ls=":")
        a.plot(grid_p, U - U[kd], color="0.1", lw=1.6, label="truth")
        a.plot(grid_p, Uh - Uh[kd], color=BLUE, lw=1.6, label="estimate")
        a.plot(grid_p[k_star], U[k_star] - U[kd], "o", color="0.1", ms=5, zorder=5)
        a.plot(grid_p[kh], Uh[kh] - Uh[kd], "v", color=BLUE, ms=6.5, mec="white", mew=0.6,
               zorder=5)
        a.text(grid_p[kh], 0.058, f"{grid_p[kh]}", color=BLUE_D, fontsize=9, ha="center",
               va="top")
        if i == 0:
            a.set_title(f"deployed at the {p}th pct", fontsize=10.5)
        if j == 0:
            a.set_ylabel("gain over the\ndeployed threshold")
        if j == 2:
            a.text(1.04, 0.5, f"{name}\n$R^2={r2:.2f}$", transform=a.transAxes, rotation=270,
                   ha="left", va="center", fontsize=9.5, multialignment="center")
        if i == len(MODELS) - 1 and j == 1:
            a.set_xlabel(r"threshold (percentile of $Q$)")
        print(f"{name.replace(chr(10), ' '):40s} deployed {p}: estimate picks {grid_p[kh]}th pct (true U {U[kh]:.4f}); "
              f"R2 {r2:.3f}")
ax[0, 0].legend(loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.1)
ax[0, 0].set_xlim(0, 100)
ax[0, 0].set_ylim(-0.06, 0.06)
fig.savefig(f"{outdir}/fig5_pool_text_model.pdf")
fig.savefig(f"{outdir}/fig5_pool_text_model.png", dpi=200)
