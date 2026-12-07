"""Exploratory figures on the 4,000-unit PopQA pilot (both potential outcomes known).

Fig 1  the discontinuity under a deployed threshold, and what it does not tell you
Fig 2  the first stage Q = gamma'X + eta and where D varies at fixed eta
Fig 3  what the eta model recovers: tau(eta) and U(phi), for three deployed thresholds

Figures in the local runs/popqa_pilot/figs (fig1-fig3), research log 2026-12-06.

Usage: python popqa_pilot_figures.py rows_pilot.jsonl outdir [c]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#1f5f9e", "#d95f02"
BLUE_D, ORANGE_D = "#0d3560", "#8f3c00"
GRAY = "0.90"
SEQ = ["#7fb0dc", "#2b70b0", "#0b2f5e"]          # deployments at the 17th, 50th, 80th pct
RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "pdf.fonttype": 42, "font.size": 10.5,
      "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
      "legend.fontsize": 9.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3}
plt.rcParams.update(RC)
CM = 1 / 2.54
W_FIG = 16 * CM

rows_path, outdir = sys.argv[1], sys.argv[2]
c = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
os.makedirs(outdir, exist_ok=True)
R = [json.loads(l) for l in open(rows_path)]
Q = np.array([r["Q"] for r in R])
Y0 = np.array([r["Y0"] for r in R], float)
Y1 = np.array([r["Y1"] for r in R], float)
tpl = np.array([r["template"] for r in R])
X = np.column_stack([[r["typo_rate"] * 10 for r in R], [r["temperature"] for r in R],
                     [r["history_tokens"] / 1000 for r in R], [r["n_examples"] for r in R],
                     tpl == 1, tpl == 2, tpl == 3]).astype(float)
n = len(Q)
TAU = Y1 - Y0                       # unit-level effect, known in the pilot
WC = TAU - c
pct = lambda v: 100 * np.mean(Q <= v)
rank = 100 * (np.argsort(np.argsort(Q)) + 0.5) / n      # Q percentile of each unit

# true policy value on a percentile grid
grid_p = np.arange(1, 100)
grid = np.quantile(Q, grid_p / 100)
U_true = np.array([np.mean(WC * (Q > p)) for p in grid])
k_star = int(np.argmax(U_true))
phi_star, p_star = grid[k_star], grid_p[k_star]

# first stage (Q is observed whatever D is, so gamma-hat does not depend on the deployment)
Xt = np.column_stack([np.ones(n), X])
g = np.linalg.lstsq(Xt, Q, rcond=None)[0]
T = Xt @ g
eta = Q - T
R2 = 1 - eta.var() / Q.var()
psi = lambda s: np.column_stack([np.ones_like(s), s, s ** 2])


def fit(phi_dep):
    """eta model fitted to data observed under D = 1{Q > phi_dep} (all n units, no split)."""
    D = (Q > phi_dep).astype(float)
    Y = np.where(D == 1, Y1, Y0)
    P = psi(eta)
    Z = np.column_stack([P, X, D[:, None] * P, D[:, None] * X])
    th = np.linalg.lstsq(Z, Y, rcond=None)[0]
    p, d = P.shape[1], X.shape[1]
    ta, b2 = th[p + d: 2 * p + d], th[2 * p + d:]
    # U-hat(phi) = m^-2 sum_i sum_j [psi(eta_i)'ta + x_j'b2 - c] 1{T_j + eta_i > phi}
    a = P @ ta - c
    o = np.argsort(T)
    Ts = T[o]
    sufG = np.append(np.cumsum((X @ b2)[o][::-1])[::-1], 0.0)
    U_hat = np.empty(len(grid))
    for k, phi in enumerate(grid):
        pos = np.searchsorted(Ts, phi - eta, side="right")
        U_hat[k] = np.sum(a * (n - pos) + sufG[pos]) / n ** 2
    tau_bar = lambda s: psi(s) @ ta + X.mean(0) @ b2     # tau-hat(eta = s), averaged over X
    return tau_bar, U_hat


def band(phi_dep, lo=0.025, hi=0.975):
    """eta values at which between 2.5% and 97.5% of setting draws are treated."""
    tl, th_ = np.quantile(T, [lo, hi])
    return phi_dep - th_, phi_dep - tl


deps = [17, 50, 80]
phis = {p: np.quantile(Q, p / 100) for p in deps}
fits = {p: fit(phis[p]) for p in deps}

# ---------------- Fig 1: the discontinuity ----------------
p1 = 50
phi1 = phis[p1]
nb = 20
edges = np.quantile(Q, np.linspace(0, 1, nb + 1))
bi = np.clip(np.searchsorted(edges, Q, side="right") - 1, 0, nb - 1)
xb = np.array([rank[bi == b].mean() for b in range(nb)])
m0 = np.array([Y0[bi == b].mean() for b in range(nb)])
m1 = np.array([Y1[bi == b].mean() for b in range(nb)])
mw = np.array([WC[bi == b].mean() for b in range(nb)])
sw = np.array([TAU[bi == b].std() / np.sqrt((bi == b).sum()) for b in range(nb)])
treated_bin = xb > p1

# local linear RD at phi1 on the percentile scale, triangular kernel, bandwidth h
h = 15.0
r = rank - p1
D1 = (r > 0).astype(float)
Yobs = np.where(D1 == 1, Y1, Y0)
wk = np.clip(1 - np.abs(r) / h, 0, None)
s = wk > 0
Z = np.column_stack([np.ones(s.sum()), D1[s], r[s], D1[s] * r[s]])
Wm = wk[s]
A = Z.T @ (Z * Wm[:, None])
bet = np.linalg.solve(A, Z.T @ (Wm * Yobs[s]))
res = Yobs[s] - Z @ bet
Ai = np.linalg.inv(A)
V = Ai @ (Z.T @ (Z * (Wm ** 2 * res ** 2)[:, None])) @ Ai
rd, rd_se = bet[1] - c, np.sqrt(V[1, 1])

fig, ax = plt.subplots(1, 2, figsize=(W_FIG, 6.2 * CM), constrained_layout=True)
a = ax[0]
a.plot(xb, m1, color=BLUE_D, lw=1.0, alpha=0.45, zorder=1)
a.plot(xb, m0, color=ORANGE_D, lw=1.0, alpha=0.45, ls="--", zorder=1)
a.plot(xb[treated_bin], m1[treated_bin], "o", color=BLUE, ms=5, zorder=3,
       label="observed, retrieved ($D=1$)")
a.plot(xb[~treated_bin], m0[~treated_bin], "^", mfc="white", mec=ORANGE, mew=1.1, ms=5.5,
       zorder=3, label="observed, closed book ($D=0$)")
a.axvline(p1, color="0.35", lw=0.7, ls=":")
a.text(p1 + 1.5, 0.58, r"deployed $\varphi_1$", fontsize=9.5, color="0.25", va="top")
a.text(30, 0.36, r"$E(Y_1\mid Q)$", ha="left", fontsize=9.5, color=BLUE_D)
a.text(72, 0.075, r"$E(Y_0\mid Q)$", ha="left", fontsize=9.5, color=ORANGE_D)
a.set_xlabel(r"percentile of the score $Q$")
a.set_ylabel("share answered correctly")
a.set_xlim(0, 100)
a.set_ylim(0, 0.6)
a.legend(loc="upper right", frameon=False, handletextpad=0.3, borderaxespad=0.2,
         bbox_to_anchor=(1.0, 0.90))
a.set_title("(a) the jump at the deployed threshold", fontsize=10.5, loc="left")

a = ax[1]
a.axhline(0, color="0.5", lw=0.6)
a.errorbar(xb, mw, yerr=1.96 * sw, fmt="o", color="0.15", ms=3.5, lw=0.7, capsize=0)
a.axvline(p_star, color=BLUE, lw=0.9)
a.axvline(p1, color="0.35", lw=0.7, ls=":")
a.errorbar([p1], [rd], yerr=[1.96 * rd_se], fmt="D", color=ORANGE, mfc="white", mew=1.2, ms=6,
           lw=1.2, capsize=2.5, zorder=4)
a.annotate("RD estimate at $\\varphi_1$:\nonly this point", xy=(p1 + 1, rd), xytext=(60, 0.27),
           fontsize=9.5, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6))
a.text(p_star + 1.5, -0.15, r"best $\varphi^*$" + f"\n({p_star}th pct)", fontsize=9.5,
       color=BLUE_D)
a.set_xlabel(r"percentile of the score $Q$")
a.set_ylabel(r"$E(Y_1-Y_0\mid Q)-c$")
a.set_xlim(0, 100)
a.set_ylim(-0.2, 0.4)
a.set_title("(b) the net effect the policy needs", fontsize=10.5, loc="left")
fig.savefig(f"{outdir}/fig1_discontinuity.pdf")
fig.savefig(f"{outdir}/fig1_discontinuity.png", dpi=200)
plt.close(fig)

# ---------------- Fig 2: first stage and overlap ----------------
fig, ax = plt.subplots(1, 2, figsize=(W_FIG, 6.4 * CM), constrained_layout=True)
a = ax[0]
ylo, yhi = -0.6, 1.2
lo, hi = band(phi1, 0.0, 1.0)
a.axhspan(hi, yhi, color=GRAY, zorder=0, lw=0)
a.axhspan(ylo, lo, color=GRAY, zorder=0, lw=0)
D = Q > phi1
sub = np.random.default_rng(0).permutation(n)[:1500]
dd = D[sub]
a.plot(T[sub][dd], eta[sub][dd], "o", color=BLUE, ms=2.4, alpha=0.75, mew=0, zorder=2)
a.plot(T[sub][~dd], eta[sub][~dd], "^", mfc="none", mec=ORANGE, ms=3.0, mew=0.6, alpha=0.8,
       zorder=2)
tt = np.linspace(T.min() - 0.02, T.max() + 0.02, 10)
a.plot(tt, phi1 - tt, color="0.15", lw=1.0, zorder=3)
a.text(0.104, -0.07, r"$\gamma'x+\eta=\varphi_1$", fontsize=9.5, ha="left", va="center",
       bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0), zorder=4)
a.text(0.11, yhi - 0.05, "retrieved for every setting", fontsize=9, va="top", color="0.3")
a.text(0.11, ylo + 0.03, "never retrieved", fontsize=9, va="bottom", color="0.3")
a.set_xlim(0.10, 0.55)
a.set_ylim(ylo, yhi)
a.set_xlabel(r"setting part $\hat\gamma'X$")
a.set_ylabel(r"residual $\hat\eta=Q-\hat\gamma'X$")
a.set_title(f"(a) first stage, $R^2={R2:.3f}$", fontsize=10.5, loc="left")

a = ax[1]
ss = np.linspace(-0.6, 1.2, 400)
Tsort = np.sort(T)
for p, col in zip(deps, SEQ):
    share = 1 - np.searchsorted(Tsort, phis[p] - ss, side="right") / n
    a.plot(ss, share, color=col, lw=1.6, label=f"$\\varphi$ at {p}th pct")
dec = np.quantile(eta, np.linspace(0.1, 0.9, 9))
for v in dec:
    a.plot([v, v], [-0.09, -0.03], color="0.3", lw=0.8)
a.text(1.18, -0.06, r"deciles of $\hat\eta$", fontsize=9, ha="right", va="center", color="0.3")
a.set_ylim(-0.12, 1.05)
a.set_xlim(-0.6, 1.2)
a.set_xlabel(r"residual $\eta$")
a.set_ylabel(r"$P(D=1\mid\eta)$")
a.legend(loc="center right", frameon=False)
a.set_title("(b) where $D$ varies at fixed $\\eta$", fontsize=10.5, loc="left")
fig.savefig(f"{outdir}/fig2_first_stage.pdf")
fig.savefig(f"{outdir}/fig2_first_stage.png", dpi=200)
plt.close(fig)

# ---------------- Fig 3: what the eta model recovers ----------------
LIGHT = "#dbe7f3"                                   # overlap band
fig, ax = plt.subplots(2, 3, figsize=(W_FIG, 10.6 * CM), constrained_layout=True,
                       sharey="row", sharex="row")
ne = 16
ee = np.quantile(eta, np.linspace(0, 1, ne + 1))
be = np.clip(np.searchsorted(ee, eta, side="right") - 1, 0, ne - 1)
xe = np.array([eta[be == b].mean() for b in range(ne)])
me = np.array([TAU[be == b].mean() for b in range(ne)])
se = np.array([TAU[be == b].std() / np.sqrt((be == b).sum()) for b in range(ne)])
xl = (-0.5, 1.15)
sgrid = np.linspace(*xl, 300)
for col, p in enumerate(deps):
    tau_bar, Uh = fits[p]
    a = ax[0, col]
    bl, bh = band(phis[p])
    a.axvspan(bl, bh, color=LIGHT, lw=0, zorder=0)
    a.axhline(0, color="0.5", lw=0.6)
    a.plot(sgrid, tau_bar(sgrid), color=BLUE, lw=1.6, zorder=3, label=r"fitted $\hat\tau(\eta)$")
    a.errorbar(xe, me, yerr=1.96 * se, fmt="o", color="0.1", ms=3, lw=0.7, capsize=0, zorder=4,
               label=r"truth $E(Y_1-Y_0\mid\hat\eta)$")
    a.set_title(f"deployed at the {p}th pct", fontsize=10.5)
    a.set_xlabel(r"residual $\hat\eta$")
    if col == 0:
        a.set_ylabel(r"effect $\tau(\eta)$")
        a.text(bh + 0.03, 0.47, "overlap\nband", fontsize=9, va="top", color="0.3")
    if col == 2:
        a.legend(loc="upper right", frameon=False, handlelength=1.4, borderaxespad=0.1,
                 fontsize=9)
    a = ax[1, col]
    k_dep = int(np.argmin(np.abs(grid_p - p)))
    kh = int(np.argmax(Uh))
    a.axhline(0, color="0.5", lw=0.6)
    a.axvline(p, color="0.35", lw=0.7, ls=":")
    a.plot(grid_p, U_true - U_true[k_dep], color="0.1", lw=1.6, label="truth")
    a.plot(grid_p, Uh - Uh[k_dep], color=BLUE, lw=1.6, label="estimate")
    a.plot(grid_p[k_star], U_true[k_star] - U_true[k_dep], "o", color="0.1", ms=5, zorder=5)
    a.plot(grid_p[kh], Uh[kh] - Uh[k_dep], "v", color=BLUE, ms=6.5, mec="white", mew=0.6,
           zorder=5)
    a.set_xlabel(r"threshold (percentile of $Q$)")
    a.text(grid_p[kh], 0.072, f"{grid_p[kh]}", color=BLUE_D, fontsize=9, ha="center",
           va="top")
    if col == 0:
        a.set_ylabel("gain over the\ndeployed threshold")
        a.legend(loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.1)
ax[1, 0].set_xlim(0, 100)
ax[1, 0].set_ylim(-0.075, 0.075)
ax[0, 0].set_xlim(*xl)
ax[0, 0].set_ylim(-0.35, 0.5)
fig.savefig(f"{outdir}/fig3_eta_model.pdf")
fig.savefig(f"{outdir}/fig3_eta_model.png", dpi=200)
plt.close(fig)

# ---------------- numbers ----------------
loss = {}
names = ["typo rate", "temperature", "history tokens", "n examples", "template"]
cols = [[0], [1], [2], [3], [4, 5, 6]]
for nm, ii in zip(names, cols):
    keep = [0] + [j + 1 for j in range(X.shape[1]) if j not in ii]
    e = Q - Xt[:, keep] @ np.linalg.lstsq(Xt[:, keep], Q, rcond=None)[0]
    loss[nm] = R2 - (1 - e.var() / Q.var())
print(f"first stage: R2 = {R2:.4f} (adj {1 - (1 - R2) * (n - 1) / (n - X.shape[1] - 1):.4f}); "
      f"sd(gamma'X) = {T.std():.3f}, sd(eta) = {eta.std():.3f}")
print("R2 lost by dropping each:", {k: round(v, 4) for k, v in loss.items()})
print(f"phi* = {phi_star:.4f} ({p_star}th pct), U* = {U_true[k_star]:.4f}; "
      f"treat all U = {WC.mean():.4f}")
print(f"RD at phi1 ({p1}th pct, Q = {phi1:.3f}): jump - c = {rd:.3f} (se {rd_se:.3f}); "
      f"truth near phi1 (bins 9-12 avg) = {mw[8:12].mean():.3f}")
for p in deps:
    bl, bh = band(phis[p])
    inb = np.mean((eta > bl) & (eta < bh))
    Uh = fits[p][1]
    kh = int(np.argmax(Uh))
    print(f"deploy {p}th pct (Q = {phis[p]:.3f}): overlap band eta in ({bl:.3f}, {bh:.3f}), "
          f"{100 * inb:.0f}% of units; argmax U-hat at {grid_p[kh]}th pct, "
          f"true U there {U_true[kh]:.4f}")
