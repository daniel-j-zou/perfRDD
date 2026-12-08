"""Introduction figures for the main paper (differing_slopes.tex, Section 1).

Run from the PerfRDD workspace with the srsd Python, writing into a manuscript worktree
(manuscript/ itself is a read-only mirror of origin/master):

    python code/experiments/scripts/ds_intro_figures.py --out <manuscript worktree>/figures

It writes two vector figures, drawn at their printed size (text width 16 cm, labels at
10.5 pt) in the paper's font (matplotlib's Computer Modern; the local TeX lacks type1ec,
so text.usetex is not used). The paper includes them at natural size, Figures 1 and 2:

* ds_intro_outcome.pdf -- why the latent ability is needed: (a) the outcome against the
  score, (b) the outcome against the latent ability, coloured by treatment. Against the
  score the two states never overlap; against the latent ability they do, and the gap
  between b(eta) and b(eta) + alpha(eta) is the effect. The units in the strip of the
  trim figure (one latent ability) are ringed in (a), where they spread over the score
  on both sides of phi0, and shaded in (b). No arrow or label for the effect (author,
  2026-12-08). No trimming here (2026-12-08, author: "figure 1
  argues why we need eta. figure 2 explains trimming").
* ds_intro_trim.pdf -- the poster's idea figure (poster/scripts/poster_figures.py,
  idea_figure) redrawn for the paper, with the trim window: latent ability against the
  linear predictor, the deployed and a candidate threshold, the supported zone
  [l0, u0] and the two trimmed zones.

Both use one sample of 600 units from the design of Section 5.1: X ~ N(0, I_3),
T = (X1 + X2 + X3)/sqrt(3), eta ~ N(0, 1), Q = T + eta, D = 1{Q > 0},
alpha(eta) = 2 + 0.4 eta + 0.8 tanh(1.5 eta), b(eta) = eta^2/2 + 0.3 sin(2 eta),
beta_1 = (0.3, -0.2, 0.1), beta_2 = (0.4, -0.25, 0.15), noise sd 0.5; trim level 0.1, so
the trim window is [-1.2816, 1.2816].
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import norm

BLUE = "#1f5f9e"        # treated (as on the poster and in the taxi figure)
ORANGE = "#d95f02"      # untreated
BLUE_D = "#0d3560"      # curves drawn over the points
ORANGE_D = "#8f3c00"
TRIM = "0.90"           # trimmed zones
STRIP = "#f2c14e"       # one latent ability
RING = "k"              # rings round the strip's units in Figure 1(a) (clear of orange and blue)

PHI0, PHI_CAND, EPS = 0.0, -0.9, 0.1
E_STRIP, HALF = 0.80, 0.10          # one latent ability, highlighted in both figures
L0, U0 = PHI0 - norm.ppf(1 - EPS), PHI0 - norm.ppf(EPS)   # T ~ N(0, 1)

RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "pdf.fonttype": 42, "font.size": 10.5,
      "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
      "legend.fontsize": 10, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3}


def alpha(e):
    return 2 + 0.4 * e + 0.8 * np.tanh(1.5 * e)


def b(e):
    return 0.5 * e ** 2 + 0.3 * np.sin(2 * e)


def sample(n=600, seed=20261205):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    T = X.sum(axis=1) / np.sqrt(3)
    eta = rng.standard_normal(n)
    Q = T + eta
    D = Q > PHI0
    beta1, beta2 = np.array([0.3, -0.2, 0.1]), np.array([0.4, -0.25, 0.15])
    Y = D * (alpha(eta) + X @ beta2) + b(eta) + X @ beta1 + 0.5 * rng.standard_normal(n)
    return T, eta, Q, D, Y


def scatter(ax, x, y, D, s=9):
    ax.scatter(x[~D], y[~D], s=s, marker="^", facecolors="none", edgecolors=ORANGE,
               linewidths=0.55, label="untreated", zorder=2)
    ax.scatter(x[D], y[D], s=s * 0.8, marker="o", color=BLUE, linewidths=0,
               label="treated", zorder=2)


def ring(ax, x, y):
    """Mark units of the strip (one latent ability) with a small ring drawn over them."""
    ax.scatter(x, y, s=30, facecolors="none", edgecolors=RING, linewidths=0.7, zorder=2.5)


def halo(lw=2.6):
    return [patheffects.withStroke(linewidth=lw, foreground="white")]


def outcome_figure(out, T, eta, Q, D, Y):
    strip = np.abs(eta - E_STRIP) <= HALF
    with plt.rc_context(RC):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)

        # (a) Against the score: treated if and only if Q > phi0. The strip's units
        # (one latent ability) sit on both sides of phi0.
        ring(a1, Q[strip], Y[strip])
        scatter(a1, Q, Y, D)
        a1.axvline(PHI0, color="k", lw=0.9, zorder=3)
        lim_q = 0.2 + np.abs(Q).max()
        a1.set_xlim(-lim_q, lim_q)
        a1.set_xticks([PHI0])
        a1.set_xticklabels([r"$\phi_0$"])
        a1.set_xlabel(r"score $Q$")
        a1.set_ylabel(r"outcome $Y$")
        a1.set_title(r"$\mathbf{(a)}$", loc="left")

        # (b) Against the latent ability: both states at one latent ability.
        lo, hi = eta.min() - 0.15, eta.max() + 0.15
        a2.axvspan(E_STRIP - HALF, E_STRIP + HALF, color=STRIP, alpha=0.55, lw=0, zorder=1)
        scatter(a2, eta, Y, D)
        e = np.linspace(-3.0, hi, 400)      # alpha(-3) = 0: the curves meet, never cross
        a2.plot(e, b(e) + alpha(e), color=BLUE_D, lw=1.3, zorder=3, path_effects=halo(),
                label=r"$b(\eta)+\alpha(\eta)$")
        a2.plot(e, b(e), color=ORANGE_D, lw=1.3, ls=(0, (4, 1.6)), zorder=3,
                path_effects=halo(), label=r"$b(\eta)$")
        a2.set_xlim(lo, hi)
        a2.set_xticks([])
        a2.set_xlabel(r"latent ability $\eta$")
        a2.set_title(r"$\mathbf{(b)}$", loc="left")
        for ax in (a1, a2):
            ax.tick_params(axis="y", labelleft=ax is a1)

        h, lab = a2.get_legend_handles_labels()
        order = [lab.index(k) for k in ("treated", "untreated", r"$b(\eta)+\alpha(\eta)$",
                                        r"$b(\eta)$")]
        handles = [h[i] for i in order] + [(Patch(facecolor=STRIP, alpha=0.55, lw=0),
                                            Line2D([], [], ls="none", marker="o", mfc="none",
                                                   mec=RING, mew=0.7, ms=4.0))]
        labels = [lab[i] for i in order] + ["one latent ability"]
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
                   handler_map={tuple: HandlerTuple(ndivide=None)},
                   bbox_to_anchor=(0.5, -0.01), markerscale=1.4, handlelength=1.8,
                   columnspacing=1.0, handletextpad=0.4)
        fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
        fig.align_xlabels([a1, a2])
        fig.savefig(out / "ds_intro_outcome.pdf", bbox_inches="tight")
        plt.close(fig)
    return int(strip.sum()), int(D[strip].sum())


def trim_figure(out, T, eta, D):
    lim = 3.1
    e_strip, half = E_STRIP, HALF
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(4.4, 4.25))
        ax.axvspan(-lim, L0, color=TRIM, lw=0, zorder=0)
        ax.axvspan(U0, lim, color=TRIM, lw=0, zorder=0)
        ax.axvspan(e_strip - half, e_strip + half, color=STRIP, alpha=0.55, lw=0, zorder=1)
        scatter(ax, eta, T, D, s=10)
        x = np.array([-lim, lim])
        ax.plot(x, PHI0 - x, color="k", lw=1.2, zorder=3, label=r"deployed threshold $\phi_0$")
        ax.plot(x, PHI_CAND - x, color="0.3", lw=1.1, ls=(0, (4, 1.6)), zorder=3,
                label=r"candidate threshold $\phi$")
        # label in the sparse lower part of the supported zone, against the strip
        ax.text(e_strip - half - 0.07, -2.3, "one latent ability:\nboth states\nobserved",
                ha="right", va="center", multialignment="right", fontsize=9.5,
                linespacing=1.1, zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.0))
        # zone names above the frame
        tr = ax.get_xaxis_transform()
        for xc, name in (((-lim + L0) / 2, "trimmed zone"), ((L0 + U0) / 2, "supported zone"),
                         ((U0 + lim) / 2, "trimmed zone")):
            ax.text(xc, 1.02, name, transform=tr, ha="center", va="bottom")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([L0, U0])
        ax.set_xticklabels([r"$l_0$", r"$u_0$"])
        ax.set_yticks([])
        ax.set_xlabel(r"latent ability $\eta$")
        ax.set_ylabel(r"linear predictor $T=\gamma^\top\tilde X$")
        h, lab = ax.get_legend_handles_labels()
        order = [lab.index(k) for k in ("treated", "untreated",
                                        r"deployed threshold $\phi_0$",
                                        r"candidate threshold $\phi$")]
        ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center",
                  bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, markerscale=1.4,
                  handlelength=2.2, columnspacing=1.2, handletextpad=0.5)
        fig.tight_layout()
        fig.savefig(out / "ds_intro_trim.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="the manuscript's figures/")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    T, eta, Q, D, Y = sample()
    n_strip, n_strip_treated = outcome_figure(args.out, T, eta, Q, D, Y)
    trim_figure(args.out, T, eta, D)
    inside = (eta >= L0) & (eta <= U0)
    print(f"wrote ds_intro_outcome.pdf and ds_intro_trim.pdf to {args.out}; "
          f"trim window [{L0:.4f}, {U0:.4f}], {inside.sum()} of {len(eta)} units inside, "
          f"{D.sum()} treated; strip |eta - {E_STRIP}| <= {HALF}: {n_strip} units, "
          f"{n_strip_treated} treated")


if __name__ == "__main__":
    main()
