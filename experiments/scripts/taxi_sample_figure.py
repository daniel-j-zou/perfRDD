"""Data figure for the taxi application (differing_slopes.tex, Section 6.1): the tip
against the fare for 600 rides drawn at random from the paper's sample.

Run from code/ with the srsd Python:

    PYTHONPATH=. python experiments/scripts/taxi_sample_figure.py --out <manuscript>/figures

It writes taxi_sample.pdf, a vector figure drawn at its printed size in the style of the
introduction figures (ds_intro_figures.py: Computer Modern, treated rides as blue filled
circles, untreated rides as orange open triangles). The sample is the main
specification's (taxi_section6.py, R2-E1; n = 633,616 daytime VTS credit-card rides);
600 rides are drawn without replacement with seed 20261205, the seed of the
introduction figures. Gray guides mark the suggested tips: $2, $3 and $4 below a fare
of $15, and 20%, 25% and 30% of the fare from $15.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from experiments.scripts import taxi_four_role as M
from experiments.scripts import taxi_section6 as S
from experiments.scripts import ds_intro_figures as F

N, SEED = 600, 20261205
DOLLARS, SHARES = (2, 3, 4), (0.20, 0.25, 0.30)
GUIDE = "0.62"
YTOP = 10.0          # the sample's largest tip is $9


def sample(n=N, seed=SEED):
    df = M.load_frame("full")
    data, _ = S.build(df, "R2-E1")
    fare, tip = np.asarray(data.fare, float), np.asarray(data.Y, float)
    i = np.random.default_rng(seed).choice(len(tip), n, replace=False)
    return fare, tip, i


def figure(out, fare, tip):
    D = fare >= M.FARE0
    xmax = 5 * np.ceil(fare.max() / 5)
    with plt.rc_context(F.RC):
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for v in DOLLARS:
            ax.plot([0, M.FARE0], [v, v], color=GUIDE, lw=0.7, zorder=1)
            ax.text(0.6, v, f"\\${v}", ha="left", va="bottom", fontsize=8.5, color="0.35")
        for p in SHARES:     # label each ray just before it leaves the frame
            ax.plot([M.FARE0, xmax], [p * M.FARE0, p * xmax], color=GUIDE, lw=0.7, zorder=1)
            xl = min(xmax - 0.6, (YTOP - 1.0) / p)
            ax.text(xl, p * xl, f"{p:.0%}", ha="right", va="bottom", fontsize=8.5,
                    color="0.35")
        F.scatter(ax, fare, tip, D, s=10)
        ax.axvline(M.FARE0, color="k", lw=0.9, zorder=3)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.3, YTOP)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.set_xlabel(r"fare (\$)")
        ax.set_ylabel(r"tip (\$)")
        handles = [
            Line2D([], [], ls="none", marker="^", mfc="none", mec=F.ORANGE, mew=0.55, ms=4.5),
            Line2D([], [], ls="none", marker="o", mfc=F.BLUE, mec="none", ms=4.0),
            Line2D([], [], color=GUIDE, lw=0.7)]
        labels = ["dollar menu (untreated)", "percentage menu (treated)", "suggested tips"]
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
                  frameon=False, handlelength=1.6, columnspacing=1.1, handletextpad=0.4,
                  fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out / "taxi_sample.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="the manuscript's figures/")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fare_all, tip_all, i = sample()
    fare, tip = fare_all[i], tip_all[i]
    figure(args.out, fare, tip)
    print(f"wrote taxi_sample.pdf to {args.out}: {len(i)} of {len(tip_all)} rides, "
          f"{(fare >= M.FARE0).sum()} with fare >= $15; fare max ${fare.max():.2f}, "
          f"tip max ${tip.max():.2f}")
    for name, f, t in (("sample", fare, tip), ("all rides", fare_all, tip_all)):
        b, a = on_suggestion(f, t)
        print(f"{name}: share of tips equal to a suggestion {b:.3f} below $15, "
              f"{a:.3f} from $15")


def on_suggestion(fare, tip):
    """Shares of tips equal to a suggested tip, below $15 (exact dollars) and from $15
    (a percentage of the fare, to within a cent of rounding)."""
    lo = fare < M.FARE0
    below = np.isin(np.round(tip[lo], 2), DOLLARS).mean()
    gap = np.abs(tip[~lo, None] - fare[~lo, None] * np.array(SHARES)).min(axis=1)
    return below, np.mean(gap <= 0.011)


if __name__ == "__main__":
    main()
