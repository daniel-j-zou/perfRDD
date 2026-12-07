"""Regret of the online threshold rules in a replay, as a figure: (a) cumulative regret against
the number of units N, (b) regret per unit, U* minus the average utility reached. Reads the
output of popqa_replay.py.

Usage: python popqa_replay_figure.py replay_log_text.out out_stem
  (writes out_stem.pdf and out_stem.png)
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#1f5f9e", "#d95f02"
RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "pdf.fonttype": 42, "font.size": 10.5,
      "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
      "legend.fontsize": 9.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
      "xtick.minor.size": 1.8, "ytick.minor.size": 1.8}
plt.rcParams.update(RC)
CM = 1 / 2.54

text = open(sys.argv[1]).read()
num = r"([\d.]+)"
pat = re.compile(rf"N=\s*(\d+): EG regret {num} \(se {num}\), last-epoch U {num}; "
                 rf"EG-pool regret {num} \(se {num}\), last-epoch U {num}; "
                 rf"keep phi_1 {num}; treat all {num}")
rows = np.array([[float(v) for v in m.groups()] for m in pat.finditer(text)])
if not len(rows):
    raise SystemExit("no replay lines found")
N, eg, eg_se, eg_pool, pool_se, keep, tall = (rows[:, j] for j in (0, 1, 2, 4, 5, 7, 8))

# (label, regret, se, color, marker style, line style)
SERIES = [("epoch-greedy, all epochs", eg_pool, pool_se, BLUE, dict(marker="o", mfc=BLUE), "-"),
          ("epoch-greedy, last epoch only", eg, eg_se, ORANGE,
           dict(marker="^", mfc="white", mew=1.1), "-"),
          ("keep the median threshold", keep, None, "0.30", dict(marker=None), "--"),
          ("treat everyone", tall, None, "0.55", dict(marker=None), "-.")]

fig, ax = plt.subplots(1, 2, figsize=(16 * CM, 8 * CM), constrained_layout=True)
for label, r, se, col, mk, ls in SERIES:
    for a, y, s in [(ax[0], r, se), (ax[1], r / N, None if se is None else se / N)]:
        a.plot(N, y, ls=ls, color=col, lw=1.5, ms=5.5, mec=col, label=label, **mk, zorder=3)
        if s is not None:
            a.errorbar(N, y, yerr=1.96 * s, fmt="none", ecolor=col, elinewidth=0.9, capsize=2,
                       zorder=2)
for a in ax:
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks(N)
    a.set_xticklabels([f"{int(n / 1000)}k" for n in N])
    a.minorticks_off()
    a.set_xlabel(r"units $N$")
    a.grid(True, which="major", color="0.90", lw=0.6, zorder=0)
    a.set_axisbelow(True)
ax[0].set_ylabel("cumulative regret")
ax[0].set_title("(a) regret", fontsize=10.5, loc="left")
ax[1].set_ylabel(r"regret per unit, $U^* - \bar U$")
ax[1].set_title("(b) regret per unit", fontsize=10.5, loc="left")
# direct labels at the right end of panel (a)
for label, r, _, col, _, _ in SERIES:
    ax[0].annotate(label.replace(", ", ",\n") if "epoch" in label else label,
                   (N[-1], r[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                   fontsize=8.5, color="0.15")
ax[0].set_xlim(N[0] / 1.4, N[-1] * 5.5)
h, lab = ax[1].get_legend_handles_labels()
fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False, handlelength=2.2,
           columnspacing=1.6)
ax[1].set_ylim(1.5e-4, 3e-2)
fig.savefig(sys.argv[2] + ".pdf")
fig.savefig(sys.argv[2] + ".png", dpi=200)
for i, n in enumerate(N):
    print(f"N={int(n):6d}: per unit EG-pool {eg_pool[i] / n:.5f}, EG {eg[i] / n:.5f}, "
          f"keep {keep[i] / n:.5f}, treat all {tall[i] / n:.5f}")
