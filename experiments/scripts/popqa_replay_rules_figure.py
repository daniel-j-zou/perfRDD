"""Regret of the epoch-greedy rules of popqa_replay_sieve.py against N, as a figure: (a) the argmax
over all thresholds, (b) the move limited to where both outcomes were observed ("-tr"). Color
is the estimator (quadratic, sieve least squares, Sieve-SGD); the two fixed rules are gray.

With --layout basis (fig8): a 2 x 2 grid, rows = how the effect in eta is fitted (least squares,
Sieve-SGD), columns = (a) all thresholds / (b) the move limited to the overlap; color = basis
(quadratic, cosine, cosine + u, u^2, cubic spline: natural spline for least squares,
Demmler-Reinsch for Sieve-SGD).

Usage: python popqa_replay_rules_figure.py out_stem replay_sieve_*.out [--layout tr|basis]
  (writes out_stem.pdf and out_stem.png; give one output file per rule)
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "pdf.fonttype": 42, "font.size": 10.5,
      "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
      "legend.fontsize": 9.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3}
plt.rcParams.update(RC)
CM = 1 / 2.54
# estimator -> (label, color, marker kwargs); palette checked with the data-viz validator
EST = {"quad": ("quadratic in $\\eta$, least squares", "#1f5f9e", dict(marker="o")),
       "sieve-ls": ("cosine sieve, least squares", "#1b9e77", dict(marker="s")),
       "sieve-sgd": ("cosine sieve, Sieve-SGD", "#d95f02", dict(marker="^", mfc="white", mew=1.1))}
# basis -> (label, color, marker kwargs); four-color palette checked all-pairs with the validator
BASIS = {"quad": ("quadratic in $\\eta$", "#1f5f9e", dict(marker="o")),
         "cos": ("cosine", "#d95f02", dict(marker="^", mfc="white", mew=1.1)),
         "cospoly": ("cosine + $u$, $u^2$", "#b2182b", dict(marker="D", ms=4.5)),
         "spline": ("cubic spline (natural spline / Demmler$-$Reinsch)", "#1b9e77",
                    dict(marker="s", ms=4.8))}
FIT = {"ls": ("least squares", {"quad": "quad", "cos": "sieve-ls", "spline": "spline-ls"}),
       "sgd": ("Sieve-SGD", {"cos": "sieve-sgd", "cospoly": "sieve-sgd-poly", "spline": "dr-sgd"})}
ap = argparse.ArgumentParser()
ap.add_argument("out_stem")
ap.add_argument("files", nargs="+")
ap.add_argument("--layout", default="tr", choices=("tr", "basis"))
args = ap.parse_args()
pat = re.compile(r"rule=(\S+) N=(\d+): regret ([\d.]+) \(se ([\d.]+)\).*?keep ([\d.]+); "
                 r"treat all ([\d.]+)")
res, bench = {}, {}
for path in args.files:
    for m in pat.finditer(open(path).read()):
        rule, N = m.group(1), int(m.group(2))
        res.setdefault(rule, {})[N] = (float(m.group(3)), float(m.group(4)))
        bench[N] = (float(m.group(5)), float(m.group(6)))
Ns = np.array(sorted(bench))


def bench_lines(a):
    a.plot(Ns, [bench[n][0] for n in Ns], "--", color="0.30", lw=1.4, label="keep the median threshold")
    a.plot(Ns, [bench[n][1] for n in Ns], "-.", color="0.55", lw=1.4, label="treat everyone")


def curve(a, rule, label, col, mk):
    if rule not in res:
        return
    n = np.array(sorted(res[rule]))
    y = np.array([res[rule][k][0] for k in n])
    se = np.array([res[rule][k][1] for k in n])
    kw = dict(ms=5.5, mec=col)
    kw.update(mk)
    a.errorbar(n, y, yerr=1.96 * se, color=col, lw=1.5, capsize=2, elinewidth=0.9, label=label,
               zorder=3, **kw)


def axes_style(a, xlabel=True):
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks(Ns)
    a.set_xticklabels([f"{int(n / 1000)}k" for n in Ns])
    a.minorticks_off()
    if xlabel:
        a.set_xlabel(r"units $N$")
    a.grid(True, which="major", color="0.90", lw=0.6)
    a.set_axisbelow(True)


if args.layout == "tr":
    fig, ax = plt.subplots(1, 2, figsize=(16 * CM, 8 * CM), constrained_layout=True, sharey=True)
    for a, tr, title in [(ax[0], False, "(a) argmax over all thresholds"),
                         (ax[1], True, "(b) move limited to the overlap")]:
        bench_lines(a)
        for est, (label, col, mk) in EST.items():
            curve(a, est + ("-tr" if tr else ""), label, col, mk)
        axes_style(a)
        a.set_title(title, fontsize=10.5, loc="left")
    ax[0].set_ylabel("cumulative regret")
    h, lab = ax[0].get_legend_handles_labels()
    order = [2, 3, 4, 0, 1][: len(h)]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="outside lower center", ncol=2,
               frameon=False, handlelength=2.2, columnspacing=1.6)
else:
    fig, ax = plt.subplots(2, 2, figsize=(16 * CM, 13.5 * CM), constrained_layout=True,
                           sharex=True, sharey=True)
    handles = {}
    for r, (fit, (fit_label, rules)) in enumerate(FIT.items()):
        for col_i, (tr, ttl) in enumerate([(False, "all thresholds"), (True, "limited to the overlap")]):
            a = ax[r, col_i]
            bench_lines(a)
            for b, rule in rules.items():
                label, col, mk = BASIS[b]
                curve(a, rule + ("-tr" if tr else ""), label, col, mk)
            axes_style(a, xlabel=(r == 1))
            a.set_title(f"({'abcd'[2 * r + col_i]}) {fit_label}, {ttl}", fontsize=10.5, loc="left")
            for h, lab in zip(*a.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        ax[r, 0].set_ylabel("cumulative regret")
    order = [BASIS[b][0] for b in BASIS] + ["keep the median threshold", "treat everyone"]
    order = [o for o in order if o in handles]
    fig.legend([handles[o] for o in order], order, loc="outside lower center", ncol=2,
               frameon=False, handlelength=2.2, columnspacing=1.6)
fig.savefig(args.out_stem + ".pdf")
fig.savefig(args.out_stem + ".png", dpi=200)
for rule in sorted(res):
    print(rule, " ".join(f"{k}:{v[0]:.1f}" for k, v in sorted(res[rule].items())))
