"""Wikipedia edit flags: jumps pooled over editions, and editions that moved a line.

``pool``   averages the jumps of ``wiki_flag_lines.py`` over editions (random effects) and regresses
           them on the score at which the line sits.
``moves``  on 10 May 2019 the Korean edition moved two lines and kept its model. For the edits whose
           color changed: share undone in the weeks after minus before, minus the same difference at
           the same scores in editions with no change that day (difference in differences; standard
           errors from weekly averages).

    PYTHONPATH=. python -m experiments.scripts.wiki_flag_pooled
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.datasets.wiki_ores import adapter as A
from experiments.scripts.wiki_flag_lines import OUT

# edition, date, band of scores, what changed for edits in the band. Only this change is usable: the
# Finnish (May), Serbian and Dutch (June) lines moved within days of a new model, after which the same
# score means something else (the 80th percentile of the Finnish scores went from 0.02 to 0.25).
MOVES = [("kowiki", "2019-05-10 15:21:34", (0.70, 0.77), "maybe -> likely color"),
         ("kowiki", "2019-05-10 15:21:34", (0.855, 0.955), "likely -> very color"),
         ("kowiki", "2019-05-10 15:21:34", (0.50, 0.70), "no change (check)")]
WINDOW = pd.Timedelta(days=54)         # both sides stay between the two model changes of 2019


def combine(b, s):
    """Random-effects mean (DerSimonian-Laird), its se, and the spread between editions."""
    w = 1 / s**2
    m = np.sum(w * b) / w.sum()
    tau2 = max(0.0, (np.sum(w * (b - m)**2) - (len(b) - 1)) / (w.sum() - np.sum(w**2) / w.sum()))
    w = 1 / (s**2 + tau2)
    return np.sum(w * b) / w.sum(), w.sum()**-0.5, tau2**0.5


def pool() -> None:
    r = pd.DataFrame(json.loads((OUT / "local.json").read_text())["rows"])
    for y in ("undone_48h", "undone_2h", "narrow", "false-0.04", "false+0.04", "x_anonymous"):
        for ln in A.LINES:
            g = r[r.line == ln]
            b, s = (np.array([v[i] for v in g[y]], float) for i in (0, 1))
            k = np.isfinite(b) & np.isfinite(s) & (s > 0) & (np.array([v[3] for v in g[y]]) > 2000)
            m = combine(100 * b[k], 100 * s[k])
            print(f"{y:11s} {ln:7s} mean jump {m[0]:+.2f} (SE {m[1]:.2f}), spread {m[2]:.2f}, "
                  f"{k.sum()} editions")
    g = r[(r.line != "maybe") & r.undone_48h.map(lambda v: v[3] > 2000)]
    b, s, lev = (np.array([100 * v[i] for v in g.undone_48h]) for i in (0, 1, 2))
    tau = combine(b, s)[2]
    for nm, x in (("score of the line (per 0.1)", 10 * (g["at"].to_numpy() - 0.8)),
                  ("share undone below (per 10 points)", (lev - 50) / 10)):
        X, w = np.column_stack([np.ones_like(x), x]), 1 / (s**2 + tau**2)
        V = np.linalg.inv((X * w[:, None]).T @ X)
        c = V @ X.T @ (w * b)
        print(f"jump (likely and very) on {nm}: at 0.8 / 50% {c[0]:+.2f} ({V[0, 0]**.5:.2f}), slope "
              f"{c[1]:+.2f} ({V[1, 1]**.5:.2f})")


def moves() -> None:
    need = sorted({m[0] for m in MOVES})
    others = ["cawiki", "enwiki", "eswiki", "frwiki", "itwiki", "nlwiki", "ptwiki", "ruwiki", "svwiki",
              "plwiki", "hewiki", "fawiki", "arwiki", "cswiki", "trwiki"]
    data = {w: A.build(w)[["time", "score", "undone_48h", "undone_2h"]] for w in sorted({*need, *others})}
    for wiki, date, (lo, hi), what in MOVES:
        t0 = pd.Timestamp(date)
        moved = {m[0] for m in MOVES if m[1] == date}
        out = []
        for y in ("undone_48h", "undone_2h"):
            diffs = {}
            for w in [wiki] + [o for o in others if o not in moved]:
                d = data[w]
                d = d[(d.score > lo) & (d.score <= hi) & ((d.time - t0).abs() < WINDOW)]
                wk = np.floor((d.time - t0) / pd.Timedelta(days=7)).astype(int)
                g = d.groupby(wk)[y].agg(["mean", "size"])
                a, b = g[g.index >= 0], g[g.index < 0]
                if min(a["size"].sum(), b["size"].sum()) < 200:
                    continue
                mean = lambda v: np.average(v["mean"], weights=v["size"])      # noqa: E731
                se = lambda v: np.sqrt(np.sum((v["size"] * (v["mean"] - mean(v)))**2)) / v["size"].sum()   # noqa: E731,E501
                diffs[w] = (mean(a) - mean(b), np.hypot(se(a), se(b)), mean(b), len(d))
            o = [diffs[w] for w in diffs if w != wiki]
            c = combine(100 * np.array([v[0] for v in o]), 100 * np.array([v[1] for v in o]))
            me = diffs[wiki]
            out.append(f"{y} {100 * me[2]:.1f}%: change {100 * me[0]:+.1f}, others {c[0]:+.1f} -> "
                       f"{100 * me[0] - c[0]:+.2f} (SE {np.sqrt((100 * me[1])**2 + c[1]**2 + c[2]**2):.2f})")
        print(f"{wiki} {date[:10]}, scores {lo}-{hi}, {what}, n {me[3]:,}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    pool()
    moves()
