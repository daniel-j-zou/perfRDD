"""Wikipedia edit flags: what can be seen without a model.

Data: ``experiments/datasets/wiki_ores`` (all edits, 24 editions). For each edition and each of its
three lines: the jump in the share of edits undone within 48 hours (local linear fits, triangular
kernel, robust standard errors; no bootstrap), the same at false lines 0.04 away, the jump in the
covariates and in the number of edits, and the share of the score that the covariates explain.

    PYTHONPATH=. python -m experiments.scripts.wiki_flag_lines
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets.wiki_ores import adapter as A

OUT = Path(__file__).resolve().parent.parent / "runs" / "wiki_flag_lines"
H = 0.03
BINS = np.round(np.arange(0, 1.0001, 0.02), 2)


def jump(u, y, h):
    """Local linear jump at u = 0 (above minus below), se, level just below, n."""
    k = np.abs(u) < h
    u, y = u[k].astype(float), y[k].astype(float)
    d, w = (u > 0) * 1.0, 1 - np.abs(u) / h
    if min(d.sum(), (1 - d).sum()) < 30:
        return [np.nan] * 3 + [int(k.sum())]
    X = np.column_stack([d, np.ones_like(u), u, u * d])
    B = np.linalg.inv((X * w[:, None]).T @ X)
    b = B @ (X.T @ (w * y))
    r = (w * (y - X @ b))[:, None] * X
    return [float(b[0]), float(np.sqrt((B @ (r.T @ r) @ B)[0, 0])), float(b[1]), int(k.sum())]


def count_jump(u, h=H, bins=30):
    """Log ratio of the number of edits just above to just below, from lines through counts."""
    c, e = np.histogram(u, np.linspace(-h, h, 2 * bins + 1))
    m = (e[1:] + e[:-1]) / 2
    f = [np.polyval(np.polyfit(m[s], c[s], 1), 0) for s in (slice(bins, None), slice(0, bins))]
    return float(np.log(f[0] / f[1])) if min(f) > 0 else np.nan


def edition(wiki: str) -> tuple:
    d = A.build(wiki)
    q, rows = d.score.to_numpy(float), []
    ok = (q > 0) & (q < 1)
    z = np.log(q[ok] / (1 - q[ok]))
    X = np.column_stack([np.ones(ok.sum()), d.loc[ok, A.X_COLS].to_numpy(float)])
    r2 = {}
    for nm, v in (("score", q[ok]), ("logit", z)):
        res = v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        r2[nm] = float(1 - res.var() / v.var())
    for ln in A.LINES:
        u = q - d[ln].to_numpy(float)
        m = np.isfinite(u)
        if ln == "very":                                  # some editions give both colors one line
            m &= (d.very - d.likely).to_numpy(float) > H
        if ln == "likely":
            m &= (d.likely - d.maybe).to_numpy(float) > H
        if m.sum() == 0:
            continue
        e = d[m]
        row = {"wiki": wiki, "line": ln, "at": float(np.average(e[ln])), "n_edits": len(d),
               "r2_score": r2["score"], "r2_logit": r2["logit"]}
        for y in ("undone_48h", "undone_2h", "undone_ever"):
            row[y] = jump(u[m], e[y].to_numpy(), H)
        row["narrow"] = jump(u[m], e.undone_48h.to_numpy(), H / 2)
        for s in (-0.04, 0.04):
            row[f"false{s:+.2f}"] = jump(u[m] - s, e.undone_48h.to_numpy(), H)
        for x in ("anonymous", "user_page", "page_rank"):
            row["x_" + x] = jump(u[m], e[x].to_numpy(), H)
        row["log_count"] = count_jump(u[m])
        rows.append(row)
    g = d.groupby(pd.cut(d.score, BINS, include_lowest=True, labels=False))
    curve = pd.DataFrame({"n": g.size(), "undone_48h": g.undone_48h.mean(),
                          "anonymous": g.anonymous.mean(), "restored": g.restored.mean()})
    return rows, curve


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for w in A.editions():
        r, c = edition(w)
        rows += r
        curves[w] = c.round(5).to_dict("list")
        print(f"{w}: {r[0]['n_edits']:,} edits, R2 score {r[0]['r2_score']:.2f}, logit "
              f"{r[0]['r2_logit']:.2f}", flush=True)
        for x in r:
            p = lambda k: f"{100 * x[k][0]:+5.1f} ({100 * x[k][1]:.1f})"     # noqa: E731
            print(f"   {x['line']:7s}at {x['at']:.3f}: {p('undone_48h')} on {100 * x['undone_48h'][2]:4.1f}"
                  f" | 2h {p('undone_2h')} | half window {p('narrow')} | false {p('false-0.04')},"
                  f" {p('false+0.04')} | anonymous {p('x_anonymous')} user page {p('x_user_page')}"
                  f" | count {x['log_count']:+.2f} | n {x['undone_48h'][3]:,}", flush=True)
        (OUT / "local.json").write_text(json.dumps({"rows": rows, "curves": curves}))


if __name__ == "__main__":
    main()
