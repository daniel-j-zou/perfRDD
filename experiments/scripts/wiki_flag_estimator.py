"""Where should the "likely damaging" color start on English Wikipedia? The logit estimator.

Data: ``experiments/datasets/wiki_ores``. The score is the model probability on the log-odds scale,
measured from the line in force. Edits between the "maybe" and the "very likely" line are used for the
outcome, so the comparison is always "maybe" color against "likely" color. Four folds, rotated:

  1. score on X by least squares (all scores): predicted part T, residual eta;
  2. undone within 48 hours: a logit with its own function of eta on each side of the line and a
     common X part, or an X part that differs above the line;
  3. and 4. average over actual edits (T, eta) of a held-out fold.

``--line`` puts the line somewhere else. Between 0.20 and 0.58, and between 0.67 and 0.90, no color
changes, so the true effect there is zero at every score and the estimate shows the error of the method.

    PYTHONPATH=. python -m experiments.scripts.wiki_flag_estimator [--line 0.4]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.datasets.wiki_ores import adapter as A
from experiments.scripts import binary_outcome_routes as R
from experiments.scripts import taxi_four_role as M
from experiments.scripts.wiki_flag_lines import OUT

SHOWN = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SLOPES = {"same slopes": [], "editor slopes free": ["anonymous", "newcomer", "user_page"],
          "all slopes free": A.X_COLS}


def logit(p):
    return np.log(p / (1 - p))


def load(line=None, start="2019-02-20", n=None, seed=0, wiki="enwiki"):
    """Score, centred score, X, Y, and the rows between the neighbouring lines. With a false line the
    arms stop at the real line, so no color changes inside them."""
    d = A.build(wiki)
    d = d[(d.time >= start) & (d.score > 0.001) & (d.score < 0.999)]
    if n and n < len(d):
        d = d.sample(n, random_state=seed)
    q = d.score.to_numpy(float)
    if line is None:
        at, lo, hi = (d[k].to_numpy(float) for k in ("likely", "maybe", "very"))
    else:
        at = np.full(len(d), line)
        below = line < 0.62
        lo = d["maybe" if below else "likely"].to_numpy(float)
        hi = d["likely" if below else "very"].to_numpy(float)
    return (q, logit(q) - logit(at), d[A.X_COLS].to_numpy(float), d.undone_48h.to_numpy(float),
            (q > lo) & (q <= hi))


def run(q, s, X, y, inside, free, seed=1):
    data = R.Data(s, R.G._standardize(X), R.G._standardize(X[:, [A.X_COLS.index(c) for c in free]])
                  if free else np.zeros((len(s), 0)), y, 0.0)
    blocks = np.array_split(np.random.default_rng(seed).permutation(len(s)), 4)
    dev, rows = [], []
    for k in range(4):
        f = {r: blocks[(j + k) % 4] for j, r in enumerate(M.ROLES)}
        Z1 = M._xt(data.Z)
        g = np.linalg.lstsq(Z1[f["gamma"]], s[f["gamma"]], rcond=None)[0]
        eta = s - Z1 @ g
        o = f["outcome"][inside[f["outcome"]]]
        up = s[o] >= 0
        J = (float(np.quantile(eta[o][up], 0.01)), float(np.quantile(eta[o][~up], 0.99)))
        fit = R.fit_logit(data, eta, o, argparse.Namespace(J=J))
        u = np.concatenate([f["index"], f["utility"]])
        u = u[inside[u] & (eta[u] >= J[0]) & (eta[u] <= J[1])]
        l0 = fit.c(eta[u], 0) + data.Z[u] @ fit.beta1
        l1 = fit.c(eta[u], 1) + data.Z[u] @ fit.beta1 + data.X[u] @ fit.beta2
        lin = np.where(s[u] >= 0, l1, l0)
        dev.append(-2 * np.sum(y[u] * lin - np.logaddexp(0, lin)))
        eff, p = R.expit(l1) - R.expit(l0), R.expit(lin)
        rows.append([[100 * eff[m].mean(), 100 * (y[u][m] - p[m]).mean(), m.sum()]
                     if (m := np.abs(q[u] - c) <= 0.025).sum() > 200 else [np.nan] * 3 for c in SHOWN])
    a = np.array(rows)
    return {"deviance": float(np.sum(dev)), "window": J, "effect": a[:, :, 0].mean(0).round(2).tolist(),
            "spread": a[:, :, 0].std(0, ddof=1).round(2).tolist(), "misfit": a[:, :, 1].mean(0).round(2).tolist()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", type=float, default=None)
    ap.add_argument("--n", type=int, default=16_000_000)
    ap.add_argument("--wiki", default="enwiki")
    a = ap.parse_args(argv)
    q, s, X, y, inside = load(a.line, n=a.n, wiki=a.wiki)
    print(f"\n{a.wiki}, line {a.line or 'likely (real)'}: {len(s):,} edits, {inside.sum():,} between the "
          f"neighbouring lines\n{'score':22s}" + "".join(f"{c:8.1f}" for c in SHOWN), flush=True)
    res = {}
    for nm, free in SLOPES.items():
        r = res[nm] = run(q, s, X, y, inside, free)
        base = res["same slopes"]["deviance"]
        for k in ("effect", "spread", "misfit"):
            print(f"{nm if k == 'effect' else '':22s}" + "".join(f"{v:8.2f}" for v in r[k]) + f"  {k}"
                  + (f", deviance {r['deviance'] - base:+.0f}" if k == "effect" else ""), flush=True)
    (OUT / f"estimator_{a.wiki}_{a.line or 'real'}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
