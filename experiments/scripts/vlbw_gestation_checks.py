"""Checks behind ``vlbw_gestation_line``: what the births near 1500 g say without an outcome
model, and which outcome model predicts survival best on births it was not fitted to.

    python -m experiments.scripts.vlbw_gestation_checks

1. Local jumps in one-year survival at 1500 g, by gestation band and as a line in gestation
   (local linear in weight, triangular kernel, HC1 standard errors, round hundreds dropped).
   The coefficient "per week" is the change of the jump for one more week of gestation; a line
   that should rise with gestation needs it to be positive.
2. The jump in mean gestation at 1500 g (a balance check).
3. Held-out deviance of the outcome models inside the trim, relative to ``const``.
"""
from __future__ import annotations

import json

import numpy as np

import experiments.scripts.vlbw_gestation_line as L
from experiments.datasets.vlbw import adapter as V


def wls(X, y, k):
    A = np.linalg.inv((X * k[:, None]).T @ X)
    b = A @ (X.T @ (k * y))
    r = (y - X @ b) * k
    S = (X * r[:, None]).T @ (X * r[:, None])
    return b, np.sqrt(np.diag(A @ S @ A))


def near(w, h, donut=True):
    return (np.abs(w - 1499.5) <= h) & (((w % 100) != 0) | (not donut))


def jump(w, y, h, donut=True):
    k = near(w, h, donut)
    x = (w[k] - 1499.5) / 100
    t = (x < 0).astype(float)
    b, s = wls(np.column_stack([np.ones_like(x), t, x, x * t]), y[k], 1 - np.abs(x) * 100 / h)
    return float(b[1]), float(s[1]), int(k.sum())


def slope(w, g, y, h, donut=True, weeks=(26, 38)):
    """(jump at 32 weeks, se, change per week, se, n)."""
    k = near(w, h, donut) & (g >= weeks[0]) & (g <= weeks[1])
    x, g = (w[k] - 1499.5) / 100, g[k] - L.G0
    t = (x < 0).astype(float)
    X = np.column_stack([t, t * g, np.ones_like(x), x, x * t, g, g ** 2, g ** 3, x * g, x * t * g])
    b, s = wls(X, y[k], 1 - np.abs(x) * 100 / h)
    return float(b[0]), float(s[0]), float(b[1]), float(s[1]), int(k.sum())


def held_out(b: L.Births, eps=0.1, seed=1):
    B = np.array_split(np.random.default_rng(seed).permutation(len(b.w)), 4)
    A = np.column_stack([np.ones(len(b.w)), b.Z])
    dev = {m: np.zeros(2) for m in L.MODELS}
    for k in range(4):
        g, o, x, u = [B[(j + k) % 4] for j in range(4)]
        T = A @ L._ls(A[g], -b.w[g])
        eta = -b.w - T
        win = L.window(eta, b.D, T[x], eta[u], eps)
        sd = eta.std()
        J = (max(win[0] - 0.7 * sd, np.quantile(eta[b.D == 1], 0.0025)),
             min(win[1] + 0.7 * sd, np.quantile(eta[b.D == 0], 0.9975)))
        u = u[(eta[u] >= win[0]) & (eta[u] <= win[1])]
        close = (b.w[u] >= 1200) & (b.w[u] < 1800)
        for m in L.MODELS:
            f = L.fit_arms(eta[o], b.Z[o], b.G[o], b.D[o], b.Y[o], J, m)
            p = np.where(b.D[u] == 1, f.prob(eta[u], b.Z[u], b.G[u], 1), f.prob(eta[u], b.Z[u], b.G[u], 0))
            p = np.clip(p, 1e-9, 1 - 1e-9)
            d = -2 * np.where(b.Y[u] == 1, np.log(p), np.log(1 - p))
            dev[m] += [d.sum(), d[close].sum()]
    return {m: (dev[m] - dev["const"]).tolist() for m in L.MODELS}


def main():
    out = {}
    fr = {k: V.sample_frame((1300.0, 1700.0), L.YEARS[k])[["weight", "gestat", "death"]].to_numpy(float)
          for k in ("early", "late")}
    fr["both"] = np.vstack([fr["early"], fr["late"]])
    for nm, a in fr.items():
        w, g, y = a[:, 0], a[:, 1], 1 - a[:, 2]
        r = {"bands": {}, "slope": {}, "gestation": {}}
        for h in (50, 100, 150):
            r["bands"][h] = [jump(w[(g >= lo) & (g <= hi)], y[(g >= lo) & (g <= hi)], h) for lo, hi in L.BANDS]
            r["slope"][h] = slope(w, g, y, h)
            r["gestation"][h] = jump(w, g, h)
            print(f"{nm} h={h}: by band " + ", ".join(f"{100 * j:.2f} ({100 * s:.2f})" for j, s, _ in r["bands"][h])
                  + f"; at 32 weeks {100 * r['slope'][h][0]:.2f} ({100 * r['slope'][h][1]:.2f}), per week "
                  f"{100 * r['slope'][h][2]:+.2f} ({100 * r['slope'][h][3]:.2f}); jump in gestation "
                  f"{r['gestation'][h][0]:+.2f} weeks ({r['gestation'][h][1]:.2f})", flush=True)
        out[nm] = r
    for nm in ("early", "late"):
        out[nm]["held_out"] = held_out(L.load(nm))
        print(nm, "held-out deviance against const (inside the trim; 1200-1800 g):", out[nm]["held_out"], flush=True)
    L.OUT.mkdir(parents=True, exist_ok=True)
    (L.OUT / "checks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
