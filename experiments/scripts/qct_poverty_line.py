"""The 25 percent poverty line of the housing tax credit (credits awarded 2003-2012).

Data: ``experiments/datasets/us_tracts_qct``. Q = poverty rate of a 2000 census tract, treatment =
at or above 25 percent (a 30 percent larger credit), Y = at least one project in the tract.

``--local``  what can be seen without a model: HUD's own flag by poverty, the jump in Y, the same
             jump for credits awarded before the line existed (1995-2000), false lines, the number
             of tracts on each side, the jump in what X alone predicts, R^2 of the score.
``--model``  the estimator with a logit in each arm (four folds, rotated; every pair of a linear
             predictor and a residual), with three sets of covariate slopes, their held-out fit,
             and the best line. The credit is paid per project, so a treated tract is worth
             theta * p1 - p0 relative to leaving it out, where p1 and p0 are the chances of a
             project with and without the bonus and theta = (r - 1.3) / (r - 1) when a project is
             worth r times its ordinary credit (r = 2 gives 0.70, r = 3 gives 0.85).

Local linear fits use a triangular kernel and robust standard errors; no bootstrap.

    PYTHONPATH=. python -m experiments.scripts.qct_poverty_line --local
    PYTHONPATH=. python -m experiments.scripts.qct_poverty_line --model
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.datasets.us_tracts_qct import adapter as A
from experiments.scripts import binary_outcome_routes as R
from experiments.scripts import taxi_four_role as M

OUT = Path(__file__).resolve().parent.parent / "runs" / "qct_poverty_line"
CUT = A.POV_CUT
POLICY = (15.0, 40.0)
SHOWN = (15, 20, 25, 30, 35)
GRID = np.arange(POLICY[0], POLICY[1] + 0.01, 0.25)
PREDICTED = (15.0, 35.0)
RATIOS = (1.5, 2.0, 3.0, 5.0)
EFFECT = ["renter", "nh_black", "hispanic", "log_density", "vacant", "metro", "award_to_94"]


def jump(q, y, h, cut=CUT):
    """Local linear jump at ``cut`` (at or above minus below), se, level just below, n."""
    u = q - cut
    k = np.abs(u) < h
    u, y = u[k], y[k]
    d, w = (u >= 0) * 1.0, 1 - np.abs(u) / h
    X = np.column_stack([d, np.ones_like(u), u, u * d])
    B = np.linalg.inv((X * w[:, None]).T @ X)
    b = B @ (X.T @ (w * y))
    r = (w * (y - X @ b))[:, None] * X
    return b[0], np.sqrt((B @ (r.T @ r) @ B)[0, 0]), b[1], int(k.sum())


def _pts(b):
    return f"{100 * b[0]:+.2f} ({100 * b[1]:.2f}), below {100 * b[2]:.1f}, n {b[3]:,}"


def local() -> None:
    df = A.build()
    print(f"tracts {len(df):,}; usable after matching to 2010 tracts "
          f"{(df.covered >= A.MATCH).mean():.3f}; metropolitan {df.metro.mean():.2f}")
    for yrs in ((1995, 2000), (2003, 2007), (2008, 2012)):
        f = A.flag_by_poverty(yrs)
        mine = (f.pov >= CUT) | (f.income_share >= A.INC_CUT)
        low = f[f.income_share < 45]
        print(f"HUD flag, projects awarded {yrs}: n {len(f):,}; agrees with poverty>=25 or income "
              f"share>=50: {np.mean(mine == (f.qct == 1)):.3f}; jump at 25, h=5: "
              f"{_pts(jump(f.pov.to_numpy(), f.qct.to_numpy(), 5))}; income share under 45: "
              f"{_pts(jump(low.pov.to_numpy(), low.qct.to_numpy(), 5))}")
    s = A.load()
    q, inc, metro = s.Q, s.extras["income_share"], s.extras["metro"] == 1
    d = df.set_index("geoid").loc[s.extras["geoid"]]
    print(f"analysis sample {s.n:,} tracts, {np.mean(q >= CUT):.3f} at or above 25; "
          f"Y mean {s.Y.mean():.3f}; income share >= 50: below 25 "
          f"{np.mean(inc[q < CUT] >= 50):.3f}, within 5 points above "
          f"{np.mean(inc[(q >= CUT) & (q < CUT + 5)] >= 50):.3f}")
    groups = {"all": np.ones(s.n, bool), "metropolitan": metro, "income share < 45": inc < 45}
    for y in ("award_03_12", "award_03_07", "award_08_12", "award_95_00"):
        v = d[y].to_numpy(float)
        for g, m in groups.items():
            print(f"{y}, {g}: " + " | ".join(f"h={h} {_pts(jump(q[m], v[m], h))}" for h in (3, 5, 10)))
    for y in ("award_03_12", "award_95_00"):
        v = d[y].to_numpy(float)
        print(f"false lines, {y}, h=5: " + ", ".join(
            f"{c}: {100 * b[0]:+.1f} ({100 * b[1]:.1f})" for c in (15, 20, 30, 35, 40)
            for b in [jump(q, v, 5, c)]))
    X1 = np.column_stack([np.ones(s.n), s.X])
    xb = X1 @ np.linalg.lstsq(X1, q, rcond=None)[0]
    print(f"R^2 of poverty on X: {1 - np.var(q - xb) / np.var(q):.3f}; sd of the residual "
          f"{np.std(q - xb):.2f} points")
    py = X1 @ np.linalg.lstsq(X1, d.award_03_12.to_numpy(float), rcond=None)[0]
    print("jump in the part of Y that X predicts, h=3, 5, 10: "
          + " | ".join(_pts(jump(q, py, h)) for h in (3, 5, 10)))
    print("tracts per point of poverty, 20 to 30:", np.histogram(q, np.arange(20, 31))[0].tolist())


# ------------------------------------------------------------------------------ the model

def _cols(s, names):
    return s.X[:, [s.feature_names.index(c) for c in names]]


MODELS = {"same slopes": [], "a few free slopes": EFFECT, "all free slopes": A.BASE_X}


def surfaces(fit, eta, T, Zb, X, grid, n_eta, chunk=400):
    """Mean over pairs of p1, p0 and 1 over {T + eta >= phi}, for each phi in ``grid``; residuals
    outside the window are already dropped from ``eta`` (``n_eta`` is the full count)."""
    o = np.argsort(-T)
    T, v0 = T[o], (Zb @ fit.beta1)[o]
    v1 = v0 + (X @ fit.beta2)[o]
    out = np.zeros((3, len(grid)))
    for a in range(0, len(eta), chunk):
        e = eta[a:a + chunk]
        P1 = np.cumsum(R.expit(fit.c(e, 1)[:, None] + v1), axis=1)
        P0 = np.cumsum(R.expit(fit.c(e, 0)[:, None] + v0), axis=1)
        k = np.searchsorted(-T, -(grid[None, :] - e[:, None]), side="right")
        r = np.arange(len(e))[:, None]
        for j, P in enumerate((P1, P0)):
            out[j] += np.where(k > 0, P[r, np.maximum(k - 1, 0)], 0.0).sum(0)
        out[2] += k.sum(0)
    return out / (n_eta * len(T))


def model(s, names, eps, seed, label, n_eta=4000) -> dict:
    data = R.Data(s.Q, R.G._standardize(s.X), R.G._standardize(_cols(s, names)) if names
                  else np.zeros((s.n, 0)), s.Y, CUT)
    design = R.make_design(data, eps, POLICY)
    blocks = np.array_split(np.random.default_rng(seed).permutation(s.n), 4)
    S, dev, near, win, fits = [], [], [], [], []
    for k in range(4):
        fold = {r: blocks[(j + k) % 4] for j, r in enumerate(M.ROLES)}
        g = np.linalg.lstsq(M._xt(data.Z[fold["gamma"]]), data.Q[fold["gamma"]], rcond=None)[0]
        eta = data.Q - M._xt(data.Z) @ g
        T = M._xt(data.Z[fold["index"]]) @ g
        l, u = R._window(data, design, eta, fold, T)
        fit = R.fit_logit(data, eta, fold["outcome"], design)
        U = fold["utility"]
        ok = U[(eta[U] >= l) & (eta[U] <= u)]
        lin = fit.c(eta[ok], 0) + data.Z[ok] @ fit.beta1
        lin1 = fit.c(eta[ok], 1) + data.Z[ok] @ fit.beta1 + data.X[ok] @ fit.beta2
        w = np.where(data.D[ok] == 1, lin1, lin)
        dev.append((-2 * np.sum(data.Y[ok] * w - np.logaddexp(0, w)), len(ok)))
        eff = R.expit(lin1) - R.expit(lin)
        c = np.abs(data.Q[ok] - CUT) <= 2
        near.append((eff[c].mean(), R.expit(lin)[c].mean()))
        fits.append([eff[np.abs(data.Q[ok] - q) <= 2.5].mean() for q in SHOWN])
        e = eta[ok]
        sub = np.random.default_rng(seed + k).permutation(len(e))[:n_eta]
        Z = data.Z[fold["index"]]
        S.append(surfaces(fit, e[sub], T, Z, data.X[fold["index"]], GRID,
                          len(sub) * len(U) / len(ok)))
        win.append((l, u, len(ok) / len(U)))
    V = np.mean(S, axis=0)
    i0 = int(np.argmin(np.abs(GRID - CUT)))
    best = {}
    for r in RATIOS:
        th = (r - 1.3) / (r - 1)
        v = th * V[0] - V[1]
        each = [float(GRID[np.argmax(th * t[0] - t[1])]) for t in S]
        best[r] = {"theta": th, "line": float(GRID[np.argmax(v)]), "rotations": each,
                   "gain_per_1000_tracts": float(1000 * (v.max() - v[i0]))}
    out = {"model": label, "n": s.n, "deviance": float(sum(d for d, _ in dev)),
           "n_dev": int(sum(n for _, n in dev)), "effect_near_line": float(np.mean([a for a, _ in near])),
           "base_near_line": float(np.mean([b for _, b in near])),
           "effect_by_poverty": np.mean(fits, 0).round(4).tolist(),
           "window": np.mean(win, 0).round(3).tolist(), "best": best,
           "surfaces": V.tolist(), "grid": GRID.tolist()}
    return out


def keep_rows(s, m):
    """The sample restricted to the rows ``m``; covariates constant there are dropped."""
    ok = s.X[m].std(0) > 0
    return replace(s, Q=s.Q[m], X=s.X[m][:, ok], Y=s.Y[m],
                   feature_names=[c for c, k in zip(s.feature_names, ok) if k],
                   extras={k: v[m] for k, v in s.extras.items()})


def run_model(eps, seed, which, pop) -> None:
    s = A.load() if which == "main" else A.load_placebo()
    if pop == "poverty_decides":      # the other tracts have the bonus already, on income
        s = keep_rows(s, s.extras["income_share"] < 45)
    # most tracts could not reach the line whatever their residual; keep those whose covariates
    # predict a poverty rate near it (a restriction on X, not on Q)
    X1 = np.column_stack([np.ones(s.n), s.X])
    t = X1 @ np.linalg.lstsq(X1, s.Q, rcond=None)[0]
    s = keep_rows(s, (t >= PREDICTED[0]) & (t <= PREDICTED[1]))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, names in MODELS.items():
        r = model(s, names, eps, seed, label)
        rows.append(r)
        d0 = rows[0]["deviance"]
        print(f"\n{which}, {pop}, {label}: n {r['n']:,}, at or above 25 {np.mean(s.Q >= CUT):.2f}, window {r['window']}, held-out deviance against "
              f"same slopes {r['deviance'] - d0:+.1f}; effect near 25: "
              f"{100 * r['effect_near_line']:+.2f} on {100 * r['base_near_line']:.1f} points\n"
              f"   effect at poverty 15, 20, 25, 30, 35: "
              f"{[round(100 * v, 2) for v in r['effect_by_poverty']]}")
        for k, b in r["best"].items():
            print(f"   project worth {k} x credit (theta {b['theta']:.2f}): best line {b['line']:.2f}, "
                  f"rotations {b['rotations']}, gain {b['gain_per_1000_tracts']:.2f} per 1000 tracts")
    (OUT / f"{which}_{pop}_eps{eps}_seed{seed}.json").write_text(json.dumps(rows, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--which", choices=("main", "placebo"), default="main")
    ap.add_argument("--pop", choices=("all", "poverty_decides"), default="poverty_decides")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if a.local or not a.model:
        local()
    if a.model:
        run_model(a.eps, a.seed, a.which, a.pop)


if __name__ == "__main__":
    main()
