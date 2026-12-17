"""Does the binary-outcome estimator report an effect where there is none? (Claude, 2026-12-16)

False-line test of the two settings whose logit fits gave an interior best line:

  * ``vlbw``:  birth weight, extra care below 1500 g, Y = survival to one year;
  * ``chile``: Chile admissions, eligibility from an average of 458, Y = university enrollment.

The sample, the first stage (score on X) and hence the residuals are those of the real runs. Only the
outcome fit changes: its two arms are cut at a false line L inside a range [lo, hi) of scores in which
everybody has the same real treatment (all births of 1500 g or more, all averages of 510 or more, ...).
The outcome model is a model of P(Y = 1 | residual, X), and which births fall in an arm is a function of
the residual and X, so an arm cut at L is as valid as one cut at the real line. If the model is right
the two arms return the same function and the effect is zero for every (residual, X).

Reported for each line: the local linear jump at L (a check that nothing happens there), the fitted
effect close to L, the marginal effect tau on either side of L, the best line at a few costs, and how far
the fitted outcomes are from the observed ones. Standard errors: the same estimate on ``PARTS`` disjoint
random parts of the sample, sd / sqrt(PARTS). No bootstrap. ``--simulate`` draws Y from the model itself
(one arm, no effect), so a correct model should report about zero.

    PYTHONPATH=. python -m experiments.scripts.false_line_test vlbw --years late [--simulate]
    PYTHONPATH=. python -m experiments.scripts.false_line_test chile --outcome same [--simulate]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "runs" / "false_line_test"
PARTS = 8
INF = float("inf")


def local_jump(s, y, L, h, Z):
    """Jump in y at L (at or above minus below), local linear, triangular kernel, X added, HC1 se."""
    m = np.abs(s - L) < h
    r, d = s[m] - L, (s[m] >= L).astype(float)
    Z = Z[m] - Z[m].mean(0)
    Z = Z[:, Z.std(0) > 1e-8]
    k = np.sqrt(1 - np.abs(r) / h)
    A = np.column_stack([np.ones_like(r), d, r, d * r, Z]) * k[:, None]
    b = y[m] * k
    Bi = np.linalg.pinv(A.T @ A)
    th = Bi @ (A.T @ b)
    e = b - A @ th
    V = Bi @ ((A * e[:, None]).T @ (A * e[:, None])) @ Bi
    return [float(th[1]), float(np.sqrt(V[1, 1]))]


def best(lines, value, mass, costs):
    """Best line at each cost and whether it is an end of the candidate range."""
    out = {}
    for c in costs:
        k = int(np.argmax(value - c * mass))
        out[str(c)] = [float(lines[k]), bool(k in (0, len(lines) - 1))]
    return out


# ---------------------------------------------------------------- birth weight

V_COSTS = (0.0, 0.01, 0.02, 0.03)
V_OFF = (-300, -150, 0, 150, 300)
# line, lo, hi: extra care is given below the line. Real line first (all births, then the arm widths of the
# false lines), then false lines among births that get no extra care, then among births that all get it.
V_LINES = [(1500, 500, 2500), (1500, 1250, 2250), (1500, 1000, 2000), (1500, 750, 1750),
           (1750, 1500, 2500), (2000, 1500, 2500), (2250, 1500, 2500),
           (850, 500, 1500), (1050, 500, 1500), (1250, 500, 1500)]
# the same width on both sides everywhere, 250 g: real, then above it, then below it
V_NARROW = [(1500, 1250, 1750), (1750, 1500, 2000), (2000, 1750, 2250), (2250, 2000, 2500),
            (1000, 750, 1250), (1250, 1000, 1500)]


def vlbw_rotation(b, folds, L, lo, hi, model, eps=0.1, width=10.0):
    from experiments.scripts import vlbw_gestation_line as W
    A = np.column_stack([np.ones(len(b.w)), b.Z])
    g = W._ls(A[folds["gamma"]], -b.w[folds["gamma"]])
    T = A @ g
    eta = -b.w - T
    D, inside = (b.w < L).astype(float), (b.w >= lo) & (b.w < hi)
    o, x, u = folds["outcome"], folds["index"], folds["utility"]
    o = o[inside[o]]
    # trim: residuals at which each arm holds at least a share eps of the births
    sT = np.sort(T[x])
    F = lambda v: np.searchsorted(sT, v, side="left") / len(sT)
    grid = np.linspace(*np.quantile(eta, [0.0005, 0.9995]), 2001)
    p1 = F(-lo + 0.5 - grid) - F(-L + 0.5 - grid)         # lo <= weight < L
    p0 = F(-L + 0.5 - grid) - F(-hi + 0.5 - grid)         # L <= weight < hi
    ok = grid[(p1 >= eps) & (p0 >= eps)]
    if len(ok) < 20:
        raise ValueError("no residual has both arms")
    e1, e0 = eta[inside & (D == 1)], eta[inside & (D == 0)]
    win = (max(ok[0], np.quantile(e1, 0.005)), min(ok[-1], np.quantile(e0, 0.995)))
    sd = eta.std()
    J = (float(max(win[0] - 0.7 * sd, np.quantile(e1, 0.0025), np.quantile(e0, 0.0025))),
         float(min(win[1] + 0.7 * sd, np.quantile(e0, 0.9975), np.quantile(e1, 0.9975))))
    win = (max(win[0], J[0]), min(win[1], J[1]))
    fit = W.fit_arms(eta[o], b.Z[o], b.G[o], D[o], b.Y[o], J, model)
    lines = np.arange(L - 350.0, L + 351, width)
    xs = x if len(x) <= 150_000 else x[:150_000]
    V, N = (m.sum(0) for m in W.surfaces(fit, eta[u], win, T[xs], b.Z[xs], b.G[xs], len(u), lines=lines, width=width))
    at = [int(np.argmin(np.abs(lines - L - off))) for off in V_OFF]
    tau = [float((V[k + 5] - V[k - 5]) / (N[k + 5] - N[k - 5])) if N[k + 5] > N[k - 5] else np.nan for k in at]
    m = u[(eta[u] >= win[0]) & (eta[u] <= win[1]) & inside[u] & (np.abs(b.w[u] - L) <= 50)]
    q1, q0 = fit.prob(eta[m], b.Z[m], b.G[m], 1), fit.prob(eta[m], b.Z[m], b.G[m], 0)
    c = (lines >= L - 300) & (lines <= L + 300)
    return {"near": float((q1 - q0).mean()), "tau": tau, "share": float(np.mean((eta[u] >= win[0]) & (eta[u] <= win[1]))),
            "misfit": float((b.Y[m] - np.where(D[m] == 1, q1, q0)).mean()), "V": V[c], "N": N[c], "lines": lines[c]}


def vlbw_sim(b, lo, hi, seed):
    """Survival drawn from one logit (spline in the residual, linear in X) fitted on [lo, hi)."""
    from experiments.scripts import vlbw_gestation_line as W
    from scipy.special import expit
    A = np.column_stack([np.ones(len(b.w)), b.Z])
    eta = -b.w - A @ W._ls(A, -b.w)
    i = np.flatnonzero((b.w >= lo) & (b.w < hi))
    J = np.quantile(eta[i], [0.0005, 0.9995])
    t = np.concatenate([np.repeat(J[0], 4), np.linspace(*J, 12)[1:-1], np.repeat(J[1], 4)])
    B = W.BSpline.design_matrix(np.clip(eta[i], *J), t, 3).toarray()
    M = np.column_stack([B, b.Z[i]])
    th = np.zeros(M.shape[1])
    th[:B.shape[1]] = np.log(b.Y[i].mean() / (1 - b.Y[i].mean()))
    p = expit(M @ W._irls(M, b.Y[i], th))
    Y = b.Y.copy()
    Y[i] = (np.random.default_rng(seed).random(len(i)) < p).astype(float)
    return W.Births(b.w, b.G, b.Z, Y, b.per_year)


def take(b, idx):
    from experiments.scripts import vlbw_gestation_line as W
    return W.Births(b.w[idx], b.G[idx], b.Z[idx], b.Y[idx], b.per_year)


def folds_of(n, seed):
    from experiments.methods.two_score import make_folds
    return make_folds(n, seed)


_B = {}


def vlbw_task(task):
    years, donut, (L, lo, hi), models, sim, seed = task
    from experiments.scripts import vlbw_gestation_line as W
    t0 = time.time()
    if years not in _B:
        _B[years] = W.load(years, donut)
    b = _B[years]
    if sim:
        b = vlbw_sim(b, lo, hi, seed)
    ins = (b.w >= lo) & (b.w < hi)
    out = {"line": L, "lo": lo, "hi": hi, "n_inside": int(ins.sum()), "models": {},
           "mean_y_near": float(b.Y[np.abs(b.w - L) <= 50].mean()),
           "local_jump": {str(h): (lambda r: [-r[0], r[1]])(local_jump(b.w[ins], b.Y[ins], L - 0.5, h, b.Z[ins]))
                          for h in (50, 100)}}
    order = np.random.default_rng(seed + 7).permutation(len(b.w))
    parts = [take(b, p) for p in np.array_split(order, PARTS)]
    for model in models:
        run = lambda s: pool([vlbw_rotation(s, f, L, lo, hi, model) for f in folds_of(len(s.w), seed)], V_COSTS)
        r = run(b)
        add_se(r, tries(run, parts))
        out["models"][model] = r
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------- Chile

C_COSTS = (0.0, 0.05, 0.1, 0.15, 0.2)
C_OFF = (-60, -30, 0, 30, 60)
# eligibility is given from the line upwards; 485 (loan) and 510 (scholarships) are kept out of the arms of
# the false lines. "hi" of the real line's matched run: the score at which the loan starts.
C_LINES = [(458, -INF, INF), (458, 400, 510), (458, 358, INF),
           (560, 510, INF), (600, 510, INF), (640, 510, INF),
           (400, -INF, 458), (420, -INF, 458)]
# 58 points below and 52 above everywhere, so that the real line's arms stop at the scholarship line, 510
C_NARROW = [(458, 400, 510), (568, 510, 620), (620, 562, 672), (680, 622, 732), (740, 682, 792), (406, 348, 458)]
POOLS = {"same": (("univ_2024", 2024), ("univ_2025", 2025)), "next": (("univ_2024", 2023), ("univ_2025", 2024))}


def chile_data(outcome, level, cohort=None):
    from experiments.datasets.chile_two_score import adapter as a
    from experiments.scripts.two_score_chile_logit import richer
    Q, X, Y = [], [], []
    for y, c in POOLS[outcome]:
        if cohort is not None and c != cohort:
            continue
        s = a._sample(y, c)
        Z = richer(s.X, list(s.feature_names), level)
        Q.append(s.Q); Y.append(s.Y)
        X.append(np.column_stack([Z, np.full(len(Z), float(c == POOLS[outcome][0][1]))]))
    X = np.vstack(X)
    return np.vstack(Q), X[:, X.std(0) > 0], np.concatenate(Y)


def chile_rotation(Q, X, Y, folds, L, lo, hi, eps=0.05):
    """``two_score.rotation_pairs`` with the arms [lo, L) and [L, hi) of the average score."""
    from experiments.methods import two_score as S
    Xc = X - X.mean(0)
    Xt = np.column_stack([np.ones(len(Xc)), Xc])
    T = Xt @ S._ols(Xt[folds["gamma"]], Q[folds["gamma"]])
    eta, avg = Q - T, Q.mean(1)
    D, inside = (avg >= L).astype(float), (avg >= lo) & (avg < hi)
    x, u, o = folds["index"], folds["utility"], folds["outcome"][inside[folds["outcome"]]]

    def least(e):                                  # the smaller of the two arms' shares at residual e
        P = [S.prob_in_rule(S.Rule("halfplane", (0.5, v)), e, T[x]) if np.isfinite(v) else np.full(len(e), float(v < 0))
             for v in (lo, L, hi)]
        return np.minimum(P[0] - P[1], P[1] - P[2])

    o = o[least(eta[o]) >= eps / 2]
    fit = S.logit_fit(eta[o], Xc[o], D[o], Y[o])
    I = (least(eta[u]) >= eps).astype(float)
    Li, R = S.logit_factors(fit, eta[u][I > 0], Xc[x])
    M = np.zeros((len(u), Li.shape[1]))
    M[I > 0] = Li
    pairs = S.ProductPairs(e=eta[u], L=M, I=I, T=T[x], R=R, n_u=len(u), n_x=len(x)).with_cost(0.0)
    gx, S0 = pairs.curve1(0.5)
    S1 = pairs.with_cost(1.0).curve1(0.5)[1]
    f = lambda v: (np.interp(v, gx, S0), np.interp(v, gx, S0 - S1))
    tau = []
    for off in C_OFF:
        a, b = f(L + off - 5.0), f(L + off + 5.0)
        tau.append(float((b[0] - a[0]) / (b[1] - a[1])) if b[1] != a[1] else np.nan)
    m = u[(I > 0) & inside[u] & (np.abs(avg[u] - L) < 10)]
    q1, q0 = fit.prob(eta[m], Xc[m], 1), fit.prob(eta[m], Xc[m], 0)
    lines = np.arange(L - 100.0, L + 101, 2.0)
    V, N = f(lines)
    return {"near": float((q1 - q0).mean()), "tau": tau, "share": float(I.mean()),
            "misfit": float((Y[m] - np.where(D[m] == 1, q1, q0)).mean()), "V": V, "N": N, "lines": lines}


def chile_sim(Q, X, Y, lo, hi, seed):
    """Enrollment drawn from one logit fitted on [lo, hi)."""
    from experiments.methods import two_score as S
    Xc = X - X.mean(0)
    Xt = np.column_stack([np.ones(len(Xc)), Xc])
    eta = Q - Xt @ S._ols(Xt, Q)
    avg = Q.mean(1)
    i = np.flatnonzero((avg >= lo) & (avg < hi))
    rng = np.random.default_rng(seed)
    fit = S.logit_fit(eta[i], Xc[i], (rng.random(len(i)) < 0.5).astype(float), Y[i])
    Y = Y.copy()
    Y[i] = (rng.random(len(i)) < fit.prob(eta[i], Xc[i], 0)).astype(float)
    return Y


def chile_task(task):
    outcome, cohort, (L, lo, hi), level, sim, seed = task
    t0 = time.time()
    Q, X, Y = chile_data(outcome, level, cohort)
    if sim:
        Y = chile_sim(Q, X, Y, lo, hi, seed)
    avg = Q.mean(1)
    ins = (avg >= lo) & (avg < hi)
    sd = np.where(X.std(0) > 0, X.std(0), 1)
    out = {"line": L, "lo": lo, "hi": hi, "level": level, "n_inside": int(ins.sum()),
           "mean_y_near": float(Y[np.abs(avg - L) < 10].mean()),
           "local_jump": {str(h): local_jump(avg[ins], Y[ins], L, h, (X / sd)[ins]) for h in (20, 30)}}
    run = lambda i: pool([chile_rotation(Q[i], X[i], Y[i], f, L, lo, hi) for f in folds_of(len(i), seed)], C_COSTS)
    r = run(np.arange(len(Y)))
    order = np.random.default_rng(seed + 7).permutation(len(Y))
    add_se(r, tries(run, np.array_split(order, PARTS)))
    out["models"] = {f"level {level}": r}
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------- shared

def pool(rots, costs):
    """Average of the four rotations; the best line is read off the averaged curves."""
    r = {k: np.nanmean([q[k] for q in rots], 0).tolist() for k in ("near", "tau", "share", "misfit")}
    V, N, lines = np.mean([q["V"] for q in rots], 0), np.mean([q["N"] for q in rots], 0), rots[0]["lines"]
    r["best"] = best(lines, V, N, costs)
    return r


def tries(run, parts):
    """The estimate on each part; a part too small for the fit is left out and counted (``parts_used``)."""
    out = []
    for p in parts:
        try:
            out.append(run(p))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            pass
    return out


def add_se(r, parts):
    r["parts_used"] = len(parts)
    if len(parts) < 2:
        r.update({k + s: (np.full(np.shape(r[k]), np.nan)).tolist() for k in ("near", "tau") for s in ("_se", "_parts_mean")})
        return
    for k in ("near", "tau"):
        a = np.array([p[k] for p in parts], float)
        r[k + "_se"] = (np.nanstd(a, 0, ddof=1) / np.sqrt(len(parts))).tolist()
        r[k + "_parts_mean"] = np.nanmean(a, 0).tolist()


def show(r, off):
    p = lambda v, s: f"{100 * v:+6.1f} ({100 * s:3.1f})"
    for nm, m in r["models"].items():
        j = list(r["local_jump"].values())[-1]
        print(f"{r['line']:5d} [{r['lo']:g}, {r['hi']:g}) {nm:8s} jump {p(*j)} | near {p(m['near'], m['near_se'])} | tau "
              + " ".join(p(a, b) for a, b in zip(m["tau"], m["tau_se"])) + f" | misfit {100 * m['misfit']:+.1f}"
              f" share {m['share']:.2f} | best " + " ".join(f"{c}:{v[0]:.0f}{'e' if v[1] else ''}" for c, v in m["best"].items())
              + (f" parts {m['parts_used']}" if m["parts_used"] < PARTS else "") + f" [{r['seconds']:.0f}s]", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("setting", choices=["vlbw", "chile"])
    ap.add_argument("--years", default="late")
    ap.add_argument("--donut", default="d100")
    ap.add_argument("--models", nargs="+", default=["const", "arms", "vary"])
    ap.add_argument("--outcome", default="same", choices=list(POOLS))
    ap.add_argument("--cohort", type=int, default=None)
    ap.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--lines", nargs="+", type=int, default=None, help="keep only these entries of the line list")
    ap.add_argument("--narrow", action="store_true", help="the lists with arms of one width, V_NARROW and C_NARROW")
    ap.add_argument("--arms", nargs="+", default=None, help="other lines, as line,lo,hi; saved under --tag")
    ap.add_argument("--tag", default="arms")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    vl = a.setting == "vlbw"
    L = (V_NARROW if vl else C_NARROW) if a.narrow else (V_LINES if vl else C_LINES)
    L = [L[i] for i in a.lines] if a.lines else L
    if a.arms:
        L = [tuple(int(v) if abs(float(v)) < INF else float(v) for v in t.split(",")) for t in a.arms]
    tasks = ([(a.years, a.donut, l, a.models, a.simulate, a.seed) for l in L] if vl else
             [(a.outcome, a.cohort, l, v, a.simulate, a.seed) for v in a.levels for l in L])
    res, off = [], V_OFF if vl else C_OFF
    print(f"{a.setting} {a.years if vl else a.outcome} {'simulated, no effect' if a.simulate else ''}: points; tau at L"
          + " ".join(f"{o:+d}" for o in off) + "; e = end of the candidate range", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(vlbw_task if vl else chile_task, tasks):
            res.append(r)
            show(r, off)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (a.tag + "_" if a.arms else "narrow_" if a.narrow else "") + (f"{a.years}_{a.donut}" if vl else f"{a.outcome}{a.cohort or ''}") + ("_sim" if a.simulate else "") + f"_s{a.seed}"
    (OUT / f"{a.setting}_{tag}{'_part' if a.lines else ''}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
