"""Very low birth weight: a treatment line that depends on gestation (exploratory, next paper).

Deployed rule: care if weight < 1500 g, whatever the gestation. Candidate rules: care if
weight < L(G), with G the weeks of gestation:
  * ``flat``:   L(G) = L;
  * ``tilted``: L(G) = a + b (G - 32), clipped to the candidate range;
  * ``bands``:  a separate line in each gestation band (``BANDS``).
Gestation is a covariate of the score, not a second score, so nothing in the first stage, the
outcome fit or the trimming changes: with Q = -weight = T + eta, a rule treats when
T_j + eta_i > -L(G_j). The pairwise utility is therefore a sum over weeks,

    U(L) = sum_g { V[g, L(g)] - c N[g, L(g)] },
    V[g, l] = (n_u n_x)^{-1} sum_i sum_{j: G_j = g} I_i effect(eta_i, X_j) 1{T_j + eta_i > -l},
    N[g, l] = the same with the effect replaced by 1 (the supported share treated),

and every rule and every cost is read off V and N, which are computed once per rotation on a
grid of lines. The residual is binned (2 g), so the effect needs no product form and the
outcome model may let slopes vary with the residual.

Outcome models (logit in each arm; effect = difference of the two probabilities):
  * ``const``: the model of ``binary_outcome_routes.fit_logit``: common covariate slopes, the
    effect's log-odds linear in gestation with a constant slope;
  * ``arms``:  separate slopes in each arm for all covariates, plus gestation cubed;
  * ``vary``:  ``arms`` with the gestation terms also interacted with the residual.

Residual distribution (``pairs``): ``indep`` pairs eta_i with every X_j, as in the paper (X
independent of eta); ``within`` gives unit j the residuals of its own week of gestation only.

    python -m experiments.scripts.vlbw_gestation_line                    # 1985-1991
    python -m experiments.scripts.vlbw_gestation_line --years late       # 1995-2002
    python -m experiments.scripts.vlbw_gestation_line --simulate         # known truth
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import expit

from experiments.datasets.vlbw import adapter as V

OUT = Path("experiments/runs/vlbw_gestation_line")
YEARS = {"early": tuple(range(1985, 1992)), "late": V.YEARS,
         "early_a": (1985, 1986, 1987, 1988), "early_b": (1989, 1990, 1991)}
LINE0 = 1500.0
LINES = np.arange(1200.0, 1800.0 + 1, 5.0)         # candidate lines, g
WEEKS = np.arange(17, 48)
G0 = 32.0                                          # centre of the tilted line
BANDS = ((17, 27), (28, 29), (30, 31), (32, 33), (34, 35), (36, 47))
SLOPES = np.arange(-150.0, 150.0 + 1, 5.0)         # g per week
MODELS = ("const", "arms", "vary")


# ---------------------------------------------------------------- data

@dataclass
class Births:
    w: np.ndarray          # weight, g
    G: np.ndarray          # gestation, completed weeks
    Z: np.ndarray          # standardized covariates (gestation and its square among them)
    Y: np.ndarray          # survival to one year
    per_year: float        # births per year in the sample

    @property
    def D(self):
        return (self.w < LINE0).astype(float)


def load(years: str = "early", donut: str = "d100") -> Births:
    ys = YEARS[years]
    d = V.sample_frame((500.0, 2500.0), ys)
    w = d.weight.to_numpy(float)
    keep = {"d100": (w % 100) != 0, "d1500": w != 1500, "none": np.ones(len(w), bool)}[donut]
    d = d.loc[keep]
    X = d[V.X_COLS].to_numpy(float)
    sd = X.std(0)
    X = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]     # some fields are absent before 1989
    return Births(d.weight.to_numpy(float), d.gestat.to_numpy(float), X,
                  1.0 - d.death.to_numpy(float), len(d) / len(ys))


# ---------------------------------------------------------------- outcome models

def _gest(G):
    g = (G - G0) / 4.0
    return np.column_stack([g, g ** 2, g ** 3])


@dataclass
class Fit:
    """Log-odds in arm d: c_d(e) + v_d(X) + s(e) r_d(X), with s(e) the scaled residual."""
    t: np.ndarray
    lo: float
    hi: float
    w: tuple                    # spline coefficients of c_0, c_1
    slope: tuple                # coefficients of the covariate terms, per arm
    inter: tuple                # coefficients of the gestation-by-residual terms, per arm
    model: str
    mid: float
    half: float

    def c(self, e, d):
        return BSpline(self.t, self.w[d], 3, extrapolate=False)(np.clip(e, self.lo, self.hi))

    def s(self, e):
        return (np.clip(e, self.lo, self.hi) - self.mid) / self.half

    def v(self, Z, G, d):
        return _cov(Z, G, self.model) @ self.slope[d]

    def r(self, G, d):
        return _gest(G)[:, :2] @ self.inter[d] if self.model == "vary" else np.zeros(len(G))

    def prob(self, e, Z, G, d):
        return expit(self.c(e, d) + self.v(Z, G, d) + self.s(e) * self.r(G, d))


def _cov(Z, G, model):
    g = _gest(G)
    return np.column_stack([Z, g[:, 0]]) if model == "const" else np.column_stack([Z, g[:, 2]])


def _irls(A, Y, th, iters=40):
    val = -np.inf
    u = A @ th
    for _ in range(iters):
        m = expit(u)
        g = A.T @ (Y - m)
        H = (A * (m * (1 - m))[:, None]).T @ A
        step = np.linalg.lstsq(H, g, rcond=1e-12)[0]
        t = 1.0
        while True:
            u2 = A @ (th + t * step)
            new = float(np.sum(Y * u2 - np.logaddexp(0, u2)))
            if new >= val or t < 1e-6:
                break
            t /= 2
        th, u = th + t * step, u2
        if new - val < 1e-9 * (1 + abs(new)):
            break
        val = new
    return th


def fit_arms(e, Z, G, D, Y, J, model: str, m: int | None = None) -> Fit:
    k = (e >= J[0]) & (e <= J[1])
    e, Z, G, D, Y = e[k], Z[k], G[k], D[k], Y[k]
    if m is None:
        n1 = int(D.sum())
        m = max(3, int(round(min(n1, len(D) - n1) ** (11 / 60))))
    t = np.concatenate([np.repeat(J[0], 4), np.linspace(J[0], J[1], m + 2)[1:-1], np.repeat(J[1], 4)])
    B = BSpline.design_matrix(np.clip(e, *J), t, 3).toarray()
    mid, half = (J[0] + J[1]) / 2, (J[1] - J[0]) / 2
    nb = B.shape[1]
    fit = Fit(t, J[0], J[1], (), (), (), model, mid, half)
    if model == "const":                       # one stacked fit, as binary_outcome_routes.fit_logit
        g = _gest(G)[:, :1]
        A = np.column_stack([(1 - D)[:, None] * B, D[:, None] * B, Z, D[:, None] * g])
        th = np.zeros(A.shape[1])
        for d in (0, 1):
            p = np.clip(Y[D == d].mean(), 1e-3, 1 - 1e-3)
            th[d * nb:(d + 1) * nb] = np.log(p / (1 - p))
        th = _irls(A, Y, th)
        b1, b2 = th[2 * nb:-1], th[-1:]
        fit.w = (th[:nb], th[nb:2 * nb])
        fit.slope = (np.append(b1, 0.0), np.append(b1, b2))
        fit.inter = (np.zeros(2), np.zeros(2))
        return fit
    w, sl, it = [], [], []
    S = ((np.clip(e, *J) - mid) / half)[:, None]
    for d in (0, 1):
        a = D == d
        cols = [B[a], _cov(Z[a], G[a], model)]
        if model == "vary":
            cols.append(S[a] * _gest(G[a])[:, :2])
        A = np.column_stack(cols)
        p = np.clip(Y[a].mean(), 1e-3, 1 - 1e-3)
        th = np.zeros(A.shape[1])
        th[:nb] = np.log(p / (1 - p))
        th = _irls(A, Y[a], th)
        q = cols[1].shape[1]
        w.append(th[:nb]); sl.append(th[nb:nb + q])
        it.append(th[nb + q:] if model == "vary" else np.zeros(2))
    fit.w, fit.slope, fit.inter = tuple(w), tuple(sl), tuple(it)
    return fit


# ---------------------------------------------------------------- one rotation

ROLES = ("gamma", "outcome", "index", "utility")


def _ls(A, y):
    return np.linalg.lstsq(A, y, rcond=None)[0]


def surfaces(fit: Fit, e, win, T, Z, G, n_u, Ge=None, lines=LINES, width=2.0, effect=None):
    """V[g, l] and N[g, l] (see the module docstring); Ge gives the residuals' weeks and
    switches to the ``within`` pairs. ``effect(e, j-arrays)`` overrides the fit (simulation)."""
    k = (e >= win[0]) & (e <= win[1])
    edges = np.arange(win[0], win[1] + width, width)
    mids = (edges[:-1] + edges[1:]) / 2
    ib = np.clip(((e[k] - win[0]) / width).astype(int), 0, len(mids) - 1)
    gi = (G - WEEKS[0]).astype(int)
    if Ge is None:
        P = np.bincount(ib, minlength=len(mids)) / n_u
    else:
        ge = (Ge - WEEKS[0]).astype(int)
        tot = np.maximum(np.bincount(ge, minlength=len(WEEKS)), 1)
        P = np.bincount(ge[k] * len(mids) + ib, minlength=len(WEEKS) * len(mids)
                        ).reshape(len(WEEKS), -1) / tot[:, None]
    n_l, step = len(lines), lines[1] - lines[0]
    size = len(WEEKS) * (n_l + 1)
    Vm, Nm = np.zeros(size), np.zeros(size)
    if effect is None:
        v = [fit.v(Z, G, d) for d in (0, 1)]
        r = [fit.r(G, d) for d in (0, 1)]
        c = [fit.c(mids, d) for d in (0, 1)]
        s = fit.s(mids)
    for b, em in enumerate(mids):
        pb = P[b] if Ge is None else P[gi, b]
        if np.max(pb) == 0:
            continue
        # unit (b, j) weighs -(T_j + em) and is treated by every line above that weight
        wt = -(T + em)
        cell = np.clip(np.floor((wt - lines[0]) / step).astype(int) + 1, 0, n_l)
        idx = gi * (n_l + 1) + cell
        if effect is None:
            eff = expit(c[1][b] + v[1] + s[b] * r[1]) - expit(c[0][b] + v[0] + s[b] * r[0])
        else:
            eff = effect(em)
        Vm += np.bincount(idx, pb * eff, minlength=size)
        Nm += np.bincount(idx, np.broadcast_to(pb, idx.shape), minlength=size)
    f = lambda M: np.cumsum(M.reshape(len(WEEKS), n_l + 1), axis=1)[:, :n_l] / len(T)
    return f(Vm), f(Nm)


def window(eta, D, T_idx, e_u, eps, tail=0.005):
    """Trim: residuals at which between eps and 1 - eps of the births are below 1500 g,
    inside the range where both arms are present (quantile caps)."""
    phi0 = -LINE0 + 0.5
    lo = max(phi0 - np.quantile(T_idx, 1 - eps), np.quantile(eta[D == 1], tail))
    hi = min(phi0 - np.quantile(T_idx, eps), np.quantile(eta[D == 0], 1 - tail))
    return float(lo), float(hi)


def rotation(b: Births, folds, eps, models, pairs, m=None):
    A = np.column_stack([np.ones(len(b.w)), b.Z])
    g = _ls(A[folds["gamma"]], -b.w[folds["gamma"]])
    T = A @ g
    eta = -b.w - T
    o, x, u = folds["outcome"], folds["index"], folds["utility"]
    win = window(eta, b.D, T[x], eta[u], eps)
    sd = eta.std()
    J = (max(win[0] - 0.7 * sd, float(np.quantile(eta[b.D == 1], 0.0025))),
         min(win[1] + 0.7 * sd, float(np.quantile(eta[b.D == 0], 0.9975))))
    out = {"window": win, "share": float(np.mean((eta[u] >= win[0]) & (eta[u] <= win[1]))),
           "r2": 1 - float(eta.var() / b.w.var())}
    for mod in models:
        fit = fit_arms(eta[o], b.Z[o], b.G[o], b.D[o], b.Y[o], J, mod, m)
        rec = {"fit": fit}
        for p in pairs:
            rec[p] = surfaces(fit, eta[u], win, T[x], b.Z[x], b.G[x], len(u),
                              b.G[u] if p == "within" else None)
        # fit and effect on the evaluation fold, by weight and gestation
        rec["diag"] = diagnostics(b, u, eta, fit, win)
        out[mod] = rec
    return out


def diagnostics(b: Births, u, eta, fit: Fit, win):
    """Observed and fitted survival and the fitted effect by band and weight (100 g cells from
    1200 g), on the births inside the trim; ``covered`` is the share of the births within
    50 g of the line that are inside it."""
    near = np.abs(b.w[u] - LINE0) <= 50
    inn = (eta[u] >= win[0]) & (eta[u] <= win[1])
    cov = [float(inn[near & (b.G[u] >= lo) & (b.G[u] <= hi)].mean()) for lo, hi in BANDS]
    u = u[inn]
    w, G, D, Y, e = b.w[u], b.G[u], b.D[u], b.Y[u], eta[u]
    p1, p0 = fit.prob(e, b.Z[u], G, 1), fit.prob(e, b.Z[u], G, 0)
    wb = np.digitize(w, (1200, 1300, 1400, 1500, 1600, 1700, 1800)) - 1
    ok = (w >= 1200) & (w < 1800)
    R = {"obs": [], "fitted": [], "effect": [], "n": [], "covered": cov}
    mean = lambda v: float(v.mean()) if len(v) else float("nan")
    for lo, hi in BANDS:
        g = ok & (G >= lo) & (G <= hi)
        for q, v in (("obs", Y), ("fitted", np.where(D == 1, p1, p0)), ("effect", p1 - p0)):
            R[q].append([mean(v[g & (wb == k)]) for k in range(6)])
        R["n"].append([int((g & (wb == k)).sum()) for k in range(6)])
    near = np.abs(w - LINE0) <= 50
    R["near"] = [mean((p1 - p0)[near & (G >= lo) & (G <= hi)]) for lo, hi in BANDS]
    R["near_all"] = float((p1 - p0)[near].mean())
    return R


def four_role(b: Births, eps=0.1, seed=1, models=MODELS, pairs=("indep", "within"), m=None):
    blocks = np.array_split(np.random.default_rng(seed).permutation(len(b.w)), 4)
    return [rotation(b, {r: blocks[(j + k) % 4] for j, r in enumerate(ROLES)}, eps, models, pairs, m)
            for k in range(4)]


# ---------------------------------------------------------------- rules

I0 = int(np.argmin(np.abs(LINES - LINE0)))


def tilted_index(a, s):
    L = np.clip(a + s * (WEEKS - G0), LINES[0], LINES[-1])
    return np.rint((L - LINES[0]) / (LINES[1] - LINES[0])).astype(int)


_TI = np.array([[tilted_index(a, s) for s in SLOPES] for a in LINES])      # (a, s, week)


def _band_rows(M):
    return np.array([M[(WEEKS >= lo) & (WEEKS <= hi)].sum(0) for lo, hi in BANDS])


def implied_cost(Vg, Ng):
    """Average effect of the births between the lines 1475 and 1525 g: the cost at which the
    deployed line is the best flat line."""
    v, n = Vg.sum(0), Ng.sum(0)
    return float((v[I0 + 5] - v[I0 - 5]) / (n[I0 + 5] - n[I0 - 5]))


def optimize(Vg, Ng, c):
    """Best flat, tilted and banded lines at cost c per treated birth."""
    M = Vg - c * Ng
    base = M[:, I0].sum()
    f = M.sum(0)
    k = int(np.argmax(f))
    r = {"c": c, "flat": float(LINES[k]), "flat_gain": float(f[k] - base)}
    t = M[np.arange(len(WEEKS)), _TI].sum(-1)
    i, j = np.unravel_index(int(np.argmax(t)), t.shape)
    r.update(tilt_a=float(LINES[i]), tilt_b=float(SLOPES[j]), tilt_gain=float(t[i, j] - base))
    B = _band_rows(M)
    kb = B.argmax(1)
    r.update(bands=LINES[kb].tolist(), band_gain=float(B.max(1).sum() - base),
             bands_edge=[bool(q in (0, len(LINES) - 1)) for q in kb])
    return r


def same_number(Vg, Ng):
    """Rules that treat as many supported births as the deployed line (no cost needed). The
    bands are chosen at the cost at which the number treated crosses that of the deployed
    line; it can jump there, so ``band_treated`` gives the ratio actually reached."""
    n0, v0 = Ng[:, I0].sum(), Vg[:, I0].sum()
    W = np.arange(len(WEEKS))
    nt, vt = Ng[W, _TI].sum(-1), Vg[W, _TI].sum(-1)
    ok = np.abs(nt / n0 - 1) <= 0.005
    v = np.where(ok, vt, -np.inf)
    i, j = np.unravel_index(int(np.argmax(v)), v.shape)
    r = {"tilt_a": float(LINES[i]), "tilt_b": float(SLOPES[j]), "tilt_gain": float(vt[i, j] - v0)}
    Vb, Nb = _band_rows(Vg), _band_rows(Ng)
    lo, hi = -0.3, 0.6
    for _ in range(50):
        c = (lo + hi) / 2
        k = (Vb - c * Nb).argmax(1)
        lo, hi = (c, hi) if Nb[np.arange(len(BANDS)), k].sum() > n0 else (lo, c)
    r.update(c=c, bands=LINES[k].tolist(), band_gain=float(Vb[np.arange(len(BANDS)), k].sum() - v0),
             band_treated=float(Nb[np.arange(len(BANDS)), k].sum() / n0))
    return r


def summarize(rots, model, pairs, costs, per_year):
    Vs, Ns = [r[model][pairs][0] for r in rots], [r[model][pairs][1] for r in rots]
    Vg, Ng = np.mean(Vs, 0), np.mean(Ns, 0)
    c0 = implied_cost(Vg, Ng)
    out = {"model": model, "pairs": pairs, "implied_cost": c0, "treated_share": float(Ng[:, I0].sum()),
           "at_implied": optimize(Vg, Ng, c0), "same_number": same_number(Vg, Ng),
           "by_cost": [optimize(Vg, Ng, c) for c in costs],
           "rot_at_implied": [optimize(v, n, implied_cost(v, n)) for v, n in zip(Vs, Ns)],
           "rot_same_number": [same_number(v, n) for v, n in zip(Vs, Ns)],
           "per_year": per_year}
    h = 10                                         # effect at the margin, +-50 g around the line
    Vb, Nb = _band_rows(Vg), _band_rows(Ng)
    ks = range(h, len(LINES) - h, 5)
    out["marginal_lines"] = [float(LINES[k]) for k in ks]
    out["marginal"] = [[float((Vb[q, k + h] - Vb[q, k - h]) / max(Nb[q, k + h] - Nb[q, k - h], 1e-12))
                        for k in ks] for q in range(len(BANDS))]
    out["margin_mass"] = [[float(Nb[q, k + h] - Nb[q, k - h]) for k in ks] for q in range(len(BANDS))]
    out["near"] = np.mean([r[model]["diag"]["near"] for r in rots], 0).tolist()
    out["near_all"] = float(np.mean([r[model]["diag"]["near_all"] for r in rots]))
    for q in ("obs", "fitted", "effect", "n", "covered"):
        out[q] = np.mean([r[model]["diag"][q] for r in rots], 0).tolist()
    return out


def show(s):
    f = lambda v, d=0: "[" + ", ".join(f"{x:.{d}f}" for x in v) + "]"
    a, e = s["at_implied"], s["same_number"]
    ny = s["per_year"]
    print(f"\n-- {s['model']}, {s['pairs']}: implied cost {100 * s['implied_cost']:.2f} points; effect within "
          f"50 g of the line {100 * s['near_all']:.2f}, by band {f(100 * np.array(s['near']), 1)}")
    print(f"   at that cost: flat {a['flat']:.0f}; tilted {a['tilt_a']:.0f} {a['tilt_b']:+.0f} g/week, "
          f"gain {ny * a['tilt_gain']:.0f}/yr; bands {f(a['bands'])}, gain {ny * a['band_gain']:.0f}/yr")
    print("   rotations: tilts", f([r["tilt_b"] for r in s["rot_at_implied"]]),
          "| bands", "; ".join(f(r["bands"]) for r in s["rot_at_implied"]))
    print(f"   same number treated: tilted {e['tilt_a']:.0f} {e['tilt_b']:+.0f} g/week, gain "
          f"{ny * e['tilt_gain']:.0f}/yr; bands {f(e['bands'])} (cost {100 * e['c']:.2f}, "
          f"{e['band_treated']:.2f} of the number), gain {ny * e['band_gain']:.0f}/yr")
    print("   rotations: tilts", f([r["tilt_b"] for r in s["rot_same_number"]]))
    for r in s["by_cost"]:
        print(f"   c={r['c']:.3f}: flat {r['flat']:.0f}; tilted {r['tilt_a']:.0f} {r['tilt_b']:+.0f}; bands {f(r['bands'])}")


# ---------------------------------------------------------------- simulation, known truth

def simulate(years="early", reps=3, eps=0.1, models=("const", "vary"), seed=1):
    """Births with a known best line. Covariates are the real ones; residuals are the real ones
    in random order, so they are independent of the covariates; survival is drawn from a
    logit fitted to the real births (the truth). The estimators are then run as on the data,
    and rules are chosen at the cost at which 1500 g is the best flat line in the truth."""
    b = load(years)
    A = np.column_stack([np.ones(len(b.w)), b.Z])
    T = A @ _ls(A, -b.w)
    eta = -b.w - T
    win = window(eta, b.D, T, eta, eps)
    sd = eta.std()
    J = (max(win[0] - 0.7 * sd, float(np.quantile(eta[b.D == 1], 0.0025))),
         min(win[1] + 0.7 * sd, float(np.quantile(eta[b.D == 0], 0.9975))))
    rng = np.random.default_rng(seed)
    res = []
    for truth in models:
        ft = fit_arms(eta, b.Z, b.G, b.D, b.Y, J, truth)
        Vt, Nt = surfaces(ft, eta, win, T, b.Z, b.G, len(T))
        c = implied_cost(Vt, Nt)
        o = optimize(Vt, Nt, c)
        print(f"\ntruth {truth}: cost {100 * c:.2f}; flat {o['flat']:.0f}; tilted {o['tilt_a']:.0f} "
              f"{o['tilt_b']:+.0f} g/week; bands {o['bands']}", flush=True)
        for r in range(reps):
            e = eta[rng.permutation(len(eta))]
            w = -(T + e)
            D = w < LINE0
            p = np.where(D, ft.prob(e, b.Z, b.G, 1), ft.prob(e, b.Z, b.G, 0))
            bs = Births(w, b.G, b.Z, (rng.random(len(p)) < p).astype(float), b.per_year)
            rots = four_role(bs, eps, seed + r, models, ("indep",))
            for m in models:
                Ve, Ne = (np.mean([q[m]["indep"][i] for q in rots], 0) for i in (0, 1))
                h = optimize(Ve, Ne, c)
                i = int(round((h["tilt_a"] - LINES[0]) / 5)), int(round((h["tilt_b"] - SLOPES[0]) / 5))
                Mt = Vt - c * Nt
                got = float(Mt[np.arange(len(WEEKS)), _TI[i]].sum() - Mt[:, I0].sum())
                h.update(truth=truth, model=m, rep=r, true=o, cost_hat=implied_cost(Ve, Ne),
                         true_gain_of_chosen=got)
                res.append(h)
                print(f"  rep {r} {m:5s}: implied cost {100 * h['cost_hat']:.2f}; flat {h['flat']:.0f}; tilted "
                      f"{h['tilt_a']:.0f} {h['tilt_b']:+.0f}; bands {h['bands']}; true gain of the chosen tilt "
                      f"{100 * got / o['tilt_gain']:.0f}% of the best", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"simulation_{years}.json").write_text(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="early", choices=list(YEARS))
    ap.add_argument("--donut", default="d100", choices=["d100", "d1500", "none"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--pairs", nargs="+", default=["indep", "within"])
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--knots", type=int, default=None)
    ap.add_argument("--costs", type=float, nargs="*", default=[0.01, 0.02, 0.03, 0.04])
    ap.add_argument("--tag", default="")
    ap.add_argument("--simulate", type=int, nargs="?", const=3, default=0, help="number of replications")
    a = ap.parse_args(argv)
    if a.simulate:
        return simulate(a.years, a.simulate, a.eps, seed=a.seed)
    t0 = time.time()
    b = load(a.years, a.donut)
    print(f"{a.years} {a.donut}: n={len(b.w):,}, below 1500 g {b.D.mean():.3f}, survival {b.Y.mean():.4f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    rots = four_role(b, a.eps, a.seed, a.models, a.pairs, a.knots)
    print(f"R2 of weight {np.mean([r['r2'] for r in rots]):.3f}; window {np.round(np.mean([r['window'] for r in rots], 0), 1)}; "
          f"share inside {np.mean([r['share'] for r in rots]):.3f} [{time.time() - t0:.0f}s]", flush=True)
    res = [summarize(rots, m, p, a.costs, b.per_year) for m in a.models for p in a.pairs]
    for s in res:
        show(s)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.years}_{a.donut}_eps{a.eps:g}_s{a.seed}{a.tag}"
    meta = {"n": len(b.w), "eps": a.eps, "seed": a.seed, "window": np.mean([r["window"] for r in rots], 0).tolist(),
            "share": float(np.mean([r["share"] for r in rots])), "r2": float(np.mean([r["r2"] for r in rots])),
            "weeks": WEEKS.tolist(), "lines": LINES.tolist(), "bands": BANDS}
    (OUT / f"{name}.json").write_text(json.dumps({"meta": meta, "results": res}, indent=1))
    np.savez_compressed(OUT / f"{name}.npz", **{f"{q}_{m}_{p}": np.mean([r[m][p][i] for r in rots], 0)
                                                for m in a.models for p in a.pairs for i, q in enumerate("VN")})
    print(f"\nsaved {OUT / name}.json [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
