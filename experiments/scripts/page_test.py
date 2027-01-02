"""The test behind the Test button of the data page (tools/data_tests.py starts it).

One test loads a data set, looks at the data around the real threshold (jump in the outcome at three
widths, jumps in the covariates, bunching, jumps where nothing changes), fits the project's
estimator once on four splits, and finds the best threshold at 25 costs from that one fit. The cost
does not enter the fit: the utility of a rule is U_0 - c * (share treated), so only the
maximization is repeated. It reports numbers and draws no conclusion about the data set.

Estimators, used as they are:
  * two scores: ``experiments.methods.two_score`` with the settings of ``two_score_apply.py``;
  * one score:  the four-role estimator of ``binary_outcome_routes.py`` (linear, or a logit in
    each arm with empirical tails for a binary outcome);
  * a dose:     ``experiments.methods.dose_schedule`` with the settings of ``dose_schedule_apply.py`` or
    of the data set's own script (linear, or the logit for a binary outcome), and the best monotone
    curve under today's budget (``page_test_budget.py``).

What can be tested, with the words the page shows, is in ``page_test_setups.py``.

    python -m experiments.scripts.page_test describe [SOURCE ...]   # update catalog/tests.json (loads, no estimates)
    python -m experiments.scripts.page_test run RUN                 # run a test saved by the page
"""
from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CODE = Path(__file__).resolve().parents[2]
TESTS = CODE / "experiments" / "runs" / "page_tests"
SETUPS = CODE / "experiments" / "datasets" / "catalog" / "tests.json"
N_COSTS = 25
N_GRID = 241
N_BINS = 12
N_EFFECT = 8                    # score bins for the effect
WIDTHS = (0.25, 0.5, 1.0)       # half-widths for the jump, in spreads of the score


# ------------------------------------------------------------------ what each kind of test loads

class Problem:
    """A loaded data set. Y is on the scale of the page; ``gain`` is the outcome to maximize."""

    def __init__(self, setup, Q, X, Y, names, goal, cluster=None, **more):
        self.setup, self.Q, self.X, self.names = setup, Q, X, list(names)
        self.Y = np.asarray(Y, float)
        self.binary = bool(np.isin(self.Y, (0, 1)).all())
        self.gain = self.Y if goal == "higher" else (1.0 - self.Y if self.binary else -self.Y)
        self.cluster = cluster
        self.__dict__.update(more)


def cluster_of(sample, keys):
    if not keys:
        return None
    parts = [np.asarray(sample.extras[k]).astype(str) for k in keys]
    joined = parts[0] if len(parts) == 1 else np.array(["|".join(p) for p in zip(*parts)])
    return np.unique(joined, return_inverse=True)[1]


def columns(names, groups, chosen, effect=False):
    """Column numbers of the chosen covariate groups. The recorded runs let the effect change with only
    some columns of a few groups; those are the group's ``effect_columns``."""
    wanted = {c for g in groups if g["name"] in chosen for c in (g.get("effect_columns") if effect else None) or g["columns"]}
    return [j for j, n in enumerate(names) if n in wanted]


# ------------------------------------------------------------------ around the threshold

def jumps(x, V, h, cluster=None):
    """Local linear jump of each column of V at x = 0 (x >= 0 is the treated side), with robust or
    cluster-robust standard errors. Uniform kernel, as in ``local_rd_checks.rd``."""
    keep = np.abs(x) < h
    u, V = x[keep], np.asarray(V, float)[keep]
    V = V[:, None] if V.ndim == 1 else V
    d = (u >= 0).astype(float)
    sides = [(d == s).sum() for s in (0, 1)]
    if min(sides) < 20 or min(len(np.unique(u[d == s])) for s in (0, 1)) < 3:
        return None, None, int(keep.sum())
    Z = np.column_stack((np.ones(len(u)), d, u / h, d * u / h))
    bread = np.linalg.inv(Z.T @ Z)
    B = bread @ (Z.T @ V)
    score = (Z @ bread[:, 1])[:, None] * (V - Z @ B)          # influence of each row on the jump
    if cluster is not None:
        g = np.unique(cluster[keep], return_inverse=True)[1]
        score = np.column_stack([np.bincount(g, weights=s) for s in score.T])
    return B[1], np.sqrt((score ** 2).sum(0)), int(keep.sum())


def spread(x):
    iqr = np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.349
    return float(min(x.std(), iqr)) if iqr > 0 else float(x.std())


def bunching(x, h):
    """McCrary (2008): local linear fits of the histogram on each side; log height just inside the
    treated side minus log height just outside, with its standard error."""
    n, values = len(x), np.unique(x[np.abs(x) < h])
    out = {"distinct": int(len(values)), "above": int(((x >= 0) & (x < h / 5)).sum()), "below": int(((x < 0) & (x >= -h / 5)).sum())}
    step = 2 * x.std() / math.sqrt(n)
    if len(values) > 1:
        step = max(step, float(np.median(np.diff(values))))
    heights = []
    for side in (1, -1):
        v = side * x[(side * x >= 0) & (side * x < h)] if side == 1 else -x[(x < 0) & (x > -h)]
        m = int(h // step)
        if m < 4 or len(v) < 50:
            return out
        count = np.histogram(v, bins=m, range=(0, m * step))[0] / (n * step)
        mid = (np.arange(m) + 0.5) * step
        w = np.clip(1 - mid / h, 0, None)
        Z = np.column_stack((np.ones(m), mid))
        heights.append(float(np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ count)[0]))
    if min(heights) > 0:
        out.update(log_jump=math.log(heights[0] / heights[1]),
                   se=math.sqrt(24 / 5 / (n * h) * (1 / heights[0] + 1 / heights[1])))
    return out


def around(label, dist, raw, P):
    """Everything about one real threshold. ``dist`` >= 0 is the treated side; ``raw`` maps a
    distance to the score as the page shows it."""
    s = spread(dist)
    wide = WIDTHS[-1] * s
    rows = []
    for w in WIDTHS:
        b, se, n = jumps(dist, P.Y, w * s, P.cluster)
        rows.append({"width": w * s, "n": n, "jump": None if b is None else b[0], "se": None if b is None else se[0]})
    out = {"label": label, "at": raw(0.0), "jumps": rows, "bunching": bunching(dist, wide)}
    h = WIDTHS[1] * s
    near = np.abs(dist) < h
    X = P.X[:, P.X[near].std(0) > 0] if near.any() else P.X[:, :0]
    names = [n for n, k in zip(P.names, P.X[near].std(0) > 0) if k] if near.any() else []
    b, se, n = jumps(dist, X, h, P.cluster) if names else (None, None, 0)
    if b is not None:
        ok = se > 0
        t = np.where(ok, b / np.where(ok, se, 1), 0.0)
        order = np.argsort(-np.abs(t))[:8]
        fit = np.linalg.lstsq(np.column_stack((np.ones(len(X)), X)), P.Y, rcond=None)[0]
        pb, pse, _ = jumps(dist, fit[0] + X @ fit[1:], h, P.cluster)
        out["covariates"] = {"tested": int(ok.sum()), "beyond_2se": int((np.abs(t) > 1.96).sum()), "width": h,
                             "largest": [{"name": names[j], "jump_sd": b[j] / X[:, j].std(), "se_sd": se[j] / X[:, j].std()} for j in order],
                             "predicted": {"jump": pb[0], "se": pse[0]}}
    out["false"] = []
    for k in (-3, -1.5, 1.5, 3):                     # one side only, so the real threshold is not in the window
        side = (dist >= 0) if k > 0 else (dist < 0)
        b, se, n = jumps(dist[side] - k * h, P.Y[side], h, None if P.cluster is None else P.cluster[side])
        if b is not None:
            out["false"].append({"at": raw(k * h), "jump": b[0], "se": se[0], "n": n})
    edges = np.linspace(-wide, wide, 2 * N_BINS + 1)
    which = np.digitize(dist, edges) - 1
    out["bins"] = []
    for j in range(2 * N_BINS):
        m = which == j
        if m.sum():
            out["bins"].append({"x": raw((edges[j] + edges[j + 1]) / 2), "y": P.Y[m].mean() if m.sum() >= 5 else None,
                                "n": int(m.sum()), "treated": bool(edges[j] >= -1e-12 * wide)})
    return out


# ------------------------------------------------------------------ costs and maximization

def cost_grid(effects, low=None, high=None, limit=np.inf):
    """25 costs with round steps that include 0, over the fitted effects unless a range is given. ``limit``
    keeps the effects of an unstable fit from stretching the range."""
    e = np.clip([x for x in effects if x is not None and np.isfinite(x)], -limit, limit)
    top, bottom = (1.25 * max(0.0, e.max()), 1.25 * min(0.0, e.min())) if len(e) else (1.0, 0.0)
    low, high = bottom if low is None else low, top if high is None else high
    if high <= low:
        high = low + 1.0
    rough = (high - low) / (N_COSTS - 1)
    power = 10.0 ** math.floor(math.log10(rough))
    step = next(m * power for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * power >= rough * 0.999)
    first = math.floor(low / step + 1e-9)
    return [float(f"{(first + k) * step:.12g}") for k in range(N_COSTS)]


def peak(x, u):
    """Maximizer on a grid with a parabola through the three best points, and whether it is at an end."""
    from experiments.methods.two_score import _quad_peak_1d
    k = int(np.argmax(u))
    return float(_quad_peak_1d(x, u, k)[0]), k in (0, len(x) - 1)


# ------------------------------------------------------------------ one score

def one_score_fits(P, req, seed, idx=None, keep_effect=True):
    """Four rotations at cost 0. Each gives U_0 and the share treated on the grid of thresholds."""
    from experiments.methods.weighted_tails import fit_weighted_tails
    from experiments.scripts import binary_outcome_routes as R
    from experiments.scripts import taxi_four_role as M
    data, design = P.data, P.design
    if idx is not None:
        same = not P.data.X.any()
        data = data.subset(idx)
        if same:
            data.X = np.zeros((len(idx), 1))
    route = "logit_emp" if req["model"] == "logit" else "lpm"
    grid = np.linspace(*design.policy, N_GRID)
    rows = None if P.rows is None else P.rows if idx is None else P.rows[idx]
    blocks = np.array_split(np.random.default_rng(seed).permutation(len(data.Q)), 4)
    out = []
    for k in range(4):
        folds = {r: blocks[(j + k) % 4] for j, r in enumerate(M.ROLES)}
        if rows is not None:                             # elsewhere another threshold changes the treatment
            folds["outcome"] = folds["outcome"][rows[folds["outcome"]]]
        design.cost = 0.0
        rot = R.rotation(data, design, folds, route)
        u0 = np.array([rot.value(p) for p in grid])
        at = {"u0": rot.value(design.phi0)}
        if route == "lpm":                                # the linear fit keeps its cost, so the share is built here
            g = np.linalg.lstsq(M._xt(data.Z[folds["gamma"]]), data.Q[folds["gamma"]], rcond=None)[0]
            e = data.Q[folds["utility"]] - M._xt(data.Z[folds["utility"]]) @ g
            e = e[(e >= rot.window[0]) & (e <= rot.window[1])]
            tails = fit_weighted_tails(M._xt(data.Z[folds["index"]]) @ g, data.X[folds["index"]], design.T_support)
            share = lambda p: float(np.sum(tails.survival(p - e)) / len(folds["utility"]))
            mass, at["mass"] = np.array([share(p) for p in grid]), share(design.phi0)
        else:
            design.cost = 1.0
            mass = u0 - np.array([rot.value(p) for p in grid])
            at["mass"] = at["u0"] - rot.value(design.phi0)
            design.cost = 0.0
        row = {"u0": u0, "mass": mass, "at": at, "window_share": rot.window_share}
        if keep_effect:
            cuts = np.linspace(*design.policy, N_EFFECT + 1)
            own = np.array([rot.own(c) for c in cuts])
            design.cost = 1.0
            count = own - np.array([rot.own(c) for c in cuts])
            design.cost = 0.0
            n, total = -np.diff(count), -np.diff(own)
            row["effect"] = [(t / m if m > 1e-4 else None, m) for t, m in zip(total, n)]
        out.append(row)
    return grid, out


def one_score_best(grid, fits, costs):
    """Per cost: the threshold of each split and whether it is at an end of the range."""
    return [[peak(grid, f["u0"] - c * f["mass"]) for f in fits] for c in costs]


def one_score(P, req, say):
    say("Looking at the data around the threshold")
    raw, now = P.raw, P.cut
    near = np.ones(len(P.Y), bool) if P.rows is None else P.rows
    part = SimpleNamespace(Y=P.Y[near], X=P.X[near], names=P.names, cluster=None if P.cluster is None else P.cluster[near])
    result = {"kind": "one", "around": [around(P.setup["scores"][0], P.dist[near], lambda d: P.cut + P.sign * d, part)]}
    A = np.column_stack((np.ones(len(P.data.Q)), P.data.Z))
    res = P.data.Q - A @ np.linalg.lstsq(A, P.data.Q, rcond=None)[0]
    result["r2"] = [{"score": P.setup["scores"][0], "r2": 1 - res.var() / P.data.Q.var()}]
    say("Fitting the effect on four splits")
    t = time.time()
    grid, fits = one_score_fits(P, req, req["seed"])
    result["fit_seconds"] = time.time() - t
    cuts = np.linspace(*P.design.policy, N_EFFECT + 1)
    bins = []
    for j in range(N_EFFECT):
        each = [f["effect"][j] for f in fits]
        have = [e for e, _ in each if e is not None]
        if len(have) == 4:
            bins.append({"x": raw((cuts[j] + cuts[j + 1]) / 2), "mean": np.mean(have), "splits": have, "share": np.mean([m for _, m in each])})
    result["effect"] = [{"label": P.setup["scores"][0], "bins": bins}]
    costs = cost_grid([b["mean"] for b in bins], req["cost_lo"], req["cost_hi"])
    say("Finding the best threshold at each cost")
    u0, mass = np.mean([f["u0"] for f in fits], 0), np.mean([f["mass"] for f in fits], 0)
    at0, atm = np.mean([f["at"]["u0"] for f in fits]), np.mean([f["at"]["mass"] for f in fits])
    full, best = np.mean([f["window_share"] for f in fits]), []
    for c, each in zip(costs, one_score_best(grid, fits, costs)):
        phi = float(np.mean([p for p, _ in each]))
        value = np.interp(phi, grid, u0) - c * np.interp(phi, grid, mass)
        best.append({"theta": [raw(phi)], "splits": [[raw(p)] for p, _ in each], "ends": int(sum(e for _, e in each)),
                     "gain": value - (at0 - c * atm), "share": np.interp(phi, grid, mass) / full})
    result.update(costs=costs, window_share=np.mean([f["window_share"] for f in fits]), share_now=atm / full,
                  curve={"x": [raw(p) for p in grid[::2]], "u0": u0[::2] - at0, "mass": mass[::2] - atm},
                  rules=[{"key": "threshold", "label": "One threshold", "main": True,
                          "dims": [dict(label=P.setup["scores"][0], now=now, lo=min(map(raw, P.design.policy)), hi=max(map(raw, P.design.policy)),
                                        side=P.setup["side"])], "best": best}])
    return result


def draw_one(P, req, costs, idx, seed):
    grid, fits = one_score_fits(P, req, seed, idx, keep_effect=False)
    rows = one_score_best(grid, fits, costs)
    return [[P.raw(float(np.mean([p for p, _ in each])))] for each in rows], [int(sum(e for _, e in each)) for each in rows]


# ------------------------------------------------------------------ two scores

class Costed:
    """A fitted split whose utility can be read at any cost: U_c = U_0 - c * (share treated).

    It offers ``curve1`` and ``surface2``, which are all that ``best_halfplane`` and
    ``best_two_cutoffs`` use."""

    def __init__(self, pairs):
        from experiments.methods.two_score import Pairs, ProductPairs
        self.base, self.cost, self._seen = pairs, 0.0, {}
        n_x = pairs.n_x
        if isinstance(pairs, ProductPairs):
            self.mass = ProductPairs(pairs.e, pairs.I[:, None], pairs.I, pairs.T, np.ones((n_x, 1)), pairs.n_u, n_x)
        else:
            self.mass = Pairs(pairs.e, pairs.I, pairs.I, pairs.T, np.zeros(n_x), pairs.n_u, n_x)

    def both(self, name, *args):
        key = (name, *args)
        if key not in self._seen:
            x, S0 = getattr(self.base, name)(*args)
            self._seen[key] = x, S0, getattr(self.mass, name)(*args)[1]
        return self._seen[key]

    def curve1(self, lam, G=4096):
        x, S0, S1 = self.both("curve1", float(lam), G)
        return x, S0 - self.cost * S1

    def surface2(self, G=512):
        x, S0, S1 = self.both("surface2", G)
        return x, S0 - self.cost * S1

    def at(self, kind, theta):
        """(U_0, share treated) of one rule."""
        if kind == "halfplane":
            x, S0, S1 = self.both("curve1", float(theta[0]), 4096)
            return float(np.interp(theta[1], x, S0)), float(np.interp(theta[1], x, S1))
        from scipy.interpolate import RegularGridInterpolator
        nodes, S0, S1 = self.both("surface2", 512)
        out = []
        for S in (S0, S1):
            Z = S[:, :1] + S[:1, :] - S if kind == "either" else S
            point = [min(max(t, n[0]), n[-1]) for t, n in zip(theta, nodes)]
            out.append(float(RegularGridInterpolator(nodes, Z)([point])[0]))
        return tuple(out)


def two_score_problem(P, req, idx=None):
    from experiments.methods.two_score import TwoScoreProblem
    Q, X, Y, dep = P.Q, P.X, P.gain, P.deployed
    if idx is not None:
        Q, X, Y, dep = Q[idx], X[idx], Y[idx], dep.subset(idx)
    return TwoScoreProblem(Q=Q, X=X[:, X.std(0) > 0], Y=Y, deployed=dep, cost=0.0, eps=req["trim"], signs=P.signs,
                           link="logit" if req["model"] == "logit" else "identity")


def best_rule(pairs, spec):
    from experiments.methods.two_score import best_halfplane, best_two_cutoffs
    if spec["kind"] == "halfplane":
        r = best_halfplane(pairs, spec.get("lam_range", (0.0, 1.0)), spec["box"], lam_fixed=spec.get("lam_fixed"))
    else:
        r = best_two_cutoffs(pairs, spec["kind"], spec["box"])
    return r["theta"], bool(r["edge"])


def main_class(P):
    return "fixed_weights" if "fixed_weights" in P.classes else P.deployed.kind


def raw_theta(P, spec, theta):
    """A rule's numbers on the scores as the page shows them."""
    if spec["kind"] == "halfplane":
        turned = P.signs[0] == P.signs[1] == -1
        cut = -theta[1] if turned else theta[1]
        return [cut] if spec.get("lam_fixed") is not None else [theta[0], cut]
    return [s * t for s, t in zip(P.signs, theta)]


def dims(P, key, spec):
    """Name, current value, range and treated side of each number of a rule."""
    tidy = lambda v: round(float(v), 4) + 0.0                # a rule's strict inequality is stored as a tiny offset
    names, now = P.setup["scores"], P.deployed
    same = now.kind == spec["kind"] or (now.kind == "unit_halfplane" and spec["kind"] == "halfplane")
    if spec["kind"] == "halfplane":
        turned = P.signs[0] == P.signs[1] == -1
        box = sorted(-b if turned else b for b in spec["box"])
        cut = {"label": P.setup.get("index", ""), "now": tidy(-now.theta[1] if turned else now.theta[1]) if same else None, "lo": box[0], "hi": box[1],
               "side": "below" if turned else "above"}
        if spec.get("lam_fixed") is not None:
            return [cut]
        low, high = spec["lam_range"]
        return [{"label": f"Weight on {names[0]}", "now": tidy(now.theta[0]) if same else None, "lo": low, "hi": high, "side": ""},
                dict(cut, label="Threshold on the weighted score")]
    return [{"label": names[k], "now": tidy(P.signs[k] * now.theta[k]) if same else None, "lo": min(P.signs[k] * b for b in spec["box"][k]),
             "hi": max(P.signs[k] * b for b in spec["box"][k]), "side": "above" if P.signs[k] > 0 else "below"} for k in (0, 1)]


CLASS_NAMES = {"fixed_weights": "Current weights, new threshold", "weights": "New weights and a new threshold",
               "both": "Treated when both scores are past a threshold", "either": "Treated when either score is past a threshold"}


def real_thresholds(P):
    """(label, distance to the threshold with the treated side positive, distance -> score shown, units it applies to)."""
    Z, dep, s = P.Q * np.asarray(P.signs, float), P.deployed, P.signs
    if dep.kind in ("halfplane", "unit_halfplane"):
        w, c = dep.unit if dep.kind == "unit_halfplane" else dep.theta
        at, sign = round(float(np.median(c)), 4), (-1 if s[0] == s[1] == -1 else 1)
        yield P.setup["index"], w * Z[:, 0] + (1 - w) * Z[:, 1] - c, lambda d: sign * (at + d), np.ones(len(Z), bool)
        return
    for k in (0, 1):
        other = Z[:, 1 - k] >= dep.theta[1 - k]
        where = ~other if dep.kind == "either" else other       # where score k alone decides the treatment
        yield P.setup["scores"][k], Z[:, k] - dep.theta[k], (lambda d, k=k: round(s[k] * dep.theta[k], 4) + s[k] * d), where


def two_score_splits(P, req, seed, idx=None):
    from experiments.methods.two_score import make_folds, rotation_pairs
    prob = two_score_problem(P, req, idx)
    for folds in make_folds(len(prob.Y), seed):
        pairs, fit, info = rotation_pairs(prob, folds)
        yield prob, folds, Costed(pairs), fit, info


def two_scores(P, req, say):
    say("Looking at the data around the threshold")
    result = {"kind": "two", "around": []}
    for label, dist, raw, where in real_thresholds(P):
        part = SimpleNamespace(Y=P.Y[where], X=P.X[where], names=P.names, cluster=None if P.cluster is None else P.cluster[where])
        result["around"].append(around(label, dist[where], raw, part))
    A = np.column_stack((np.ones(len(P.X)), P.X))
    res = P.Q - A @ np.linalg.lstsq(A, P.Q, rcond=None)[0]
    result["r2"] = [{"score": n, "r2": 1 - res[:, k].var() / P.Q[:, k].var()} for k, n in enumerate(P.setup["scores"])]
    say("Fitting the effect on four splits")
    t, splits, main = time.time(), [], main_class(P)
    spec0 = P.classes[main]
    axes = [0] if spec0["kind"] == "halfplane" else [0, 1]
    shown = dims(P, main, spec0)
    edges = [np.linspace(d["lo"], d["hi"], N_EFFECT + 1) for d in shown]
    per = [[] for _ in axes]
    for number, (prob, folds, costed, fit, info) in enumerate(two_score_splits(P, req, req["seed"])):
        say(f"Fitting the effect on four splits: {number + 1} of 4 done")
        u = folds["utility"][costed.base.I > 0]
        e = costed.base.e[costed.base.I > 0]
        W = fit.effect(e, prob.Xc[u]) if req["model"] == "logit" else fit.alpha(e) + prob.Xc[u] @ fit.beta2
        for a in axes:
            if spec0["kind"] == "halfplane":
                lam = spec0["lam_fixed"]
                q = (lam * prob.Z[u, 0] + (1 - lam) * prob.Z[u, 1]) * (-1 if P.signs[0] == P.signs[1] == -1 else 1)
            else:
                q = prob.Q[u, a]
            j = np.digitize(q, edges[a]) - 1
            per[a].append([(float(W[j == b].mean()) if (j == b).sum() >= 5 else None, float((j == b).mean()) * info["trim_share"]) for b in range(N_EFFECT)])
        splits.append((costed, info))
    result["fit_seconds"] = time.time() - t
    result["window_share"] = np.mean([i["trim_share"] for _, i in splits])
    result["effect"], means = [], []
    for a in axes:
        bins = []
        for b in range(N_EFFECT):
            have = [s[b][0] for s in per[a] if s[b][0] is not None]
            if len(have) == 4:
                bins.append({"x": (edges[a][b] + edges[a][b + 1]) / 2, "mean": np.mean(have), "splits": have, "share": np.mean([s[b][1] for s in per[a]])})
        result["effect"].append({"label": shown[a]["label"], "bins": bins})
        means += [b["mean"] for b in bins]
    costs = cost_grid(means, req["cost_lo"], req["cost_hi"])
    now = []                                                     # the current rule's own value on each split
    for costed, info in splits:
        dep = info["deployed"]
        if dep.kind in ("both", "either"):
            now.append(costed.at(dep.kind, dep.theta))
        else:
            now.append((costed.base.value(dep), costed.mass.value(dep)))
    full = np.mean([i["trim_share"] for _, i in splits])
    result.update(costs=costs, rules=[], share_now=np.mean([m for _, m in now]) / full)
    for key, spec in sorted(P.classes.items(), key=lambda kv: kv[0] != main):
        say(f"Finding the best rule at each cost: {CLASS_NAMES[key].lower()}")
        best = []
        for c in costs:
            each = []
            for costed, _ in splits:
                costed.cost = c
                each.append(best_rule(costed, spec))
            theta = np.mean([t for t, _ in each], 0)
            values = [costed.at(spec["kind"], theta) for costed, _ in splits]
            gain = np.mean([(u - c * m) - (u1 - c * m1) for (u, m), (u1, m1) in zip(values, now)])
            best.append({"theta": raw_theta(P, spec, theta), "splits": [raw_theta(P, spec, t) for t, _ in each],
                         "ends": int(sum(e for _, e in each)), "gain": gain, "share": np.mean([m for _, m in values]) / full})
        result["rules"].append({"key": key, "label": CLASS_NAMES[key], "main": key == main, "dims": dims(P, key, spec), "best": best})
    if spec0["kind"] == "halfplane":
        grid = np.linspace(*spec0["box"], N_GRID // 2 + 1)
        read = [[costed.at("halfplane", (spec0["lam_fixed"], g)) for g in grid] for costed, _ in splits]
        u0, mass = np.mean(read, 0).T
        base = np.mean(now, 0)
        result["curve"] = {"x": [raw_theta(P, spec0, (spec0["lam_fixed"], g))[0] for g in grid], "u0": u0 - base[0], "mass": mass - base[1]}
    return result


def draw_two(P, req, costs, idx, seed):
    spec = P.classes[main_class(P)]
    each = []
    for _, _, costed, _, _ in two_score_splits(P, req, seed, idx):
        row = []
        for c in costs:
            costed.cost = c
            row.append(best_rule(costed, spec))
        each.append(row)
    return ([raw_theta(P, spec, np.mean([s[k][0] for s in each], 0)) for k in range(len(costs))],
            [int(sum(s[k][1] for s in each)) for k in range(len(costs))])


# ------------------------------------------------------------------ a dose

def probability_bins(fit, eta, X, Z, Q, edges, a, a_ref, extra=None):
    """``dose_schedule.psi_bins`` for the logit: mean change in the probability at each dose, by score bin.
    Every unit keeps its own covariates, as in ``dose_schedule.effect``."""
    from scipy.special import expit
    which = np.clip(np.searchsorted(edges, Q, side="right") - 1, 0, len(edges) - 2)
    many = np.maximum(np.bincount(which, minlength=len(edges) - 1), 1)
    u, W = fit.reference_index(eta, X, extra), fit.W(eta)
    slope, base = Z @ fit.tau if Z.shape[1] else np.zeros(len(Q)), expit(u)
    return np.column_stack([np.bincount(which, weights=expit(u + W @ b + (x - a_ref) * slope) - base, minlength=len(edges) - 1) / many
                            for x, b in zip(a, fit.basis(a))])


def dose_fit(P, req, seed, idx=None):
    """The three rotations. Without the three additions below this is ``dose_schedule.estimate``: a logit
    for a binary outcome, extra baseline columns (a spline in the score), and a region of the score that
    is evaluated while every unit is used in the fit. The last two are the recorded settings of a few sources."""
    from dataclasses import replace
    from experiments.methods import dose_schedule as ds
    prob, cluster, extra, region = P.prob, P.cluster, P.cfg.get("extra"), P.cfg.get("region")
    if idx is not None:
        prob = replace(prob, **{k: getattr(prob, k)[idx] for k in ("Q", "X", "A", "Y", "Z")})
        cluster, extra, region = (None if v is None else v[idx] for v in (cluster, extra, region))
    link = "logit" if req["model"] == "logit" else "identity"
    if link == "identity" and extra is None and region is None:
        return ds.estimate(prob, n_bins=P.cfg["n_bins"] or 10, seed=seed, a_grid=P.doses, score_edges=P.edges, cluster=cluster)
    fold = ds.make_folds(len(prob.Y), seed, cluster)
    n_fit = (prob.in_range & (fold == 1)).sum()
    K, k = max(3, int(round(n_fit ** 0.2))), max(3, int(round(n_fit ** (1 / 7))))
    out, a_ref = [], prob.basis.a_ref
    for r0, r1, r2 in ds.ROTATIONS:
        _, eta, _ = ds.first_stage(prob.Q, prob.X, fold == r0)
        fit = ds.outcome_fit(prob, eta, fold == r1, K, k, extra_cols=extra, link=link, extra_se=False)
        ev = (fold == r2) if region is None else (fold == r2) & region
        if link == "logit":
            out.append(probability_bins(fit, eta[ev], prob.X[ev], prob.Z[ev], prob.Q[ev], P.edges, P.doses, a_ref, None if extra is None else extra[ev]))
        else:
            out.append(ds.psi_bins(fit, eta[ev], prob.Z[ev], prob.Q[ev], P.edges, P.doses, a_ref)[0])
    return {"psi": np.mean(out, 0), "psi_rot": np.array(out), "edges": P.edges}


def dose_best(est, costs, a):
    """Best dose of each score bin at each cost per unit of dose: [cost][split][bin]."""
    return [[[float(a[k]) for k in np.argmax(psi - c * a[None, :], axis=1)] for psi in est["psi_rot"]] for c in costs]


def dose(P, req, say):
    from experiments.methods import dose_schedule as ds
    prob, a = P.prob, P.doses
    a_ref = prob.basis.a_ref
    say("Looking at the score and the dose")
    _, eta, T = ds.first_stage(prob.Q, prob.X, np.ones(len(prob.Q), bool))
    region, given = P.cfg.get("region"), P.cfg.get("defined")       # the scores evaluated; the units with a dose
    given = np.ones(len(prob.Q), bool) if given is None else given
    shown = P.cfg.get("display") or (lambda q: q)
    result = {"kind": "dose", "r2": [{"score": P.setup["scores"][0], "r2": np.var(T) / np.var(prob.Q)}]}
    say("Fitting the effect of the dose on three splits")
    t = time.time()
    est = dose_fit(P, req, req["seed"])
    result["fit_seconds"] = result["draw_seconds"] = time.time() - t
    edges, zero = est["edges"], int(np.argmin(np.abs(a - a_ref)))
    effect = est["psi"] - est["psi"][:, [zero]]
    sd = (est["psi_rot"] - est["psi_rot"][:, :, [zero]]).std(0)
    use = np.ones(len(prob.Q), bool) if region is None else region
    Q, A, Y, given = prob.Q[use], prob.A[use], P.Y[use], given[use]
    cover = ds.coverage(eta[use], A, Q, edges, a, a_ref, levels=P.cfg["levels"], band=0.04 * np.ptp(A[given]) / np.ptp(A))
    which = np.clip(np.searchsorted(edges, Q, side="right") - 1, 0, len(edges) - 2)
    many = np.bincount(which, minlength=len(edges) - 1)
    mean = lambda v, m=slice(None): np.bincount(which[m], weights=v[m], minlength=len(edges) - 1) / np.maximum(np.bincount(which[m], minlength=len(edges) - 1), 1)
    say("Finding the best dose at each cost")
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = (effect / (a - a_ref)[None, :])[:, np.abs(a - a_ref) > 0.2 * np.ptp(a)]
    costs = cost_grid(np.quantile(slopes[np.isfinite(slopes)], [0.05, 0.95]), req["cost_lo"], req["cost_hi"], 2 * np.std(P.Y) / np.ptp(a))
    each = dose_best(est, costs, a)
    result.update(
        widest=np.ptp(np.quantile(P.Y, [0.001, 0.999])), costs=costs, reference=a_ref, doses=a, bins=[{"lo": shown(edges[j]), "hi": shown(edges[j + 1]), "n": int(many[j]), "dose": d, "y": y}
                                                     for j, (d, y) in enumerate(zip(mean(A, given), mean(Y)))],
        effect_by_dose=effect, spread=sd, covered=cover, shown=[int(np.argmin(np.abs(a - x))) for x in P.coarse],
        best=[{"dose": np.mean(s, 0), "splits": s, "ends": [int(sum(v in (a[0], a[-1]) for v in col)) for col in zip(*s)]} for s in each])
    if P.budget is not None:
        from experiments.scripts import page_test_budget as B
        say("Finding the best curve under today's budget")
        t = time.time()
        result["budget"] = B.curve(P, req, say)
        result["draw_seconds"] += (time.time() - t) / result["budget"]["halvings"]
    return result


def draw_dose(P, req, costs, idx, seed):
    each = dose_best(dose_fit(P, req, seed, idx), costs, P.doses)
    out = [np.mean(s, 0).tolist() for s in each], [int(sum(v in (P.doses[0], P.doses[-1]) for v in np.ravel(s))) for s in each]
    if P.budget is None:
        return out
    from experiments.scripts import page_test_budget as B
    return (*out, B.draw(P, req, idx, seed))


# ------------------------------------------------------------------ intervals

KINDS = {"one": (one_score, draw_one), "two": (two_scores, draw_two), "dose": (dose, draw_dose)}
_W = {}


def _start(request):
    _W["P"], _W["req"] = load(request), request


def _one_draw(task):
    """One bootstrap sample, everything re-estimated. Units that repeat are drawn whole."""
    b, costs = task
    P, req = _W["P"], _W["req"]
    rng = np.random.default_rng(req["seed"] + 1_000 + b)
    if P.cluster is None:
        idx = rng.integers(0, len(P.Y), len(P.Y))
    else:
        rows = np.split(np.argsort(P.cluster, kind="stable"), np.cumsum(np.bincount(P.cluster))[:-1])
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
    return KINDS[P.setup["kind"]][1](P, req, costs, idx, req["seed"] + 1_000 + b)


def workers_for(n):
    """Processes for the resampling; each holds the data, so fewer for a large table and one for the largest."""
    return max(1, min((os.cpu_count() or 2) - 2, 5 if n < 300_000 else 3 if n < 1_000_000 else 2 if n < 2_200_000 else 1))


def intervals(P, req, costs, say):
    """Percentile intervals (95%) for the best threshold at each cost, by the bootstrap."""
    draws, ends, gains, failed = [], [], [], 0
    workers, tasks = workers_for(len(P.Y)), [(b, costs) for b in range(req["draws"])]
    _W.update(P=P, req=req)
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(req,)) if workers > 1 else contextlib.nullcontext() as pool:
        if pool:
            results = (job.result for job in as_completed([pool.submit(_one_draw, t) for t in tasks]))
        else:                                            # in this process: no second copy of the data
            results = (functools.partial(_one_draw, t) for t in tasks)
        for done, result in enumerate(results, 1):
            try:
                theta, end, *gain = result()
                draws.append(theta), ends.append(end), gains.extend(gain)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                failed += 1
            say(f"Resampling for the intervals: {done} of {req['draws']} done")
    if len(draws) < 20:
        raise RuntimeError("too few resamples could be fitted for an interval")
    low, high = np.quantile(np.array(draws), [0.025, 0.975], axis=0)
    more = {"budget_sd": np.std(gains, ddof=1)} if gains else {}        # of the change under the budget curve
    return {"draws": len(draws), "failed": failed, "low": low, "high": high, "ends": np.mean(ends, 0), "by_cluster": P.cluster is not None, **more}


# ------------------------------------------------------------------ loading

def complete(req):
    """The setup a request names, and the request with the defaults filled in."""
    setup = next(s for s in json.loads(SETUPS.read_text())[req["source"]]["setups"] if s["key"] == req["setup"])
    names = [c["name"] for c in setup["covariates"]]
    usual = {"covariates": names, "varies": setup["varies"], "trim": setup["trim"], "seed": setup["seed"], "goal": setup["goal"],
             "model": setup["models"][0], "range": [[r["lo"], r["hi"]] for r in setup["ranges"]], "draws": 0, "cost_lo": None, "cost_hi": None, "band": None}
    return setup, {**usual, **{k: v for k, v in req.items() if v is not None}}


def load(req):
    from experiments.scripts import page_test_setups as S
    setup, req = complete(req)
    with contextlib.redirect_stdout(sys.stderr):
        return S.build(req["source"], setup, req)


# ------------------------------------------------------------------ running a saved test

def plain(x):
    """Numbers JSON can hold: no numpy types, and nothing that is not finite."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.7g}") if np.isfinite(x) else None
    return x


def code_version(source):
    """The commit, and the changed files among those a test uses: a result can depend on both."""
    git = lambda *a: subprocess.run(["git", "-C", str(CODE), *a], capture_output=True, text=True).stdout.strip()
    changed = git("status", "--porcelain", "-uno", "--", "experiments/methods", "experiments/scripts", f"experiments/datasets/{source}")
    return {"commit": git("rev-parse", "--short", "HEAD"), "changed": [line[2:].strip() for line in changed.splitlines()]}


def num(x):
    return "none" if x is None else f"{x:,.0f}" if abs(x) >= 10_000 else f"{x:.3g}"


def headline(result, setup, goal=None):
    """Two or three sentences for the history. Numbers only."""
    out = []
    for a in result.get("around", []):
        j = a["jumps"][1]
        if j["jump"] is not None:
            out.append(f"Jump at the threshold ({a['label']}): {num(j['jump'])} (standard error {num(j['se'])}).")
    costs = result["costs"]
    picks = sorted({int(np.argmin(np.abs(np.array(costs)))), len(costs) // 2, len(costs) - 1})
    if result["kind"] == "dose":
        for k in picks:
            b = result["best"][k]["dose"]
            out.append(f"Cost {num(costs[k])} per unit: best dose from {num(min(b))} to {num(max(b))} across the score.")
        if result.get("budget"):
            b = result["budget"]
            sign = 1 if (setup["goal"] if goal is None else goal) == "higher" else -1
            sd = (result.get("intervals") or {}).get("budget_sd")
            out.insert(0, "Best curve under today's budget: today's curve is kept." if b["raised"] + b["lowered"] == 0 else
                       f"Best curve under today's budget: the outcome changes by {num(sign * b['gain'])}{'' if sd is None else f' (95% interval +/- {num(1.96 * sd)})'} on the units "
                       f"not used to choose it; the dose is raised for {100 * b['raised']:.0f}% and lowered for {100 * b['lowered']:.0f}%.")
    else:
        rule = result["rules"][0]
        for k in picks:
            b = rule["best"][k]
            out.append(f"Cost {num(costs[k])}: best threshold {' and '.join(num(t) for t in b['theta'])}, at an end of the range in {b['ends']} of 4 splits.")
    out.append("Covariates explain " + " and ".join(f"{100 * r['r2']:.0f}%" for r in result["r2"]) + " of the score.")
    if result.get("intervals"):
        out.append(f"95% intervals from {result['intervals']['draws']} resamples.")
    return out


def compute(req, say=lambda step: None):
    """Run a request and return the result. Nothing is saved."""
    began = time.time()
    say("Loading the data")
    setup, req = complete(req)
    P = load(req)
    loaded = time.time() - began
    result = KINDS[setup["kind"]][0](P, req, say)
    result.update(n=len(P.Y), treated=None if setup["kind"] == "dose" else float(np.mean(P.D)), binary=P.binary)
    if req.get("draws"):
        say("Resampling for the intervals")
        result["intervals"] = intervals(P, req, result["costs"], say)
    fit = result.pop("fit_seconds")
    result["seconds"] = {"load": loaded, "fit": fit, "draw": result.pop("draw_seconds", fit), "total": time.time() - began}
    return plain(result), setup


def run(name):
    path = TESTS / f"{name}.json"
    data = json.loads(path.read_text())

    def put(**more):
        data.update(more)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(data, ensure_ascii=False))
        part.replace(path)

    put(pid=os.getpid(), code=code_version(data["request"]["source"]))
    try:
        result, setup = compute(data["request"], lambda step: put(step=step))
        put(state="done", step="Done", result=result, headline=headline(result, setup, data["request"].get("goal")))
    except Exception as exc:                          # the page shows the reason; the log has the details
        import traceback
        traceback.print_exc()
        why = ("a data file is missing" if isinstance(exc, FileNotFoundError) else "the computer ran out of memory" if isinstance(exc, MemoryError) else
               "the estimator could not be fitted with these settings. Often too few units are left, or the covariates chosen barely predict the score")
        put(state="failed", error=f"{why} ({type(exc).__name__}: {exc})")
        return 1
    return 0


# ------------------------------------------------------------------ describing the setups

def grouped(names, X):
    """Covariates as the page lists them: sets of indicators (states, years) count as one."""
    first = lambda n: re.split(r"_(?=[^_]*$)", n)[0]
    is01 = {n: bool(np.isin(X[:, j][np.isfinite(X[:, j])], (0, 1)).all()) for j, n in enumerate(names)}
    sets = {}
    for n in names:
        for cut in {n.split("_")[0], first(n)}:
            if "_" in n and (is01[n] or "spline_" in n) and not n.endswith("_missing"):
                sets.setdefault(cut, []).append(n)
    taken, out = set(), []
    for n in names:
        if n in taken:
            continue
        family = max((sets[c] for c in {n.split("_")[0], first(n)} if n in sets.get(c, [])), key=len, default=[])
        base = n[:-8] if n.endswith("_missing") else n
        if len(family) >= 4:
            cols, label = [m for m in family if m not in taken], os.path.commonprefix(family).rsplit("_", 1)[0]
        elif n.endswith("_missing") and base in names:
            continue
        else:
            cols, label = [n] + [m for m in (f"{n}_missing",) if m in names], n
        taken.update(cols)
        out.append({"name": label, "columns": cols})
    return out


def _describe(task):
    from experiments.scripts import page_test_setups as S
    source, key = task
    with contextlib.redirect_stdout(sys.stderr):
        return source, key, S.describe(source, key, grouped)


def save_setups(data):
    """Write ``tests.json``, one test per line, so that a change shows as a short diff."""
    row = lambda x: json.dumps(x, ensure_ascii=False)
    tests = lambda d: '{"setups": [\n' + ",\n".join("  " + row(x) for x in d["setups"]) + "\n]}"
    body = ",\n".join(f"{row(k)}: {tests(data[k]) if data[k]['setups'] else row(data[k])}" for k in sorted(data))
    SETUPS.write_text("{\n" + body + "\n}\n")


def describe(only):
    from experiments.scripts import page_test_setups as S
    old = json.loads(SETUPS.read_text()) if SETUPS.exists() else {}
    tasks = [(s, x["key"]) for s, items in S.ALL.items() for x in items if not only or s in only]
    new, failed = {}, 0
    with ProcessPoolExecutor(5) as pool:
        for job in as_completed([pool.submit(_describe, t) for t in tasks]):
            try:
                source, key, row = job.result()
                new[source, key] = row
            except Exception as exc:
                failed += 1
                print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    for source, items in S.ALL.items():
        before = {x["key"]: x for x in old.get(source, {}).get("setups", [])}
        rows = []
        for x in items:
            row = new.get((source, x["key"])) or before.get(x["key"])
            if row:
                if "seconds" in before.get(x["key"], {}):
                    row.setdefault("seconds", before[x["key"]]["seconds"])
                rows.append(row)
        if rows:
            old[source] = {"setups": rows}
    save_setups({**{k: old[k] for k in old if k in S.ALL}, **{k: {"setups": [], "why_not": why} for k, why in S.NOT_CONNECTED.items()}})
    print(f"{len(new)} described, {failed} failed")
    return 1 if failed else 0


def main(argv=None):
    command, *rest = (sys.argv[1:] if argv is None else argv) or [""]
    if command == "run" and rest:
        return run(rest[0])
    if command == "describe":
        return describe(rest)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
