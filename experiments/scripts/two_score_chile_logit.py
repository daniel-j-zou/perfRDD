"""The four Chile samples with a binary outcome: logit against linear probability model.

Q = (best reading, best math-1), deployed rule (Q1 + Q2)/2 >= 458, Y = university
enrollment (``chile_two_score``). For each sample and link the four rotations are fitted
once (eps = 0.05, cross-validated penalty, the seed of two_score_apply.py) and the utility
is maximized at several costs c, in units of the enrollment probability.

Also reported, to judge the fit:
  * the local jump in Y at 458 (local linear in the average score, triangular kernel,
    robust se) and the same by NEM tercile;
  * the model's effect for students within 10 points of 458, in the evaluation folds;
  * the calibration of each arm in the evaluation folds (observed against fitted mean Y);
  * the marginal effect along the deployed direction: tau(phi) = the mean effect of the
    students at the cutoff phi, from the slope of U and of the treated mass.

``--misfit`` instead checks where the logit's fitted enrollment is off, by bins of the
average score, with X linear and with squares, cubes and NEM interactions added (two
rotations, evaluation folds).

Run from ``code/``:
    python -m experiments.scripts.two_score_chile_logit --workers 4
    python -m experiments.scripts.two_score_chile_logit --misfit --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.methods.two_score import (
    Pairs, Rule, TwoScoreProblem, best_halfplane, best_two_cutoffs, make_folds, rotation_pairs)

OUT = Path(__file__).resolve().parent.parent / "runs" / "two_score_chile_logit"
SEED = 20261028
SAMPLES = {"2023 cohort, next year": "load_2023_univ_2024",
           "2024 cohort, same year": "load_univ_2024",
           "2024 cohort, next year": "load_univ_2025",
           "2025 cohort, same year": "load_2025_univ_2025"}
COSTS = (0.0, 0.05, 0.1, 0.15, 0.2)
CUT = 458.0
BOX = (300.0, 700.0)
CLASSES = {"fixed_weights": {"lam_fixed": 0.5}, "weights": {"lam_range": (0.2, 0.8)},
           "both": {"box": ((250.0, 750.0), (250.0, 750.0))}}
PHIS = np.arange(380.0, 621.0, 5.0)


def local_jump(s, y, h, w=None):
    """Local-linear jump in y at 458, HC1 se."""
    keep = np.abs(s - CUT) < h
    if w is not None:
        keep &= w
    r, d = s[keep] - CUT, (s[keep] >= CUT).astype(float)
    k = np.sqrt(1 - np.abs(r) / h)
    A = np.column_stack([np.ones_like(r), d, r, d * r]) * k[:, None]
    b = y[keep] * k
    Bi = np.linalg.inv(A.T @ A)
    th = Bi @ A.T @ b
    e = b - A @ th
    V = Bi @ ((A * e[:, None]).T @ (A * e[:, None])) @ Bi * len(b) / (len(b) - 4)
    return [float(th[1]), float(np.sqrt(V[1, 1]))]


def at_cost(pairs, c):
    if isinstance(pairs, Pairs):
        return Pairs(pairs.e, pairs.u - c * pairs.I, pairs.I, pairs.T, pairs.x, pairs.n_u, pairs.n_x)
    return pairs.with_cost(c)


def rotation(task):
    sample, link, k = task
    from experiments.datasets.chile_two_score import adapter as a
    s = getattr(a, SAMPLES[sample])()
    X = s.X[:, s.X.std(0) > 0]
    prob = TwoScoreProblem(Q=s.Q, X=X, Y=s.Y, deployed=Rule("halfplane", (0.5, CUT)), link=link)
    folds = make_folds(len(s.Y), SEED)[k]
    t0 = time.time()
    pairs, fit, info = rotation_pairs(prob, folds)
    t_fit = time.time() - t0
    uf = folds["utility"]
    Xt = np.column_stack([np.ones(len(uf)), prob.Xc[uf]])
    e, x = prob.Z[uf] - Xt @ info["gamma"], prob.Xc[uf]
    if link == "logit":
        p0, p1 = fit.prob(e, x, 0), fit.prob(e, x, 1)
    else:
        B = fit.basis(e)
        p0, p1 = B @ fit.w0 + x @ fit.d0, B @ fit.w1 + x @ fit.d1
    eff, D, Y, avg, inn = p1 - p0, prob.D[uf], prob.Y[uf], s.Q[uf].mean(1), pairs.I > 0
    near = np.abs(avg - CUT) < 10
    nem = X[uf, 0]
    q = np.quantile(nem[near], [1 / 3, 2 / 3])
    ter = [near & (nem <= q[0]), near & (nem > q[0]) & (nem <= q[1]), near & (nem > q[1])]
    out = {"pen": info["pen"], "trim_share": info["trim_share"], "seconds_fit": t_fit,
           "effect_near": float(eff[near & inn].mean()),
           "effect_near_nem": [float(eff[t & inn].mean()) for t in ter],
           "calibration": {f"arm{d}_{lab}": [float(Y[m & (D == d)].mean()),
                                             float((p1 if d else p0)[m & (D == d)].mean())]
                           for d in (0, 1) for lab, m in (("all", inn), ("near", near & inn))},
           "outside_01": float(np.mean((p0[inn] < 0) | (p0[inn] > 1) | (p1[inn] < 0) | (p1[inn] > 1)))}
    x0, S0 = pairs.curve1(0.5)
    _, S1 = at_cost(pairs, 1.0).curve1(0.5)
    h = 5.0
    dU = (np.interp(PHIS + h, x0, S0) - np.interp(PHIS - h, x0, S0)) / (2 * h)
    dM = (np.interp(PHIS + h, x0, S0 - S1) - np.interp(PHIS - h, x0, S0 - S1)) / (2 * h)
    out["tau"] = (dU / dM).tolist()
    dep = pairs.value(Rule("halfplane", (0.5, CUT)))
    mass = dep - at_cost(pairs, 1.0).value(Rule("halfplane", (0.5, CUT)))
    out["opt"] = {}
    for c in COSTS:
        pc = at_cost(pairs, c)
        r = {"U_deployed": dep - c * mass}
        for lab, sp in CLASSES.items():
            b = (best_two_cutoffs(pc, "both", sp["box"]) if lab == "both" else
                 best_halfplane(pc, sp.get("lam_range", (0, 1)), BOX, lam_fixed=sp.get("lam_fixed"), n_lam=25))
            r[lab] = {"theta": list(map(float, b["theta"])), "U": float(b["U"]), "edge": bool(b["edge"])}
        out["opt"][str(c)] = r
    out["seconds"] = time.time() - t0
    return out


EDGES = (300, 400, 440, 458, 470, 490, 520, 560, 620, 700)


def richer(X, names, level):
    """X (level 0), + squares and cubes of NEM and ranking (1), + NEM interactions (2)."""
    if level == 0:
        return X
    col = {k: X[:, names.index(k)] for k in names}
    z = (X[:, :2] - X[:, :2].mean(0)) / X[:, :2].std(0)
    yr = col["years_since_grad"][:, None] / 10
    out = [X, z ** 2, z[:, :1] * z[:, 1:], z ** 3, yr ** 2]
    if level == 2:
        out += [z[:, :1] * np.column_stack([col[k] for k in ("public", "private", "technical", "female")]),
                z[:, :1] * yr]
    return np.column_stack(out)


def misfit(task):
    sample, level = task
    from experiments.datasets.chile_two_score import adapter as a
    s = getattr(a, SAMPLES[sample])()
    keep = s.X.std(0) > 0
    X = richer(s.X[:, keep], [f for f, k in zip(s.feature_names, keep) if k], level)
    prob = TwoScoreProblem(Q=s.Q, X=X, Y=s.Y, deployed=Rule("halfplane", (0.5, CUT)), link="logit")
    gap, near, opt = [], [], []
    for folds in make_folds(len(s.Y), SEED)[:2]:
        pairs, fit, info = rotation_pairs(prob, folds)
        uf = folds["utility"]
        x = prob.Xc[uf]
        e = prob.Z[uf] - np.column_stack([np.ones(len(uf)), x]) @ info["gamma"]
        p0, p1, inn = fit.prob(e, x, 0), fit.prob(e, x, 1), pairs.I > 0
        avg = s.Q[uf].mean(1)
        fitted, k = np.where(prob.D[uf] == 1, p1, p0), np.digitize(avg, EDGES)
        gap.append([float((fitted - prob.Y[uf])[(k == j) & inn].mean()) for j in range(1, len(EDGES))])
        near.append(float((p1 - p0)[(np.abs(avg - CUT) < 10) & inn].mean()))
        opt.append([best_halfplane(at_cost(pairs, c), (0.2, 0.8), BOX, n_lam=25)["theta"]
                    for c in (0.1, 0.15, 0.2)])
    return {"sample": sample, "level": level, "fit_minus_observed": np.mean(gap, 0).tolist(),
            "effect_near": float(np.mean(near)), "theta_c0.1_c0.15_c0.2": np.mean(opt, 0).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", nargs="+", default=list(SAMPLES), choices=list(SAMPLES))
    ap.add_argument("--misfit", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.misfit:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(misfit, [(n, l) for n in a.samples for l in (0, 1, 2)]))
        (OUT / "misfit.json").write_text(json.dumps({"edges": EDGES, "rows": rows}, indent=1))
        for r in rows:
            print(r["sample"], "level", r["level"], "near", round(100 * r["effect_near"], 1),
                  "fit - obs (points)", (100 * np.array(r["fit_minus_observed"])).round(1).tolist(),
                  "theta", np.round(r["theta_c0.1_c0.15_c0.2"], 2).tolist(), flush=True)
        return
    from experiments.datasets.chile_two_score import adapter
    res = {}
    for name in a.samples:
        s = getattr(adapter, SAMPLES[name])()
        avg, nem = s.Q.mean(1), s.X[:, 0]
        near = np.abs(avg - CUT) < 10
        q = np.quantile(nem[near], [1 / 3, 2 / 3])
        res[name] = {"n": s.n, "local_jump": {str(h): local_jump(avg, s.Y, h) for h in (10, 20, 30)},
                     "local_jump_nem_h20": [local_jump(avg, s.Y, 20, w) for w in
                                            (nem <= q[0], (nem > q[0]) & (nem <= q[1]), nem > q[1])]}
    tasks = [(n, link, k) for n in a.samples for link in ("logit", "identity") for k in range(4)]
    with ProcessPoolExecutor(a.workers) as ex:
        for t, r in zip(tasks, ex.map(rotation, tasks)):
            res[t[0]].setdefault(t[1], []).append(r)
            print(t, f"{r['seconds']:.0f}s", "pen", r["pen"], "near", round(r["effect_near"], 3), flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
