"""Simulation check of the two-score estimator with a binary outcome (exploratory).

Scores, covariates and the deployed rule are those of the ``symmetric`` design of
two_score_population.py: Q = G X + eta, D = 1{Q_1 > 0, Q_2 > 0}. The outcome is binary,

    P(Y = 1 | eta, X, d) = F(a_d(eta) + X'delta_d),   F logistic,
    a_0 = -0.5 + 0.4 eta_1 + 0.4 eta_2,   a_1 = a_0 + 0.3 + m(eta),
    m = 1.2 (log 2 - log(exp(-eta_1) + exp(-eta_2)))    (large only if both are),
    delta_0 = (0.2, 0.2, 0.2),  delta_1 = delta_0 + beta_2 / 2,  cost c = 0.05,

so the effect on the probability scale changes sign and the best rules are interior. The
target is the pairwise utility at the true functions on 3 x 300,000 draws. The same data
are fitted with the logit and with the linear probability model (identity link).

Run from ``code/``:
    python -m experiments.scripts.two_score_logit_sim --n 64000 256000 --reps 40 20 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.methods.two_score import (
    ProductPairs, Rule, TwoScoreProblem, best_halfplane, best_two_cutoffs, estimate)
from experiments.scripts.binary_outcome_routes import Sieve
from experiments.scripts.two_score_population import DESIGNS, TwoScorePopulation

OUT = Path(__file__).resolve().parent.parent / "runs" / "two_score_logit_sim"
D0 = np.array([0.2, 0.2, 0.2])
D1 = D0 + 0.5 * np.asarray(DESIGNS["symmetric"].beta2, float)
COST = 0.05
BOX2 = ((-3.0, 3.0), (-3.0, 3.0))
CLASSES = {"both": {"kind": "both", "box": BOX2},
           "half": {"kind": "halfplane", "lam_range": (0.05, 0.95), "box": (-3.0, 3.0)},
           "half_fixed": {"kind": "halfplane", "lam_fixed": 0.5, "box": (-3.0, 3.0)}}


def a0(e):
    return -0.5 + 0.4 * e[:, 0] + 0.4 * e[:, 1]


def a1(e):
    return a0(e) + 0.3 + 1.2 * (np.log(2.0) - np.logaddexp(-e[:, 0], -e[:, 1]))


def draw(n, seed):
    pop = TwoScorePopulation(DESIGNS["symmetric"])
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, pop.G.shape[1]))
    eta = rng.standard_normal((n, 2)) @ np.linalg.cholesky(pop.Seta).T
    return pop, rng, X, eta, X @ pop.G.T


def maximize(pairs):
    out = {}
    for k, s in CLASSES.items():
        r = (best_two_cutoffs(pairs, s["kind"], s["box"]) if s["kind"] != "halfplane" else
             best_halfplane(pairs, s.get("lam_range", (0, 1)), s["box"], lam_fixed=s.get("lam_fixed")))
        out[k] = r["theta"]
    return out


def target(n=300_000, reps=3):
    res = []
    for b in range(reps):
        pop, _, X, _, T = draw(n, 900 + b)
        _, _, _, eta, _ = draw(n, 950 + b)
        eps = pop.d.eps
        p0 = pop.pi0(eta)
        I = ((p0 >= eps) & (p0 <= 1 - eps)).astype(float)
        L, R = [np.zeros((n, 1))], [np.ones((n, 1))]
        for f, d, s in ((a1, D1, 1.0), (a0, D0, -1.0)):
            a, v = f(eta), X @ d
            sv = Sieve(a[I > 0].min(), a[I > 0].max(), 24)
            L.append(s * sv.phi(a) * I[:, None])
            R.append(sv.psi(v))
        pp = ProductPairs(eta, np.hstack(L), I, T, np.hstack(R), n, n).with_cost(COST)
        res.append(maximize(pp))
    return {k: (np.mean([r[k] for r in res], 0).tolist(),
                (np.std([r[k] for r in res], 0, ddof=1) / np.sqrt(reps)).tolist()) for k in CLASSES}


def replicate(task):
    n, seed = task
    pop, rng, X, eta, T = draw(n, seed)
    Q = T + eta
    D = (Q > 0).all(1)
    p = np.where(D, expit(a1(eta) + X @ D1), expit(a0(eta) + X @ D0))
    Y = (rng.random(n) < p).astype(float)
    out = {}
    for link in ("logit", "identity"):
        prob = TwoScoreProblem(Q=Q, X=X, Y=Y, deployed=Rule("both", (0.0, 0.0)), cost=COST,
                               eps=pop.d.eps, link=link)
        r = estimate(prob, CLASSES, seed=seed + 1)
        out[link] = {k: r[k]["theta"] for k in CLASSES}
        out[link + "_pen"] = r["pen"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[64000, 256000])
    ap.add_argument("--reps", nargs="+", type=int, default=[40, 20])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    tg = target()
    print("target", {k: np.round(v[0], 4).tolist() for k, v in tg.items()},
          "mc se", {k: np.round(v[1], 4).tolist() for k, v in tg.items()}, flush=True)
    summ = {"target": tg}
    for n, reps in zip(a.n, a.reps):
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(replicate, [(n, 20261215 + 1000 * r + n) for r in range(reps)]))
        summ[str(n)] = {"reps": reps, "rows": rows}
        for link in ("logit", "identity"):
            for k in CLASSES:
                th = np.array([r[link][k] for r in rows])
                b = th.mean(0) - np.array(tg[k][0])
                sd = th.std(0, ddof=1)
                summ[str(n)][f"{link}_{k}"] = {"bias": b.tolist(), "sd": sd.tolist()}
                print(n, link, k, "bias", b.round(3), "sd", sd.round(3),
                      "mc se", (sd / np.sqrt(reps)).round(3), flush=True)
        print(f"n={n} {time.time() - t0:.0f}s", flush=True)
        (OUT / "summary.json").write_text(json.dumps(summ))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
