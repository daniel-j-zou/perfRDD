"""Pooled epoch-greedy threshold rule: simulation in a design that satisfies (F1)-(F5) of online_regret.tex.

Checks the C/m rate for adaptively chosen thresholds (Theorem 2 of the note as revised 2026-12-22, author:
"Draft pooled rule", then "Replace the note"). Its Section 6 reports the results.

Design: Q = X + eta, X and eta independent Beta(4,4) rescaled to [-1,1]; psi(s) = (1, s, s^2);
Y = b(eta) + .5 X + D W + eps, W = alpha(eta) + .4 X + R_W; alpha = -.1 + .9 s + .5 s^2,
b = .2 + .3 s - .2 s^2; Gaussian eps (sd .5) and R_W (sd .3); cost 0; Phi = [-.9, .9].
Estimator: Section 4.2 of the note, biweight kernel, h = m^(-2/7), pairs i != j. The pair sums are
computed on a grid of width 1/2048 with linear binning and FFT; the maximum is refined by a parabola.

Rules (first epoch 250 units, epochs double):
  EG        re-estimate from the last epoch only
  EG-pool   from all units so far; first half (in order of arrival) for the regressions, second for the pairs
  2fold     from all units so far; odd and even units as folds, roles swapped, criteria averaged
            (the rule of Theorem 7 in online_regret_upper.tex)

Usage:
  python online_regret_pooled_check.py --start -0.6 --rules EG EG-pool 2fold [--reps 400] [--epochs 10]
  python online_regret_pooled_check.py --far [--start -0.6] [--reps 120]
        how often epochs 4-8 run at a threshold more than .5 from phi*, and what the next estimate is
        worth; then the smallest eigenvalue of E zz' by threshold
Run one process per rule and start (about 1 minute each at 400 reps).
"""
import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from scipy.stats import beta

COST, TA, B2 = 0.0, np.array([-0.10, 0.9, 0.5]), 0.4
TB, B1 = np.array([0.2, 0.3, -0.2]), 0.5
SD_E, SD_W = 0.5, 0.3
PHI = (-0.9, 0.9)
STEP, LO = 1 / 2048, -3.0
NG = int(6 / STEP) + 1
GRID = LO + np.arange(NG) * STEP
IN_PHI = (GRID >= PHI[0]) & (GRID <= PHI[1])


def dens(s):
    return beta.pdf((s + 1) / 2, 4, 4) / 2


def psi(s):
    return np.column_stack([np.ones_like(s), s, s * s])


def tau(x, s):
    return TA[0] + TA[1] * s + TA[2] * s * s + B2 * x - COST


# exact utility by quadrature
_x = np.linspace(-1, 1, 4001)


def dU(p):
    return -np.sum(tau(_x, p - _x) * dens(p - _x) * dens(_x)) * (_x[1] - _x[0])


_p = np.arange(PHI[0], PHI[1] + 1e-9, 0.001)
_d = np.array([dU(p) for p in _p])
_U = np.concatenate([[0], np.cumsum((_d[1:] + _d[:-1]) / 2 * 0.001)])
_k = _U.argmax()
PHI_STAR = brentq(dU, _p[_k] - 0.02, _p[_k] + 0.02)
CURV = (dU(PHI_STAR + 1e-3) - dU(PHI_STAR - 1e-3)) / 2e-3


def loss(p):
    return np.interp(PHI_STAR, _p, _U) - np.interp(p, _p, _U)


def binned(v, w):
    t = (v - LO) / STEP
    k = np.floor(t).astype(int)
    r = t - k
    return np.bincount(k, w * (1 - r), NG) + np.bincount(k + 1, w * r, NG)


def regressions(X, Q, D, Y):
    Xt = np.column_stack([np.ones(len(X)), X])
    g = np.linalg.lstsq(Xt, Q, rcond=None)[0]
    P = psi(Q - Xt @ g)
    th = np.linalg.lstsq(np.column_stack([P, X, D[:, None] * P, D * X]), Y, rcond=None)[0]
    return g, th[4:7], th[7]


def criterion(X, Q, est, h):
    """U-hat on GRID: mean over pairs i != j of tau-hat(X_j, eta_i) Lambda((T_j + eta_i - phi) / h)."""
    g, a, b = est
    T = g[0] + g[1] * X
    s = Q - T
    ai, bj, one, m = psi(s) @ a - COST, b * X, np.ones(len(X)), len(X)
    conv = fftconvolve(binned(s, ai), binned(T, one)) + fftconvolve(binned(s, one), binned(T, bj))
    k0 = int(round(-LO / STEP))
    mass = conv[k0:k0 + NG] - binned(Q, ai + bj)            # drop the pairs i = j, where T_i + eta_i = Q_i
    L = int(h / STEP) + 1
    u = np.arange(-L, L + 1) * STEP / h
    K = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0)
    smooth = fftconvolve(mass, K / K.sum(), mode="same")
    return (np.cumsum(smooth[::-1])[::-1] - smooth / 2) / (m * (m - 1))


def argmax(C):
    v, q = C[IN_PHI], GRID[IN_PHI]
    k = v.argmax()
    if 0 < k < len(v) - 1:
        c2 = v[k - 1] - 2 * v[k] + v[k + 1]
        if c2 < 0:
            return q[k] + STEP * 0.5 * (v[k - 1] - v[k + 1]) / c2
    return q[k]


def estimate(X, Q, D, Y, two_folds=False):
    m = len(X)
    h = m ** (-2 / 7)
    if two_folds:
        A, B = slice(0, None, 2), slice(1, None, 2)
        return argmax(criterion(X[B], Q[B], regressions(X[A], Q[A], D[A], Y[A]), h)
                      + criterion(X[A], Q[A], regressions(X[B], Q[B], D[B], Y[B]), h))
    a = m // 2
    return argmax(criterion(X[a:], Q[a:], regressions(X[:a], Q[:a], D[:a], Y[:a]), h))


def run(rule, start, n1, epochs, rng):
    """Per epoch: regret, and the error of the estimate made at its end."""
    p, S, out = start, [], []
    for k in range(epochs):
        n = n1 * 2 ** k
        X, eta = 2 * rng.beta(4, 4, n) - 1, 2 * rng.beta(4, 4, n) - 1
        Q = X + eta
        D = (Q > p) * 1.0
        Y = (psi(eta) @ TB + B1 * X + D * (psi(eta) @ TA + B2 * X + SD_W * rng.normal(size=n))
             + SD_E * rng.normal(size=n))
        S.append((X, Q, D, Y))
        reg = n * loss(p)
        data = S[-1] if rule == "EG" else tuple(np.concatenate(v) for v in zip(*S))
        p = estimate(*data, two_folds=rule == "2fold")
        out.append((reg, p - PHI_STAR))
    return np.array(out)


def far(start, reps):
    for rule in ("EG", "EG-pool"):
        used, nxt = [], []
        for r in range(reps):
            err = np.r_[start - PHI_STAR, run(rule, start, 250, 8, np.random.default_rng([r, int(100 * (start + 2)), 7]))[:, 1]]
            used += list(np.abs(err[3:8]))
            nxt += list(err[4:9] ** 2)
        used, nxt = np.array(used), np.array(nxt)
        w = used > 0.5
        print(f"{rule}: epochs 4-8 run more than .5 from phi*: {w.sum()} of {len(w)}; root mean squared error of the "
              f"next estimate: {np.sqrt(nxt[w].mean()):.3f} after those, {np.sqrt(nxt[~w].mean()):.3f} after the others")
    rng, n = np.random.default_rng(1), 400_000
    X, eta = 2 * rng.beta(4, 4, n) - 1, 2 * rng.beta(4, 4, n) - 1
    for p in (-0.9, -0.6, 0.0, 0.1, 0.6, 0.9):
        D, P = (X + eta > p) * 1.0, psi(eta)
        z = np.column_stack([P, X, D[:, None] * P, D * X])
        print(f"phi0 = {p:4.1f}: P(D=1) = {D.mean():.3f}, smallest eigenvalue of E zz' = {np.linalg.eigvalsh(z.T @ z / n)[0]:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=-0.6)
    ap.add_argument("--rules", nargs="*", default=["EG", "EG-pool", "2fold"], choices=["EG", "EG-pool", "2fold"])
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--far", action="store_true")
    args = ap.parse_args()
    print(f"phi* = {PHI_STAR:.4f}, U'' = {CURV:.4f}, loss per unit at the start {loss(args.start):.4f}")
    if args.far:
        far(args.start, args.reps or 120)
        raise SystemExit
    reps, n1 = args.reps or 400, 250
    N = np.cumsum(n1 * 2.0 ** np.arange(args.epochs))
    for rule in args.rules:
        A = np.array([run(rule, args.start, n1, args.epochs, np.random.default_rng([r, int(100 * (args.start + 2)), 7]))
                      for r in range(reps)])
        total = A[:, :, 0].sum(1)
        print(f"{rule}: N = {N[-1]:.0f}, {reps} runs, mean regret {total.mean():.1f} (se {total.std() / reps ** .5:.1f})")
        print("  regret by epoch            ", np.round(A[:, :, 0].mean(0), 2))
        print("  N_k x mean squared error   ", np.round(N * (A[:, :, 1] ** 2).mean(0), 1), flush=True)
