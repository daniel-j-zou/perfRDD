"""Diagnose the Monte Carlo gap in the quadratic-logistic design.

Parameter-only check: with the true law of X and true f_eta, the estimate is the root of
U'(phi; theta-hat, gamma-hat). Its asymptotic variance is Var(G' IF_zeta)/U''^2 with the plain
derivative G (G_gamma0 = -U''), not G_pl. If n Var approaches this as n grows, the gap in the
full estimator is a finite-sample effect; if not, the influence function of (theta-hat, gamma-hat)
is wrong.
"""
import sys
import numpy as np
from scipy.optimize import brentq
from online_regret_sharp_numerics import Model

cases = {
    "linear-Gaussian": Model(2, "gauss", (0.2, 1.0), [0.0, 0.5], 0.3, [0.0, 1.0], 0.4, 0.5, 1.0, 0.7),
    "quadratic-logistic": Model(3, "logis", (0.2, 1.0), [0.0, 0.5, 0.3], 0.3, [0.0, 1.0, -0.2], 0.4, 0.5, 1.0, 0.7),
}


def vpar(m):
    pc = m.pieces()
    X, S, W = m.grid2()
    D, z, mp, sig2, Xt = m.design(m.phistar, X, S, W) if False else m.design(X, S, m.phistar)
    Ezz = (z * W[:, None]).T @ z
    Ezzs = (z * (W * sig2)[:, None]).T @ z
    B = (z * (W * mp)[:, None]).T @ Xt
    EXX = (Xt * W[:, None]).T @ Xt
    Gth = pc["Gth"]
    Gg = np.array([pc["G_g0_raw"], pc["G_g1"]])
    cg = Gg + B.T @ np.linalg.solve(Ezz, Gth)
    IFg = np.linalg.solve(EXX, (Xt * S[:, None]).T).T
    v = np.linalg.solve(Ezz, Gth)
    return (np.sum(W * (IFg @ cg) ** 2) + v @ Ezzs @ v) / pc["Upp"] ** 2


def one(m, n, rng):
    p = m.p
    X = rng.standard_normal(n)
    if m.eta_kind == "gauss":
        eta = rng.standard_normal(n)
    else:
        u = rng.uniform(size=n)
        eta = m.bs * np.log(u / (1 - u))
    Q = m.g0 + m.g1 * X + eta
    D = (Q > m.phistar).astype(float)
    P = m.psi(eta)
    Y = P @ m.thb + X * m.b1 + D * (P @ m.tha + X * m.b2 + m.sn * rng.standard_normal(n)) + m.se * rng.standard_normal(n)
    Xt = np.stack([np.ones(n), X], 1)
    gh = np.linalg.lstsq(Xt, Q, rcond=None)[0]
    eh = Q - Xt @ gh
    Ph = m.psi(eh)
    zh = np.concatenate([Ph, X[:, None], D[:, None] * Ph, (D * X)[:, None]], 1)
    th = np.linalg.lstsq(zh, Y, rcond=None)[0]
    tha, b2 = th[p + 1:2 * p + 1], th[2 * p + 1]
    f = lambda t: m.Up(t, g0=gh[0], g1=gh[1], tha=tha, b2=b2)
    grid = np.linspace(m.phistar - 1.5, m.phistar + 1.5, 31)
    vals = np.array([f(t) for t in grid])
    idx = np.where((vals[:-1] > 0) & (vals[1:] < 0))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[np.argmin(np.abs(0.5 * (grid[idx] + grid[idx + 1]) - m.phistar))]
    return brentq(f, grid[i], grid[i + 1], xtol=1e-10)


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    for name, m in cases.items():
        print(f"=== {name}: V_par (formula, true F_X and f_eta) = {vpar(m):.3f}")
        for n in (1000, 4000, 16000):
            rng = np.random.default_rng(7)
            est = np.array([one(m, n, rng) for _ in range(reps)])
            nf = np.isnan(est).sum(); est = est[~np.isnan(est)]
            v = n * np.var(est, ddof=1)
            print(f"  n={n:6d}: n Var = {v:8.3f} (s.e. {v*np.sqrt(2/(len(est)-1)):.3f}), sqrt(n) bias = {np.sqrt(n)*(est.mean()-m.phistar): .3f}, failures {nf}", flush=True)
