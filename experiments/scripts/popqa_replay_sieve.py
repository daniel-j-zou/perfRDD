"""Replay of epoch-greedy threshold rules with sieve estimators of the effect in eta, on a PopQA
pool (online_settings.tex, Section 4.1). Author, 2026-12-07: "try the sieve sgd, it more likely
will work better for theory" and "Also test this idea you have" (a move limited to where both
outcomes were observed).

Outcome model, as in popqa_replay.py: Y = g0(eta) + x'b0 + D {g1(eta) + x'b1}, first stage
Q = gamma'x + eta on the score scale log(Q + 0.05), x = settings + text score. Every rule is
epoch-greedy re-estimated on all units so far (first epoch 250 units, doubling, start at the
median), and chooses the argmax of the pairwise estimate
  U-hat(phi) = mean_i mean_j {g1-hat(eta_i) + x_j'b1-hat - c} 1{gamma-hat'x_j + eta_i > phi}.
The rules differ in g0, g1 and how they are fitted:

  quad       least squares, g = quadratic in eta (the rule of popqa_replay.py); half the units fit
             the model, the other half enter U-hat
  sieve-ls   least squares, g = cosine basis psi_1 = 1, psi_j(u) = sqrt(2) cos((j - 1) pi u) in
             u = Phi((eta - mu) / sigma), with J = ceil(m^(1 / (2s + 1))) terms for m fitting units
  sieve-sgd  Sieve-SGD (Zhang and Simon, Ann. Statist. 2022, eq. 22): one pass over the units in
             the order they arrive, f_i = f_(i-1) + gamma_i (Y_i - f_(i-1)(z_i)) sum_j t_j z_ij e_j
             with t_j = j^(-2 omega) on the j-th cosine term of g0 and of g1 (1 on the linear terms),
             J_i = ceil(i^(1 / (2s + 1))) active terms, gamma_i = gamma_0 i^(-1 / (2s + 1)), f_0 = 0,
             and the Polyak average of the iterates as the estimate; U-hat uses all units so far
             (at most --pair-max of them, drawn at random)

Added 2026-12-07 after "why cosine sieve and not cubic splines?" (author: "Try these out"):

  spline-ls       least squares, g = natural cubic spline in z = (eta - mu) / sigma with
                  K = max(3, J) knots at equally spaced quantiles of z from 0.05 to 0.95
                  (linear beyond the end knots), J as for sieve-ls
  sieve-sgd-poly  Sieve-SGD with cosines plus the shifted Legendre terms sqrt(3)(2u - 1) and
                  sqrt(5)(6u^2 - 6u + 1), which get weight 1 like the covariates; the cosine
                  series of the remainder then has no end-slope term (coefficients ~ j^(-4))
  dr-sgd          Sieve-SGD on the Demmler-Reinsch basis of [0, 1]: the eigenfunctions of the
                  cubic smoothing-spline penalty int f''^2 (1, sqrt(3)(2u - 1) and the free-free
                  beam modes), orthonormal on [0, 1], with the same weights t_j = j^(-2 omega)

A suffix "-tr" limits the move: the new threshold must lie in the interval of thresholds around
the current one for which at most --tr-share of the units it would switch (among the units so
far) have eta outside the range where both outcomes were observed: the hull of the eta bins (50
bins of 2% of the units so far) whose share treated is between 0.02 and 0.98.

Units are drawn with replacement from the pool, the same draws for every rule (common random
numbers); regret is measured against the pool's exact U on the grid of 97 thresholds. mu and
sigma of the transform come from the first epoch; the covariates are standardized with the
pool's means and sds (covariates only, no outcomes).

Usage:
  python popqa_replay_sieve.py rows.jsonl cov.npz --rules quad sieve-ls sieve-sgd sieve-ls-tr
                               sieve-sgd-tr spline-ls dr-sgd ...
                               [--sizes 2000 8000 32000 128000] [--reps 100]
                               [--s 2] [--omega 0.51] [--g0 0.5] [--tr-share 0.1]
  Several runs in parallel: set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 first. Without it, eight
  runs on 8 cores took about ten times as long (threads competing for the cores).
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from popqa_covariates import COVARIATE_SETS, design, read_jsonl, score_scale  # noqa: E402

RULES = ("quad", "sieve-ls", "sieve-sgd", "quad-tr", "sieve-ls-tr", "sieve-sgd-tr",
         "spline-ls", "spline-ls-tr", "sieve-sgd-poly", "sieve-sgd-poly-tr", "dr-sgd", "dr-sgd-tr")
SGD_BASIS = {"sieve-sgd": "cos", "sieve-sgd-poly": "cospoly", "dr-sgd": "dr"}
ap = argparse.ArgumentParser()
ap.add_argument("rows")
ap.add_argument("cov")
ap.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES)
ap.add_argument("--c", type=float, default=0.05)
ap.add_argument("--covariates", default="text", choices=COVARIATE_SETS)
ap.add_argument("--scale", default="log", choices=("log", "raw"))
ap.add_argument("--sizes", type=int, nargs="*", default=[2000, 8000, 32000, 128000])
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--n1", type=int, default=250)
ap.add_argument("--start", type=float, default=50, help="start at this percentile of Q (default 50, the median)")
ap.add_argument("--s", type=float, default=2.0, help="assumed smoothness of g0, g1")
ap.add_argument("--omega", type=float, default=0.51, help="Sieve-SGD weights t_j = j^(-2 omega)")
ap.add_argument("--g0", type=float, default=0.5,
                help="Sieve-SGD gamma_0 as a multiple of 1 / mean weighted squared feature norm")
ap.add_argument("--tr-share", type=float, default=0.1)
ap.add_argument("--pair-max", type=int, default=20000)
args = ap.parse_args()

c = args.c
R = read_jsonl(args.rows)
Q = score_scale([r["Q"] for r in R], args.scale)
Y0 = np.array([r["Y0"] for r in R], float)
Y1 = np.array([r["Y1"] for r in R], float)
X = design(R, dict(np.load(args.cov)), args.covariates)
Xs = (X - X.mean(0)) / X.std(0)
n_pool, d = Xs.shape
W = Y1 - Y0 - c
grid = np.quantile(Q, np.linspace(0.02, 0.98, 97))
Ug = np.array([np.mean(W * (Q > p)) for p in grid])
k_star = int(np.argmax(Ug))
U_star = Ug[k_star]
pct = np.array([100 * np.mean(Q <= g) for g in grid])
RATE = 1 / (2 * args.s + 1)


def cosbasis(u, J):
    B = np.sqrt(2) * np.cos(np.pi * np.outer(u, np.arange(J)))
    B[:, 0] = 1.0
    return B


def legendre2(u):
    """Shifted Legendre polynomials of degree 1 and 2, orthonormal on [0, 1]."""
    return np.column_stack([np.sqrt(3) * (2 * u - 1), np.sqrt(5) * (6 * u ** 2 - 6 * u + 1)])


def _beam_betas(n):
    """First n positive roots of cos(b) cosh(b) = 1 (free-free beam), near (k + 1/2) pi."""
    f = lambda b: np.cos(b) * np.cosh(b) - 1  # noqa: E731
    return np.array([brentq(lambda b: f(b) / np.cosh(b), (k + 0.5) * np.pi - 0.3,
                            (k + 0.5) * np.pi + 0.3) for k in range(1, n + 1)])


def drbasis(u, J):
    """Demmler-Reinsch basis of [0, 1]: 1, sqrt(3)(2u - 1), then free-free beam modes
    cosh + cos - sigma (sinh + sin), evaluated without cancellation and normalized on [0, 1]."""
    u = np.asarray(u, float)
    B = np.empty((len(u), J))
    B[:, 0] = 1.0
    if J > 1:
        B[:, 1] = np.sqrt(3) * (2 * u - 1)
    for j, b in enumerate(_beam_betas(max(J - 2, 0))):
        den = np.sinh(b) - np.sin(b)
        sig = (np.cosh(b) - np.cos(b)) / den
        one_m_sig = (np.cos(b) - np.sin(b) - np.exp(-b)) / den
        # cosh(bu) - sig sinh(bu) = e^{bu}(1 - sig)/2 + e^{-bu}(1 + sig)/2
        B[:, j + 2] = (np.exp(b * (u - 1)) * np.exp(b) * one_m_sig / 2 + np.exp(-b * u) * (1 + sig) / 2
                       + np.cos(b * u) - sig * np.sin(b * u))
    return B


def natspline(z, knots):
    """Natural cubic spline basis (Hastie, Tibshirani and Friedman, eq. 5.4-5.5): K functions."""
    K = len(knots)
    dk = lambda k: (np.maximum(z - knots[k], 0) ** 3 - np.maximum(z - knots[-1], 0) ** 3) \
        / (knots[-1] - knots[k])  # noqa: E731
    cols = [np.ones_like(z), z] + [dk(k) - dk(K - 2) for k in range(K - 2)]
    return np.column_stack(cols)


def quad(eta):
    return np.column_stack([np.ones_like(eta), eta, eta ** 2])


def u_grid(a, bx, T, eta):
    """mean_i mean_j (a_i + bx_j) 1{T_j + eta_i > phi} on the grid."""
    o = np.argsort(T)
    Ts = T[o]
    m = len(Ts)
    sufF = np.arange(m, 0, -1)
    sufG = np.cumsum(bx[o][::-1])[::-1]
    out = np.empty(len(grid))
    for k, phi in enumerate(grid):
        pos = np.searchsorted(Ts, phi - eta, side="right")
        F = np.where(pos < m, sufF[np.minimum(pos, m - 1)], 0)
        G = np.where(pos < m, sufG[np.minimum(pos, m - 1)], 0.0)
        out[k] = np.sum(a * F + G)
    return out / (len(eta) * m)


def first_stage(idx):
    Xt = np.column_stack([np.ones(len(idx)), Xs[idx]])
    return np.linalg.lstsq(Xt, Q[idx], rcond=None)[0]


def eta_of(idx, g):
    return Q[idx] - g[0] - Xs[idx] @ g[1:]


def trust_interval(k_cur, eta, D, Qv):
    """Grid indices around k_cur whose switched units mostly have eta where both outcomes occur."""
    if D.min() == D.max():
        return 0, len(grid) - 1
    edges = np.quantile(eta, np.linspace(0, 1, 51))     # 50 bins of 2% of the units so far
    b = np.clip(np.searchsorted(edges[1:-1], eta, side="right"), 0, 49)
    cnt = np.bincount(b, minlength=50)
    share = np.bincount(b, weights=D, minlength=50) / np.maximum(cnt, 1)
    both = np.flatnonzero((share >= 0.02) & (share <= 0.98) & (cnt > 0))
    if len(both) == 0:
        return k_cur, k_cur
    lo, hi = edges[both[0]], edges[both[-1] + 1]
    o = np.argsort(Qv)
    Qs = Qv[o]
    out_c = np.r_[0, np.cumsum((eta[o] < lo) | (eta[o] > hi))]
    pos = np.searchsorted(Qs, grid, side="right")      # units with Q <= grid[k]
    p0 = pos[k_cur]

    def ok(k):
        a, b = sorted((pos[k], p0))
        return b == a or (out_c[b] - out_c[a]) / (b - a) <= args.tr_share

    k_lo = k_cur
    while k_lo > 0 and ok(k_lo - 1):
        k_lo -= 1
    k_hi = k_cur
    while k_hi < len(grid) - 1 and ok(k_hi + 1):
        k_hi += 1
    return k_lo, k_hi


def choose(Uh, k_cur, eta, D, Qv, tr):
    if tr:
        k_lo, k_hi = trust_interval(k_cur, eta, D, Qv)
        return k_lo + int(np.argmax(Uh[k_lo: k_hi + 1]))
    return int(np.argmax(Uh))


def ls_estimate(idx, D, Y, rng, basis):
    m = len(idx)
    perm = rng.permutation(m)
    I1, I2 = perm[: m // 2], perm[m // 2:]
    g = first_stage(idx[I1])
    eh = eta_of(idx, g)
    J = int(np.ceil(len(I1) ** RATE))
    mu, sd = eh[I1].mean(), eh[I1].std()
    if basis == "quad":
        P = quad(eh)
    elif basis == "ns":
        z = (eh - mu) / sd
        P = natspline(z, np.quantile(z[I1], np.linspace(0.05, 0.95, max(3, J))))
    else:
        P = cosbasis(norm.cdf((eh - mu) / sd), J)
    Xi = Xs[idx]
    z = np.column_stack([P, Xi, D[:, None] * P, D[:, None] * Xi])
    th = np.linalg.lstsq(z[I1], Y[I1], rcond=None)[0]
    p = P.shape[1]
    ta, b1 = th[p + d: 2 * p + d], th[2 * p + d:]
    T = g[0] + Xi[I2] @ g[1:]
    Uh = u_grid(P[I2] @ ta - c, Xi[I2] @ b1, T, eh[I2])
    return Uh, eh


class SieveSGD:
    """Sieve-SGD on z = [psi_1..J(u), p(u), x, D psi_1..J(u), D p(u), D x], Polyak-averaged;
    psi weighted by t_j, the extra terms p(u) (cospoly only) and x by 1."""

    def __init__(self, n_max, basis="cos"):
        self.basis = basis
        self.J_max = int(np.ceil(n_max ** RATE)) + 1
        J = self.J_max
        self.e = 2 if basis == "cospoly" else 0
        t = np.arange(1, J + 1, dtype=float) ** (-2 * args.omega)
        one = np.ones(self.e + d)
        self.wJ = [np.r_[np.where(np.arange(J) < k, t, 0.0), one,
                         np.where(np.arange(J) < k, t, 0.0), one] for k in range(J + 1)]
        self.beta = np.zeros(2 * (J + self.e + d))
        self.bsum = np.zeros_like(self.beta)
        self.i = 0
        self.gamma0 = None
        self.mu = self.sd = None

    def g_basis(self, eta):
        """[psi_1..J(u), p(u)] for g0 and g1."""
        u = norm.cdf((eta - self.mu) / self.sd)
        if self.basis == "dr":
            return drbasis(u, self.J_max)
        B = cosbasis(u, self.J_max)
        return np.column_stack([B, legendre2(u)]) if self.basis == "cospoly" else B

    def features(self, eta, Xi, D):
        B = self.g_basis(eta)
        return np.column_stack([B, Xi, D[:, None] * B, D[:, None] * Xi])

    def update(self, Z, Y):
        if self.gamma0 is None:
            self.gamma0 = args.g0 / np.mean((Z ** 2) @ self.wJ[self.J_max])
        beta, bsum, wJ, g0 = self.beta, self.bsum, self.wJ, self.gamma0
        i = self.i
        for zrow, y in zip(Z, Y):
            i += 1
            Ji = min(int(np.ceil(i ** RATE)), self.J_max)
            r = y - zrow @ beta
            beta += (g0 * i ** (-RATE) * r) * (wJ[Ji] * zrow)
            bsum += beta
        self.i = i

    def coef(self):
        return self.bsum / self.i


def run(N, rule, idx_all, rng):
    tr = rule.endswith("-tr")
    kind = rule[:-3] if tr else rule
    k = int(np.argmin(np.abs(grid - np.quantile(Q, args.start / 100))))
    used, n, reg, path = 0, args.n1, 0.0, []
    seen, Dseen, Yseen = [], [], []
    sgd = SieveSGD(N, SGD_BASIS[kind]) if kind in SGD_BASIS else None
    g_cur = None
    while used < N:
        nk = min(n, N - used)
        idx = idx_all[used: used + nk]
        D = (Q[idx] > grid[k]).astype(float)
        Y = np.where(D == 1, Y1[idx], Y0[idx])
        reg += nk * (U_star - Ug[k])
        used += nk
        path.append(k)
        seen.append(idx); Dseen.append(D); Yseen.append(Y)
        I, DD, YY = np.concatenate(seen), np.concatenate(Dseen), np.concatenate(Yseen)
        if kind in ("quad", "sieve-ls", "spline-ls"):
            Uh, eh = ls_estimate(I, DD, YY, rng, {"quad": "quad", "sieve-ls": "cos",
                                                  "spline-ls": "ns"}[kind])
            k = choose(Uh, k, eh, DD, Q[I], tr)
        else:
            if g_cur is None:                     # first epoch: its own Q (no outcomes needed)
                g_cur = first_stage(idx)
                e1 = eta_of(idx, g_cur)
                sgd.mu, sgd.sd = e1.mean(), e1.std()
            sgd.update(sgd.features(eta_of(idx, g_cur), Xs[idx], D), Y)
            g_cur = first_stage(I)                # for the next epoch and for U-hat
            beta = sgd.coef()
            p = sgd.J_max + sgd.e
            eh = eta_of(I, g_cur)
            sub = rng.choice(len(I), args.pair_max, replace=False) if len(I) > args.pair_max \
                else np.arange(len(I))
            B = sgd.g_basis(eh[sub])
            a = B @ beta[p + d: 2 * p + d] - c
            bx = Xs[I[sub]] @ beta[2 * p + d:]
            T = g_cur[0] + Xs[I[sub]] @ g_cur[1:]
            Uh = u_grid(a, bx, T, eh[sub])
            k = choose(Uh, k, eh, DD, Q[I], tr)
        n *= 2
    return reg, path


if __name__ == "__main__":
    t0 = time.time()
    k1 = int(np.argmin(np.abs(grid - np.quantile(Q, args.start / 100))))
    print(f"pool {n_pool} units, {d} covariates ({args.covariates}, {args.scale} score); c = {c}; "
          f"phi* at pct {pct[k_star]:.0f}, U* = {U_star:.4f}; start at pct {pct[k1]:.0f}, "
          f"U = {Ug[k1]:.4f}; s = {args.s}, omega = {args.omega}, g0 = {args.g0}, "
          f"tr-share = {args.tr_share}, reps = {args.reps}", flush=True)
    for N in args.sizes:
        res = {r: ([], [], []) for r in args.rules}
        for rep in range(args.reps):
            idx_all = np.random.default_rng([rep, N, 77]).integers(n_pool, size=N)
            for j, rule in enumerate(args.rules):
                reg, path = run(N, rule, idx_all, np.random.default_rng([rep, N, RULES.index(rule)]))
                res[rule][0].append(reg); res[rule][1].append(path[-1]); res[rule][2].append(len(path))
        for rule in args.rules:
            rs, lk, ne = (np.array(v) for v in res[rule])
            q1, q2, q3 = np.percentile(pct[lk], [25, 50, 75])
            print(f"rule={rule} N={N}: regret {rs.mean():.1f} (se {rs.std() / np.sqrt(len(rs)):.1f}), "
                  f"last-epoch U {Ug[lk].mean():.4f}, last threshold pct median {q2:.0f} "
                  f"(IQR {q1:.0f}-{q3:.0f}), epochs {ne[0]}; keep {N * (U_star - Ug[k1]):.1f}; "
                  f"treat all {N * (U_star - np.mean(W)):.1f}", flush=True)
        print(f"[{time.time() - t0:.0f} s]", flush=True)
