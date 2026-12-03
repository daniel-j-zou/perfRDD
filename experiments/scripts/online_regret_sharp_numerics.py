"""Numerical checks for the efficiency bound of the optimal threshold (manuscript online_regret_sharp.tex, Proposition 1 and Remarks 12-14).

Model: X ~ N(0,1) (d=1), eta independent with mean 0, Q = g0 + g1 X + eta,
Y = psi(eta)'th_b + X b1 + D (psi(eta)'th_a + X b2 + nu) + eps, Gaussian homoskedastic errors.
Checks:
  (1) pathwise derivatives of Psi = U'(phi*) along explicit paths against the formulas
      (ell_eta via q, G_gamma1, G_theta_alpha, and G-tilde_gamma0 along the efficient path);
  (2) V* (efficiency bound) <= V_cf (full-sample plug-in) and V_split = split-sample plug-in;
      equality V* = V_cf expected in the linear-Gaussian case;
  (3) Monte Carlo variance of the full-sample smoothed pairwise plug-in estimator against V_cf.
"""
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


class Model:
    def __init__(self, p, eta_kind, gam, thb, b1, tha, b2, c, se, sn):
        self.p, self.eta_kind = p, eta_kind
        self.g0, self.g1 = gam
        self.thb, self.b1 = np.array(thb, float), b1
        self.tha, self.b2 = np.array(tha, float), b2
        self.c, self.se, self.sn = c, se, sn
        if eta_kind == "gauss":
            self.L = 9.0
        else:  # logistic with variance 1
            self.bs = np.sqrt(3) / np.pi
            self.L = 30 * self.bs
        # grids
        self.xg = np.linspace(-8, 8, 4001)
        self.wx = norm.pdf(self.xg); self.wx /= self.wx.sum()
        self.sg = np.linspace(-self.L, self.L, 4001)
        self.ws = self.f(self.sg); self.ws /= self.ws.sum()
        self.s2 = np.sum(self.ws * self.sg ** 2) - np.sum(self.ws * self.sg) ** 2
        self.If = np.sum(self.ws * self.chi(self.sg) ** 2)
        self.phistar = self._phistar()

    # densities
    def f(self, s):
        if self.eta_kind == "gauss":
            return norm.pdf(s)
        b = self.bs
        u = np.exp(-np.abs(s) / b)
        return u / (b * (1 + u) ** 2)

    def fp(self, s):  # f'
        return -self.chi(s) * self.f(s)

    def chi(self, s):  # -f'/f
        if self.eta_kind == "gauss":
            return s
        b = self.bs
        return np.tanh(s / (2 * b)) / b

    def psi(self, s):
        return np.stack([s ** k for k in range(self.p)], -1)

    def dpsi(self, s):
        return np.stack([k * s ** (k - 1) if k > 0 else 0 * s for k in range(self.p)], -1)

    def alpha(self, s, tha=None):
        tha = self.tha if tha is None else tha
        return self.psi(s) @ tha

    def dalpha(self, s):
        return self.dpsi(s) @ self.tha

    def tau(self, x, s, tha=None, b2=None):
        b2 = self.b2 if b2 is None else b2
        return self.alpha(s, tha) + x * b2 - self.c

    # U' and U'' (one-dimensional integrals over X)
    def Up(self, phi, g0=None, g1=None, tha=None, b2=None, fpert=None):
        g0 = self.g0 if g0 is None else g0
        g1 = self.g1 if g1 is None else g1
        s = phi - g0 - g1 * self.xg
        fs = self.f(s) if fpert is None else fpert(s)
        return -np.sum(self.wx * self.tau(self.xg, s, tha, b2) * fs)

    def Upp(self, phi):
        s = phi - self.g0 - self.g1 * self.xg
        hs = self.dalpha(s) * self.f(s) + self.tau(self.xg, s) * self.fp(s)
        return -np.sum(self.wx * hs)

    def _phistar(self):
        grid = np.linspace(-4, 4, 801)
        vals = np.array([self.Up(t) for t in grid])
        # maximizer: U' changes sign from + to -
        idx = np.where((vals[:-1] > 0) & (vals[1:] <= 0))[0]
        assert len(idx) == 1, f"expected one interior max, got {idx}"
        i = idx[0]
        return brentq(self.Up, grid[i], grid[i + 1], xtol=1e-13)

    # pieces of the efficient influence function
    def pieces(self):
        ps, g0, g1 = self.phistar, self.g0, self.g1
        x, wx = self.xg, self.wx
        sx = ps - g0 - g1 * x
        ellX = -self.tau(x, sx) * self.f(sx)
        s, ws = self.sg, self.ws
        t = ps - s
        g = norm.pdf((t - g0) / g1) / abs(g1)
        EXgT = (t - g0) / g1
        q = (self.alpha(s) - self.c + self.b2 * EXgT) * g
        elleta = -q
        Eeta_ell = np.sum(ws * s * elleta)
        ellbar = elleta - Eeta_ell / self.s2 * s
        p = self.p
        # G-tilde, ordering theta = (th_b[p], b1, th_a[p], b2), gamma = (g0, g1)
        Gth = np.zeros(2 * p + 2)
        Gth[p + 1:2 * p + 1] = -np.sum(wx[:, None] * self.psi(sx) * self.f(sx)[:, None], 0)
        Gth[2 * p + 1] = -np.sum(wx * x * self.f(sx))
        hs = self.dalpha(sx) * self.f(sx) + self.tau(x, sx) * self.fp(sx)
        G_g1 = np.sum(wx * x * hs)
        G_g0_raw = np.sum(wx * hs)
        G_g0_plug = np.sum(wx * self.dalpha(sx) * self.f(sx))
        G_g0_tilde = G_g0_plug + Eeta_ell / self.s2
        return dict(ellX=ellX, elleta=elleta, ellbar=ellbar, q=q, Eeta_ell=Eeta_ell,
                    Gth=Gth, G_g1=G_g1, G_g0_raw=G_g0_raw, G_g0_plug=G_g0_plug,
                    G_g0_tilde=G_g0_tilde, Ell_eta=np.sum(ws * elleta), Upp=self.Upp(ps))

    def grid2(self, nx=601, ns=601):
        x = np.linspace(-7, 7, nx); wx = norm.pdf(x); wx /= wx.sum()
        s = np.linspace(-self.L * 0.8, self.L * 0.8, ns); ws = self.f(s); ws /= ws.sum()
        X, S = np.meshgrid(x, s, indexing="ij")
        W = np.outer(wx, ws)
        return X.ravel(), S.ravel(), W.ravel()

    def design(self, X, S, phi0):
        D = ((self.g0 + self.g1 * X + S) > phi0).astype(float)
        P = self.psi(S)
        z = np.concatenate([P, X[:, None], D[:, None] * P, (D * X)[:, None]], 1)
        mp = self.dpsi(S) @ self.thb + D * (self.dpsi(S) @ self.tha)
        sig2 = self.se ** 2 + D * self.sn ** 2
        Xt = np.stack([np.ones_like(X), X], 1)
        return D, z, mp, sig2, Xt

    def info(self, phi0, X, S, W):
        D, z, mp, sig2, Xt = self.design(X, S, phi0)
        a = W / sig2
        Itt = (z * a[:, None]).T @ z
        Bm = Xt * mp[:, None]
        Itg = -(z * a[:, None]).T @ Bm
        EX2 = np.sum(W * X ** 2)
        Igg = np.diag([1 / self.s2, self.If * EX2]) + (Bm * a[:, None]).T @ Bm
        return np.block([[Itt, Itg], [Itg.T, Igg]])

    def bounds(self, phi0=None):
        phi0 = self.phistar if phi0 is None else phi0
        pc = self.pieces()
        U2 = pc["Upp"] ** 2
        Ex = np.sum(self.wx * pc["ellX"] ** 2)
        Ee = np.sum(self.ws * pc["ellbar"] ** 2)
        X, S, W = self.grid2()
        I = self.info(phi0, X, S, W)
        Gt = np.concatenate([pc["Gth"], [pc["G_g0_tilde"], pc["G_g1"]]])
        Vstar = (Ex + Ee + Gt @ np.linalg.solve(I, Gt)) / U2
        # plug-in (least squares with generated regressors, OLS gamma)
        D, z, mp, sig2, Xt = self.design(X, S, phi0)
        Ezz = (z * W[:, None]).T @ z
        Ezzs = (z * (W * sig2)[:, None]).T @ z
        B = (z * (W * mp)[:, None]).T @ Xt
        EXX = (Xt * W[:, None]).T @ Xt
        Gth = pc["Gth"]
        Gg = np.array([pc["G_g0_plug"], pc["G_g1"]])
        cg = Gg + B.T @ np.linalg.solve(Ezz, Gth)
        IFg = np.linalg.solve(EXX, (Xt * S[:, None]).T).T  # rows: IF of gamma-hat
        ellX2 = -self.tau(X, self.phistar - self.g0 - self.g1 * X) * self.f(self.phistar - self.g0 - self.g1 * X)
        t = self.phistar - S
        g = norm.pdf((t - self.g0) / self.g1) / abs(self.g1)
        elleta2 = -(self.alpha(S) - self.c + self.b2 * (t - self.g0) / self.g1) * g
        lin = ellX2 + elleta2 + IFg @ cg
        Var1 = np.sum(W * lin ** 2) - np.sum(W * lin) ** 2
        v = np.linalg.solve(Ezz, Gth)
        Var2 = v @ Ezzs @ v
        Vcf = (Var1 + Var2) / U2
        VU = np.sum(W * (ellX2 + elleta2) ** 2)
        Vb = np.sum(W * (IFg @ cg) ** 2) + Var2
        Vsplit = 2 * (VU + Vb) / U2
        # level-shift family of the addendum (Remark 9)
        fQ = np.sum(self.wx * self.f(self.phistar - self.g0 - self.g1 * self.xg))
        SQ = np.sum(self.wx * norm.sf((self.phistar - self.g0 - self.g1 * self.xg) / 1.0)) if self.eta_kind == "gauss" else np.nan
        if self.eta_kind != "gauss":
            Sq = lambda s: 1 / (1 + np.exp(s / self.bs))
            SQ = np.sum(self.wx * Sq(self.phistar - self.g0 - self.g1 * self.xg))
        Vsub = fQ ** 2 * (self.se ** 2 + self.sn ** 2) / (U2 * SQ)
        design_free = (Ex + Ee) / U2
        return dict(Vstar=Vstar, Vcf=Vcf, Vsplit=Vsplit, Vsub=Vsub, design_free=design_free,
                    I=I, Gt=Gt, Upp=pc["Upp"])


def check_paths(m, eps=1e-5):
    pc = m.pieces()
    ps = m.phistar
    out = {}
    out["E ell_eta (should be 0)"] = (pc["Ell_eta"], 0.0)
    out["G_g0_raw vs -U''"] = (pc["G_g0_raw"], -pc["Upp"])
    # f_eta path with b(s) = s^2 - 1 adjusted to be orthogonal to 1 and s
    s, ws = m.sg, m.ws
    b = s ** 2 - np.sum(ws * s ** 2)
    b = b - np.sum(ws * b * s) / m.s2 * s
    from numpy import interp
    bf = lambda u: (u ** 2 - np.sum(ws * s ** 2)) - np.sum(ws * (s ** 2 - np.sum(ws * s ** 2)) * s) / m.s2 * u
    d_num = (m.Up(ps, fpert=lambda u: m.f(u) * (1 + eps * bf(u))) - m.Up(ps, fpert=lambda u: m.f(u) * (1 - eps * bf(u)))) / (2 * eps)
    out["f_eta path: dPsi vs E[ell_eta b]"] = (d_num, np.sum(ws * pc["elleta"] * b))
    d_num = (m.Up(ps, g1=m.g1 + eps) - m.Up(ps, g1=m.g1 - eps)) / (2 * eps)
    out["gamma1 path: dPsi vs G_g1"] = (d_num, pc["G_g1"])
    for k in range(m.p):
        e = np.zeros(m.p); e[k] = eps
        d_num = (m.Up(ps, tha=m.tha + e) - m.Up(ps, tha=m.tha - e)) / (2 * eps)
        out[f"theta_alpha[{k}] path"] = (d_num, pc["Gth"][m.p + 1 + k])
    d_num = (m.Up(ps, b2=m.b2 + eps) - m.Up(ps, b2=m.b2 - eps)) / (2 * eps)
    out["beta2 path"] = (d_num, pc["Gth"][2 * m.p + 1])
    # efficient gamma0 path: gamma0 + t, f_eta (1 - t (chi - s/sigma^2))
    def Psi_t(t):
        fp = lambda u: m.f(u) * (1 - t * (m.chi(u) - u / m.s2))
        return m.Up(ps, g0=m.g0 + t, fpert=fp)
    d_num = (Psi_t(eps) - Psi_t(-eps)) / (2 * eps)
    out["efficient gamma0 path: dPsi vs G-tilde_g0"] = (d_num, pc["G_g0_tilde"])
    return out


def simulate(m, n, reps, h, seed=1):
    rng = np.random.default_rng(seed)
    p = m.p
    est = []
    nfail = 0
    for r in range(reps):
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
        tha_h, b2_h = th[p + 1:2 * p + 1], th[2 * p + 1]
        Th = Xt @ gh
        a_i = m.psi(eh) @ tha_h - m.c  # depends on unit i (eta)
        b_j = X * b2_h                # depends on unit j (X)
        A = Th[None, :] + eh[:, None]  # [i, j]
        tauij = a_i[:, None] + b_j[None, :]
        np.fill_diagonal(tauij, 0.0)
        def Up(phi):
            u = (A - phi) / h
            K = np.exp(-0.5 * u ** 2) / (np.sqrt(2 * np.pi) * h)
            return -np.sum(tauij * K) / (n * (n - 1))
        grid = np.linspace(m.phistar - 1.2, m.phistar + 1.2, 13)
        vals = np.array([Up(t) for t in grid])
        idx = np.where((vals[:-1] > 0) & (vals[1:] < 0))[0]
        if len(idx) == 0:
            nfail += 1
            continue
        i = idx[np.argmin(np.abs(0.5 * (grid[idx] + grid[idx + 1]) - m.phistar))]
        phi = brentq(Up, grid[i], grid[i + 1], xtol=1e-8)
        est.append(phi)
    est = np.array(est)
    return est, nfail


if __name__ == "__main__":
    cases = {
        "linear-Gaussian": Model(2, "gauss", (0.2, 1.0), [0.0, 0.5], 0.3, [0.0, 1.0], 0.4, 0.5, 1.0, 0.7),
        "quadratic-Gaussian": Model(3, "gauss", (0.2, 1.0), [0.0, 0.5, 0.3], 0.3, [0.0, 1.0, -0.2], 0.4, 0.5, 1.0, 0.7),
        "linear-logistic": Model(2, "logis", (0.2, 1.0), [0.0, 0.5], 0.3, [0.0, 1.0], 0.4, 0.5, 1.0, 0.7),
        "quadratic-logistic": Model(3, "logis", (0.2, 1.0), [0.0, 0.5, 0.3], 0.3, [0.0, 1.0, -0.2], 0.4, 0.5, 1.0, 0.7),
    }
    do_sim = len(sys.argv) > 1 and sys.argv[1] == "sim"
    for name, m in cases.items():
        print(f"\n=== {name}: phi* = {m.phistar:.5f}, U''(phi*) = {m.Upp(m.phistar):.5f}, I_f = {m.If:.4f}, var(eta) = {m.s2:.4f}")
        for k, (a, b) in check_paths(m).items():
            print(f"  {k:45s} numeric {a: .6f}   formula {b: .6f}")
        bd = m.bounds()
        print(f"  V* = {bd['Vstar']:.4f}  design-free part = {bd['design_free']:.4f}  V_cf = {bd['Vcf']:.4f}  V_split = {bd['Vsplit']:.4f}  V_sub = {bd['Vsub']:.4f}")
        print(f"  ratios: V_cf/V* = {bd['Vcf']/bd['Vstar']:.4f}, V_split/V* = {bd['Vsplit']/bd['Vstar']:.4f}, EG constant (2/ln2) V_split/V* = {2/np.log(2)*bd['Vsplit']/bd['Vstar']:.3f}")
        if do_sim and name == "quadratic-logistic":
            n, reps, h = 1000, 500, 0.15
            est, nfail = simulate(m, n, reps, h, seed=1)
            v = n * np.var(est, ddof=1)
            se = v * np.sqrt(2 / (reps - 1))
            print(f"  MC (n={n}, reps={reps}, h={h}): n*Var(phi-hat) = {v:.4f} (s.e. {se:.4f}); bias*sqrt(n) = {np.sqrt(n)*(est.mean()-m.phistar):.3f}")
            print(f"  failures (no sign change): {nfail} of {reps}; used {len(est)}")
