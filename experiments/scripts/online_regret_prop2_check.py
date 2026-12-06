"""Check Proposition 2 of manuscript online_regret_upper.tex against the formulas of online_regret_sharp.tex.

Proposition 2 (linear basis psi(s) = (1, s)):
    U''(phi*)^2 {V_cf - V*} = (sigma_eta^2 - 1/I_eta) H_X' Sigma_X^{-1} H_X
                              + G_theta' {A^{-1} Omega A^{-1} - W_sigma^{-1}} G_theta,
    H_X = E{X tau(X, phi* - T) f_eta'(phi* - T)}.
The second term is zero when the error variances are constant within each treatment group,
as in the designs of Section 4 of the sharp note. This script evaluates H_X and both terms by
quadrature, and compares them with V_cf - V* computed directly from the formulas in
online_regret_sharp_numerics.py (Model.bounds), at two grid resolutions.

Question it answers: the sharp note's table reports V_cf/V* = 1.0000 for "linear, logistic eta";
is that consistent with the strictly positive first term for non-Gaussian eta?
Deterministic quadrature only; no simulation.
"""
import numpy as np
from online_regret_sharp_numerics import Model


def with_grid(m, nx, ns):
    """Return Model.bounds() evaluated on an nx-by-ns grid for the (X, eta) expectations."""
    orig = m.grid2
    m.grid2 = lambda nx_=nx, ns_=ns: orig(nx_, ns_)
    try:
        return m.bounds()
    finally:
        m.grid2 = orig


def prop2_terms(m, nx, ns):
    ps = m.phistar
    # H_X by one-dimensional quadrature over X ~ N(0, 1) on the model's fine grid
    x, wx = m.xg, m.wx
    sx = ps - m.g0 - m.g1 * x
    HX = np.sum(wx * x * m.tau(x, sx) * m.fp(sx))
    SigX = np.sum(wx * x ** 2)
    first = (m.s2 - 1 / m.If) * HX ** 2 / SigX
    # second term on the two-dimensional grid at phi0 = phi*
    X, S, W = m.grid2(nx, ns)
    D, z, mp, sig2, Xt = m.design(X, S, ps)
    A = (z * W[:, None]).T @ z
    Om = (z * (W * sig2)[:, None]).T @ z
    Ws = (z * (W / sig2)[:, None]).T @ z
    Gth = m.pieces()["Gth"]
    Ai = np.linalg.inv(A)
    second = Gth @ (Ai @ Om @ Ai - np.linalg.inv(Ws)) @ Gth
    return dict(HX=HX, SigX=SigX, factor=m.s2 - 1 / m.If, first=first, second=second)


if __name__ == "__main__":
    cases = {
        "linear-Gaussian": Model(2, "gauss", (0.2, 1.0), [0.0, 0.5], 0.3, [0.0, 1.0], 0.4, 0.5, 1.0, 0.7),
        "linear-logistic": Model(2, "logis", (0.2, 1.0), [0.0, 0.5], 0.3, [0.0, 1.0], 0.4, 0.5, 1.0, 0.7),
    }
    for name, m in cases.items():
        U2 = m.Upp(m.phistar) ** 2
        print(f"\n=== {name}: phi* = {m.phistar:.6f}, U''(phi*) = {m.Upp(m.phistar):.6f}, "
              f"var(eta) = {m.s2:.6f}, I_eta = {m.If:.6f} (pi^2/9 = {np.pi**2/9:.6f})")
        for nx, ns in [(601, 601), (1201, 1201)]:
            bd = with_grid(m, nx, ns)
            t = prop2_terms(m, nx, ns)
            direct = U2 * (bd["Vcf"] - bd["Vstar"])
            formula = t["first"] + t["second"]
            print(f"  grid {nx}x{ns}: V* = {bd['Vstar']:.6f}, V_cf = {bd['Vcf']:.6f}, "
                  f"V_cf/V* - 1 = {bd['Vcf']/bd['Vstar']-1:.3e}")
            print(f"    H_X = {t['HX']:.6e}, factor sigma^2 - 1/I = {t['factor']:.6f}, "
                  f"first term = {t['first']:.6e}, second term = {t['second']:.3e}")
            print(f"    U''^2 (V_cf - V*): direct = {direct:.6e}, Proposition 2 = {formula:.6e}; "
                  f"predicted V_cf/V* - 1 = {formula/U2/bd['Vstar']:.3e}")
