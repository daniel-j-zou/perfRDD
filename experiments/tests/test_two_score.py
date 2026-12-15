import unittest

import numpy as np

from scipy.special import expit

from experiments.methods.two_score import (
    Pairs, ProductPairs, Rule, TwoScoreProblem, estimate, logit_factors, logit_fit, prob_in_rule)


def _pairs(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    T = rng.standard_normal((n, 2)) @ np.array([[1.0, 0.3], [0.0, 0.9]])
    I = (np.abs(e[:, 0] + e[:, 1]) < 2.5).astype(float)
    u = I * (0.5 * e[:, 0] + 0.3 * e[:, 1] - 0.2)
    x = 0.4 * rng.standard_normal(n)
    return Pairs(e=e, u=u, I=I, T=T, x=x, n_u=n, n_x=n)


class TwoScoreTest(unittest.TestCase):
    def test_binned_surfaces_match_the_exact_pairwise_value(self):
        pr = _pairs()
        from scipy.interpolate import RegularGridInterpolator as R
        (n0, n1), S = pr.surface2()
        both = R((n0, n1), S)
        either = R((n0, n1), S[:, :1] + S[:1, :] - S)
        for phi in [(0.0, 0.0), (-1.0, 0.7), (1.2, -0.4)]:
            self.assertAlmostEqual(float(both([phi])[0]), pr.value(Rule("both", phi)), delta=2e-4)
            self.assertAlmostEqual(float(either([phi])[0]), pr.value(Rule("either", phi)), delta=2e-4)
        for lam, phi in [(0.5, 0.2), (0.2, -0.5)]:
            x, Sc = pr.curve1(lam)
            self.assertAlmostEqual(float(np.interp(phi, x, Sc)),
                                   pr.value(Rule("halfplane", (lam, phi))), delta=2e-4)
            # a per-unit rule with constant weight and cutoff is the same half-plane
            n = len(pr.T)
            unit = Rule("unit_halfplane", (lam, phi), unit=(np.full(n, lam), np.full(n, phi)))
            self.assertAlmostEqual(pr.value(unit), pr.value(Rule("halfplane", (lam, phi))), places=12)

    def test_prob_in_rule_matches_brute_force(self):
        rng = np.random.default_rng(1)
        T = rng.standard_normal((4000, 2))
        e = rng.standard_normal((50, 2))
        unit = (rng.uniform(0.1, 0.9, len(T)), rng.normal(0.2, 0.3, len(T)))
        for rule in (Rule("halfplane", (0.3, 0.2)), Rule("both", (0.1, -0.2)),
                     Rule("either", (0.5, 0.4)), Rule("unit_halfplane", (0.5, 0.2), unit=unit)):
            brute = np.array([rule.treat_adj(T + ei).mean() for ei in e])
            self.assertLess(np.max(np.abs(prob_in_rule(rule, e, T) - brute)), 0.01)

    def test_estimate_recovers_the_population_optimum(self):
        # 'symmetric' design of two_score_population.py: best both-cutoffs rule (-0.496, -0.496)
        from experiments.scripts.two_score_sim import generate
        pop, X, eta, T, Q, Y = generate("symmetric", 32000, 11)
        d = pop.d
        prob = TwoScoreProblem(Q=Q, X=X, Y=Y, deployed=Rule("both", tuple(d.phi0)),
                               cost=d.cost, eps=d.eps)
        r = estimate(prob, {"both": {"kind": "both", "box": ((-3, 3), (-3, 3))}}, seed=3)
        self.assertEqual(r["both"]["edge_rotations"], 0)
        np.testing.assert_allclose(r["both"]["theta"], [-0.496, -0.496], atol=0.35)

    def test_product_pairs_reduce_to_pairs(self):
        pr = _pairs()
        pp = ProductPairs(e=pr.e, L=np.column_stack([pr.u, pr.I]), I=pr.I, T=pr.T,
                          R=np.column_stack([np.ones(pr.n_x), pr.x]), n_u=pr.n_u, n_x=pr.n_x)
        for rule in (Rule("halfplane", (0.4, 0.3)), Rule("both", (0.1, -0.2)),
                     Rule("either", (0.5, 0.4))):
            self.assertAlmostEqual(pp.value(rule), pr.value(rule), places=12)
        (a0, a1), S = pr.surface2()
        (b0, b1), S2 = pp.surface2()
        np.testing.assert_allclose(b0, a0)
        np.testing.assert_allclose(S2, S, atol=1e-10)
        x, C = pr.curve1(0.3)
        x2, C2 = pp.curve1(0.3)
        np.testing.assert_allclose(x2, x)
        np.testing.assert_allclose(C2, C, atol=1e-10)

    def test_logit_fit_factors_and_utility(self):
        # a logit in each arm, linear in eta and x: the fit recovers the probabilities, the
        # factors reproduce the effect at every pair, and the grid matches brute force
        rng = np.random.default_rng(5)
        n = 40000
        e, X = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
        D = (rng.random(n) < 0.5).astype(float)
        a0, a1 = -0.5 + 0.6 * e[:, 0], 0.3 + 0.2 * e[:, 0] + 0.5 * e[:, 1]
        v0, v1 = X @ [0.5, -0.3], X @ [0.2, 0.4]
        Y = (rng.random(n) < expit(np.where(D == 1, a1 + v1, a0 + v0))).astype(float)
        fit = logit_fit(e, X, D, Y, pen="cv")
        inner = np.abs(e).max(1) < 1.5
        err = fit.effect(e, X) - (expit(a1 + v1) - expit(a0 + v0))
        self.assertLess(np.sqrt(np.mean(err[inner] ** 2)), 0.02)
        eu, T, Xj = e[:400], 0.8 * rng.standard_normal((500, 2)), X[400:900]
        L, R = logit_factors(fit, eu, Xj)
        full = np.array([fit.effect(np.repeat(eu[i:i + 1], 500, 0), Xj) for i in range(400)])
        np.testing.assert_allclose(L @ R.T, full, atol=1e-7)
        cost = 0.05
        pp = ProductPairs(e=eu, L=L, I=np.ones(400), T=T, R=R, n_u=400, n_x=500).with_cost(cost)
        for lam, phi in [(0.5, 0.2), (0.8, -0.4)]:
            Z = T[None] + eu[:, None]
            brute = float(np.mean((full - cost) * (lam * Z[..., 0] + (1 - lam) * Z[..., 1] >= phi)))
            self.assertAlmostEqual(pp.value(Rule("halfplane", (lam, phi))), brute, places=7)
            x, S = pp.curve1(lam)
            self.assertAlmostEqual(float(np.interp(phi, x, S)), brute, delta=1e-3)

    def test_logit_link_needs_a_binary_outcome(self):
        with self.assertRaises(ValueError):
            TwoScoreProblem(Q=np.zeros((3, 2)), X=np.zeros((3, 1)), Y=np.array([0.0, 0.5, 1.0]),
                            deployed=Rule("both", (0.0, 0.0)), link="logit")


if __name__ == "__main__":
    unittest.main()
