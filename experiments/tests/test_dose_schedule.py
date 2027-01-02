"""Checks of experiments/methods/dose_schedule.py on the Model 2 design of the dose note.

S ~ U[-0.5, 1], Z ~ U[-1, 1], eta ~ U[-1/4, 1/4], Q = S + eta;
Y = S - 0.5 Z + sin(6 eta) + f(eta, A) + 0.2 A Z + N(0, 0.25^2), f = (1 + 0.5 e) a - 0.4 a^2;
cost c(a) = 0.2 a + a^2, so d*(q) = (0.8 + 0.5 E[eta | Q = q]) / 2.8.
"""
import unittest

import numpy as np

from experiments.methods import dose_schedule as ds
from experiments.scripts import dose_logit as dl
from experiments.scripts import dose_settings_figures as dsf


def draw(n, rng, schedule, score_modifier=0.0):
    S, Z, eta = rng.uniform(-0.5, 1, n), rng.uniform(-1, 1, n), rng.uniform(-0.25, 0.25, n)
    Q = S + eta
    A = schedule(Q)
    f = (1 + 0.5 * eta + score_modifier * S) * A - 0.4 * A ** 2
    Y = S - 0.5 * Z + np.sin(6 * eta) + f + 0.2 * A * Z + 0.25 * rng.standard_normal(n)
    return Q, np.column_stack([S, Z]), A, Y, Z[:, None]


def d_star(q):
    lo, hi = np.maximum(-0.25, q - 1), np.minimum(0.25, q + 0.5)
    return (0.8 + 0.5 * (lo + hi) / 2) / 2.8


class TestDoseSchedule(unittest.TestCase):
    def test_continuous_schedule_recovers_d_star(self):
        rng = np.random.default_rng(1)
        Q, X, A, Y, Z = draw(150_000, rng, lambda q: np.clip(0.5 - q, 0, None))
        prob = ds.DoseProblem(Q, X, A, Y, Z, ds.DoseBasis(0.0, 0.6, l=3), a_lo=0.0)
        est = ds.estimate(prob, n_bins=15, seed=0)
        mid = 0.5 * (est["edges"][:-1] + est["edges"][1:])
        dh = ds.d_hat(est["psi"], est["a_grid"], lambda a: 0.2 * a + a ** 2)
        inner = (mid > -0.5) & (mid < 1.0)
        self.assertLess(np.max(np.abs(dh - d_star(mid))[inner]), 0.06)
        # one-to-one schedule: the score-direction modifier is absorbed by f
        self.assertGreater(ds.modifier_test(prob)["r2_absorbed"], 0.99)

    def test_step_schedule_levels_and_modifier_test(self):
        steps = lambda q: np.select([q < 0.0, q < 0.5], [0.4, 0.2], 0.0)
        levels = np.array([0.2, 0.4])
        rng = np.random.default_rng(2)
        Q, X, A, Y, Z = draw(150_000, rng, steps)
        prob = ds.DoseProblem(Q, X, A, Y, Z, ds.DoseBasis(0.0, 0.4, levels=levels), a_lo=0.0)
        est = ds.estimate(prob, n_bins=10, seed=0)
        mid = 0.5 * (est["edges"][:-1] + est["edges"][1:])
        lo, hi = np.maximum(-0.25, mid - 1), np.minimum(0.25, mid + 0.5)
        m1 = (lo + hi) / 2
        for j, a in enumerate(est["a_grid"]):
            truth = (1 + 0.5 * m1) * a - 0.4 * a ** 2     # E[Z | Q] = 0
            self.assertLess(np.max(np.abs(est["psi"][:, j] - truth)), 0.03)
        t0 = ds.modifier_test(prob)
        self.assertLess(t0["r2_absorbed"], 0.97)
        self.assertLess(abs(t0["coef"]) / t0["se"], 3.5)
        # a modifier along the score direction is detected
        Q, X, A, Y, Z = draw(150_000, np.random.default_rng(3), steps, score_modifier=0.4)
        t1 = ds.modifier_test(ds.DoseProblem(Q, X, A, Y, Z, ds.DoseBasis(0.0, 0.4, levels=levels), a_lo=0.0))
        self.assertGreater(abs(t1["coef"]) / t1["se"], 5)


class TestLogitLink(unittest.TestCase):
    """Binary outcome with the logit of the GLM note (manuscript binary_outcome_vlbw.tex)."""

    def test_logit_coef_matches_sklearn_and_drops_collinear_columns(self):
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(4)
        X = rng.standard_normal((20_000, 5))
        u = -2.0 + X @ np.array([0.5, -1.0, 0.0, 0.3, 0.8])
        Y = (rng.random(len(u)) < 1 / (1 + np.exp(-u))).astype(float)
        D = np.column_stack([np.ones(len(Y)), X])
        sk = LogisticRegression(penalty=None, fit_intercept=False, tol=1e-10, max_iter=5000).fit(D, Y)
        coef, info = ds.logit_coef(D.copy(), Y)
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(coef, sk.coef_[0], atol=1e-4)
        # a duplicated column, its complement and an empty column leave the fitted index unchanged
        g = (X[:, 0] > 0).astype(float)
        D1 = np.column_stack([D, g])
        D2 = np.column_stack([D, g, 1 - g, np.zeros(len(Y))])
        c1, _ = ds.logit_coef(D1.copy(), Y)
        c2, i2 = ds.logit_coef(D2.copy(), Y)
        self.assertEqual(i2["rank"], D1.shape[1])
        self.assertEqual(c2[-1], 0.0)
        np.testing.assert_allclose(D1 @ c1, D2 @ c2, atol=1e-5)

    def test_both_effects_recovered(self):
        rng = np.random.default_rng(5)
        n = 240_000
        S, Z, eta = rng.uniform(-0.5, 1, n), rng.uniform(-1, 1, n), rng.uniform(-0.25, 0.25, n)
        Q = S + eta
        A = np.clip(0.5 - Q, 0, None)
        base = 1.5 + 1.5 * S - 0.5 * Z + np.sin(6 * eta)
        g = lambda a: 3.0 * ((1 + 0.5 * eta) * a - 0.4 * a ** 2) + 0.6 * a * Z
        F = lambda v: 1 / (1 + np.exp(-v))
        Y = (rng.random(n) < F(base + g(A))).astype(float)
        X = np.column_stack([S, Z])
        prob = ds.DoseProblem(Q, X, A, Y, Z[:, None], ds.DoseBasis(0.0, 0.6, l=3), a_lo=0.0)
        fold = ds.make_folds(n, 0)
        m = prob.in_range
        got, lin = [], []
        for r0, r1, r2 in ds.ROTATIONS:
            _, eh, _ = ds.first_stage(Q, X, fold == r0)
            fit = ds.outcome_fit(prob, eh, fold == r1, 8, 4, link="logit")
            self.assertTrue(fit.info["converged"])
            e = (fold == r2) & m & (A > 0.1)
            dp, dl = ds.effect(fit, eh[e], X[e], Z[e][:, None], 0.5 * A[e], A[e], 0.0)
            ti = base[e] + g(A)[e]
            tn = base[e] + (3.0 * ((1 + 0.5 * eta) * 0.5 * A - 0.4 * 0.25 * A ** 2) + 0.3 * A * Z)[e]
            got.append((dp.mean() - (F(tn) - F(ti)).mean(), dl.mean() - (tn - ti).mean()))
            lin.append((abs((F(tn) - F(ti)).mean()), abs((tn - ti).mean())))
        bias, size = np.abs(np.mean(got, 0)), np.mean(lin, 0)
        self.assertLess(bias[0], 0.12 * size[0])
        self.assertLess(bias[1], 0.12 * size[1])

    def test_near_collinear_column_is_kept(self):
        # a column that differs from another by 1e-6 of its size but carries a real effect
        rng = np.random.default_rng(7)
        x, e = rng.standard_normal(30_000), rng.standard_normal(30_000)
        u = 0.3 * x + 1.0 * e
        Y = (rng.random(len(u)) < 1 / (1 + np.exp(-u))).astype(float)
        D = np.column_stack([np.ones(len(Y)), x, x + 1e-6 * e])
        coef, info = ds.logit_coef(D.copy(), Y)
        ref, _ = ds.logit_coef(np.column_stack([np.ones(len(Y)), x, e]), Y)
        self.assertEqual(info["rank"], 3)
        self.assertAlmostEqual(coef[2] * 1e-6, ref[2], places=3)

    def test_separated_fit_is_flagged(self):
        rng = np.random.default_rng(8)
        x, g = rng.standard_normal(20_000), (rng.random(20_000) < 0.1).astype(float)
        Y = (rng.random(len(x)) < 1 / (1 + np.exp(-(x - 1)))).astype(float)
        Y[g == 1] = 0.0                                    # a category without events
        D = np.column_stack([np.ones(len(Y)), x, g])
        coef, info = ds.logit_coef(D.copy(), Y)
        ref, ok = ds.logit_coef(D[g == 0][:, :2].copy(), Y[g == 0])
        self.assertTrue(info["separated"] and info["converged"])
        self.assertFalse(ok["separated"])
        self.assertLess(coef[2], -10)
        np.testing.assert_allclose(coef[:2], ref, atol=1e-4)

    def test_identity_link_returns_the_gain_on_both_scales(self):
        rng = np.random.default_rng(6)
        Q, X, A, Y, Z = draw(20_000, rng, lambda q: np.clip(0.5 - q, 0, None))
        prob = ds.DoseProblem(Q, X, A, Y, Z, ds.DoseBasis(0.0, 0.6, l=3), a_lo=0.0)
        _, eh, _ = ds.first_stage(Q, X, np.ones(len(Q), bool))
        fit = ds.outcome_fit(prob, eh, np.ones(len(Q), bool), 6, 3)
        a, b = ds.effect(fit, eh, X, Z, 0.5 * A, A, 0.0)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a, ds.gain(fit, eh, Z, 0.5 * A, 0.0) - ds.gain(fit, eh, Z, A, 0.0))


class TestDoseLogitScript(unittest.TestCase):
    """experiments/scripts/dose_logit.py on a design where events are missing at high doses."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9)
        n = 90_000
        S, Z, eta = rng.uniform(-0.5, 1, n), rng.uniform(-1, 1, n), rng.uniform(-0.25, 0.25, n)
        Q = S + eta
        cls.A = A = np.clip(0.5 - Q, 0, 0.6)
        u = lambda a: -1.0 + 1.5 * S - 0.5 * Z + np.sin(6 * eta) + (2.0 + eta) * a
        cls.F = F = lambda v: 1 / (1 + np.exp(-v))
        cls.p = lambda self, a: np.where(a > 0.45, 0.0, F(u(a)))
        Y = (rng.random(n) < np.where(A > 0.45, 0.0, F(u(A)))).astype(float)
        cls.prob = ds.DoseProblem(Q, np.column_stack([S, Z]), A, Y, Z[:, None], ds.DoseBasis(0.0, 0.6, l=3), a_lo=0.0)
        cls.lin, _, _ = dsf.fits_for(cls.prob, np.arange(n))
        cls.log, _, _ = dsf.fits_for(cls.prob, np.arange(n), link="logit")
        cls.fn = staticmethod(lambda th, i: th * A[i])

    def test_linear_numbers_are_those_of_the_linear_figures(self):
        th = np.array([0.0, 0.5, 1.0])
        U, sup = dl.utilities(self.prob, self.lin, self.log, None, self.fn, th)
        vals, sup0, _ = dsf.utility(self.prob, self.lin, self.fn, th)
        np.testing.assert_allclose(U["lpm"], vals, atol=1e-12)
        np.testing.assert_allclose(sup, sup0)
        for s in dl.RECORDED:
            np.testing.assert_allclose(U[s][:, 2], 0.0, atol=1e-12)

    def test_probability_scale_survives_missing_events(self):
        for rule in (dl._cells, dl._local):
            U, _ = dl.utilities(self.prob, self.lin, self.log, None, self.fn, np.array([0.5]), support=rule)
            truth = []
            for r in range(3):
                _, eta, ev, _ = self.lin[r]
                e = np.where(ev & self.prob.in_range)[0]
                ok = rule(self.prob, self.lin, e, r)
                ok = ok(0.5 * self.A[e]) & ok(self.A[e])
                truth.append((self.p(0.5 * self.A) - self.p(self.A))[e][ok].mean())
            self.assertLess(abs(U["prob"].mean() - np.mean(truth)), 0.01)
            self.assertGreater(U["share_beyond_5"].mean(), 0.01)
            self.assertLessEqual(np.abs(U["logodds_cap5"]).max(), 5.0)

    def test_budget_rule_keeps_predicted_spending(self):
        x = np.exp(self.prob.Q)
        A = np.clip(x, 0.0, 1.0)
        rng = np.random.default_rng(10)
        weeks = 10 + 5 * A + rng.standard_normal(len(A))
        prob = ds.DoseProblem(self.prob.Q, self.prob.X, A, self.prob.Y, self.prob.Z,
                              ds.DoseBasis(1.0, 1.0, l=3, a_lo=float(A.min())), a_lo=float(A.min()))
        t = dl.budget_rates(prob, dict(weeks=weeks, x=x, kappas=np.array([0.9, 0.97, 1.0])), np.arange(len(A)), 0)
        np.testing.assert_allclose(t[:, 2], 1.0, atol=1e-3)     # today's cap needs today's rate
        self.assertTrue((t[:, 1] > 1.01).all())                 # a lower cap leaves room for a higher rate
        self.assertTrue(np.isnan(t[:, 0]).all())                # a 0.9 cap cannot spend today's budget at any rate


if __name__ == "__main__":
    unittest.main()
