"""False-line test script: with full arms it is the existing estimator, and it finds no effect where none is."""
import unittest

import numpy as np
from scipy.special import expit

from experiments.methods import two_score as S
from experiments.scripts import false_line_test as F


def sample(n, seed, jump):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 3))
    Q = 500 + 60 * X[:, :1] + 25 * X[:, 1:2] + 70 * r.normal(size=(n, 1)) + 50 * r.normal(size=(n, 2))
    avg = Q.mean(1)
    p = expit(0.004 * (avg - 500) + 0.3 * X[:, 2] + jump * (avg >= 500))
    return Q, X, (r.random(n) < p).astype(float)


class FalseLine(unittest.TestCase):
    def test_full_arms_match_two_score(self):
        Q, X, Y = sample(8000, 0, 0.5)
        folds = S.make_folds(len(Y), 3)[0]
        r = F.chile_rotation(Q, X, Y, folds, 500, -np.inf, np.inf)
        prob = S.TwoScoreProblem(Q=Q, X=X, Y=Y, deployed=S.Rule("halfplane", (0.5, 500.0)), link="logit")
        pairs = S.rotation_pairs(prob, folds)[0]
        x, U = pairs.curve1(0.5)
        np.testing.assert_allclose(r["V"], np.interp(r["lines"], x, U), atol=1e-10)

    def test_no_effect_inside_an_arm(self):
        """A real jump at 500, a false line at 560 inside [500, inf): the effect there is about zero."""
        Q, X, Y = sample(60000, 1, 1.0)
        near = [F.chile_rotation(Q, X, Y, f, 560, 500, np.inf)["near"] for f in S.make_folds(len(Y), 2)]
        self.assertLess(abs(np.mean(near)), 0.03)
        real = [F.chile_rotation(Q, X, Y, f, 500, -np.inf, np.inf)["near"] for f in S.make_folds(len(Y), 2)]
        self.assertGreater(np.mean(real), 0.15)

    def test_best_flags_the_ends(self):
        lines = np.arange(5.0)
        out = F.best(lines, np.array([0, 2, 3, 2, 0.0]), np.array([4, 3, 2, 1, 0.0]), (0.0, 5.0))
        self.assertEqual(out["0.0"], [2.0, False])
        self.assertEqual(out["5.0"], [4.0, True])


if __name__ == "__main__":
    unittest.main()
