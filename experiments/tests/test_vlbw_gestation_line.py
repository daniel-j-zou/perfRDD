import unittest

import numpy as np
from scipy.special import expit

from experiments.scripts import vlbw_gestation_line as L


def _births(n, seed=0):
    rng = np.random.default_rng(seed)
    G = np.clip(np.round(rng.normal(32, 3, n)), 20, 42)
    x = rng.standard_normal(n)
    Z = np.column_stack([(G - 32) / 3, ((G - 32) / 3) ** 2 - 1, x])
    T = -1600 - 60 * (G - 32) + 40 * x
    e = rng.normal(0, 150, n)
    w = -(T + e)
    D = (w < L.LINE0).astype(float)
    g = (G - L.G0) / 4
    a0 = 2.2 - e / 300 + 0.5 * g + 0.2 * x
    p = expit(a0 + D * (0.6 + 0.4 * g))
    return G, Z, T, e, D, (rng.random(n) < p).astype(float)


class GestationLineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.G, cls.Z, cls.T, cls.e, cls.D, cls.Y = _births(6000)
        cls.fits = {m: L.fit_arms(cls.e, cls.Z, cls.G, cls.D, cls.Y, (-350.0, 350.0), m, 3)
                    for m in L.MODELS}

    def test_surfaces_match_the_brute_force_pairwise_average(self):
        n, win = 400, (-250.0, 250.0)
        e, T, Z, G = self.e[:n], self.T[n:2 * n], self.Z[n:2 * n], self.G[n:2 * n]
        lines = np.arange(1200.0, 1801.0, 100.0)
        inside = (e >= win[0]) & (e <= win[1])
        for m, fit in self.fits.items():
            for within in (False, True):
                Ge = self.G[:n] if within else None
                Vg, Ng = L.surfaces(fit, e, win, T, Z, G, n, Ge, lines=lines, width=0.5)
                Vb, Nb = np.zeros_like(Vg), np.zeros_like(Ng)
                for i in np.flatnonzero(inside):
                    ei = np.full(n, e[i])
                    eff = fit.prob(ei, Z, G, 1) - fit.prob(ei, Z, G, 0)
                    wt = np.full(n, 1.0 / n)
                    if within:
                        wt = (G == self.G[i]) / np.sum(self.G[:n] == self.G[i])
                    for k, line in enumerate(lines):
                        treat = -(T + e[i]) < line
                        np.add.at(Vb[:, k], (G - L.WEEKS[0]).astype(int), wt * eff * treat / n)
                        np.add.at(Nb[:, k], (G - L.WEEKS[0]).astype(int), wt * treat / n)
                np.testing.assert_allclose(Ng.sum(0), Nb.sum(0), atol=1.5e-3)
                np.testing.assert_allclose(Vg.sum(0), Vb.sum(0), atol=2e-4)
                np.testing.assert_allclose(Vg, Vb, atol=2e-4)

    def test_rules_are_read_off_the_surfaces(self):
        # effect 3 - (line - 1500) / 100 - slope term: the best line per week is known
        W, best = L.WEEKS, 1500 + 20 * (L.WEEKS - 32)
        n = np.ones((len(W), len(L.LINES))) * 0.01
        N = np.cumsum(n, 1)
        mids = L.LINES
        V = np.cumsum(n * (best[:, None] - mids[None, :] + 2.5) / 1000, 1)
        r = L.optimize(V, N, 0.0)
        self.assertEqual(r["tilt_b"], 20.0)
        self.assertEqual(r["tilt_a"], 1500.0)
        self.assertEqual(L.tilted_index(1500.0, 0.0).tolist(), [L.I0] * len(W))
        s = L.same_number(V, N)
        self.assertAlmostEqual(s["band_treated"], 1.0, delta=0.02)
        self.assertGreater(s["tilt_gain"], 0)

    def test_outcome_models_recover_the_effect(self):
        G, Z, T, e, D, Y = _births(200_000, 1)
        g = (G - L.G0) / 4
        a0 = 2.2 - e / 300 + 0.5 * g + 0.2 * Z[:, 2]
        true = expit(a0 + 0.6 + 0.4 * g) - expit(a0)
        near = (np.abs(e) < 150) & (np.abs(G - 32) <= 3)
        for m in L.MODELS:
            f = L.fit_arms(e, Z, G, D, Y, (-350.0, 350.0), m, 3)
            d = f.prob(e, Z, G, 1) - f.prob(e, Z, G, 0)
            self.assertLess(abs(float(np.mean((d - true)[near]))), 0.01)


if __name__ == "__main__":
    unittest.main()
