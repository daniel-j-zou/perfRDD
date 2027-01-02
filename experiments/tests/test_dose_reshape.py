"""Tests of the budget-neutral monotone curve chooser (experiments/scripts/dose_reshape.py)."""
import itertools

import numpy as np
from sklearn.isotonic import IsotonicRegression

from experiments.scripts import dose_reshape as dr


def _random_problem(rng, S=3, G=4):
    mid = np.sort(rng.uniform(0.3, 0.9, S + 1))          # a band around a nondecreasing curve, as in the real problem
    grid = mid[:, None] * (1 + np.linspace(-0.3, 0.3, G))
    return rng.normal(size=(S, G, G)), rng.uniform(0, 1, (S, G, G)), grid


def _value(M, j):
    return sum(M[s][j[s], j[s + 1]] for s in range(len(M)))


def test_dynamic_program_is_the_exhaustive_minimum():
    rng = np.random.default_rng(0)
    for _ in range(30):
        loss, cost, grid = _random_problem(rng)
        lam = rng.normal()
        banned = np.zeros(grid.shape, bool)
        banned[0, 0] = True
        for mono, ban in ((True, None), (False, None), (True, banned)):
            ok = [j for j in itertools.product(range(4), repeat=4)
                  if (not mono or all(grid[s + 1, j[s + 1]] >= grid[s, j[s]] - 1e-12 for s in range(3)))
                  and (ban is None or not ban[0, j[0]])]
            best = min(_value(loss + lam * cost, j) for j in ok)
            h, j = dr.best_curve(loss, cost, grid, lam, mono, ban)
            assert tuple(j) in ok
            assert abs(_value(loss + lam * cost, j) - best) < 1e-10
            assert np.allclose(h, grid[np.arange(4), j])


def test_quadratic_loss_gives_isotonic_regression():
    """With loss sum_g w_g (s_g - z_g)^2 the nondecreasing minimizer is the weighted isotonic regression of z."""
    rng = np.random.default_rng(1)
    G, g = 9, np.linspace(0, 1, 401)
    for _ in range(5):
        z, w = np.linspace(0.3, 0.7, G) + rng.normal(0, 0.15, G), rng.uniform(0.5, 2, G)
        node = w[:, None] * (g[None, :] - z[:, None]) ** 2
        loss = np.repeat(node[1:, None, :], len(g), axis=1)
        loss[0] = loss[0] + node[0][:, None]
        h, _ = dr.best_curve(loss, np.zeros_like(loss), np.tile(g, (G, 1)), 0.0)
        iso = np.clip(IsotonicRegression().fit(np.arange(G), z, sample_weight=w).predict(np.arange(G)), 0, 1)
        assert np.abs(h - iso).max() < 0.004


def test_chosen_curves_bracket_the_budget():
    rng = np.random.default_rng(2)
    for _ in range(20):
        loss, _, grid = _random_problem(rng, S=4, G=5)
        cost = (grid[:-1, :, None] + grid[1:, None, :]) / 2 / 4 - 0.6 / 4          # mean dose minus today's
        T = np.stack([loss, loss, cost])
        h1, h0, lam = dr.choose(T, np.arange(5.0), grid, 0)
        spend = lambda h: np.mean((h[:-1] + h[1:]) / 2) - 0.6
        assert np.all(np.diff(h1) >= -1e-12) and np.all(np.diff(h0) >= -1e-12)
        assert spend(h1) >= -1e-12 and spend(h0) <= 1e-12


def test_todays_schedule_is_a_curve():
    q = np.sort(np.random.default_rng(3).normal(0, 0.6, 5000))
    q = q[q > np.log(0.2)]
    kn = dr.knots(q)
    assert np.allclose(dr.curve(q, kn, dr.today(kn, 0.1)), dr.today(q, 0.1))
    h = dr.heights(kn, 0.1, 0.2)
    assert np.allclose(h[:, dr.LEVELS // 2], dr.today(kn, 0.1))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
