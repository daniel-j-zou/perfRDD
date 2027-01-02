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


def test_budget_search_is_the_exhaustive_minimum():
    """Best loss among the nondecreasing curves that meet the budget, up to the width of the budget."""
    rng = np.random.default_rng(2)
    width, found = 0.01, 0
    for t in range(40):
        loss, cost, grid = _random_problem(rng)
        budget = rng.uniform(1.0, 2.0)
        mono = t % 2 == 0
        banned = np.zeros(grid.shape, bool)
        banned[0, 0] = t % 4 < 2
        curves = [(j, _value(loss, j), _value(cost, j)) for j in itertools.product(range(4), repeat=4)
                  if (not mono or all(grid[s + 1, j[s + 1]] >= grid[s, j[s]] - 1e-12 for s in range(3))) and not banned[0, j[0]]]
        inside = [v for _, v, c in curves if abs(c - budget) <= width]
        h = dr.choose(loss, cost, grid, budget, width / 50, mono, banned)
        exact = [v for _, v, c in curves if abs(c - budget) <= width / 50]
        assert (h is None) == (not exact)
        h = dr.choose(loss, cost, grid, budget, width, mono, banned)
        if h is None:
            continue
        found += 1
        j = [int(np.argmin(np.abs(g - a))) for g, a in zip(grid, h)]
        assert abs(_value(cost, j) - budget) <= width + 1e-12 and not (mono and np.any(np.diff(h) < -1e-12)) and not banned[0, j[0]]
        assert min(inside) - 1e-12 <= _value(loss, j)
        if len(inside) == 1:
            assert abs(_value(loss, j) - inside[0]) < 1e-12
    assert found > 10


def test_budget_search_finds_known_optimum():
    """Loss sum_g (s_g - z_g)^2 with the mean of s fixed: isotonic regression of z shifted by a constant."""
    rng = np.random.default_rng(5)
    G, g = 7, np.linspace(0, 1, 101)
    for _ in range(5):
        z = np.linspace(0.35, 0.65, G) + rng.normal(0, 0.08, G)
        node, pay = (g[None, :] - z[:, None]) ** 2, np.tile(g / G, (G, 1))
        loss, cost = (np.repeat(m[1:, None, :], len(g), axis=1) for m in (node, pay))
        loss[0], cost[0] = loss[0] + node[0][:, None], cost[0] + pay[0][:, None]
        h = dr.choose(loss, cost, np.tile(g, (G, 1)), z.mean() + 0.05, 0.001)
        iso = IsotonicRegression().fit(np.arange(G), z).predict(np.arange(G)) + 0.05
        assert abs(h.mean() - iso.mean()) <= 0.0011 and ((h - z) ** 2).sum() <= ((iso - z) ** 2).sum() + 0.002
        assert np.abs(h - iso).max() < 0.04


def test_todays_schedule_is_a_curve():
    q = np.sort(np.random.default_rng(3).normal(0, 0.6, 5000))
    q = q[q > np.log(0.2)]
    kn = dr.knots(q)
    assert np.allclose(dr.curve(q, kn, dr.today(kn, 0.1)), dr.today(q, 0.1))
    h = dr.heights(kn, 0.1, 0.2)
    assert np.allclose(h[:, dr.LEVELS // 2], dr.today(kn, 0.1))


def test_without_a_band_curves_stay_within_the_data():
    """No band: today's heights are in the grid and always allowed; other pairs need MIN_SUPPORT."""
    rng = np.random.default_rng(4)
    kn = np.log(np.array([0.3, 0.5, 0.8, 1.0, 1.5]))
    grid = dr.heights(kn, 0.2, np.inf)
    s0 = dr.today(kn, 0.2)
    j0 = [int(np.argmin(np.abs(g - a))) for g, a in zip(grid, s0)]
    assert np.allclose(grid[np.arange(5), j0], s0) and np.all(np.diff(grid, axis=1) >= 0)
    G = grid.shape[1]
    mean = (grid[:-1, :, None] + grid[1:, None, :]) / 2
    for _ in range(10):
        cost = (mean - (s0[:-1] + s0[1:])[:, None, None] / 2) / 4
        T = np.stack([rng.normal(size=(4, G, G)), rng.normal(size=(4, G, G)), cost, rng.uniform(0.6, 1, (4, G, G))])
        W = dr.within_data(T, kn, grid, 0.2)
        for h in [dr.choose(W[0], W[2], grid, 0.0, 0.002)]:
            j = [int(np.argmin(np.abs(g - a))) for g, a in zip(grid, h)]
            assert np.all(np.diff(h) >= -1e-12)
            assert all(T[3, s, j[s], j[s + 1]] >= dr.MIN_SUPPORT or (j[s], j[s + 1]) == (j0[s], j0[s + 1]) for s in range(4))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
