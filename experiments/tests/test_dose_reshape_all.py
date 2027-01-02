"""Tests of the general schedule reshaping (experiments/scripts/dose_reshape_all.py)."""
import numpy as np

from experiments.methods import dose_schedule as ds
from experiments.scripts import dose_logit as dl
from experiments.scripts import dose_reshape_all as da


def _problem(rng, n=30_000, gap=False):
    x, e = rng.normal(size=n), rng.normal(size=n)
    q = x + e
    a = np.clip(1 / (1 + np.exp(-q)), 0, 1)
    if gap:
        a = np.where(a < 0.4, 0.0, a)                    # nobody between 0 and 0.4
    p = ds.DoseProblem(q, x[:, None], a, rng.normal(size=n) + a, x[:, None], ds.DoseBasis(0.0, 1.0, l=3), a_lo=0.0)
    return p, [(None, e, np.arange(n) % 3 == 2, np.arange(n) % 3 == 1)] * 3


def test_support_excludes_gaps_and_keeps_masses():
    p, fits = _problem(np.random.default_rng(0), gap=True)
    e = np.where(fits[0][2] & (np.abs(fits[0][1]) < 1))[0]
    near = da.neighbours(p, fits, e, 0)
    old = dl._local(p, fits, e, 0)
    at = lambda f, a: f(np.full(len(e), a)).mean()
    assert at(old, 0.03) > 0.9 and at(near, 0.03) == 0 and at(near, 0.2) == 0        # the gap next to the mass at 0
    low = e[fits[0][1][e] < 0]
    assert da.neighbours(p, fits, low, 0)(np.zeros(len(low))).mean() > 0.95           # the mass itself is supported
    assert da.neighbours(p, fits, low, 0)(np.full(len(low), 0.5)).mean() > 0.95


def test_support_agrees_with_the_local_rule_inside_the_data():
    rng = np.random.default_rng(1)
    p, fits = _problem(rng)
    e = np.where(fits[0][2])[0]
    a = rng.uniform(0.05, 0.95, len(e))
    new, old = da.neighbours(p, fits, e, 0)(a), dl._local(p, fits, e, 0)(a)
    assert np.mean(new & ~old) < 0.01 and np.mean(new) > 0.75 * np.mean(old)


def _setting(rng, effect, n=24_000):
    """Outcome = effect(eta) x dose; today's dose = min(score, 1)."""
    x, e = rng.normal(size=n), rng.normal(size=n)
    q = 1.0 + 0.35 * x + 0.35 * e
    a = np.clip(q, 0.1, 1.5)
    y = 0.5 * x + effect(e) * a + rng.normal(0, 0.2, n)
    p = ds.DoseProblem(q, x[:, None], a, y, np.zeros((n, 0)), ds.DoseBasis(0.1, 1.5, l=3), a_lo=0.1)
    return da.Setting(prob=p, label="test", sign=-1, u=q, b0=lambda u: np.clip(u, 0.1, 1.5))


def test_reshaping_finds_a_gain_where_there_is_one():
    """The dose helps low-eta units only: money should move to low scores, at the same spending."""
    S = _setting(np.random.default_rng(2), lambda e: np.where(e < 0, 2.0, 0.0))
    kn = S.knots()
    r = da.one_split(S, [], kn, 0)["same"]
    gain, spend = np.mean([x["other"][0] for x in r]), np.mean([x["other"][1] for x in r])
    h = np.mean([x["h"] for x in r], 0)
    assert gain > 0.05 and abs(spend) < 0.01 and h[len(kn) // 4] > S.b0(kn)[len(kn) // 4]
    assert all(np.all(np.diff(x["h"]) >= -1e-9) for x in r)


def test_no_gain_where_the_effect_is_constant():
    """A constant effect: every curve with the same spending has the same mean outcome."""
    S = _setting(np.random.default_rng(3), lambda e: np.ones_like(e))
    r = da.one_split(S, [], S.knots(), 0)["same"]
    assert abs(np.mean([x["other"][0] for x in r])) < 0.02


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
