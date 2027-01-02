"""The best dose curve under today's budget, for the dose tests of the data page.

Author, 2027-01-01: the goal is "a reasonable dose schedule curve that improves on the current, where its not
just reduction or increase across the board", and "we need monotonicity". This is the problem of
``dose_reshape.py`` (UI benefits) for any dose source of the page:

    maximize E{Y(s(Q))}  subject to  E{w s(Q)} = today's,  s monotone in the direction of today's schedule,

over curves s of the score. w = 1 (the average dose stays what it is, every unit counted once), or the number
of units of time the dose is paid, which may respond to the dose (weeks of benefits). Doses stay inside the
data: a piece of a curve is allowed if 90% of its units have neighbours in the data at the new dose, by the
local rule of ``dose_logit`` (25 fitted units within 0.25 sd of eta and 5% of the dose range). With ``band``, a dose
may also move by at most that share of today's.

Curves. A continuous dose: linear between knots at quantiles of the score and at the kinks of the schedule. A
dose with a few levels: one level per score group, all monotone assignments tried.

Today. Where today's dose also depends on other things than the score (year, state, family size), both curves
give everyone at one score one dose, and the best curve is compared with today's average curve, so that the
comparison is about the shape alone. The comparison with everyone's actual dose is recorded beside it.

Value. A curve is chosen on one random half of the units and evaluated with the fits and units of the other
half, both ways, over several halvings. The page shows the average of these curves, which is monotone too, so that the
curve and its value belong together. This guards against noise, not against a wrong model.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

KNOTS = 13                  # for a continuous dose, kinks included
HEIGHTS = 41                # doses a curve may take at a knot
LATTICE = 81                # doses at which each unit's response is computed; linear in between
CELLS = 8                   # cells per piece of the curve when the pieces are tabulated
MIN_SUPPORT = 0.9
LOCAL = dict(m=25, eta_sd=0.25, dose_range=0.05)            # the rule of dose_logit._local
MOVED = 0.005               # a dose counts as changed beyond this share of the dose range
NEAR_BUDGET = 0.01          # a dose with levels: spending this close to today's, as a share of it or of the dose range
UNITS = 20_000              # evaluated units per rotation, at most


# ------------------------------------------------------------------ curves

def knots(q, kinks=(), size=KNOTS):
    """Quantiles of the score between the kinks, each stretch with its share of the knots (``dose_reshape.knots``
    for one kink)."""
    lo, hi = float(q.min()), float(q.max())
    marks = [lo, *sorted(k for k in kinks if lo < k < hi), hi]
    out = [lo]
    for j, (a, b) in enumerate(zip(marks[:-1], marks[1:])):
        part = q[(q >= a) & ((q < b) if j < len(marks) - 2 else (q <= b))]
        m = max(1, int(round((size - 1) * len(part) / len(q))))
        if len(part):
            out += list(np.quantile(part, np.linspace(0, 1, m + 1)[1:-1]))
        out.append(b)
    return np.unique(out)


class Shape:
    """The family of curves of one source and today's average curve in it.

    ``x`` is the score on the scale on which a curve is linear; ``sign`` is +1 when today's dose rises with
    the score. ``steps``: the doses allowed, for a dose with levels (None for a continuous one)."""

    def __init__(self, q, A, prob, kinks=(), scale=None, levels=None, groups=None, band=None):
        from scipy.stats import rankdata
        from sklearn.isotonic import IsotonicRegression
        self.scale = scale or (lambda v: v)
        self.lo, self.hi = float(prob.a_lo), float(prob.basis.a_bar)
        self.band, self.steps = band, None
        self.sign = 1.0 if np.corrcoef(rankdata(q), rankdata(A))[0, 1] >= 0 else -1.0
        if levels is None:
            self.kn = knots(q, kinks)
            self.x = self.scale(self.kn)
            H = self.hats(q)
            h = np.linalg.lstsq(H, A, rcond=None)[0]
            self.today = np.clip(IsotonicRegression(increasing=self.sign > 0).fit_transform(np.arange(len(h)), np.clip(h, self.lo, self.hi),
                                                                                            sample_weight=np.maximum(H.sum(0), 1e-9)), self.lo, self.hi)
            self.lattice = np.linspace(self.lo, self.hi, LATTICE)
        else:
            self.steps = self.lattice = np.unique(np.r_[levels, prob.basis.a_ref])
            self.kn = np.asarray(groups, float)
            g = self.group(q)
            near = np.abs(A[:, None] - self.steps[None]).argmin(1)
            count = np.zeros((len(self.kn) - 1, len(self.steps)))
            np.add.at(count, (g, near), 1.0)
            mean = count @ self.steps / np.maximum(count.sum(1), 1)
            order = IsotonicRegression(increasing=self.sign > 0).fit_transform(np.arange(len(mean)), mean, sample_weight=np.maximum(count.sum(1), 1e-9))
            usual = self.steps[count.argmax(1)]                    # the most common level, if that is monotone
            self.today = usual if (self.sign * np.diff(usual) >= 0).all() else self.steps[np.abs(order[:, None] - self.steps[None]).argmin(1)]
        self.explained = 1 - np.mean((A - self.dose(q, self.today)) ** 2) / np.var(A)

    def hats(self, q):
        j, t = self.place(q)
        H = np.zeros((len(q), len(self.kn)))
        H[np.arange(len(q)), j], H[np.arange(len(q)), j + 1] = 1 - t, t
        return H

    def place(self, q):
        """Piece of the curve and position in it, for a continuous dose."""
        j = np.clip(np.searchsorted(self.kn, q, side="right") - 1, 0, len(self.kn) - 2)
        return j, np.clip((self.scale(q) - self.x[j]) / (self.x[j + 1] - self.x[j]), 0.0, 1.0)

    def group(self, q):
        return np.clip(np.searchsorted(self.kn, q, side="right") - 1, 0, len(self.kn) - 2)

    def dose(self, q, h):
        h = np.asarray(h, float)
        if self.steps is not None:
            return h[self.group(q)]
        j, t = self.place(q)
        return (1 - t) * h[j] + t * h[j + 1]

    def heights(self):
        """Doses allowed at each knot (rows), today's among them."""
        if self.band is not None:
            away = np.abs(self.today)[:, None] * self.band * np.linspace(-1, 1, 17)[None]
            return np.clip(self.today[:, None] + away, self.lo, self.hi)
        g = np.tile(np.linspace(self.lo, self.hi, HEIGHTS), (len(self.kn), 1))
        g[np.arange(len(g)), np.abs(g - self.today[:, None]).argmin(1)] = self.today
        return g


# ------------------------------------------------------------------ the response of each unit

def near_rule(eta_fit, A_fit, eta, doses):
    """(units, doses): has the unit LOCAL["m"] fitted units close in eta and in the dose? The neighbour count of
    ``dose_logit._local`` at every dose, by sorting instead of a tree."""
    lo, hi = np.quantile(A_fit, [0.01, 0.99])
    se, sa = LOCAL["eta_sd"] * eta_fit.std(), LOCAL["dose_range"] * (hi - lo)
    out, order, by_eta = np.zeros((len(eta), len(doses)), bool), np.argsort(eta), np.argsort(eta_fit)
    eta, eta_fit, A_fit = eta[order], eta_fit[by_eta], A_fit[by_eta]        # sorted once, so that each search is fast
    for j, a in enumerate(doses):
        e = eta_fit[np.abs(A_fit - a) <= sa]
        out[order, j] = np.searchsorted(e, eta + se, side="right") - np.searchsorted(e, eta - se, side="left") >= LOCAL["m"]
    return out


class Units:
    """The evaluated units of one rotation: change of the outcome from today's curve, spending and support at
    every dose of the lattice."""

    def __init__(self, shape, prob, fits, r, where, extra=None, pay=None, seed=0):
        from scipy.special import expit
        fit, eta, ev, fitted = fits[r]
        e = np.flatnonzero(ev & where)
        if len(e) > UNITS:
            e = np.sort(np.random.default_rng([seed, r]).choice(e, UNITS, replace=False))
        f = fitted & prob.in_range
        a_ref = prob.basis.a_ref
        self.shape, self.Q, self.A, self.index = shape, prob.Q[e], prob.A[e], e
        L = shape.lattice
        B = fit.basis(L)

        def response(fit):
            """Linear predictor of each unit at every dose of the lattice, minus its value at a_ref."""
            slope = prob.Z[e] @ fit.tau if prob.Z.shape[1] else np.zeros(len(e))
            return fit.W(eta[e]) @ B.T + (L - a_ref)[None] * slope[:, None]

        # Everything is read from the same tables, today's dose included, so an unchanged dose changes nothing.
        a0, new = shape.dose(self.Q, shape.today), response(fit)
        if fit.link == "logit":
            new = expit(new + fit.reference_index(eta[e], prob.X[e], None if extra is None else extra[e])[:, None])
        ok = near_rule(eta[f], prob.A[f], eta[e], L)
        inside = lambda a: self.at(ok.astype(float), a) > 1 - 1e-9
        self.a0, self.ok0, have = a0, inside(a0), inside(a0) & inside(self.A)
        self.ok = ok & self.ok0[:, None]
        old = self.at(new, a0)
        self.gain = np.where(self.ok, new - old[:, None], 0.0)
        self.one_curve = np.where(have, old - self.at(new, self.A), 0.0)  # today's average curve against today's actual doses
        if pay is None:                                                   # every unit counted once
            self.spend, self.spend0, self.actual = np.broadcast_to(L[None], new.shape), a0, self.A
        else:                                                             # the time it is paid, which may respond to the dose
            time, paid = pay[0][e], response(pay[1][r][0])
            change = np.where(self.ok, paid - self.at(paid, self.A)[:, None], 0.0)
            self.spend = np.maximum(time[:, None] + change, 0.0) * L[None]
            self.spend0, self.actual = self.at(self.spend, a0), time * self.A

    def at(self, table, a):
        """Row i of a table read at dose a_i."""
        L = self.shape.lattice
        i = np.arange(len(a))
        if self.shape.steps is not None:
            return table[i, np.abs(a[:, None] - L[None]).argmin(1)]
        p = np.clip((a - L[0]) / (L[-1] - L[0]) * (len(L) - 1), 0, len(L) - 1)
        j = np.minimum(p.astype(int), len(L) - 2)
        return (1 - (p - j)) * table[i, j] + (p - j) * table[i, j + 1]

    def under(self, h):
        """Each unit's dose, change of the outcome and spending under a curve."""
        a = self.shape.dose(self.Q, h)
        return a, np.where(a == self.a0, 0.0, self.at(self.gain, a)), self.at(self.spend, a)


def halves(ids, seed):
    """Two random halves of the units; the rows of one id stay together."""
    _, inv = np.unique(ids, return_inverse=True)
    return np.random.default_rng(seed).integers(0, 2, inv.max() + 1)[inv]


# ------------------------------------------------------------------ choosing a curve

def tables(units, grid):
    """Continuous dose. Per piece and pair of heights: mean gain and spending (the pieces add up to the mean over
    units), and the share of the piece's supported units that stay supported; averaged over the rotations."""
    sh = units[0].shape
    S, G, L = len(sh.kn) - 1, grid.shape[1], sh.lattice
    T = np.zeros((3, S, G, G))
    for u in units:
        j, t = sh.place(u.Q)
        cell = j * CELLS + np.minimum((t * CELLS).astype(int), CELLS - 1)
        many = np.bincount(cell, minlength=S * CELLS)
        where = np.bincount(cell, weights=t, minlength=S * CELLS) / np.maximum(many, 1)
        order = np.argsort(cell, kind="stable")
        start = np.r_[0, np.cumsum(many)]
        sums = []
        for table in (u.gain, u.spend, u.ok):                         # sums over the units of each cell, at every dose
            c = np.zeros((len(order) + 1, len(L)))
            np.cumsum(table[order], axis=0, out=c[1:])
            sums.append(c[start[1:]] - c[start[:-1]])
        base = np.bincount(j, weights=u.ok0, minlength=S)
        for s in range(S):
            for c in range(s * CELLS, (s + 1) * CELLS):
                if many[c]:
                    a = grid[s][:, None] * (1 - where[c]) + grid[s + 1][None] * where[c]
                    for o, scale in enumerate((len(u.Q), len(u.Q), max(base[s], 1))):
                        T[o, s] += np.interp(a, L, sums[o][c]) / scale / len(units)
    return T


def best_lines(units):
    """Continuous dose: dynamic programming at a price on spending, the price by bisection, then the mixture of
    the curves on both sides of the budget (as in ``dose_reshape.choose`` and ``settle``). A mixture can pass through
    doses outside the data, so today's curve is kept when the mixture is not better on these same units (by more
    than rounding)."""
    from experiments.scripts.dose_reshape import best_curve
    sh = units[0].shape
    grid = sh.heights()
    T = tables(units, grid)
    S, now = len(sh.kn) - 1, np.abs(grid - sh.today[:, None]).argmin(1)
    if sh.band is None:
        fine = T[2] >= MIN_SUPPORT
        fine[np.arange(S), now[:-1], now[1:]] = True
    else:
        fine = np.ones_like(T[2], bool)
    loss, cost = np.where(fine, -T[0], np.inf), T[1]
    budget = sum(cost[s][now[s], now[s + 1]] for s in range(S))
    spent = lambda j: sum(cost[s][j[s], j[s + 1]] for s in range(S))
    size = lambda v: float(np.ptp(v[fine])) or 1.0
    hi = 1e3 * size(T[0]) / size(cost)
    lo = -hi
    for _ in range(50):
        lam = 0.5 * (lo + hi)
        _, j = best_curve(loss, cost, sh.sign * grid, lam)
        lo, hi = (lam, hi) if spent(j) > budget else (lo, lam)
    dear, cheap = (sh.sign * best_curve(loss, cost, sh.sign * grid, lam)[0] for lam in (lo, hi))
    over = lambda w: np.mean([u.under(w * dear + (1 - w) * cheap)[2].mean() - u.spend0.mean() for u in units])
    a, b = 0.0, 1.0                                                   # weight on the dearer curve
    if over(b) <= 0:
        a = 1.0
    elif over(a) < 0:
        for _ in range(25):
            w = 0.5 * (a + b)
            a, b = (w, b) if over(w) < 0 else (a, w)
    h = a * dear + (1 - a) * cheap
    better = np.mean([u.under(h)[1].mean() for u in units]) > 1e-9 * np.mean([np.abs(u.gain).mean() for u in units])
    return h if better else sh.today


@lru_cache(maxsize=2)
def monotone(levels, groups):
    return np.array(list(combinations_with_replacement(range(levels), groups)), np.int8)


def best_steps(units):
    """Dose with levels: every monotone assignment of levels to score groups, the best one with today's spending."""
    sh = units[0].shape
    B, L = len(sh.kn) - 1, len(sh.steps)
    T = np.zeros((3, B, L))
    for u in units:
        g = sh.group(u.Q)
        base = np.maximum(np.bincount(g, weights=u.ok0, minlength=B), 1)
        for o, (table, scale) in enumerate(((u.gain, len(g)), (u.spend, len(g)), (u.ok, base[:, None]))):
            s = np.zeros((B, L))
            np.add.at(s, g, table)
            T[o] += s / scale / len(units)
    now = np.abs(sh.today[:, None] - sh.steps[None]).argmin(1)
    fine = T[2] >= MIN_SUPPORT
    fine[np.arange(B), now] = True
    if sh.band is not None:
        fine &= np.abs(sh.steps[None] - sh.today[:, None]) <= sh.band * np.abs(sh.today[:, None]) + 1e-9
    every = monotone(L, B)[:, :: int(sh.sign)]
    row = np.arange(B)
    every = every[fine[row, every].all(1)]
    value, spent, budget = T[0][row, every].sum(1), T[1][row, every].sum(1), T[1][row, now].sum()
    size = min(np.mean([np.abs(u.spend0).mean() for u in units]), sh.hi - sh.lo)
    value = np.where(np.abs(spent - budget) <= NEAR_BUDGET * size, value, -np.inf)
    best = every[value.argmax()] if np.isfinite(value).any() and value.max() > T[0][row, now].sum() + 1e-12 else now
    return sh.steps[best]


def best(units):
    return (best_lines if units[0].shape.steps is None else best_steps)(units)


def read(units, h, edges):                                   # edges: the score groups of the table on the page
    """What a curve does on these units, averaged over the rotations."""
    out, groups = [], []
    for u in units:
        a, gain, spend = u.under(h)
        move = (a - u.a0) / (u.shape.hi - u.shape.lo)
        moved, kept = np.abs(move) > MOVED, u.at(u.ok.astype(float), a) > 0.5
        out.append([gain.mean(), gain.mean() + u.one_curve.mean(), spend.mean(), u.spend0.mean(), u.actual.mean(), (move > MOVED).mean(), (move < -MOVED).mean(),
                    kept.mean(), kept[moved].mean() if moved.any() else 1.0])
        b = np.clip(np.searchsorted(edges, u.Q, side="right") - 1, 0, len(edges) - 2)
        many = np.bincount(b, minlength=len(edges) - 1)
        groups.append([np.bincount(b, weights=v, minlength=len(many)) / np.maximum(many, 1) for v in (np.ones(len(b)), u.a0, a, gain)] + [many / len(b)])
    keys = ("gain", "gain_actual", "spend", "spend_now", "spend_actual", "raised", "lowered", "supported", "supported_moved")
    return dict(zip(keys, np.mean(out, 0))), np.mean(groups, 0)[1:]          # groups: dose now, new dose, gain, share of the units


# ------------------------------------------------------------------ one source

class Data:
    """What the calculation needs of a loaded test, or of a resample of it."""

    def __init__(self, P, req, idx=None):
        from dataclasses import replace
        cfg, take = P.cfg, (lambda v: v) if idx is None else (lambda v: None if v is None else v[idx])
        self.prob = P.prob if idx is None else replace(P.prob, **{k: getattr(P.prob, k)[idx] for k in ("Q", "X", "A", "Y", "Z")})
        self.cluster, self.extra = take(P.cluster), take(cfg.get("extra"))
        n = len(P.prob.Q)
        self.ids = self.cluster if P.cluster is not None else np.arange(n) if idx is None else idx
        where = np.isfinite(P.prob.A) & P.prob.in_range
        for key in ("region", "defined"):
            if cfg.get(key) is not None:
                where = where & cfg[key]
        self.where = take(where)
        self.link = "logit" if req["model"] == "logit" else "identity"
        self.time = take(cfg.get("time"))                             # how long the dose is paid, if spending depends on it
        self.same = bool(cfg.get("time_is_outcome"))                  # the outcome itself, so its fit is used

    def fits(self, seed, rows=None):
        """(problem, fits, extra, pay) with everything refitted on some rows."""
        from dataclasses import replace
        from experiments.scripts.dose_settings_figures import fits_for
        prob, cluster, extra, time = self.prob, self.ids if rows is not None else self.cluster, self.extra, self.time
        if rows is not None:
            X, Z = prob.X[rows], prob.Z[rows]
            prob = replace(prob, Q=prob.Q[rows], X=X[:, np.any(X != 0, 0)], A=prob.A[rows], Y=prob.Y[rows], Z=Z)
            cluster, extra, time = (None if v is None else v[rows] for v in (cluster, extra, time))
        fits = fits_for(prob, cluster, extra, seed=seed, link=self.link, extra_se=False)[0]
        return prob, fits, extra, self.pay(prob, fits, cluster, extra, time, seed)

    def pay(self, prob, fits, cluster, extra, time, seed):
        from dataclasses import replace
        from experiments.scripts.dose_settings_figures import fits_for
        if time is None:
            return None
        if self.same:                                                # the page's outcome is "gain": minus the time when lower is better
            turn = -1.0 if np.corrcoef(prob.Y, time)[0, 1] < 0 else 1.0
            flip = lambda f: replace(f, Wf=turn * f.Wf, tau=turn * f.tau)
            return time, [(flip(f[0]), *f[1:]) for f in fits]
        return time, fits_for(replace(prob, Y=time), cluster, extra, seed=seed, extra_se=False)[0]


def units_of(shape, data, fitted, seed, rows=None):
    prob, fits, extra, pay = fitted
    where = data.where if rows is None else data.where[rows]
    return [Units(shape, prob, fits, r, where, extra, pay, seed) for r in range(3)]


def one_halving(shape, data, seed, edges):
    """Choose on one half, evaluate on the other, both ways."""
    side, rows, units = halves(data.ids, seed), [], []
    for s in (0, 1):
        rows.append(np.flatnonzero(side == s))
        units.append(units_of(shape, data, data.fits(seed, rows[s]), seed, rows[s]))
    out = []
    for a, b in ((0, 1), (1, 0)):
        h = best(units[a])
        value, groups = read(units[b], h, edges)
        out.append({"h": h, "value": value, "own": read(units[a], h, edges)[0]["gain"], "groups": groups})
    return out


def shape_of(P, req, data):
    spec = P.budget
    w = data.where
    return Shape(data.prob.Q[w], data.prob.A[w], data.prob, kinks=spec.get("kinks", ()), scale=spec.get("scale") or P.cfg.get("display"),
                 levels=P.cfg["levels"], groups=spec.get("groups"), band=req.get("band"))


def halvings_for(n):
    return 10 if n < 40_000 else 5 if n < 150_000 else 3 if n < 700_000 else 1


def curve(P, req, say=lambda step: None):
    """The budget curve of one test, its value on units not used to choose it, and who gains and loses."""
    data = Data(P, req)
    shape, count, each = shape_of(P, req, data), halvings_for(len(P.Y)), []
    edges = P.edges if shape.steps is None else shape.kn
    for k in range(count):
        say(f"Choosing the curve on one half of the data and checking it on the other: {k + 1} of {count}")
        each += one_halving(shape, data, req["seed"] + k, edges)
    mean = {key: float(np.mean([e["value"][key] for e in each])) for key in each[0]["value"]}
    shown = P.cfg.get("display") or (lambda q: q)
    if shape.steps is None:
        q = np.unique(np.r_[shape.kn, np.linspace(shape.kn[0], shape.kn[-1], 121)])
    else:                                                            # both ends of every step
        q = np.ravel([(a, np.nextafter(b, a)) for a, b in zip(shape.kn[:-1], shape.kn[1:])])
    curves = [shape.dose(q, e["h"]) for e in each]
    groups = np.mean([e["groups"] for e in each], 0)                  # dose now, new dose, gain, share of the units
    return {"x": shown(q), "today": shape.dose(q, shape.today), "best": np.mean(curves, 0), "halves": curves[:10], "steps": shape.steps is not None,
            "rising": shape.sign > 0, "explained": shape.explained, "halvings": count, "units": int(data.where.sum()), **mean,
            "own": np.mean([e["own"] for e in each]), "each": np.reshape([e["value"]["gain"] for e in each], (count, 2)).mean(1),
            "groups": [dict(zip(("lo", "hi", "now", "best", "gain", "share"), (shown(a), shown(b), *g))) for a, b, g in zip(edges[:-1], edges[1:], groups.T) if g[3] > 0]}


def draw(P, req, idx, seed):
    """One bootstrap resample: the value of a curve chosen on one half of it, checked on the other half."""
    data = Data(P, req, idx)
    return float(np.mean([e["value"]["gain"] for e in one_halving(shape_of(P, req, data), data, seed, P.edges)]))
