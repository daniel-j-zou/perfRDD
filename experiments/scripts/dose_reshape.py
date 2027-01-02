"""Budget-neutral reshaping of a dose schedule: move the same money, do not cut or raise it.

Author, 2027-01-01: the goal is "a reasonable dose schedule curve that improves on the current, where
its not just reduction or increase across the board", under today's budget, and "we need
monotonicity". Setting: UI benefits in four states (CWBH), dose = weekly benefit / cap.

Problem. Over curves s on the score,

    minimize E{Y(s(Q))}  subject to  E{weeks(s(Q)) s(Q)} <= today's,  s nondecreasing,
    |s(q) - s0(q)| <= BAND s0(q),  s(q) inside the observed doses,

Y = weeks paid (linear model) or exhausted (logit, probability scale). s is linear in earnings
x = exp(Q) between KNOTS, so a curve is its heights at the knots and today's schedule min(x, 1) is one of them. Spending uses predicted weeks, so it includes the
response to the benefit. A claimant without neighbours in the data at both doses (dose_logit._local)
keeps the observed outcome and weeks.

Solver. For a price lam on spending the objective is a sum over segments between knots of a function
of the two heights, so dynamic programming finds the best nondecreasing curve on a grid of heights
exactly, whether or not the objective is convex. (With a convex objective that is separable over
score groups, pool-adjacent-violators, the algorithm of isotonic regression, would give the same
answer; the estimated response curves need not be convex.) lam is found by bisection, and the curves on either
side of the budget are mixed: a mixture of two nondecreasing curves inside the band is one too.

Evaluation. Claimants are split in two halves. The curve is chosen with the fits of one half and
evaluated with the fits and claimants of the other half, both ways, then averaged over several random
splits. The same numbers on the half that chose the curve are kept to show the optimism. This guards
against noise, not against a wrong model, since both halves use the same one. --states chooses the
curve in three states and evaluates it with the fits of the fourth. Curves that lower the cap are not
reliable: few claimants sit just below it, so the effect of a small cut for high earners is an
extrapolation (held-out Missouri: -77 weeks each). Rules: "monotone"; "protect", which
also cuts nobody in the lowest third of scores; "free", without the monotonicity.

    python -m experiments.scripts.dose_reshape --splits 10 [--first S --tag T] [--boot B] [--states ID LA MO NM] [--pooled]
    python -m experiments.scripts.dose_reshape --merge
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.methods import dose_schedule as ds
from experiments.scripts import dose_logit as dl
from experiments.scripts import dose_schedule_apply as app
from experiments.scripts import dose_settings_figures as dsf

KNOTS = 13          # quantiles of Q below the kink, the kink, and quantiles above it
LEVELS = 17         # heights per knot inside the band
A_REF = 1.0
OUTCOMES = ("weeks", "exhausted")


def load():
    """Claims with both outcomes: (prob for weeks, exhausted, cluster). Dose = benefit / cap."""
    from experiments.datasets.ui_cwbh import adapter as ad
    cfg = app.cwbh(argparse.Namespace(x="linear", outcome="exhausted", seed=0))
    p = cfg["prob"]
    s = ad.load_dose(outcome="exhausted")
    keep, _ = app._cwbh_sample(s, "main")
    d = ad.dose_frame()
    d = d[np.isfinite(d.exhausted)].reset_index(drop=True)
    assert len(d) == len(s.Q) and np.allclose((d.s / d.s_cap).to_numpy(), s.Q)
    weeks = d.weeks_paid.to_numpy(float)[keep]
    return dict(Q=p.Q, X=p.X, A=p.A, Z=p.Z, basis=p.basis, a_lo=p.a_lo, weeks=weeks, exhausted=p.Y,
                cluster=np.unique(cfg["cluster"], return_inverse=True)[1], state=d.state.to_numpy()[keep])


def today(q, a_lo):
    return np.clip(np.exp(q), a_lo, 1.0)


def knots(Q):
    below, above = Q[Q < 0], Q[Q >= 0]
    m = int(round((KNOTS - 1) * len(below) / len(Q)))
    k = np.concatenate([np.quantile(below, np.linspace(0, 1, m + 1)[:-1]), [0.0],
                        np.quantile(above, np.linspace(0, 1, KNOTS - m)[1:])])
    k[0], k[-1] = Q.min(), Q.max()
    return np.unique(k)


def curve(q, kn, h):
    return np.interp(np.exp(q), np.exp(kn), h)


def half_fits(D, idx, seed):
    """The three role rotations inside one half: per rotation the evaluation claimants and the two fits."""
    X, Z = D["X"][idx], D["Z"][idx]
    X, Z = X[:, np.any(X != 0, 0)], Z[:, Z.std(0) > 0]          # cells and state indicators absent from this subset
    probs = {y: ds.DoseProblem(D["Q"][idx], X, D["A"][idx], D[y][idx], Z, D["basis"], a_lo=D["a_lo"])
             for y in ("weeks", "exhausted")}
    cl = D["cluster"][idx]
    fw, _, _ = dsf.fits_for(probs["weeks"], cl, seed=seed)
    fe, _, _ = dsf.fits_for(probs["exhausted"], cl, seed=seed, link="logit")
    out = []
    for r in range(3):
        _, eta, ev, _ = fw[r]
        e = np.where(ev & probs["weeks"].in_range)[0]
        near = dl._local(probs["weeks"], fw, e, r)
        p = probs["weeks"]
        out.append(dict(Q=p.Q[e], A=p.A[e], eta=eta[e], X=p.X[e], Z=p.Z[e], weeks=p.Y[e], near=near, ok0=near(p.A[e]),
                        fw=fw[r][0], fe=fe[r][0], g0=ds.gain(fw[r][0], eta[e], p.Z[e], p.A[e], A_REF)))
    return out


def respond(R, a1, sub=None):
    """Predicted changes at doses a1 for claimants sub of one rotation: weeks, exhaustion, spending, supported."""
    i = slice(None) if sub is None else sub
    ok = R["near"](a1, i) & R["ok0"][i]
    dw = np.where(ok, ds.gain(R["fw"], R["eta"][i], R["Z"][i], a1, A_REF) - R["g0"][i], 0.0)
    de = np.where(ok, ds.effect(R["fe"], R["eta"][i], R["X"][i], R["Z"][i], a1, R["A"][i], A_REF)[0], 0.0)
    w0 = R["weeks"][i]
    return dw, de, np.maximum(w0 + dw, 0.0) * a1 - w0 * R["A"][i], ok


def tables(half, kn, grid):
    """Per segment and pair of heights: mean change in weeks, exhaustion and spending (sum over segments =
    the mean over claimants), averaged over the rotations."""
    S, G = len(kn) - 1, grid.shape[1]
    T = np.zeros((3, S, G, G))
    for R in half:
        n = len(R["Q"])
        seg = np.clip(np.searchsorted(kn, R["Q"], side="right") - 1, 0, S - 1)
        for s in range(S):
            i = np.where(seg == s)[0]
            if not len(i):
                continue
            t = (np.exp(R["Q"][i]) - np.exp(kn[s])) / (np.exp(kn[s + 1]) - np.exp(kn[s]))
            # every claimant at every pair of heights: interpolate the response over a fine dose grid
            lo, hi = min(grid[s].min(), grid[s + 1].min()), max(grid[s].max(), grid[s + 1].max())
            fine = np.linspace(lo, hi, 17)
            F = np.array([respond(R, np.full(len(i), a), i)[:3] for a in fine])          # (17, 3, n_s)
            a = grid[s][:, None, None] * (1 - t) + grid[s + 1][None, :, None] * t         # (G, G, n_s)
            pos = (a - lo) / max(hi - lo, 1e-12) * (len(fine) - 1)
            j = np.clip(pos.astype(int), 0, len(fine) - 2)
            w = pos - j
            col = np.arange(len(i))
            for o in range(3):
                T[o, s] += (((1 - w) * F[j, o, col] + w * F[j + 1, o, col]).sum(-1)) / n / len(half)
    return T


def best_curve(loss, cost, grid, lam, monotone=True, banned=None):
    """Dynamic programming: heights minimizing sum_s loss + lam cost, nondecreasing if monotone.
    banned (knots x levels) marks heights that may not be used."""
    S, G = loss.shape[0], loss.shape[1]
    wall = np.zeros((S + 1, G)) if banned is None else np.where(banned, np.inf, 0.0)
    V, back = wall[0], []
    for s in range(S):
        M = V[:, None] + loss[s] + lam * cost[s]
        if monotone:
            M = np.where(grid[s + 1][None, :] >= grid[s][:, None] - 1e-12, M, np.inf)
        back.append(M.argmin(0))
        V = M.min(0) + wall[s + 1]
    j = [int(V.argmin())]
    for b in reversed(back):
        j.append(int(b[j[-1]]))
    j = j[::-1]
    return grid[np.arange(S + 1), j], j


def choose(T, kn, grid, which, budget=0.0, monotone=True, banned=None):
    """Budget-neutral curve: price on spending by bisection, then a mixture of the curves on both sides."""
    loss, cost = T[which], T[2]

    def spend(j):
        return sum(cost[s][j[s], j[s + 1]] for s in range(len(kn) - 1))
    lo, hi = -500.0, 500.0                       # at price lo it overspends, at hi it saves
    for _ in range(50):
        lam = 0.5 * (lo + hi)
        _, j = best_curve(loss, cost, grid, lam, monotone, banned)
        lo, hi = (lam, hi) if spend(j) > budget else (lo, lam)
    return best_curve(loss, cost, grid, lo, monotone, banned)[0], best_curve(loss, cost, grid, hi, monotone, banned)[0], hi


def evaluate(half, kn, h):
    """Mean changes (weeks, exhaustion, spending as a share of today's) and supported share, over the rotations."""
    out = []
    for R in half:
        a1 = curve(R["Q"], kn, h)
        dw, de, dc, ok = respond(R, a1)
        moved = np.abs(a1 - R["A"]) > 0.005
        out.append([dw.mean(), de.mean(), dc.mean() / np.mean(R["weeks"] * R["A"]), ok.mean(),
                    (a1 > R["A"] + 0.005).mean(), (a1 < R["A"] - 0.005).mean(), ok[moved].mean() if moved.any() else 1.0])
    return np.mean(out, 0)


def settle(half, kn, h1, h0):
    """Mixture of the two curves that spends exactly today's money on the claimants of ``half``."""
    spend = lambda w: evaluate(half, kn, w * h1 + (1 - w) * h0)[2]      # w = weight on the dearer curve h1
    (lo, slo), (hi, shi) = (0.0, spend(0.0)), (1.0, spend(1.0))
    if shi <= 0 or slo >= 0:
        return h1 if shi <= 0 else h0
    for _ in range(4):                           # spending is close to linear in w: false position
        w = lo - slo * (hi - lo) / (shi - slo)
        s = spend(w)
        if abs(s) < 1e-5:
            break
        lo, slo, hi, shi = (w, s, hi, shi) if s < 0 else (lo, slo, w, s)
    return w * h1 + (1 - w) * h0


def heights(kn, a_lo, band):
    s0 = today(kn, a_lo)
    return np.clip(s0[:, None] * (1 + band * np.linspace(-1, 1, LEVELS)[None, :]), a_lo, 1.0)


RULES = ("monotone", "protect", "free")


def choose_all(half, kn, a_lo, band, outcomes):
    """{outcome|rule: (heights, price)} chosen on the claimants and fits of ``half``."""
    grid = heights(kn, a_lo, band)
    T = tables(half, kn, grid)
    low = (np.arange(len(kn)) <= (len(kn) - 1) // 3)[:, None] & (grid < today(kn, a_lo)[:, None] - 1e-9)
    out = {}
    for rule in RULES:
        for y in outcomes:
            h1, h0, lam = choose(T, kn, grid, OUTCOMES.index(y), monotone=rule != "free", banned=low if rule == "protect" else None)
            out[f"{y}|{rule}"] = settle(half, kn, h1, h0), lam
    return out


def one_split(D, idx, seed, band, outcomes, kn):
    """Choose on one half, evaluate on the other, both ways. {outcome|rule: two rows}."""
    rng = np.random.default_rng(seed)
    side = rng.integers(0, 2, D["cluster"].max() + 1)[D["cluster"][idx]]
    halves = [half_fits(D, idx[side == s], seed) for s in (0, 1)]
    res = {}
    for a, b in ((0, 1), (1, 0)):
        for key, (h, lam) in choose_all(halves[a], kn, D["a_lo"], band, outcomes).items():
            res.setdefault(key, []).append(dict(h=h.tolist(), lam=lam, own=evaluate(halves[a], kn, h).tolist(),
                                                other=evaluate(halves[b], kn, h).tolist()))
    return res


def leave_state_out(D, band, outcomes, kn, states, seed=0):
    """Choose in three states, evaluate with the fits and claimants of the fourth."""
    out = {}
    for s in states:
        here = D["state"] == s
        rest = half_fits(D, np.where(~here)[0], seed)
        own = half_fits(D, np.where(here)[0], seed)
        for key, (h, lam) in choose_all(rest, kn, D["a_lo"], band, outcomes).items():
            out.setdefault(key, {})[str(s)] = dict(h=h.tolist(), own=evaluate(rest, kn, h).tolist(),
                                                   other=evaluate(own, kn, h).tolist())
    return out


def pooled(D, band, outcomes, kn, seed=0):
    """The curve chosen with all claimants (read its value from ``one_split``, not from here)."""
    full = half_fits(D, np.arange(len(D["Q"])), seed)
    return {key: dict(h=h.tolist(), lam=lam, own=evaluate(full, kn, h).tolist())
            for key, (h, lam) in choose_all(full, kn, D["a_lo"], band, outcomes).items()}


def merge(band):
    """Join the part files of one band into reshape_ui_band<band>.json; without part files, read that file."""
    out, parts = None, sorted(OUT.glob(f"reshape_ui_band{band:g}_part_*.json"))
    if not parts:
        return json.load(open(OUT / f"reshape_ui_band{band:g}.json"))
    for f in parts:
        r = json.load(open(f))
        if out is None:
            out = r
            continue
        assert r["knots"] == out["knots"]
        for k in ("splits", "boot"):
            out[k] = out.get(k, []) + r.get(k, [])
        for key, v in r.get("states", {}).items():
            out.setdefault("states", {}).setdefault(key, {}).update(v)
        if "pooled" in r:
            out["pooled"] = r["pooled"]
    json.dump(out, open(OUT / f"reshape_ui_band{band:g}.json", "w"), indent=1)
    return out


def show(rec):
    for part in ("splits", "boot"):
        for key in (rec[part][0] if rec.get(part) else {}):
            v = {w: np.array([np.mean([x[w] for x in s[key]], 0) for s in rec[part]]) for w in ("own", "other")}
            print(part, len(rec[part]), key, *[f"{w}: " + " ".join(f"{c} {m:+.4f}" for c, m in zip(COLUMNS, v[w].mean(0))) for w in v],
                  sep="\n   ", flush=True)
            print("    other, weeks / exhausted, 2.5 and 97.5%:", np.quantile(v["other"][:, :2], [0.025, 0.975], axis=0).T.round(4).tolist())
    for key, v in rec.get("states", {}).items():
        print("states", key, {s: np.round(x["other"][:4], 4).tolist() for s, x in v.items()})
    for key, v in rec.get("pooled", {}).items():
        print("pooled", key, np.round(v["h"], 3).tolist(), np.round(v["own"], 4).tolist(), "price", round(v["lam"], 3))


def figure(rec, stem):
    """A: today's schedule and the reshaped ones. B, C: changes on the half of claimants not used to choose."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    look = {"exhausted|monotone": (dsf.BLUE, "-", "o", "fewest exhaustions"),
            "exhausted|protect": (dsf.ORANGE, "--", "^", "same, lowest third not cut"),
            "weeks|monotone": (dsf.GREEN, "-.", "s", "fewest weeks paid")}
    with plt.rc_context(dsf.RC):
        fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.1), gridspec_kw=dict(width_ratios=[2.1, 1, 1]))
        kn = np.array(rec["knots"])
        x = np.linspace(np.exp(kn[0]), 2.0, 600)
        s0 = np.interp(x, np.exp(kn), rec["today"])
        ax[0].fill_between(x, 0.8 * s0, np.minimum(1.2 * s0, 1), color="#e9e8e4", lw=0, label="within 20% of today's")
        ax[0].plot(x, s0, color="black", lw=1.6, label="today")
        for key, (c, ls, mk, lab) in look.items():
            ax[0].plot(x, np.interp(x, np.exp(kn), rec["pooled"][key]["h"]), color=c, ls=ls, lw=1.6, label=lab)
        ax[0].set(xlabel="earnings / earnings where the cap binds", ylabel="weekly benefit / cap", title="A. Schedules, same spending")
        ax[0].legend(frameon=False, loc="lower right", fontsize=8)
        for a, col, scale, title in ((ax[1], 0, 1.0, "B. Weeks paid"), (ax[2], 1, 100.0, "C. Exhausted (pp)")):
            for i, (key, (c, _, mk, lab)) in enumerate(look.items()):
                m = scale * np.mean([np.mean([r["other"][col] for r in s[key]]) for s in rec["splits"]])
                b = scale * np.array([np.mean([r["other"][col] for r in s[key]]) for s in rec["boot"]])
                sd = b.std(ddof=1)
                a.errorbar(i, m, yerr=1.96 * sd, color=c, marker=mk, ms=6, capsize=3, lw=1.4)
            a.axhline(0, color="black", lw=0.8)
            a.set(xlim=(-0.6, 2.6), xticks=[], title=title)
        for a in ax:
            a.title.set_fontsize(10)
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{stem}.{ext}", dpi=200)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--band", type=float, default=0.2)
    p.add_argument("--splits", type=int, default=0)
    p.add_argument("--first", type=int, default=0, help="seed of the first split or bootstrap draw")
    p.add_argument("--boot", type=int, default=0)
    p.add_argument("--states", nargs="*", default=[], help="states to hold out, one at a time (ID LA MO NM)")
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--tag", default="a")
    a = p.parse_args()
    if a.merge:
        rec = merge(a.band)
        show(rec)
        return figure(rec, f"reshape_ui_band{a.band:g}")
    D = load()
    kn = knots(D["Q"])
    rec = dict(band=a.band, knots=kn.tolist(), today=today(kn, D["a_lo"]).tolist(), n=len(D["Q"]), columns=COLUMNS,
               mean_weeks=float(D["weeks"].mean()), mean_exhausted=float(D["exhausted"].mean()))
    seeds = range(a.first, a.first + max(a.splits, a.boot))
    if a.splits:
        rec["splits"] = [one_split(D, np.arange(len(D["Q"])), s, a.band, OUTCOMES, kn) for s in seeds]
    if a.boot:
        order = np.argsort(D["cluster"], kind="stable")
        start = np.searchsorted(D["cluster"][order], np.arange(D["cluster"].max() + 2))
        rec["boot"] = []
        for s in seeds:
            pick = np.random.default_rng(5000 + s).integers(0, len(start) - 1, len(start) - 1)
            idx = np.concatenate([order[start[c]:start[c + 1]] for c in pick])
            rec["boot"].append(one_split(D, idx, 5000 + s, a.band, OUTCOMES, kn))
    if a.states:
        rec["states"] = leave_state_out(D, a.band, OUTCOMES, kn, a.states)
    if a.pooled:
        rec["pooled"] = pooled(D, a.band, OUTCOMES, kn)
    json.dump(rec, open(OUT / f"reshape_ui_band{a.band:g}_part_{a.tag}.json", "w"), indent=1)
    show(rec)


OUT = dsf.FIG.parent
COLUMNS = ("weeks", "exhausted", "spending", "supported", "raised", "cut", "supported_moved")

if __name__ == "__main__":
    main()
