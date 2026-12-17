"""Wikipedia edit flags: the false-line test with the outcome fitted only near the line. (Claude, 2026-12-17)

English Wikipedia, "likely damaging" line, edits from 20 February 2019 (``experiments/datasets/wiki_ores``,
``wiki_flag_estimator``). The score s is the log-odds of the model's probability minus the log-odds of the
line in force, so the line is at s = 0 (probability 0.63 to 0.64) and an edit is colored when s > 0. The
"maybe" line is at s = -2.24 to -2.31 and the "very likely" line at s = 1.85 to 2.31, so between them only
the "likely" line changes the color. Near 0.63, 0.1 in s is about 0.023 in probability.

On 16 December the outcome was fitted on all edits between the neighbouring lines, and false lines gave 2 to
3 points where the truth is zero, against an effect of 1 to 2. Chile passed the same test once the outcome
was fitted only on scores near the line (``false_line_test``). Here the arms are (lo, L] and (L, hi] for a
line L and a range in which nobody's real color changes:

  * ``narrow``: 0.4 on each side (about 0.09 in probability), the real line and seven false lines;
  * ``wide``:   0.8 on each side, the real line and three false lines;
  * ``all``:    the arms of the 16 December run (between the neighbouring lines), the real line and false
                lines at probabilities of about 0.78, 0.45 and 0.35, as then.

Four roles rotated, as before: score on X by least squares (gamma), the outcome logit with a spline in the
residual for each arm and a common linear X part (outcome), the residual distribution of the index fold for
the trim (index), and evaluation on held-out edits (utility). Trim: at a residual both arms must hold at least
a share eps of the index fold's edits. Reported per line: the local linear jump, the fitted effect within 0.05
of L ("near"), the effect at L - 0.3, ..., L + 0.3, the misfit near L, and the best line at a few costs per
colored edit. Standard errors: the same estimate on ``PARTS`` disjoint random parts, sd / sqrt(PARTS). No
bootstrap. ``--simulate`` draws Y from one logit with no effect, so a correct method reports about zero.

Models (``--models``), on the logit scale: ``const``, a spline in the residual for each arm plus one linear X
part; ``editor``, plus an effect that differs by kind of editor; ``arms``, separate X slopes in each arm;
``curve``, ``const`` plus a shared curvature, (T - L)^2 and (T - L) * residual, T the first-stage prediction.

The 38.7 million edits are cut once to those with |s| <= 2.4 and a random tenth of all edits (for the first
stage and the trim), and cached in ``runs/false_line_test/wiki_enwiki.npz`` (``--prepare``, about a minute).

    PYTHONPATH=. python -m experiments.scripts.wiki_false_line --prepare
    PYTHONPATH=. python -m experiments.scripts.wiki_false_line --set narrow wide --models const arms curve
    PYTHONPATH=. python -m experiments.scripts.wiki_false_line --summary
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np

from experiments.scripts.false_line_test import OUT, PARTS, add_se, local_jump, pool, tries

CACHE = OUT / "wiki_enwiki.npz"
START = "2019-02-20"
X_COLS = ["anonymous", "newcomer", "user_page", "hour_sin", "hour_cos", "weekend", "page_rank",
          "title_length", "title_digit"]                     # experiments.datasets.wiki_ores.adapter.X_COLS
# X slopes that may differ above the line: none, the editor kind, or all (separate slopes in each arm)
FREE = {"const": [], "editor": ["anonymous", "newcomer", "user_page"], "arms": X_COLS, "curve": []}
# "curve": as "const" plus a shared curvature in the score, (T - L)^2 and (T - L) * residual in the common part
CURVE = ("curve",)
W_COSTS = (0.0, 0.005, 0.01, 0.015, 0.02)
W_OFF = (-0.3, -0.15, 0.0, 0.15, 0.3)
NEAR = 0.05
AT = 0.63                                                     # the line in probability, for printing
# line, lo, hi on the s scale; colored above the line
SETS = {
    "narrow": [(0.0, -0.4, 0.4), (0.45, 0.05, 0.85), (0.85, 0.45, 1.25), (1.25, 0.85, 1.65),
               (-0.45, -0.85, -0.05), (-0.85, -1.25, -0.45), (-1.25, -1.65, -0.85), (-1.65, -2.05, -1.25)],
    "wide": [(0.0, -0.8, 0.8), (0.85, 0.05, 1.65), (-0.85, -1.65, -0.05), (-1.4, -2.2, -0.6)],
    "all": [(0.0, -2.2, 1.8), (0.75, 0.05, 1.8), (-0.75, -2.2, -0.05), (-1.15, -2.2, -0.05)],
}


def _logit(p):
    return np.log(p / (1 - p))


def prepare(seed: int = 7, share: float = 0.1) -> None:
    from experiments.datasets.wiki_ores import adapter as A
    assert list(A.X_COLS) == X_COLS
    d = A.build("enwiki")
    d = d[(d.time >= START) & (d.score > 0.001) & (d.score < 0.999)]
    s = _logit(d.score.to_numpy(float)) - _logit(d.likely.to_numpy(float))
    X = d[X_COLS].to_numpy(np.float32)
    y = d.undone_48h.to_numpy(np.float32)
    del d
    n = len(s)
    rng = np.random.default_rng(seed)
    part = rng.integers(0, PARTS, n).astype(np.uint8)
    fold = rng.integers(0, 4, n).astype(np.uint8)
    pop = rng.random(n) < share
    mu, sd = X[pop].mean(0), X[pop].std(0)
    r = np.abs(s) <= 2.4
    z = lambda m: ((X[m] - mu) / sd).astype(np.float32)          # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, s=s[r], Z=z(r), y=y[r], part=part[r], fold=fold[r],
             ps=s[pop], pZ=z(pop), ppart=part[pop], pfold=fold[pop], n=n)
    print(f"{n:,} edits; {r.sum():,} with |s| <= 2.4; {pop.sum():,} in the random tenth -> {CACHE}")


_D: dict = {}


def cached() -> dict:
    if not _D:
        with np.load(CACHE) as f:
            _D.update({k: f[k] for k in f.files})
    return _D


def rotation(s, Z, y, fold, ps, pZ, pfold, k, L, lo, hi, free, eps, curve=False):
    """One rotation of the four roles. (s, Z, y, fold): edits with lo < s <= hi; (ps, pZ, pfold): a random
    sample of all edits, for the first stage and the trim."""
    from experiments.scripts import binary_outcome_routes as R
    gamma, outcome, index, utility = ((j + k) % 4 for j in range(4))
    gi = pfold == gamma
    g = np.linalg.lstsq(np.column_stack([np.ones(gi.sum()), pZ[gi]]), ps[gi], rcond=None)[0]
    T = g[0] + Z @ g[1:]
    eta = s - T
    Tx = np.sort(g[0] + pZ[pfold == index] @ g[1:])
    F = lambda v: np.searchsorted(Tx, v, side="right") / len(Tx)  # noqa: E731
    least = np.minimum(F(L - eta) - F(lo - eta), F(hi - eta) - F(L - eta))   # (lo, L] and (L, hi]
    o = np.flatnonzero((fold == outcome) & (least >= eps / 2))
    u = np.flatnonzero((fold == utility) & (least >= eps))
    if len(o) < 2000 or len(u) < 2000:
        raise ValueError("trim leaves too few edits")
    J = (float(eta[o].min()), float(eta[o].max()))
    Zb = np.column_stack([Z, (T - L) ** 2, (T - L) * eta]) if curve else Z
    data = R.Data(s, Z, Z[:, free], y, float(np.nextafter(L, np.inf)), Zb=Zb)   # D = 1{s > L}
    fit = R.fit_logit(data, eta, o, argparse.Namespace(J=J))
    base = Zb[u] @ fit.beta1
    l0 = fit.c(eta[u], 0) + base
    l1 = fit.c(eta[u], 1) + base + Z[u][:, free] @ fit.beta2
    eff, su = R.expit(l1) - R.expit(l0), s[u]
    p = np.where(su > L, R.expit(l1), R.expit(l0))
    near = np.abs(su - L) <= NEAR
    tau = []
    for off in W_OFF:
        m = np.abs(su - L - off) <= NEAR
        tau.append(float(eff[m].mean()) if m.sum() > 100 else np.nan)
    lines = L + np.round(np.arange(-0.35, 0.351, 0.01), 2)
    i = np.argsort(su)
    ce = np.concatenate([[0.0], np.cumsum(eff[i])])
    pos = np.searchsorted(su[i], lines, side="right")
    n_u = float((fold == utility).sum())
    return {"near": float(eff[near].mean()), "tau": tau, "share": len(u) / n_u,
            "misfit": float((y[u][near] - p[near]).mean()),
            "V": (ce[-1] - ce[pos]) / n_u, "N": (len(u) - pos) / n_u, "lines": lines}


def simulate(s, Z, y, ps, pZ, seed, fit_n=1_000_000):
    """Y drawn from one logit, a spline in the residual and linear in X, fitted on the arms' edits."""
    from scipy.interpolate import BSpline
    from scipy.special import expit
    from experiments.scripts import vlbw_gestation_line as W
    g = np.linalg.lstsq(np.column_stack([np.ones(len(ps)), pZ]), ps, rcond=None)[0]
    eta = s - g[0] - Z @ g[1:]
    J = np.quantile(eta, [0.0005, 0.9995])
    t = np.concatenate([np.repeat(J[0], 4), np.linspace(*J, 12)[1:-1], np.repeat(J[1], 4)])
    M = lambda i: np.column_stack([BSpline.design_matrix(np.clip(eta[i], *J), t, 3).toarray(), Z[i]])  # noqa: E731
    rng = np.random.default_rng(seed)
    i = np.sort(rng.permutation(len(s))[:fit_n])
    th = np.zeros(len(t) - 4 + Z.shape[1])
    th[:len(t) - 4] = _logit(float(y.mean()))
    th = W._irls(M(i), y[i].astype(float), th)
    out = np.empty(len(s), np.float32)
    for c in np.array_split(np.arange(len(s)), max(1, len(s) // 1_000_000)):
        out[c] = rng.random(len(c)) < expit(M(c) @ th)
    return out


def task(t):
    L, lo, hi, models, sim, seed, eps = t
    t0 = time.time()
    D = cached()
    ins = (D["s"] > lo) & (D["s"] <= hi)
    s, Z, y, part, fold = D["s"][ins].astype(float), D["Z"][ins], D["y"][ins], D["part"][ins], D["fold"][ins]
    ps, pZ, ppart, pfold = D["ps"].astype(float), D["pZ"], D["ppart"], D["pfold"]
    if sim:
        y = simulate(s, Z, y, ps, pZ, seed)
    Lx = float(np.nextafter(L, np.inf))
    out = {"line": L, "lo": lo, "hi": hi, "eps": eps, "simulated": sim, "n_inside": int(ins.sum()),
           "mean_y_near": float(y[np.abs(s - L) <= NEAR].mean()),
           "local_jump": {str(h): local_jump(s, y, Lx, h, Z) for h in (0.15, 0.3)}, "models": {}}
    for nm in models:
        free = [X_COLS.index(c) for c in FREE[nm]]

        def run(ri, pi):
            return pool([rotation(s[ri], Z[ri], y[ri], fold[ri], ps[pi], pZ[pi], pfold[pi], k, L, lo, hi, free, eps, nm in CURVE)
                         for k in range(4)], W_COSTS)
        r = run(slice(None), slice(None))
        add_se(r, tries(lambda p: run(part == p, ppart == p), range(PARTS)))
        out["models"][nm] = r
    out["seconds"] = time.time() - t0
    return out


def show(r):
    p = lambda v, se: f"{100 * v:+5.2f} ({100 * se:4.2f})"                    # noqa: E731
    q = 1 / (1 + np.exp(-(r["line"] + _logit(AT))))
    for nm, m in r["models"].items():
        j = r["local_jump"]["0.3"]
        print(f"{r['line']:+5.2f} (q {q:.2f}) ({r['lo']:+.2f}, {r['hi']:+.2f}] {nm:6s} jump {p(*j)} | near "
              f"{p(m['near'], m['near_se'])} | tau " + " ".join(p(a, b) for a, b in zip(m["tau"], m["tau_se"]))
              + f" | misfit {100 * m['misfit']:+.2f} share {m['share']:.2f} | best "
              + " ".join(f"{float(c) * 100:g}:{v[0]:+.2f}{'e' if v[1] else ''}" for c, v in m["best"].items())
              + (f" parts {m['parts_used']}" if m["parts_used"] < PARTS else "") + f" [{r['seconds']:.0f}s]", flush=True)


def summary() -> None:
    """For each saved run: the real line against its local jump, the error at the false lines (truth zero), and
    the real effect minus the false lines' average error, with the spread of that error across false lines."""
    f = lambda v: f"{100 * v:+5.2f}"                                           # noqa: E731
    for path in sorted(OUT.glob("wiki_*_s*.json")):
        res = json.loads(path.read_text())
        real, false = res[0], res[1:]
        print(f"\n{path.stem}: real line jump {f(real['local_jump']['0.3'][0])}; effect at L"
              + " ".join(f"{o:+g}" for o in W_OFF) + " (points)")
        for nm in real["models"]:
            R0 = real["models"][nm]
            E = np.array([r["models"][nm]["tau"] for r in false])
            print(f"  {nm:6s} real near {f(R0['near'])} ({100 * R0['near_se']:.2f})  tau " + " ".join(f(v) for v in R0["tau"])
                  + f"  misfit {f(R0['misfit'])}")
            print(f"  {'':6s} false lines, near: " + " ".join(f(r["models"][nm]["near"]) for r in false)
                  + f"; misfit: {f(min(r['models'][nm]['misfit'] for r in false))} to "
                  f"{f(max(r['models'][nm]['misfit'] for r in false))}")
            print(f"  {'':6s} false lines, tau: mean " + " ".join(f(v) for v in E.mean(0)) + ", largest |error| "
                  + " ".join(f(v) for v in np.abs(E).max(0)))
            print(f"  {'':6s} real minus mean false: " + " ".join(f(v) for v in np.array(R0["tau"]) - E.mean(0))
                  + "  (sd across false lines " + " ".join(f(v) for v in E.std(0, ddof=1)) + ")")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="build the cache and stop")
    ap.add_argument("--summary", action="store_true", help="summarize the saved runs and stop")
    ap.add_argument("--set", nargs="+", default=["narrow"], choices=list(SETS))
    ap.add_argument("--lines", nargs="+", type=int, default=None, help="keep only these entries of each set")
    ap.add_argument("--arms", nargs="+", default=None, help="other lines, as line,lo,hi; saved under --tag")
    ap.add_argument("--tag", default="arms")
    ap.add_argument("--models", nargs="+", default=["const"], choices=list(FREE))
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    if a.summary:
        return summary()
    if a.prepare or not CACHE.exists():
        prepare()
        if a.prepare:
            return
    groups = {a.tag: [tuple(float(v) for v in t.split(",")) for t in a.arms]} if a.arms else \
        {nm: [SETS[nm][i] for i in a.lines] if a.lines else SETS[nm] for nm in a.set}
    print(f"enwiki, 'likely' line{' (simulated, no effect)' if a.simulate else ''}: points; s = log-odds minus the "
          "line's; tau at L" + " ".join(f"{o:+g}" for o in W_OFF) + "; best line at costs in points; e = end of range",
          flush=True)
    for nm, L in groups.items():
        res = []
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(task, [(*l, a.models, a.simulate, a.seed, a.eps) for l in L]):
                res.append(r)
                show(r)
        tag = f"wiki_{nm}_{'_'.join(a.models)}" + (f"_eps{a.eps:g}" if a.eps != 0.05 else "") + ("_sim" if a.simulate else "") + f"_s{a.seed}"
        (OUT / f"{tag}{'_part' if a.lines else ''}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
