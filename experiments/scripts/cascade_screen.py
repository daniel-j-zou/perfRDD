"""Pilot checks for the model cascade, learning to defer (manuscript online_settings.tex, 4.2).

Reads the rows of cascade_grade.py (problems x 8 draws of the settings, both outcomes) and reports,
for each problem set and for the sets together:
  A. accuracy of both models, W = Y(1) - Y(0), unreadable and cut answers, ties in the score;
  B. check (ii): R^2 of the score on the randomized settings, and the drop without each one;
  C. additivity: does a setting's slope change with the problem's mean score?
  D. the spread of the residual eta-hat by group of each setting;
  E. check (iii): E(W - c) by decile of Q, the best threshold and its utility;
  F. is one threshold enough? The best threshold (treat Q > a) against the best band (treat
     a < Q <= b), chosen on half of the problems and valued on the other half. A band wins when the
     large model also fails on the hardest problems, the risk named in the note.
  G. check (iv): GPU time for a 20,000-unit pool from the measured throughput.
Standard errors are clustered by problem. The score is log(Q + shift) in B-D, shift 0.05 as in the
retrieval setting unless --shift says otherwise; a threshold on it is a threshold on Q.

Usage:
  python cascade_screen.py --rows rows_4b_32b.jsonl --info answers_4b_info.json answers_32b_info.json --out report_4b.md
  python cascade_screen.py --fake 4000 [--fake-band] --out fake.md
"""
import argparse
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cascade_units import read_json, read_jsonl  # noqa: E402
from popqa_screen import auc, demean, ols  # noqa: E402

SETTINGS = ["temperature", "context_words", "n_examples"]
LABEL = dict(temperature="temperature", context_words="context (per 1,000 words)", n_examples="worked examples")
SCORES = dict(Q="average surprisal, all answer tokens (the note's score)", Q_max="largest token surprisal",
              Q_sum="total surprisal", Q_first20="average over the first 20 tokens",
              Q_final="total surprisal of the final answer line")
SHIFT = 0.05


def fake_rows(n, band=False, seed=0):
    """Simulated rows. The effect rises with difficulty; with band=True it falls again at the top."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n // 8):
        a = rng.normal(0, 1)
        for d in range(8):
            x = dict(temperature=rng.uniform(), context_words=int(rng.integers(0, 1501)),
                     n_examples=int(rng.integers(0, 5)), template=int(rng.integers(4)))
            lq = (-1.5 + 0.35 * a + 0.5 * x["temperature"] + 0.1 * x["context_words"] / 1000
                  - 0.03 * x["n_examples"] + rng.normal(0, 0.15))
            p0 = 1 / (1 + np.exp(-(1.2 - 1.5 * a)))
            p1 = 1 / (1 + np.exp(-((2.2 - 2.5 * a) if band else (3.0 - 0.6 * a))))
            q = float(np.exp(lq))
            rows.append(dict(x, pid=str(i), set="gsm8k" if i % 2 else "mmlu_pro", unit_id=f"{i}_{d}", Q=q, Q_max=q,
                             Q_sum=q, Q_first20=q, Q_final=q, Y0=int(rng.random() < p0), Y1=int(rng.random() < p1),
                             how0="line", how1="line", finish0="stop", finish1="stop", n_gen0=300, n_gen1=300,
                             n_prompt=1500))
    return rows


def design(rows):
    cols = [np.array([r["temperature"] for r in rows], float),
            np.array([r["context_words"] for r in rows], float) / 1000,
            np.array([r["n_examples"] for r in rows], float)]
    t = np.array([r["template"] for r in rows])
    cols += [(t == k).astype(float) for k in (1, 2, 3)]
    return np.column_stack(cols), SETTINGS + [f"template={k}" for k in (1, 2, 3)]


def cluster_mean(v, g):
    """Mean and its standard error clustered by problem."""
    e = np.bincount(g, v - v.mean())
    G = np.sum(np.bincount(g) > 0)
    return v.mean(), np.sqrt(np.sum(e ** 2) * G / max(G - 1, 1)) / len(v)


def best_threshold(q, w):
    """a maximizing the sum of w over q > a (a = -inf treats everyone, a = max q no one)."""
    o = np.argsort(q); q, w = q[o], w[o]
    tail = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])       # treat units k, k + 1, ...
    ok = np.concatenate([[True], q[1:] > q[:-1], [True]])
    k = int(np.argmax(np.where(ok, tail, -np.inf)))
    return (-np.inf if k == 0 else q[k - 1]), tail[k]


def best_band(q, w):
    """(a, b] maximizing the sum of w over a < q <= b, by the maximum-subarray recursion."""
    o = np.argsort(q); q, w = q[o], w[o]
    vals, start = np.unique(q, return_index=True)
    s = np.add.reduceat(w, start)
    best, cur, i0, lohi = 0.0, 0.0, 0, None
    for i, v in enumerate(s):
        if cur <= 0:
            cur, i0 = 0.0, i
        cur += v
        if cur > best:
            best, lohi = cur, (i0, i)
    if lohi is None:
        return np.inf, np.inf, 0.0
    return (-np.inf if lohi[0] == 0 else vals[lohi[0] - 1]), vals[lohi[1]], best


def band_against_threshold(q, w, g, n_split=200, seed=1):
    """Utility of the chosen threshold and of the chosen band on held-out problems."""
    rng = np.random.default_rng(seed)
    G = g.max() + 1
    out = []
    for _ in range(n_split):
        half = rng.permutation(G) < G // 2
        u_t = u_b = 0.0
        for side in (True, False):
            fit, val = half[g] == side, half[g] != side
            a, _ = best_threshold(q[fit], w[fit])
            lo, hi, _ = best_band(q[fit], w[fit])
            u_t += w[val][q[val] > a].sum(); u_b += w[val][(q[val] > lo) & (q[val] <= hi)].sum()
        out.append((u_t / len(w), u_b / len(w)))
    return np.array(out)


def report(rows, title, cost, score="Q", shift=SHIFT):
    out = []
    P = out.append
    rows = [r for r in rows if r.get(score) is not None and np.isfinite(r[score])]
    g = np.unique([r["pid"] for r in rows], return_inverse=True)[1]
    Q = np.array([r[score] for r in rows], float)
    Y0 = np.array([r["Y0"] for r in rows], float); Y1 = np.array([r["Y1"] for r in rows], float)
    W = Y1 - Y0; n = len(rows)
    P(f"# {title}\n\n{n} units, {g.max() + 1} problems, cost c = {cost}, score: {SCORES[score]}.\n")

    P("## A. Outcomes and score\n")
    P(f"- Small model correct {Y0.mean():.3f}, large model correct {Y1.mean():.3f}. W = +1 / 0 / -1 in "
      f"{np.mean(W == 1):.3f} / {np.mean(W == 0):.3f} / {np.mean(W == -1):.3f} of units.")
    P(f"- Answers that could not be read: small {np.mean([r['how0'] == 'none' for r in rows]):.3f}, large "
      f"{np.mean([r['how1'] == 'none' for r in rows]):.3f}. Cut at the token limit: small "
      f"{np.mean([r['finish0'] == 'length' for r in rows]):.3f}, large {np.mean([r['finish1'] == 'length' for r in rows]):.3f}.")
    P(f"- Median answer length: small {np.median([r['n_gen0'] for r in rows]):.0f} tokens, large "
      f"{np.median([r['n_gen1'] for r in rows]):.0f}; median prompt {np.median([r['n_prompt'] for r in rows]):.0f}.")
    vals, cnt = np.unique(Q, return_counts=True)
    P(f"- Check (i): {len(vals)} distinct scores, largest tie {cnt.max()} units; quantiles 1/10/50/90/99%: "
      + ", ".join(f"{v:.3f}" for v in np.quantile(Q, [.01, .1, .5, .9, .99])) + ".\n")
    X, names = design(rows)
    P("| score | AUC for a wrong small-model answer | Spearman with W | R^2 on the settings, log |\n|---|---|---|---|")
    for k, lab in SCORES.items():
        v = np.array([np.nan if r.get(k) is None else r[k] for r in rows], float)
        m = np.isfinite(v)
        if m.sum() > 100 and 0 < Y0[m].mean() < 1:
            P(f"| {lab} | {auc(v[m], 1 - Y0[m]):.3f} | {stats.spearmanr(v[m], W[m])[0]:.3f} | "
              f"{ols(np.log(v[m] + shift), X[m], g[m])[2]:.3f} |")

    y = np.log(Q + shift)
    coef, se, r2, eta = ols(y, X, g)
    P(f"\n## B. Check (ii): the settings and the score, log(Q + {shift})\n\nR^2 = {r2:.3f} (raw Q: {ols(Q, X, g)[2]:.3f}). "
      f"The note asks for 0.1 to 0.9. Problems alone explain {1 - np.sum(demean(y, g) ** 2) / np.sum((y - y.mean()) ** 2):.3f}.\n")
    P("| setting | coefficient (t) | R^2 drop without it |\n|---|---|---|")
    varies = [(j, c) for j, c in enumerate(SETTINGS) if np.ptp(X[:, j]) > 0]     # the pool has no unrelated text
    for j, c in varies:
        P(f"| {LABEL[c]} | {coef[1 + j]:.4f} ({coef[1 + j] / se[1 + j]:.1f}) | {r2 - ols(y, np.delete(X, j, 1), g)[2]:.4f} |")
    P("| template | " + ", ".join(f"{coef[4 + k]:.3f} ({coef[4 + k] / se[4 + k]:.1f})" for k in range(3))
      + f" | {r2 - ols(y, X[:, :3], g)[2]:.4f} |")

    P("\n## C. Additivity: a setting's slope for easy and hard problems\n")
    P("Judge by the size of the change: the mean score comes from the same answers, which inflates t.\n")
    m = np.bincount(g, y) / np.bincount(g)
    mc = m[g] - m.mean()
    cw, sw, _, _ = ols(demean(y, g), demean(np.column_stack([X, X[:, :3] * mc[:, None]]), g), g, intercept=False)
    q10, q90 = np.quantile(m - m.mean(), [.1, .9])
    P("| setting | slope, easy (10%) | slope, hard (90%) | t of the change |\n|---|---|---|---|")
    for j, c in varies:
        b, d = cw[j], cw[X.shape[1] + j]
        P(f"| {LABEL[c]} | {b + d * q10:.4f} | {b + d * q90:.4f} | {d / sw[X.shape[1] + j]:.1f} |")

    P("\n## D. Spread of the residual by setting\n\n| setting | sd of eta-hat by group | largest / smallest |\n|---|---|---|")
    for c in [c for _, c in varies] + ["template"]:
        v = np.array([r[c] for r in rows], float)
        if c in ("n_examples", "template"):
            groups = [v == l for l in np.unique(v)]
        else:
            t1, t2 = np.quantile(v, [1 / 3, 2 / 3]); groups = [v <= t1, (v > t1) & (v <= t2), v > t2]
        sd = [eta[k].std() for k in groups]
        P(f"| {LABEL.get(c, c)} | " + ", ".join(f"{s:.3f}" for s in sd) + f" | {max(sd) / min(sd):.2f} |")

    P("\n## E. Check (iii): the net effect by decile of the score\n")
    P("| decile | Q up to | small correct | large correct | E(W - c) | se |\n|---|---|---|---|---|---|")
    edges = np.quantile(Q, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, Q, side="right") - 1, 0, 9)
    w = W - cost
    for k in range(10):
        s = b == k
        mu, sk = cluster_mean(w[s], np.unique(g[s], return_inverse=True)[1])
        P(f"| {k + 1} | {edges[k + 1]:.3f} | {Y0[s].mean():.3f} | {Y1[s].mean():.3f} | {mu:+.3f} | {sk:.3f} |")
    a, tot = best_threshold(Q, w)
    P(f"\nBest threshold on these units: treat the top {np.mean(Q > a):.1%} of scores (Q > {a:.3f}), utility {tot / n:.4f}; "
      f"treating everyone gives {w.mean():.4f} and no one 0.")

    P("\n## F. Is one threshold enough?\n")
    lo, hi, tb = best_band(Q, w)
    P(f"- On the same units the best band treats scores between the {np.mean(Q <= lo):.0%} and {np.mean(Q <= hi):.0%} points, "
      f"utility {tb / n:.4f}, against {tot / n:.4f} for the best threshold. It is never smaller on the same units.")
    r = band_against_threshold(Q, w, g)
    d = r[:, 1] - r[:, 0]
    P(f"- Chosen on half of the problems and valued on the other half (200 splits): threshold {r[:, 0].mean():.4f}, band "
      f"{r[:, 1].mean():.4f}; band minus threshold {d.mean():+.4f}, positive in {np.mean(d > 0):.0%} of splits.")
    top, mid = Q > np.quantile(Q, 0.9), (Q > np.quantile(Q, 0.6)) & (Q <= np.quantile(Q, 0.9))
    s = top | mid
    z = np.where(top[s], w[s], 0.0)
    cf, sf, _, _ = ols(w[s], top[s].astype(float)[:, None], g[s])
    P(f"- Net effect in the top tenth of scores {z.sum() / top.sum():+.3f}, less that of the 60-90% range: "
      f"{cf[1]:+.3f} (se {sf[1]:.3f}). Clearly negative means the gain falls again for the hardest problems.\n")
    return "\n".join(out)


def pool_cost(infos, rate):
    out = ["# Check (iv): a 20,000-unit pool\n", "| model | units | hours of generation | GPU-hours for 20,000 | dollars |", "|---|---|---|---|---|"]
    total = 0.0
    by_model = {}                                                   # shards of one run are added up
    for i in infos:
        m = by_model.setdefault(i["model"], dict(i, units=0, seconds_generate=0.0))
        m["units"] += i["units"]; m["seconds_generate"] += i["seconds_generate"]
    for i in by_model.values():
        h = i["seconds_generate"] / 3600
        full = h * i["gpus"] * 20000 / max(i["units"], 1)
        total += full
        out.append(f"| {os.path.basename(i['model'].rstrip('/'))} | {i['units']} | {h:.2f} | {full:.1f} | {full * rate:.2f} |")
    out.append(f"\nTogether {total:.1f} GPU-hours, about ${total * rate:.2f} at ${rate} per GPU-hour.\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows")
    ap.add_argument("--info", nargs="*", default=[])
    ap.add_argument("--cost", type=float, default=0.05)
    ap.add_argument("--gpu-rate", type=float, default=0.13, help="dollars per A40-hour (2026-12-07: $0.15 for 1.2 hours)")
    ap.add_argument("--score", default="Q", choices=sorted(SCORES))
    ap.add_argument("--shift", type=float, default=SHIFT, help="added to the score before the logarithm")
    ap.add_argument("--fake", type=int, default=0)
    ap.add_argument("--fake-band", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = fake_rows(a.fake, a.fake_band) if a.fake else read_jsonl(a.rows)
    parts = [report([r for r in rows if r["set"] == s], s, a.cost, a.score, a.shift) for s in sorted({r["set"] for r in rows})]
    if len(parts) > 1:
        parts.append(report(rows, "both sets together", a.cost, a.score, a.shift))
    if a.info:
        parts.append(pool_cost([read_json(p) for p in a.info], a.gpu_rate))
    with open(a.out, "w") as f:
        f.write("\n".join(parts) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
