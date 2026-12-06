"""Covariate screening for the adaptive-retrieval pool (manuscript online_settings.tex, 4.1).

Reads the pilot rows written by popqa_generate.py (500 questions x 8 draws of the settings) and
reports, for each candidate covariate, what the model Q = gamma'X + eta with X independent of
eta needs:
  A. the outcomes and the score: accuracy closed-book and with retrieval, ties and atoms in Q;
  B. how much the covariates move Q: R^2 of Q on X and the drop in R^2 without each covariate;
  C. additivity: with a separate intercept for each question, does the covariate's slope change
     with the question's mean score (easy versus hard questions)?
  D. independence of the residual: quantiles and spread of eta-hat = Q - gamma-hat'X by
     covariate level;
  E. effects on Y(0), Y(1) and W = Y(1) - Y(0), and the differing slope beta_2 (the coefficient
     of X in a regression of W on a cubic in eta-hat and X);
  F. pilot check (iii): the average of W - c by bins of Q, and the threshold maximizing U on the
     pilot units; check (iv): GPU time for the 20,000-unit pool from the measured throughput.
B-D are computed on the raw score and on log Q. Standard errors are clustered by question.

Usage:  python popqa_screen.py --rows rows_pilot.jsonl [--info rows_pilot_info.json] --out report.md
        python popqa_screen.py --fake 4000 --out fake_report.md     (test on simulated rows)
"""
import argparse
import json
import sys

import numpy as np
from scipy import stats

COST = 0.05
CONT = ["typo_rate", "temperature", "history_tokens", "n_examples", "log_pop"]
LABEL = dict(typo_rate="typo rate", temperature="temperature", history_tokens="history tokens",
             n_examples="worked examples", log_pop="log10 popularity", template="template")


def fake_rows(n, seed=0):
    """Simulated pilot rows with the structure of the real ones (for testing the report)."""
    rng = np.random.default_rng(seed)
    nq = n // 8
    a = rng.normal(0, 0.6, nq); pop = rng.normal(3, 1, nq)
    rows = []
    for i in range(nq):
        for d in range(8):
            x = dict(typo_rate=rng.uniform(0, .08), temperature=rng.uniform(0, 1),
                     history_tokens=int(rng.integers(0, 1500)), n_examples=int(rng.integers(0, 5)),
                     template=int(rng.integers(4)), log_pop=pop[i])
            lq = (-0.5 + a[i] - 0.3 * (pop[i] - 3) + 6 * x["typo_rate"] + 0.4 * x["temperature"] * (1 + 0.5 * a[i])
                  + 0.0002 * x["history_tokens"] - 0.05 * x["n_examples"] + 0.1 * (x["template"] == 2)
                  + rng.normal(0, 0.3))
            q = float(np.exp(lq))
            p0 = 1 / (1 + np.exp(-(1.0 - 2 * lq)))
            p1 = 1 / (1 + np.exp(-(0.3 - 0.6 * lq - 8 * x["typo_rate"])))
            rows.append(dict(x, qid=str(i), unit_id=f"{i}_{d}", Q=q, Q_text=q,
                             Y0=int(rng.random() < p0), Y1=int(rng.random() < p1),
                             finish0="stop", finish1="stop", answer_in_passages=int(rng.random() < .6),
                             answer_in_passages_clean=int(rng.random() < .65), n_typos=0))
    return rows


def design(rows, covs, template=True):
    cols, names = [], []
    for c in covs:
        v = np.array([r[c] for r in rows], float)
        if c == "history_tokens":
            v = v / 100.0
        cols.append(v); names.append(c)
    if template:
        t = np.array([r["template"] for r in rows])
        for k in (1, 2, 3):
            cols.append((t == k).astype(float)); names.append(f"template={k}")
    return np.column_stack(cols), names


def ols(y, X, groups, intercept=True):
    """OLS with standard errors clustered by group. Returns coef, se, r2, residuals."""
    Z = np.column_stack([np.ones(len(y)), X]) if intercept else X
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ coef
    ZtZi = np.linalg.pinv(Z.T @ Z)
    _, gi = np.unique(groups, return_inverse=True)
    G = gi.max() + 1
    sc = np.zeros((G, Z.shape[1]))
    np.add.at(sc, gi, Z * e[:, None])
    V = ZtZi @ (sc.T @ sc) @ ZtZi * G / max(G - 1, 1)
    tss = np.sum((y - y.mean()) ** 2) if intercept else np.sum(y ** 2)
    return coef, np.sqrt(np.diag(V)), 1 - np.sum(e ** 2) / tss, e


def demean(v, gi):
    G = gi.max() + 1
    if v.ndim == 1:
        m = np.bincount(gi, v, G) / np.bincount(gi, minlength=G)
        return v - m[gi]
    return np.column_stack([demean(v[:, j], gi) for j in range(v.shape[1])])


def fmt(x, d=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


SCORES = dict(Q="average surprisal, all answer tokens (the note's score)",
              Q_text="average surprisal, without the end-of-answer token",
              Q_max="largest token surprisal", Q_first="surprisal of the first token",
              Q_sum="total surprisal (minus the log-probability of the answer)")


def add_scores(rows):
    """Alternative scores from the stored token log-probabilities of the closed-book answer."""
    for r in rows:
        lp = r.get("logprobs0")
        if lp:
            s = [-x for x in lp]
            r.update(Q_max=max(s), Q_first=s[0], Q_sum=sum(s))
        else:
            r.update(Q_max=r["Q"], Q_first=r["Q"], Q_sum=r["Q"])
    return rows


def auc(score, bad):
    """P(score of a unit with bad = 1 > score of a unit with bad = 0), ties counted half."""
    rk = stats.rankdata(score)
    n1 = bad.sum(); n0 = len(bad) - n1
    return (rk[bad == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def compare_scores(rows):
    out = ["## S. Candidate scores\n",
           "AUC for a wrong closed-book answer (Y(0) = 0); Spearman correlation with W = Y(1) - Y(0); "
           "R^2 of the score (and of its log) on the randomized settings; ties and zeros. "
           "Answer length matters because filler tokens lower an average.\n",
           "| score | AUC, Y(0)=0 | Spearman with W | R^2 settings | R^2 settings, log | distinct | zeros | Spearman with answer length |",
           "|---|---|---|---|---|---|---|---|"]
    gi = np.unique([r["qid"] for r in rows], return_inverse=True)[1]
    Y0 = np.array([r["Y0"] for r in rows]); W = np.array([r["Y1"] - r["Y0"] for r in rows])
    L = np.array([len(r.get("logprobs0") or [1]) for r in rows])
    X, _ = design(rows, ["typo_rate", "temperature", "history_tokens", "n_examples"])
    for k, lab in SCORES.items():
        q = np.array([r[k] for r in rows], float)
        pos = q > 0
        r2 = ols(q, X, gi)[2]
        r2l = ols(np.log(q[pos]), X[pos], gi[pos])[2] if pos.sum() > 50 else np.nan
        out.append(f"| {k}: {lab} | {auc(q, 1 - Y0):.3f} | {stats.spearmanr(q, W)[0]:.3f} | {r2:.3f} | {r2l:.3f} | "
                   f"{len(np.unique(q))} | {np.sum(~pos)} | {stats.spearmanr(q, L)[0]:.3f} |")
    out.append("")
    out.append(f"Answer length: median {np.median(L):.0f} tokens; more than 10 tokens in {np.mean(L > 10):.3f} of units. "
               f"Closed-book accuracy {Y0[L <= 10].mean():.3f} for answers of at most 10 tokens and {Y0[L > 10].mean():.3f} for longer ones.")
    Xl, names = design(rows, ["typo_rate", "temperature", "history_tokens", "n_examples"])
    c, se, r2, _ = ols(np.log(L), Xl, gi)
    out.append("Effect of the settings on log answer length (t): " +
               ", ".join(f"{LABEL.get(nm, nm)} {c[1 + j]:.3f} ({c[1 + j] / se[1 + j]:.1f})" for j, nm in enumerate(names)) +
               f"; R^2 = {r2:.3f}.\n")
    return "\n".join(out)


def report(rows, info=None, score="Q"):
    out = []
    P = lambda *a: out.append(" ".join(str(x) for x in a))
    rows = [r for r in add_scores(rows) if np.isfinite(r[score])]
    qid = np.array([r["qid"] for r in rows])
    _, gi = np.unique(qid, return_inverse=True)
    Q = np.array([r[score] for r in rows]); Y0 = np.array([r["Y0"] for r in rows], float)
    Y1 = np.array([r["Y1"] for r in rows], float); W = Y1 - Y0
    n, G = len(rows), gi.max() + 1

    P(f"# Covariate screening, adaptive retrieval pilot: score {score}\n")
    P(f"{n} units, {G} questions, cost c = {COST}. Score Q = {SCORES[score]}.\n")
    P(compare_scores(rows))
    P("## A. Outcomes and score\n")
    P(f"- Closed-book accuracy E Y(0) = {Y0.mean():.3f}; with retrieval E Y(1) = {Y1.mean():.3f}; "
      f"E W = {W.mean():.3f}; W = +1 / 0 / -1 in {np.mean(W == 1):.3f} / {np.mean(W == 0):.3f} / {np.mean(W == -1):.3f} of units.")
    P(f"- Answer string in the top 5 passages: {np.mean([r['answer_in_passages'] for r in rows]):.3f} "
      f"(typed query), {np.mean([r['answer_in_passages_clean'] for r in rows]):.3f} (clean question).")
    P(f"- Answers cut at the token limit: closed-book {np.mean([r['finish0'] == 'length' for r in rows]):.3f}, "
      f"retrieval {np.mean([r['finish1'] == 'length' for r in rows]):.3f}.")
    vals, counts = np.unique(Q, return_counts=True)
    P(f"- Q: {len(vals)} distinct values among {n}; largest atom {counts.max()} units at Q = {vals[counts.argmax()]:.3g}; "
      f"Q < 1e-4 in {np.mean(Q < 1e-4):.3f}; quantiles 1/10/50/90/99%: "
      + ", ".join(fmt(v, 3) for v in np.quantile(Q, [.01, .1, .5, .9, .99])) + ".")
    pos = Q > 0
    P(f"- Q = 0 exactly in {np.sum(~pos)} units (dropped for the log scale).\n")

    scales = {"raw Q": (Q, np.ones(n, bool)), "log Q": (np.log(np.where(pos, Q, 1.0)), pos)}
    rand = ["typo_rate", "temperature", "history_tokens", "n_examples"]
    for sname, (y_all, keep) in scales.items():
        R = [r for r, k in zip(rows, keep) if k]; y = y_all[keep]; g = gi[keep]
        P(f"## B-D on {sname}\n")
        P("### B. How much each covariate moves the score (OLS, SE clustered by question)\n")
        for label, covs in [("randomized settings", rand), ("settings + popularity", rand + ["log_pop"])]:
            X, names = design(R, covs)
            coef, se, r2, e = ols(y, X, g)
            P(f"**{label}**: R^2 = {r2:.3f}\n")
            P("| covariate | coef | t | R^2 drop without it |"); P("|---|---|---|---|")
            for c in covs + ["template"]:
                drop = [j for j, nm in enumerate(names) if nm == c or (c == "template" and nm.startswith("template"))]
                Xd = np.delete(X, drop, axis=1)
                r2d = ols(y, Xd, g)[2]
                if c == "template":
                    cs = ", ".join(f"{coef[1 + j]:.3f}" for j in drop)
                    ts = ", ".join(f"{coef[1 + j] / se[1 + j]:.1f}" for j in drop)
                else:
                    j = drop[0]; cs = f"{coef[1 + j]:.4f}"; ts = f"{coef[1 + j] / se[1 + j]:.1f}"
                unit = " (per 100 tokens)" if c == "history_tokens" else ""
                P(f"| {LABEL[c]}{unit} | {cs} | {ts} | {r2 - r2d:.4f} |")
            P("")
        # C. additivity within questions
        P("### C. Additivity: does the slope change with the question's mean score?\n")
        P("Within-question regression of the score on the settings and on each setting times the "
          "question's centered mean score m. Slope at the 10th and 90th percentile of m.\n")
        X, names = design(R, rand)
        m = np.bincount(g, y, g.max() + 1) / np.bincount(g, minlength=g.max() + 1)
        mc = m[g] - m.mean()
        inter = X[:, :len(rand)] * mc[:, None]
        Xw = demean(np.column_stack([X, inter]), g); yw = demean(y, g)
        coef, se, _, _ = ols(yw, Xw, g, intercept=False)
        q10, q90 = np.quantile(m - m.mean(), [.1, .9])
        P("| covariate | slope | interaction | t | slope, easy (m 10%) | slope, hard (m 90%) |")
        P("|---|---|---|---|---|---|")
        k = X.shape[1]
        for j, c in enumerate(rand):
            b, d, td = coef[j], coef[k + j], coef[k + j] / se[k + j]
            P(f"| {LABEL[c]} | {b:.4f} | {d:.4f} | {td:.1f} | {b + d * q10:.4f} | {b + d * q90:.4f} |")
        # popularity is constant within a question: compare its pooled slope across question halves
        P("")
        P("### D. Is the residual independent of each covariate?\n")
        X, names = design(R, rand + ["log_pop"])
        _, _, _, e = ols(y, X, g)
        P("Residual of the pooled regression on the settings and popularity, by covariate group "
          "(terciles for continuous covariates). KS p-values ignore the clustering, so treat them "
          "as rough.\n")
        P("| covariate | group | n | sd | 10% | 50% | 90% |"); P("|---|---|---|---|---|---|---|")
        verdict = {}
        for c in rand + ["log_pop", "template"]:
            v = np.array([r[c] for r in R], float)
            if c in ("n_examples", "template"):
                levels = np.unique(v); grp = [(f"{int(l)}", v == l) for l in levels]
            else:
                t1, t2 = np.quantile(v, [1 / 3, 2 / 3])
                grp = [("low", v <= t1), ("mid", (v > t1) & (v <= t2)), ("high", v > t2)]
            sds = []
            for lab, mask in grp:
                ee = e[mask]; sds.append(ee.std())
                P(f"| {LABEL[c]} | {lab} | {mask.sum()} | {ee.std():.3f} | " +
                  " | ".join(f"{x:.3f}" for x in np.quantile(ee, [.1, .5, .9])) + " |")
            ks = stats.ks_2samp(e[grp[0][1]], e[grp[-1][1]]).pvalue
            verdict[c] = (max(sds) / min(sds), ks)
        P("")
        P("| covariate | sd ratio (largest / smallest group) | KS p, first vs last group |"); P("|---|---|---|")
        for c, (rat, ks) in verdict.items():
            P(f"| {LABEL[c]} | {rat:.2f} | {ks:.2g} |")
        P("")

    P("## E. Effects on the outcomes (linear probability, SE clustered by question)\n")
    covs = rand + ["log_pop"]
    X, names = design(rows, covs)
    eta = ols(Q, X, gi)[3]
    eb = (eta - eta.mean()) / eta.std()
    P("| covariate | on Y(0) (t) | on Y(1) (t) | on W (t) | beta_2: on W given eta-hat (t) |"); P("|---|---|---|---|---|")
    fits = [ols(v, X, gi) for v in (Y0, Y1, W)]
    Xb = np.column_stack([eb, eb ** 2, eb ** 3, X])
    fb = ols(W, Xb, gi)
    for j, c in enumerate(names):
        cells = [f"{f[0][1 + j]:.4f} ({f[0][1 + j] / f[1][1 + j]:.1f})" for f in fits]
        cells.append(f"{fb[0][4 + j]:.4f} ({fb[0][4 + j] / fb[1][4 + j]:.1f})")
        unit = " (per 100 tokens)" if c == "history_tokens" else ""
        P(f"| {LABEL.get(c, c)}{unit} | " + " | ".join(cells) + " |")
    P("")
    P("## F. Pilot checks (iii) and (iv)\n")
    edges = np.quantile(Q, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, Q, side="right") - 1, 0, 9)
    P("| Q decile | Q range | E Y(0) | E Y(1) | E(W - c) | se |"); P("|---|---|---|---|---|---|")
    for k in range(10):
        mk = b == k
        w = W[mk] - COST
        P(f"| {k + 1} | {edges[k]:.3f}-{edges[k + 1]:.3f} | {Y0[mk].mean():.3f} | {Y1[mk].mean():.3f} | "
          f"{w.mean():.3f} | {w.std() / np.sqrt(mk.sum()):.3f} |")
    order = np.argsort(-Q)
    gain = np.concatenate([[0.0], np.cumsum((W - COST)[order])]) / n
    kbest = int(np.argmax(gain))
    phistar = Q[order][kbest - 1] if kbest > 0 else np.inf
    P(f"\nOn the pilot units, U(phi) = mean((W - c) 1(Q > phi)) is largest when the {kbest} units with the "
      f"largest scores are treated ({kbest / n:.3f} of units; phi* about {fmt(phistar)}), "
      f"U(phi*) = {gain[kbest]:.4f}, against U = {gain[-1]:.4f} when every unit is treated and 0 when none is.")
    if info:
        rate = info.get("prompt_tokens_per_s")
        sec = info.get("seconds_generate", 0) + info.get("seconds_history", 0)
        P(f"\nCheck (iv): {info['units']} units took {sec:.0f} s of generation "
          f"({rate} prompt tokens per second, {info.get('gpu')}, vLLM {info.get('vllm')}); "
          f"20,000 units would take about {sec * 20000 / info['units'] / 3600:.2f} GPU-hours "
          f"plus {info.get('seconds_load', 0):.0f} s to load the model.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows")
    ap.add_argument("--info")
    ap.add_argument("--fake", type=int, default=0)
    ap.add_argument("--score", default="Q", choices=sorted(SCORES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = fake_rows(a.fake) if a.fake else [json.loads(l) for l in open(a.rows)]
    info = json.load(open(a.info)) if a.info else None
    text = report(rows, info, a.score)
    open(a.out, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
