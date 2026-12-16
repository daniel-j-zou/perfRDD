"""Why the published jumps at the Wikipedia flag lines are larger than the ones in the full data.

Fits the paper's kind of model (logit, own slope on each side of the line, edition effects, edits
within 0.03) on the authors' two stratified samples, with two sets of weights:

  authors   share of the group in the population / share of the group in the fitted edits, where the
            population count runs over all scores but only edits within 0.03 of the line are fitted
            (their ``fit_rdds_base.R``);
  design    1 / sampling rate of the group.

A maximum-likelihood fit, not their Bayesian one. Needs the four sample files in one directory:

    unzip ~/Downloads/dataverse_files.zip 'cutoff_revisions_sample*' 'threshold_strata_counts*' -d DIR
    PYTHONPATH=. python -m experiments.scripts.wiki_flag_published_check DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets.wiki_ores import adapter as A
from experiments.datasets.wiki_ores.extract import EXCLUDED

H = 0.03
LABEL = {"maybe": "maybebad", "likely": "likelybad", "very": "verylikelybad"}


def logit_fit(X, y, w):
    b = np.zeros(X.shape[1])
    for _ in range(30):
        m = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve((X * (w * m * (1 - m))[:, None]).T @ X + 1e-8 * np.eye(len(b)),
                               X.T @ (w * (y - m)))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def load(sample: Path, strata: Path) -> pd.DataFrame:
    d = pd.read_csv(sample, usecols=["wiki_db", "event_timestamp", "reverted_in_48h", "strata",
                                     "prob_damaging"], escapechar="\\", low_memory=False)
    d = d[~d.wiki_db.isin(EXCLUDED)]
    d["time"] = pd.to_datetime(d.event_timestamp, errors="coerce")
    d["q"] = pd.to_numeric(d.prob_damaging, errors="coerce")
    d["y"] = d.reverted_in_48h.astype(str).str.lower().map({"true": 1.0, "false": 0.0})
    s = pd.read_csv(strata).set_index("strata")
    d["total"], d["design"] = d.strata.map(s["count"]), d.strata.map(1 / s.fraction)
    d["label"] = d.strata.str.extract(r"nearest\.threshold_([a-z]+)")[0]
    d = d[d.time.notna() & d.q.notna() & d.total.notna()].sort_values("time")
    d = pd.merge_asof(d, A.lines(), left_on="time", right_on="start", by="wiki_db")
    D = np.column_stack([d.q - d[k] for k in A.LINES])
    k = np.where(np.isnan(D), 9, np.abs(D)).argmin(1)
    d["near"], d["u"] = np.array(list(A.LINES))[k], D[np.arange(len(d)), k]
    return d[d.start.notna() & (d["u"].abs() <= H) & d.y.notna()]


def main(folder: str) -> None:
    p = Path(folder)
    for tag in ("", "_vlbfix"):
        d = load(p / f"cutoff_revisions_sample{tag}.csv", p / f"threshold_strata_counts{tag}.csv")
        print(f"\ncutoff_revisions_sample{tag}.csv")
        for ln in A.LINES:
            g = d[d.near == ln].copy()
            g = g[g.wiki_db.map(g.wiki_db.value_counts()) >= 3]
            n = g.groupby("strata").strata.transform("size")
            g["authors"] = (g.total / g.drop_duplicates("strata").total.sum()) / (n / len(g))
            above, u = (g["u"] > 0).to_numpy(float), g["u"].to_numpy(float)
            right = (g.label == LABEL[ln]).to_numpy()
            W = pd.get_dummies(g.wiki_db).to_numpy(float)
            out = []
            for w in ("authors", "design"):
                v = (g[w] / g[w].mean()).to_numpy()
                b = logit_fit(np.column_stack([above, u, u * above, W]), g.y.to_numpy(), v)
                lin = W @ b[3:]
                lo, hi = (100 * np.average(1 / (1 + np.exp(-lin - z)), weights=v) for z in (0, b[0]))
                out.append(f"{w} weights {lo:.1f} -> {hi:.1f}")
            print(f"  {ln:7s} n {len(g):,}: " + "; ".join(out) + "; group labelled with the right line: "
                  f"{100 * right[above == 0].mean():.0f}% below, {100 * right[above == 1].mean():.0f}% above")


if __name__ == "__main__":
    main(sys.argv[1])
