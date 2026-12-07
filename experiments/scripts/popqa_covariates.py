"""Covariates of the adaptive-retrieval setting (online_settings.tex, Section 4.1) and the score
scale of its first stage. Author, 2026-12-06: "so only include text score then": the randomized
prompt settings plus a text score read from the question, with the first stage fitted to
log(Q + 0.05). The relation dummies are still written (an earlier choice, "Let's just add the
first two, and then use a log scale"); on the pilot they added 0.001 to R^2 beyond the text
score, which already carries relation type, and raised regret (research log, 2026-12-06).

settings  typo rate x 10, temperature, history tokens / 1000, number of worked examples, and
          dummies for system prompts 1-3 (randomized; see popqa_units.py)
relation  dummies for the PopQA relation (prop); the first relation in sorted order is the
          reference
text      a text score: ridge regression (alpha = 3) of log(Q + 0.05) on TF-IDF character
          2-4-grams of the subject entity (the question minus its relation's template) and
          relation one-hots

Score scale. Retrieving when log(Q + 0.05) > phi is the rule Q > exp(phi) - 0.05, so the
threshold class, D and the utility are the same on either scale; only the first-stage model
changes. Q is an average surprisal, -log of the geometric-mean token probability, so log Q is
a log-log transform of that probability; the offset 0.05 keeps the near-certain answers
(Q close to 0) from dominating.

The relation and the text score are not randomized, so X independent of eta holds only
approximately (pilot diagnostics in the research log, 2026-12-06). The text score is learned
from other questions' Q:
  - on the training rows themselves it is cross-fitted, 5 folds grouped by question;
  - with --apply it is fitted once on all training rows (the pilot) and frozen, then applied to
    other units (the pool), whose questions are disjoint from the pilot's. Only the question
    text and relation of those units are read, so --apply works on a units file before
    generation.

Usage:
  python popqa_covariates.py rows_pilot.jsonl cov_pilot.npz
  python popqa_covariates.py rows_pilot.jsonl cov_pool.npz --apply units_pool.jsonl
"""
import argparse
import json
import os

import numpy as np

OFFSET = 0.05
RIDGE_ALPHA = 3.0
N_FOLDS = 5
COVARIATE_SETS = ("settings", "relation", "text", "relation+text")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def score_scale(Q, scale="log"):
    Q = np.asarray(Q, float)
    return np.log(Q + OFFSET) if scale == "log" else Q


def settings_matrix(rows):
    t = np.array([r["template"] for r in rows])
    return np.column_stack([[r["typo_rate"] * 10 for r in rows], [r["temperature"] for r in rows],
                            [r["history_tokens"] / 1000 for r in rows],
                            [r["n_examples"] for r in rows], t == 1, t == 2, t == 3]).astype(float)


def design(rows, cov=None, covariates="text"):
    """First-stage covariates X: the settings, plus the relation dummies and text score from a
    file written by this script for the same units in the same order."""
    if covariates not in COVARIATE_SETS:
        raise ValueError(f"covariates must be one of {COVARIATE_SETS}")
    X = settings_matrix(rows)
    if covariates == "settings":
        return X
    if list(cov["unit_id"]) != [r["unit_id"] for r in rows]:
        raise ValueError("covariate file and rows list different units")
    parts = [X]
    if "relation" in covariates:
        parts.append(cov["rel"])
    if "text" in covariates:
        parts.append(cov["text"][:, None])
    return np.column_stack(parts)


def templates(rows):
    """Prefix and suffix shared by every question of a relation, cut back to a word boundary."""
    pre, suf = {}, {}
    for k in sorted({r["prop"] for r in rows}):
        qs = sorted({r["question"] for r in rows if r["prop"] == k})
        a = os.path.commonprefix(qs)
        b = os.path.commonprefix([q[::-1] for q in qs])[::-1]
        while a and a[-1].isalnum():
            a = a[:-1]
        while b and b[0].isalnum():
            b = b[1:]
        pre[k], suf[k] = a, b
    return pre, suf


def entities(rows, pre, suf):
    out = []
    for r in rows:
        q, a, b = r["question"], pre[r["prop"]], suf[r["prop"]]
        if not (q.startswith(a) and q.endswith(b)) or len(a) + len(b) >= len(q):
            raise ValueError(f"question does not fit its relation's template: {q!r}")
        out.append(q[len(a): len(q) - len(b)])
    return out


def onehot(prop, relations):
    from scipy.sparse import csr_matrix
    return csr_matrix(np.column_stack([prop == u for u in relations]).astype(float))


def fit_predict(ent_tr, prop_tr, y_tr, ent_te, prop_te, relations):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    A = hstack([v.fit_transform(ent_tr), onehot(prop_tr, relations)]).tocsr()
    B = hstack([v.transform(ent_te), onehot(prop_te, relations)]).tocsr()
    return Ridge(alpha=RIDGE_ALPHA).fit(A, y_tr).predict(B)


def r2(y, X):
    Z = np.column_stack([np.ones(len(y)), X])
    e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return 1 - e.var() / y.var()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("train", help="rows with Q (the pilot)")
    ap.add_argument("out", help="output .npz")
    ap.add_argument("--apply", help="units to score with the frozen text score (the pool)")
    args = ap.parse_args()

    train = read_jsonl(args.train)
    target = read_jsonl(args.apply) if args.apply else train
    if args.apply and {r["qid"] for r in train} & {r["qid"] for r in target}:
        raise ValueError("the applied units share questions with the training rows")
    pre, suf = templates(train + target if args.apply else train)
    for k in pre:
        print(f"  template {k:15s} {pre[k]!r} ... {suf[k]!r}")
    ent_tr = entities(train, pre, suf)
    prop_tr = np.array([r["prop"] for r in train])
    y = score_scale([r["Q"] for r in train])
    rel_tr = sorted(set(prop_tr))

    if args.apply:
        ent_te = entities(target, pre, suf)
        prop_te = np.array([r["prop"] for r in target])
        text = fit_predict(ent_tr, prop_tr, y, ent_te, prop_te, rel_tr)
        unseen = sorted(set(prop_te) - set(rel_tr))
        if unseen:
            print(f"relations not in the training rows (no relation term in the text score): {unseen}")
    else:
        from sklearn.model_selection import GroupKFold
        ent_te, prop_te = ent_tr, prop_tr
        qid = np.array([r["qid"] for r in train])
        text = np.zeros(len(train))
        for tr, te in GroupKFold(N_FOLDS).split(y, groups=qid):
            text[te] = fit_predict([ent_tr[i] for i in tr], prop_tr[tr], y[tr],
                                   [ent_tr[i] for i in te], prop_tr[te], rel_tr)

    relations = sorted(set(prop_te))
    rel = np.column_stack([prop_te == u for u in relations[1:]]).astype(float)
    np.savez(args.out, unit_id=np.array([r["unit_id"] for r in target]), relations=np.array(relations),
             rel=rel, text=text, entity=np.array(ent_te),
             note=np.array(f"text score fitted on {os.path.basename(args.train)}; "
                           f"{'frozen, applied' if args.apply else 'cross-fitted by question'}; "
                           f"target log(Q + {OFFSET})"))
    print(f"{len(target)} units, {len(relations)} relations (reference {relations[0]!r}); wrote {args.out}")

    if all("Q" in r for r in target):
        cov = dict(unit_id=np.array([r["unit_id"] for r in target]), rel=rel, text=text)
        for scale in ("raw", "log"):
            s = score_scale([r["Q"] for r in target], scale)
            line = " ".join(f"{c} {r2(s, design(target, cov, c)):.3f}" for c in COVARIATE_SETS)
            print(f"first-stage R^2 on the {scale} score: {line}")


if __name__ == "__main__":
    main()
