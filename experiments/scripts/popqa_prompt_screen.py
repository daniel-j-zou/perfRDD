"""Covariates computed from the prompt (no 8B answer needed) on the PopQA pilot; R^2 and
independence diagnostics for several covariate sets. Exploratory.

Screen behind the research-log entry of 2026-12-06 ("Adaptive retrieval: covariates from the
prompt, and a log score scale"). The adopted covariates are built by popqa_covariates.py.

Usage: python popqa_prompt_screen.py rows_pilot.jsonl passages_pilot.jsonl prompt_screen.npz
"""
import difflib
import json
import os
import sys

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
pas = {}
for l in open(sys.argv[2]):
    p = json.loads(l)
    pas[p["unit_id"]] = p["passages"]
n = len(rows)
Q = np.array([r["Q"] for r in rows])
prop = np.array([r["prop"] for r in rows])

# entity = question minus the relation's template
pre, suf = {}, {}
for k in np.unique(prop):
    qs = sorted({r["question"] for r in rows if r["prop"] == k})
    a = os.path.commonprefix(qs)
    b = os.path.commonprefix([q[::-1] for q in qs])[::-1]
    while a and a[-1].isalnum():
        a = a[:-1]
    while b and b[0].isalnum():
        b = b[1:]
    pre[k], suf[k] = a, b
ent, ent_typos = [], []
for r in rows:
    q, a, b = r["question"], pre[r["prop"]], suf[r["prop"]]
    lo, hi = len(a), len(q) - len(b)
    ent.append(q[lo:hi])
    ops = difflib.SequenceMatcher(None, q, r["query"], autojunk=False).get_opcodes()
    ent_typos.append(sum(1 for tag, i1, i2, _, _ in ops if tag != "equal" and i1 < hi and i2 >= lo))
ent_typos = np.array(ent_typos, float)
print("templates:", {k: (pre[k], suf[k]) for k in list(pre)[:4]}, "...")
print("entity examples:", ent[:5])

f = {}
f["ent_chars"] = np.array([len(e) for e in ent], float)
f["ent_words"] = np.array([len(e.split()) for e in ent], float)
f["ent_digit"] = np.array([any(ch.isdigit() for ch in e) for e in ent], float)
f["ent_paren"] = np.array(["(" in e for e in ent], float)
f["ent_nonascii"] = np.array([any(ord(ch) > 127 for ch in e) for e in ent], float)
f["ent_typos"] = ent_typos
f["other_typos"] = np.array([r["n_typos"] for r in rows], float) - ent_typos
f["prompt_tokens"] = np.array([r["n_prompt0"] for r in rows], float) / 1000
npas = np.array([len(pas[r["unit_id"]]) for r in rows])
print("units with fewer than 5 passages:", int((npas < 5).sum()), "min", npas.min())
s = np.array([([p["score"] for p in pas[r["unit_id"]]] + [0.0] * 5)[:5] for r in rows])
f["bm25_top"] = s[:, 0]
f["bm25_gap"] = s[:, 0] - s[:, 1]
f["bm25_mean"] = s.mean(1)
f["title_sim"] = np.array([max([0.0] + [difflib.SequenceMatcher(None, p["title"].lower(), e.lower()).ratio()
                               for p in pas[r["unit_id"]]]) for r, e in zip(rows, ent)])
f["title_exact"] = np.array([any(p["title"].lower() == e.lower() for p in pas[r["unit_id"]])
                             for r, e in zip(rows, ent)], float)
f["title_count"] = np.array([sum(e.lower() in p["title"].lower() for p in pas[r["unit_id"]])
                             for r, e in zip(rows, ent)], float)
f["log_pop"] = np.array([r["log_pop"] for r in rows])

# cross-fitted text score: ridge on character n-grams of the entity + relation, folds by question
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack, csr_matrix
qid = np.array([r["qid"] for r in rows])
up = np.unique(prop)
P = np.column_stack([(prop == u).astype(float) for u in up])
oof = np.zeros(n)
for tr, te in GroupKFold(5).split(Q, groups=qid):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    A = hstack([v.fit_transform([ent[i] for i in tr]), csr_matrix(P[tr])]).tocsr()
    B = hstack([v.transform([ent[i] for i in te]), csr_matrix(P[te])]).tocsr()
    oof[te] = Ridge(alpha=3.0).fit(A, Q[tr]).predict(B)
f["text_score"] = oof

t = np.array([r["template"] for r in rows])
S = np.column_stack([[r["typo_rate"] * 10 for r in rows], [r["temperature"] for r in rows],
                     [r["history_tokens"] / 1000 for r in rows], [r["n_examples"] for r in rows],
                     t == 1, t == 2, t == 3]).astype(float)
temp = S[:, 1]
REL = P[:, 1:]


def diag(name, X):
    Z = np.column_stack([np.ones(n), X])
    b = np.linalg.lstsq(Z, Q, rcond=None)[0]
    T = Z @ b
    e = Q - T
    r2 = 1 - e.var() / Q.var()
    qq = np.quantile(T, [0.2, 0.4, 0.6, 0.8])
    gi = np.digitize(T, qq)
    sds = np.array([e[gi == j].std() for j in range(5)])
    floor = np.mean(e < -T + 0.01)                 # units within 0.01 of Q = 0
    tt = np.digitize(temp, [1 / 3, 2 / 3])
    st = [e[tt == j].std() for j in range(3)]
    lo, hi = np.quantile(T, [0.025, 0.975])
    print(f"{name:34s} k={X.shape[1]:2d} R2={r2:.3f}  sd(eta) by fifth of g'X: "
          f"{' '.join(f'{v:.2f}' for v in sds)} (ratio {sds.max() / sds.min():.1f})  "
          f"by temp third: {' '.join(f'{v:.2f}' for v in st)}  band width {hi - lo:.2f}")


print("\nsingle features added to the settings (R2 gain):")
base = 1 - np.var(Q - np.column_stack([np.ones(n), S]) @ np.linalg.lstsq(np.column_stack([np.ones(n), S]), Q, rcond=None)[0]) / Q.var()
for k, v in f.items():
    Z = np.column_stack([np.ones(n), S, v])
    r2 = 1 - np.var(Q - Z @ np.linalg.lstsq(Z, Q, rcond=None)[0]) / Q.var()
    print(f"  {k:14s} +{r2 - base:.3f}   corr with Q {np.corrcoef(v, Q)[0, 1]:+.2f}")

ENT = np.column_stack([f[k] for k in ["ent_chars", "ent_words", "ent_digit", "ent_paren", "ent_nonascii"]])
BM = np.column_stack([f[k] for k in ["bm25_top", "bm25_gap", "bm25_mean", "title_sim", "title_exact", "title_count"]])
TY = np.column_stack([f["ent_typos"], f["other_typos"]])
print()
diag("settings", S)
diag("settings + entity typos", np.column_stack([S, TY]))
diag("settings + relation", np.column_stack([S, REL]))
diag("settings + relation + pop", np.column_stack([S, REL, f["log_pop"]]))
diag("settings + entity form", np.column_stack([S, TY, ENT]))
diag("settings + BM25", np.column_stack([S, TY, BM]))
diag("settings + text score", np.column_stack([S, TY, f["text_score"]]))
ALL = np.column_stack([S, TY, REL, f["log_pop"], ENT, BM, f["text_score"], f["prompt_tokens"]])
diag("everything", ALL)
np.savez(sys.argv[3], S=S, TY=TY, REL=REL, ENT=ENT, BM=BM, text=f["text_score"],
         pop=f["log_pop"], ptok=f["prompt_tokens"])
