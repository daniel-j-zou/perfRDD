"""Replay of the online threshold rules on a model-cascade pool (online_settings.tex, Section 4.2).

Author, 2026-12-17: "try the epoch-greedy online learner on these units". The rules are those of
popqa_replay.py (EG of online_regret.tex, last epoch only and pooled) and popqa_replay_sieve.py
(quad, quad-tr, sieve and spline rules), run unchanged: this wrapper stands in for
popqa_covariates, the module that supplies their data, with the cascade's rows and settings.

  rows      rows_<small>_<large>.jsonl from cascade_grade.py (both models on every unit), so the
            pool's exact utility U(phi) = mean{(Y1 - Y0 - c) 1(Q > phi)} is known
  score     log(Q + shift), shift 0.001 by default (the 2026-12-16 pilot: the settings' slopes are
            then nearly equal for easy and hard problems, as the additive first stage assumes)
  X         the randomized settings that vary in the rows: temperature, number of worked examples,
            context length (per 1,000 words; constant 0 in the pool, so dropped) and the template
            dummies

Units are drawn with replacement from the pool; every rule sees X, Q and only the outcome of the
model it chose. Regret is against the best of 97 thresholds (2nd to 98th percentiles of Q).

Usage:
  python cascade_replay.py eg rows.jsonl [--c 0.05] [--sizes 2000 8000 32000] [--reps 100]
  python cascade_replay.py sieve rows.jsonl --rules quad quad-tr dr-sgd [--c 0.05] [...]
  --shift S sets the score's shift; --start P starts both kinds of rule at the P-th percentile of
  Q (default 50, the median; added 2026-12-19, author: "Free replay first")
"""
import os
import runpy
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {"eg": "popqa_replay.py", "sieve": "popqa_replay_sieve.py"}


def cascade_module(shift):
    m = types.ModuleType("popqa_covariates")
    m.COVARIATE_SETS = ("settings",)
    m.OFFSET = shift

    def read_jsonl(path):
        import json
        with open(path) as f:
            return [json.loads(line) for line in f]

    def score_scale(Q, scale="log"):
        Q = np.asarray(Q, float)
        return np.log(Q + shift) if scale == "log" else Q

    def design(rows, cov=None, covariates="settings"):
        t = np.array([r["template"] for r in rows])
        X = np.column_stack([[r["temperature"] for r in rows], [r["n_examples"] for r in rows],
                             [r["context_words"] / 1000 for r in rows], t == 1, t == 2, t == 3]).astype(float)
        return X[:, np.ptp(X, axis=0) > 0]           # the replay standardizes X: drop constants

    m.read_jsonl, m.score_scale, m.design = read_jsonl, score_scale, design
    return m


def main(argv):
    shift = 0.001
    if "--shift" in argv:
        i = argv.index("--shift")
        shift = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if not argv or argv[0] not in SCRIPTS:
        sys.exit(__doc__)
    which, rows, rest = argv[0], argv[1], argv[2:]
    sys.modules["popqa_covariates"] = cascade_module(shift)
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "no_cov.npz")       # the scripts load a covariate file; none is used
        np.savez(empty)
        sys.argv = [SCRIPTS[which], rows, empty, "--covariates", "settings", "--scale", "log"] + rest
        print(f"cascade replay: {which} rules on {rows}, score log(Q + {shift})", flush=True)
        runpy.run_path(os.path.join(HERE, SCRIPTS[which]), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
