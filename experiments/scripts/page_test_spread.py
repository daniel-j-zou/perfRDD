"""How much the budget curve of a large dose test varies: many random halvings and bootstrap resamples.

The data page uses one halving for its largest sources (CHIP, MIPS), so it cannot show a spread. This script does
the same calculation (``page_test_budget.one_halving``, the page's default settings) in pieces that can run side by
side on the cluster (``experiments/cluster/page_test_spread_array.sbatch``):

- ``halving`` k: seed ``seed + k`` on the data as they are. k = 0 is the page's own result.
- ``draw`` b: one halving of a bootstrap resample of whole clusters, everything refitted, with the seeds the page
  uses for its intervals (``page_test._one_draw``).

    python -m experiments.scripts.page_test_spread run --test mips_qpp:present --kind draw --start 0 --count 10 --out DIR
    python -m experiments.scripts.page_test_spread summary --out DIR

Each finished item is one line of ``DIR/<source>.<setup>.<kind>.<start>.jsonl``; a restarted piece skips those.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from experiments.scripts import page_test as T
from experiments.scripts import page_test_budget as B


def resample(cluster, n, seed):
    """Rows of one bootstrap sample, clusters drawn whole: the draw of ``page_test._one_draw``."""
    rng = np.random.default_rng(seed)
    if cluster is None:
        return rng.integers(0, n, n)
    order, ends = np.argsort(cluster, kind="stable"), np.cumsum(np.bincount(cluster))
    starts = np.r_[0, ends[:-1]]
    take = rng.integers(0, len(ends), len(ends))
    size = (ends - starts)[take]
    return order[np.repeat(starts[take] - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum())]


def one(P, req, kind, k):
    """One halving: of the data (``halving``) or of a resample (``draw``)."""
    seed = req["seed"] + (k if kind == "halving" else 1_000 + k)
    data = B.Data(P, req, None if kind == "halving" else resample(P.cluster, len(P.Y), seed))
    shape = B.shape_of(P, req, data)
    both = B.one_halving(shape, data, seed, P.edges if shape.steps is None else shape.kn)
    return {"kind": kind, "k": k, "gain": np.mean([e["value"]["gain"] for e in both]), "knots": shape.kn, "today": shape.today,
            "each": [{"h": e["h"], "value": e["value"], "own": e["own"], "groups": e["groups"]} for e in both]}


def run(args):
    source, key = args.test.split(":")
    path = Path(args.out) / f"{source}.{key}.{args.kind}.{args.start:03d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["k"] for line in path.read_text().splitlines()} if path.exists() else set()
    todo = [k for k in range(args.start, args.start + args.count) if k not in done]
    if not todo:
        return
    setup, req = T.complete({"source": source, "setup": key})
    t = time.time()
    P = T.load(req)
    print(f"{args.test}: {len(P.Y):,} units loaded in {time.time() - t:.0f} s", flush=True)
    for k in todo:
        t = time.time()
        item = one(P, req, args.kind, k)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
        item.update(seconds=time.time() - t, peak_gb=peak)
        with open(path, "a") as f:
            f.write(json.dumps(T.plain(item)) + "\n")
        print(f"{args.kind} {k}: change {item['gain']:+.5g}, {item['seconds']:.0f} s, peak {peak:.1f} GB", flush=True)


def read(out):
    """{test: {kind: items in order of k}}"""
    tests = {}
    for path in sorted(Path(out).glob("*.jsonl")):
        source, key, kind, _ = path.name.split(".", 3)
        for line in path.read_text().splitlines():
            item = json.loads(line)
            tests.setdefault(f"{source}:{key}", {}).setdefault(kind, {})[item["k"]] = item
    return {t: {kind: [v[k] for k in sorted(v)] for kind, v in kinds.items()} for t, kinds in tests.items()}


def summarize(kinds, sign=1):
    """The change under the budget curve (``sign`` +1 when a higher outcome is better): average and range over the
    halvings, and the bootstrap spread. ``low`` and ``high`` are the average of the halvings -/+ 1.96 bootstrap
    standard deviations; a resample uses one halving, so they allow for the choice of the halves too."""
    half, draws = (sign * np.array([i["gain"] for i in kinds.get(k, [])], float) for k in ("halving", "draw"))
    out = {"halvings": len(half), "draws": len(draws)}
    if len(half):
        out.update(change=half.mean(), first=half[0], smallest=half.min(), largest=half.max(), better=int((sign * half > 0).sum()))
    if len(half) > 1:
        out["sd_halvings"] = half.std(ddof=1)
    if len(draws) > 1:
        out.update(sd_draws=draws.std(ddof=1), draw_mean=draws.mean(), draw_low=np.quantile(draws, 0.025), draw_high=np.quantile(draws, 0.975))
        if len(half):
            out.update(low=half.mean() - 1.96 * out["sd_draws"], high=half.mean() + 1.96 * out["sd_draws"])
    if len(half):                                                    # by score group: dose now, new dose, change, share of the units
        each = np.array([[e["groups"] for e in i["each"]] for i in kinds["halving"]], float).mean(1)
        out["groups"] = [dict(now=g[0], best=g[1], best_low=lo[1], best_high=hi[1], change=sign * g[2], share=g[3])
                         for g, lo, hi in zip(each.mean(0).T, each.min(0).T, each.max(0).T)]
    return out


def summary(args):
    setups = json.loads(T.SETUPS.read_text())
    result = {}
    for test, kinds in read(args.out).items():
        source, key = test.split(":")
        setup = next(s for s in setups[source]["setups"] if s["key"] == key)
        result[test] = s = summarize(kinds, 1 if setup["goal"] == "higher" else -1)
        s["label"] = setup["label"]
        print(f"{test} ({setup['label']}): " + ", ".join(f"{k} {v:.4g}" for k, v in s.items() if isinstance(v, (int, float))))
    (Path(args.out) / "summary.json").write_text(json.dumps(T.plain(result), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--test", required=True, help="source:setup, as in datasets/catalog/tests.json")
    r.add_argument("--kind", required=True, choices=["halving", "draw"])
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--count", type=int, default=1)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    (run if args.what == "run" else summary)(args)


if __name__ == "__main__":
    main()
