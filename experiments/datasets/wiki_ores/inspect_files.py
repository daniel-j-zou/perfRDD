"""First look at the Wikipedia flag files: columns, score range, outcome, strata.

The column names are not documented, so nothing is assumed about them. Run from ``code/``:

    python -m experiments.datasets.wiki_ores.inspect_files
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent / "data" / "raw"
SAMPLE = "cutoff_revisions_sample"
CHUNK = 500_000


def read(path: Path, **kw):
    return pd.read_csv(path, sep="\t" if path.suffix == ".tab" else ",", low_memory=False, **kw)


def summarize(path: Path) -> pd.DataFrame:
    """One row per column over the whole file, read in chunks: type, missing share, range, and the
    distinct values when there are at most 12."""
    stats: dict = {}
    n = 0
    for part in read(path, chunksize=CHUNK):
        n += len(part)
        for c in part.columns:
            s = part[c]
            r = stats.setdefault(c, {"type": str(s.dtype), "missing": 0, "min": None, "max": None,
                                     "values": set()})
            r["missing"] += int(s.isna().sum())
            v = s.dropna()
            if len(v) and pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
                r["min"] = v.min() if r["min"] is None else min(r["min"], v.min())
                r["max"] = v.max() if r["max"] is None else max(r["max"], v.max())
            if r["values"] is not None:
                r["values"] |= set(v.unique()[:13].tolist())
                if len(r["values"]) > 12:
                    r["values"] = None
    out = pd.DataFrame(stats).T
    out["missing"] = out.missing / max(n, 1)
    out["values"] = [sorted(map(str, v)) if v is not None else "" for v in out["values"]]
    out.attrs["rows"] = n
    return out


def main() -> int:
    files = sorted(p for p in RAW.glob("*") if p.suffix in (".csv", ".tab"))
    if not files:
        print(f"nothing in {RAW}; see README.md for the three files to download")
        return 1
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 60)
    for f in files:
        s = summarize(f)
        print(f"\n== {f.name}: {s.attrs['rows']:,} rows, {len(s)} columns\n{s.to_string()}")
        unit = s[(s["min"].map(lambda v: v is not None and v >= 0))
                 & (s["max"].map(lambda v: v is not None and v <= 1)) & (s["values"] == "")]
        print("columns that could be a score in [0, 1]:", unit.index.tolist())
        if f.stem == SAMPLE:
            for c in unit.index:
                h = sum((read_col.value_counts(bins=[-0.001] + [k / 20 for k in range(1, 21)])
                         .sort_index() for read_col in
                         (p[c] for p in read(f, usecols=[c], chunksize=CHUNK))))
                print(f"{c}, edits per 0.05 of score:", h.tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
