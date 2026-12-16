"""Read the full file of edits out of the author's download, one parquet file per edition.

The two ``cutoff_revisions_2periods.csv.gz`` parts are streamed straight from ``dataverse_files.zip``
(4.6 GB compressed), so nothing large is unpacked. The stratified samples in the same zip are not
used: the bigger one is wrong at high scores (41 percent of edits above 0.9 undone, against 69 in the
authors' corrected sample), and the corrected one is worth only about 61,000 unweighted edits.

    PYTHONPATH=. python -m experiments.datasets.wiki_ores.extract [--zip ~/Downloads/dataverse_files.zip]
"""
from __future__ import annotations

import argparse
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

RAW = Path(__file__).parent / "data" / "raw"
OUT = RAW.parent / "processed" / "edits"
PARTS = ["cutoff_revisions_2periods.csv.gz.part1", "cutoff_revisions_2periods.csv.gz.part2"]
SMALL = ["README.md", "historical_thresholds.csv", "code.tar.gz"]
# not Wikipedias, or left out by the authors (simplewiki uses the English model)
EXCLUDED = ("wikidatawiki", "eswikibooks", "eswikiquote", "simplewiki")
USE = ["wiki_db", "event_timestamp", "page_id", "page_title", "revision_id", "anon_new_established",
       "revert_timestamp", "has_user_page", "is_controversial", "prob_damaging"]
EDITOR = {"established": 0, "newcomer": 1, "anonymous": 2}


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(d.event_timestamp, errors="coerce")
    r = pd.to_datetime(d.revert_timestamp, errors="coerce")
    title = d.page_title.astype(str)
    out = pd.DataFrame({
        "wiki": d.wiki_db, "time": t, "revision": pd.to_numeric(d.revision_id, errors="coerce"),
        "score": pd.to_numeric(d.prob_damaging, errors="coerce").astype("float32"),
        "hours_to_undo": ((r - t).dt.total_seconds() / 3600).astype("float32"),
        "restored": d.is_controversial.eq("true"),
        "editor": d.anon_new_established.map(EDITOR).fillna(-1).astype("int8"),
        "user_page": d.has_user_page.eq("true"),
        "page": pd.to_numeric(d.page_id, errors="coerce"),
        "title_length": title.str.len().clip(upper=255).astype("int16"),
        "title_digit": title.str.contains(r"[0-9]")})
    ok = (out.time.notna() & out.score.between(0, 1) & (out.editor >= 0) & out.page.notna()
          & out.revision.notna() & ~out.wiki.isin(EXCLUDED))
    return out[ok].astype({"page": "int64", "revision": "int64"})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=Path.home() / "Downloads" / "dataverse_files.zip")
    a = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip) as z:
        for f in SMALL:
            (RAW / f).write_bytes(z.read(f))
    OUT.mkdir(parents=True, exist_ok=True)
    unzip = subprocess.Popen(["unzip", "-p", str(a.zip), *PARTS], stdout=subprocess.PIPE)
    gunzip = subprocess.Popen(["gunzip", "-c"], stdin=unzip.stdout, stdout=subprocess.PIPE)
    unzip.stdout.close()
    reader = pc.open_csv(
        pa.PythonFile(gunzip.stdout, mode="r"), read_options=pc.ReadOptions(block_size=1 << 26),
        parse_options=pc.ParseOptions(escape_char="\\", invalid_row_handler=lambda r: "skip"),
        convert_options=pc.ConvertOptions(include_columns=USE, column_types={c: pa.string() for c in USE}))
    writers, seen, kept, t0 = {}, 0, 0, time.time()
    for k, batch in enumerate(reader):
        d = batch.to_pandas()
        c = _clean(d)
        seen, kept = seen + len(d), kept + len(c)
        for wiki, g in c.groupby("wiki", observed=True):
            tab = pa.Table.from_pandas(g.drop(columns="wiki"), preserve_index=False)
            if wiki not in writers:
                writers[wiki] = pq.ParquetWriter(OUT / f"{wiki}.parquet", tab.schema, compression="zstd")
            writers[wiki].write_table(tab)
        if k % 50 == 0:
            print(f"{seen:,} read, {kept:,} kept, {time.time() - t0:.0f}s", flush=True)
    for w in writers.values():
        w.close()
    if gunzip.wait() or unzip.wait():
        raise RuntimeError("the compressed file did not end cleanly")
    print(f"done: {seen:,} read, {kept:,} kept in {len(writers)} editions, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
