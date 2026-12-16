"""Census 2000 tract tables and the 2000-2010 tract crosswalk, from www2.census.gov.

Qualified Census Tracts for credits awarded in 2003-2012 were set from the 2000 census. This
script reads four of the 76 data segments of Summary File 3 and the geographic header for each
state, keeps the census-tract rows (summary level 140) of the tables listed in ``TABLES``, and
deletes the zips. About 900 MB is transferred; about 15 MB stays on disk.

    python -m experiments.datasets.us_tracts_qct.download

HUD's project file is shared with ``us_tracts_lic`` (``data/raw/lihtc_hud.csv`` there). HUD's
own designation tables are a browser download (README.md).
"""
from __future__ import annotations

import io
import re
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent / "data" / "raw"
TRACTS = RAW / "sf3_tracts_2000.csv.gz"
CROSSWALK = RAW / "us2010trf.txt"
BASE = "https://www2.census.gov/census_2000/datasets/Summary_File_3/"
CROSSWALK_URL = "https://www2.census.gov/geo/docs/maps-data/data/rel/trf_txt/us2010trf.txt"
AGENT = {"User-Agent": "generic-client/1.0"}
SEGMENTS = ("01", "06", "07", "56")
TABLES = ("P001", "P005", "P007", "P008", "P010", "P014", "P052", "P053", "P076", "P077", "P087",
          "H006", "H007")
STATES = {
    "al": "Alabama", "ak": "Alaska", "az": "Arizona", "ar": "Arkansas", "ca": "California",
    "co": "Colorado", "ct": "Connecticut", "de": "Delaware", "dc": "District_of_Columbia",
    "fl": "Florida", "ga": "Georgia", "hi": "Hawaii", "id": "Idaho", "il": "Illinois",
    "in": "Indiana", "ia": "Iowa", "ks": "Kansas", "ky": "Kentucky", "la": "Louisiana",
    "me": "Maine", "md": "Maryland", "ma": "Massachusetts", "mi": "Michigan", "mn": "Minnesota",
    "ms": "Mississippi", "mo": "Missouri", "mt": "Montana", "ne": "Nebraska", "nv": "Nevada",
    "nh": "New_Hampshire", "nj": "New_Jersey", "nm": "New_Mexico", "ny": "New_York",
    "nc": "North_Carolina", "nd": "North_Dakota", "oh": "Ohio", "ok": "Oklahoma", "or": "Oregon",
    "pa": "Pennsylvania", "ri": "Rhode_Island", "sc": "South_Carolina", "sd": "South_Dakota",
    "tn": "Tennessee", "tx": "Texas", "ut": "Utah", "vt": "Vermont", "va": "Virginia",
    "wa": "Washington", "wv": "West_Virginia", "wi": "Wisconsin", "wy": "Wyoming"}
# name, first and last character (1-based) in the geographic header record
GEO = {"sumlev": (9, 11), "geocomp": (12, 13), "logrecno": (19, 25), "state": (30, 31),
       "county": (32, 34), "tract": (56, 61), "msacmsa": (107, 110), "pmsa": (116, 119),
       "arealand": (173, 186), "pop100": (293, 301), "hu100": (302, 310)}


def _get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))
    raise AssertionError


def layout() -> dict:
    """Segment -> ordered cell names, from the Bureau's table matrix (a .doc, read with the
    macOS `textutil`)."""
    doc = RAW / "0SF3_table_matrix.doc"
    if not doc.exists():
        doc.write_bytes(_get(BASE + doc.name))
    text = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(doc)], check=True,
                          capture_output=True).stdout.decode("utf-8", "replace")
    cells: dict = {}
    for name, seg in re.findall(r"\b([PH](?:CT)?\d{3}[A-Z]?\d{3}) +(\d{2})\b", text):
        cells.setdefault(seg, []).append(name)
    return cells


def _unzip(raw: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return z.read(z.namelist()[0])


def state_tracts(st: str, cells: dict) -> pd.DataFrame:
    base = f"{BASE}{STATES[st]}/{st}"
    lines = _unzip(_get(base + "geo_uf3.zip")).decode("latin-1").splitlines()
    g = pd.DataFrame([{k: s[a - 1:b].strip() for k, (a, b) in GEO.items()}
                      for s in lines if s[8:11] == "140" and s[11:13] == "00"])
    for seg in SEGMENTS:
        time.sleep(1)
        names = cells[seg]
        raw = _unzip(_get(f"{base}000{seg}_uf3.zip"))
        width = raw[:raw.index(b"\n")].count(b",") + 1
        if width != 5 + len(names):
            raise ValueError(f"{st} segment {seg}: {width} fields, expected {5 + len(names)}")
        keep = [i for i, n in enumerate(names) if n[:4] in TABLES]
        d = pd.read_csv(io.BytesIO(raw), header=None, usecols=[4] + [5 + i for i in keep],
                        dtype={4: str})
        d.columns = ["logrecno"] + [names[i] for i in keep]
        g = g.merge(d, on="logrecno", how="left", validate="1:1")
    return g


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not CROSSWALK.exists():
        CROSSWALK.write_bytes(_get(CROSSWALK_URL))
        print(CROSSWALK.name, CROSSWALK.stat().st_size, flush=True)
    if TRACTS.exists():
        print("already there:", TRACTS)
        return
    cells, parts = layout(), []
    for st in STATES:
        t0 = time.time()
        parts.append(state_tracts(st, cells))
        print(st, len(parts[-1]), f"{time.time() - t0:.0f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(TRACTS, index=False)
    print("tracts", len(out), "bytes", TRACTS.stat().st_size)


if __name__ == "__main__":
    main()
