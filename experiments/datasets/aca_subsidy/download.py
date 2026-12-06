"""Download the public files for the ACA premium-subsidy dose setting (Claude, 2026-12-05).

Requested by the author: "Get the data" (2026-12-05), after the ACA marketplace subsidy
schedule was proposed as a dose-schedule setting with a binary outcome (insured).

Sources (direct links, no login; checked 2026-12-05):

    ACS 1-year PUMS, United States person and household files (csv_pus.zip, csv_hus.zip):
        https://www2.census.gov/programs-surveys/acs/data/pums/<year>/1-Year/
        years 2014-2019 and 2021-2024 (~0.8-0.9 GB a year; 2020 has no standard 1-year
        file, only the experimental release; 2025 is not out on 2026-12-05)
        data dictionaries: https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/
    CPS ASEC public-use CSVs, survey years 2021-2026 (income and coverage years 2020-2025;
    ~140-170 MB each), with the record layouts and the full dictionary:
        https://www2.census.gov/programs-surveys/cps/datasets/<year>/march/
    Survey years 2016-2020 are already in ``../cps_medicaid/data/raw/``.

robots.txt of www2.census.gov (fetched 2026-12-05) disallows only the named crawlers
RavenCrawler, MegaIndex, MegaIndex.ru/2.0, BLP_bbot, BLP_bbot/0.1 and TweetmemeBot, and
sets Crawl-delay: 30 for Applebot, Googlebot, Yahoo! Slurp and bingbot; no rule for other
agents. The script waits a few seconds between files.

Files go to ``data/raw/acs/<year>/`` and ``data/raw/cps/<year>/`` and stay zipped; nothing in
them is executed. Idempotent: a file is skipped when present with the server's size; each
download goes to ``<name>.part`` first.

    python -m experiments.datasets.aca_subsidy.download             # everything (~9.5 GB)
    python -m experiments.datasets.aca_subsidy.download --check     # sizes on disk only
    python -m experiments.datasets.aca_subsidy.download --only cps
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
ACS = "https://www2.census.gov/programs-surveys/acs/data/pums/{y}/1-Year/{f}"
DICT = "https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/{f}"
CPS = "https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/{f}"
UA = "Mozilla/5.0 (PerfRDD-research-download/1.0; python urllib)"
PAUSE = 3.0

ACS_YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024]
CPS_YEARS = [2021, 2022, 2023, 2024, 2025, 2026]


def acs_dict(y: int) -> str:
    return f"PUMSDataDict{y % 100}.txt" if y <= 2016 else f"PUMS_Data_Dictionary_{y}.csv"


def jobs(only=None):
    out = []
    if only in (None, "cps"):
        for y in CPS_YEARS:
            yy = y % 100
            for f in [f"asecpub{yy}csv.zip", f"asec{y}_ddl_pub_full.pdf",
                      "persfmt.txt", "famlfmt.txt", "hhldfmt.txt"]:
                out.append((CPS.format(y=y, f=f), RAW / "cps" / str(y) / f))
    if only in (None, "acs"):
        for y in ACS_YEARS:
            out.append((DICT.format(f=acs_dict(y)), RAW / "acs" / str(y) / acs_dict(y)))
            for f in ["csv_hus.zip", "csv_pus.zip"]:
                out.append((ACS.format(y=y, f=f), RAW / "acs" / str(y) / f))
    return out


def _size(url: str):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
    return int(n) if n else None


def _fetch(url: str, dest: Path) -> None:
    expected = _size(url)
    if dest.exists() and dest.stat().st_size > 0 and (expected is None or dest.stat().st_size == expected):
        print(f"[skip]  {dest.relative_to(RAW)}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[fetch] {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if expected is not None and part.stat().st_size != expected:
        raise IOError(f"size mismatch for {url}: {part.stat().st_size} vs {expected}")
    part.rename(dest)
    print(f"[done]  {dest.relative_to(RAW)}  {dest.stat().st_size / 1e6:.1f} MB", flush=True)
    time.sleep(PAUSE)


def main(only=None, check=False):
    for url, dest in jobs(only):
        if check:
            size = dest.stat().st_size / 1e6 if dest.exists() else 0.0
            print(f"{'ok ' if size else '-- '} {str(dest.relative_to(RAW)):45s} {size:8.1f} MB")
        else:
            _fetch(url, dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", choices=["acs", "cps"])
    a = ap.parse_args()
    main(a.only, a.check)
