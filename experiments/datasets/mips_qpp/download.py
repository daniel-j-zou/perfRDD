"""Download the QPP Experience public-use files, performance years 2017-2024 (Claude, 2026-12-05).

Requested by the author: "i need data that does not take weeks. find more data" and "and test
them" (2026-12-05), for the dose-schedule (Treatment Intensities) side track.

Source: the data.cms.gov catalog (https://data.cms.gov/data.json, dataset "Quality Payment
Program Experience"), which lists one CSV per performance year under the static path
/sites/default/files/ (about 0.35-0.4 GB each). Data dictionary:
https://data.cms.gov/sites/default/files/2024-04/2022%20QPP%20Experience%20Report%20Public%20Use%20Files%20Data%20Dictionary.pdf

robots.txt of data.cms.gov (2026-12-05) disallows /core/, /profiles/, /admin/, /search/, /user/*,
/data-api/v1/download-request and the dataset-view tracker for all agents ("Disallow: /" only for
Arquivo-web-crawler and two other named bots) and asks for a 10-second crawl delay. The server
also answers HTTP 429 after about 1 GB in quick succession, so the script waits 10 seconds
between files and 10 minutes after a 429 (three tries per file).

Files go to ``data/raw/puf_<year>.csv``; nothing in them is executed. A file is skipped when it
is present and larger than 100 MB.

    python -m experiments.datasets.mips_qpp.download
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
BASE = "https://data.cms.gov/sites/default/files/"
FILES = {
    2017: "2023-04/d117f544-48ac-40be-9c30-74868837f587/2017_puf_qppar_QPPAR_17663.csv",
    2018: "2023-04/d2a19b56-7a5f-49c7-b78d-4d0dd49b9391/2018_puf_qppar-QPPAR-17662.csv",
    2019: "2023-04/f9ef9f64-91d8-49a2-a1be-5a48bbdcc1e9/2019_puf_qppar_QPPAR-17661.csv",
    2020: "2023-04/fb3758dd-6ace-4ddb-863b-1b895cef4d7e/2020_puf_qppar_QPPAR-17660.csv",
    2021: "2023-05/0bac88bc-a4c8-4dff-bdbf-660d24e6a689/2021_puf_QPPAR-18260.csv",
    2022: "2024-04/a963b1e9-d6d2-47a5-a385-80e37884aca2/2022_puf.csv",
    2023: "2025-07/03fd602a-7b94-4a2b-ae69-772f52ccec85/puf_output_file_output.csv",
    2024: "2026-05/b86ecc53-1a18-44cb-b09b-b4a409583751/puf_output_file_output.csv",
}
UA = {"User-Agent": "Mozilla/5.0 (PerfRDD-research/1.0)"}


def fetch(year: int, rel: str, tries: int = 3) -> None:
    out = RAW / f"puf_{year}.csv"
    if out.exists() and out.stat().st_size > 100e6:
        print(f"{year}: present ({out.stat().st_size} bytes)")
        return
    part = out.with_suffix(".part")
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + rel, headers=UA), timeout=300) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            part.rename(out)
            print(f"{year}: {out.stat().st_size} bytes")
            return
        except urllib.error.HTTPError as e:
            print(f"{year}: HTTP {e.code} (try {t + 1})")
            if e.code != 429:
                raise
            time.sleep(600)
    raise RuntimeError(f"{year}: still rate-limited after {tries} tries; rerun later")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for y, rel in FILES.items():
        fetch(y, rel)
        time.sleep(10)


if __name__ == "__main__":
    main()
