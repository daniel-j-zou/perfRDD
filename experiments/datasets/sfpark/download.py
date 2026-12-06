"""Download the SFpark evaluation sensor file (Claude, 2026-12-05).

Requested by the author: "i need data that does not take weeks. find more data" and "and test
them" (2026-12-05), for the dose-schedule (Treatment Intensities) side track.

Source: the SFMTA "SFpark evaluation" page
(https://www.sfmta.com/getting-around/drive-park/demand-responsive-pricing/sfpark-evaluation),
which links three CSVs on Azure blob storage. Only the hourly on-street occupancy file is used
(1,485,448,660 bytes; block x hour, April 2011 - July 2013, with the hourly meter rate):

    https://safitwebapps.blob.core.windows.net/$web/streets/sfpark/SFpark_ParkingSensorData_HourlyOccupancy_20112013.csv

robots.txt of www.sfmta.com (2026-12-05) disallows only Drupal paths (/core/, /admin/, /user/...);
the blob host has no robots.txt (HTTP 400). Nothing in the file is executed.

    python -m experiments.datasets.sfpark.download
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
URL = ("https://safitwebapps.blob.core.windows.net/$web/streets/sfpark/"
       "SFpark_ParkingSensorData_HourlyOccupancy_20112013.csv")
SIZE = 1_485_448_660


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / URL.rsplit("/", 1)[1]
    if out.exists() and out.stat().st_size == SIZE:
        print(f"{out.name}: present")
        return
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (PerfRDD-research/1.0)"})
    part = out.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    part.rename(out)
    print(f"{out.name}: {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
