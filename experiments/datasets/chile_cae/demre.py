"""DEMRE open files for one admission year, and the check of the 475 line.

``frame(year)`` reads the three files under ``data/raw/<year>/{inscripcion,rendicion,
matricula}/`` (extracted from the portal's archives) and links them by ``ID_aux``: one row
per registrant, with the reading/math average of the year (``s``), enrollment in a
university of the centralized system (``y``) and the minimum average of the program the
student enrolled in (``minimum``, from the annex of the enrollment dictionary).

``check(year)`` asks whether a jump in enrollment at 475 can be read as the effect of the
loan. Many universities use 475 as their own minimum, so the jump is split by the minimum
of the program: programs with a minimum of 450 are open on both sides of 475, and only the
loan changes for them there.

Run from ``code/``:  python -m experiments.datasets.chile_cae.demre 2014
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets.fl_school_grades._spreadsheet import read

RAW = Path(__file__).parent / "data" / "raw"


def _one(year: int, kind: str, pattern: str) -> Path:
    hits = sorted((RAW / str(year) / kind).rglob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{RAW / str(year) / kind}: {len(hits)} files match {pattern}; see README.md")
    return hits[0]


def _csv(year: int, kind: str) -> pd.DataFrame:
    return pd.read_csv(_one(year, kind, "*.csv"), sep=";", decimal=",", encoding="latin-1", low_memory=False)


def programs(year: int) -> pd.DataFrame:
    """The program list: university, score weights, minimum average (MINIMO_LEN_MAT), places.

    A program with several tracks is listed once per track; one row per code is kept."""
    rows = list(read(_one(year, "matricula", "*.xlsx"), 1))
    p = pd.DataFrame(rows[1:], columns=rows[0])
    p["CODIGO"] = p.CODIGO.astype(float).astype(int)
    for c in ("MINIMO_LEN_MAT", "MINIMO_PONDERADO", "TOTAL_CUPOS"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    if (p.groupby("CODIGO").MINIMO_LEN_MAT.nunique() > 1).any():
        raise ValueError(f"{year}: a program code with two minimum averages")
    return p.drop_duplicates("CODIGO")


def frame(year: int) -> pd.DataFrame:
    b, c, m = (_csv(year, k) for k in ("inscripcion", "rendicion", "matricula"))
    m = m.merge(programs(year)[["CODIGO", "MINIMO_LEN_MAT"]], left_on="CODIGO_CARRERA",
                right_on="CODIGO", how="left", validate="many_to_one")
    d = c.merge(b[["ID_aux", "SEXO", "INGRESO_BRUTO_FAM", "GRUPO_FAMILIAR", "BEA"]], on="ID_aux", how="left")
    d = d.merge(m[["ID_aux", "MINIMO_LEN_MAT"]].rename(columns={"MINIMO_LEN_MAT": "minimum"}),
                on="ID_aux", how="left", validate="one_to_one")
    d["y"] = d.ID_aux.isin(set(m.ID_aux)).astype(float)
    d["s"] = d.PROMEDIO_LM_ACTUAL.astype(float)
    d["income"] = pd.to_numeric(d.INGRESO_BRUTO_FAM, errors="coerce")
    d["first_time"] = (d.RINDIO_PROCESO == 1) & (d.SITUACION_EGRESO == 1)
    return d


def jump(s, y, cut, h):
    """Local-linear jump in y at ``cut`` (triangular kernel, robust se) and the level below."""
    s, y = np.asarray(s, float), np.asarray(y, float)
    k = np.abs(s - cut) < h
    r = s[k] - cut
    z, w = (r >= 0).astype(float), np.sqrt(1 - np.abs(r) / h)
    A = np.column_stack([np.ones_like(r), z, r, z * r]) * w[:, None]
    Bi = np.linalg.inv(A.T @ A)
    th = Bi @ A.T @ (y[k] * w)
    e = y[k] * w - A @ th
    V = Bi @ ((A * e[:, None]).T @ (A * e[:, None])) @ Bi
    return float(th[1]), float(np.sqrt(V[1, 1])), float(th[0])


def check(year: int) -> None:
    p, d = programs(year), frame(year)
    t = p.groupby("MINIMO_LEN_MAT").agg(programs=("CODIGO", "size"), places=("TOTAL_CUPOS", "sum"),
                                        universities=("UNIVERSIDAD", "nunique"))
    print(f"{year}: {p.UNIVERSIDAD.nunique()} universities; programs by minimum average\n{t.to_string()}")
    f = d[(d.s > 0) & d.first_time]
    print(f"registrants {len(d)}, tested this year {int((d.s > 0).sum())}, first-time new graduates {len(f)}")

    def show(label, y, cut=475.0, sub=f):
        out = [jump(sub.s, y[sub.index], cut, h) for h in (10, 20)]
        print(f"  {label:42s}" + "   ".join(f"h={h}: {100 * j:+.1f} ({100 * se:.1f}) from {100 * b:.1f}"
                                            for h, (j, se, b) in zip((10, 20), out)))
    print("jump in enrollment, points")
    for cut in (450.0, 475.0, 500.0):
        show(f"any program, at {cut:g}", d.y, cut)
    show("programs with minimum 475, at 475", (d.minimum == 475).astype(float))
    show("programs with minimum 450, at 475 (loan)", (d.minimum == 450).astype(float))
    for lo, hi in ((1, 2), (3, 4), (5, 12)):
        show(f"  the same, income bracket {lo}-{hi}", (d.minimum == 450).astype(float), 475.0,
             f[f.income.between(lo, hi)])


if __name__ == "__main__":
    for y in map(int, sys.argv[1:] or ["2014"]):
        check(y)
