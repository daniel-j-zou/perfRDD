"""Wikipedia edits colored as possibly damaging, January 2019 - March 2020.

A model (ORES) gives each edit a probability of being damaging. An edit above a line gets a color
on the pages that volunteer patrollers read. Each language edition has three lines ("maybe",
"likely", "very likely damaging"), and they changed two to four times in the period.

Q   : the probability (0-1), as sent out when the edit was made.
D   : 1{Q > line}; the line is the one in force in that edition on that date.
Y   : 1 if somebody undid the edit within 48 hours. Rebuilt here from the two time stamps: the
      file's own ``reverted_in_48h`` compares thousands of seconds with a limit in seconds, so it
      marks every edit undone at any later date in the file.
X   : what is known without reading the edit: editor not signed in, new editor, editor has a user
      page, hour and weekend, how old the page is (rank of its number within the edition), length
      of the title, a digit in the title.

All edits are used (``extract.py``), so no sampling weights. Edits by bots, edits undone by bots and
edits undone by their own author are not in the file.
Source: TeBlunthuis, Hill and Halfaker, doi:10.7910/DVN/E0RYJ4, CC0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments._core.sample import RDDSample
from experiments.datasets.wiki_ores.extract import OUT, RAW

LINES = {"maybe": "damaging_maybebad_min_value", "likely": "damaging_likelybad_min_value",
         "very": "damaging_verylikelybad_min_value"}
LAST = pd.Timestamp("2020-03-29")                # later edits have no full 48 hours in the file
X_COLS = ["anonymous", "newcomer", "user_page", "hour_sin", "hour_cos", "weekend", "page_rank",
          "title_length", "title_digit"]


def lines() -> pd.DataFrame:
    """One row per edition and date on which the settings were deployed."""
    h = pd.read_csv(RAW / "historical_thresholds.csv", low_memory=False)
    h["start"] = pd.to_datetime(h.deploy_dt, utc=True).dt.tz_localize(None)
    for k, c in LINES.items():
        v = pd.to_numeric(h[c], errors="coerce")
        h[k] = v.where(v > 0)
    return h.dropna(subset=["maybe", "likely"])[["wiki_db", "start", *LINES]].sort_values("start")


def editions() -> list:
    return sorted(p.stem for p in OUT.glob("*.parquet"))


def build(wiki: str) -> pd.DataFrame:
    """All edits of one edition with the lines in force and the outcomes."""
    f = OUT / f"{wiki}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing; run `python -m experiments.datasets.wiki_ores.extract`"
                                " (README.md).")
    d = pd.read_parquet(f).drop_duplicates("revision").sort_values("time")
    h = lines()
    d["time"] = d.time.astype("datetime64[ns]")
    d = pd.merge_asof(d[d.time < LAST], h[h.wiki_db == wiki].drop(columns="wiki_db").astype(
        {"start": "datetime64[ns]"}), left_on="time", right_on="start")
    d = d[d.maybe.notna()].reset_index(drop=True)
    ang = 2 * np.pi * (d.time.dt.hour + d.time.dt.minute / 60) / 24
    d["undone_48h"] = (d.hours_to_undo <= 48).astype("float32")
    d["undone_2h"] = (d.hours_to_undo <= 2).astype("float32")
    d["undone_ever"] = d.hours_to_undo.notna().astype("float32")
    d["anonymous"] = (d.editor == 2).astype("float32")
    d["newcomer"] = (d.editor == 1).astype("float32")
    d["user_page"] = d.user_page.astype("float32")
    d["hour_sin"], d["hour_cos"] = np.sin(ang).astype("float32"), np.cos(ang).astype("float32")
    d["weekend"] = (d.time.dt.dayofweek >= 5).astype("float32")
    d["page_rank"] = d.page.rank(pct=True).astype("float32")
    d["title_length"] = np.log1p(d.title_length).astype("float32")
    d["title_digit"] = d.title_digit.astype("float32")
    return d.drop(columns=["revision", "page", "editor", "start"])


def load(wiki: str = "itwiki", line: str = "likely", n: int = 500_000, seed: int = 0) -> RDDSample:
    """One edition and one line, at most ``n`` edits drawn at random. Q is the score on the log-odds
    scale minus the line in force, so the threshold is 0. ``extras["between"]`` marks the edits
    between the neighbouring lines, where only this line changes the color."""
    d = build(wiki)
    d = d[(d.score > 0.001) & (d.score < 0.999) & d[line].notna()]
    if n < len(d):
        d = d.sample(n, random_state=seed)
    logit = lambda p: np.log(p / (1 - p))                                     # noqa: E731
    q, at = d.score.to_numpy(float), d[line].to_numpy(float)
    k = list(LINES).index(line)
    lo = d[list(LINES)[k - 1]].to_numpy(float) if k > 0 else np.zeros(len(d))
    hi = d[list(LINES)[k + 1]].to_numpy(float) if k < 2 else np.ones(len(d))
    return RDDSample(
        Q=logit(q) - logit(at), X=d[X_COLS].to_numpy(float), Y=d.undone_48h.to_numpy(float),
        threshold=0.0, name=f"wiki_ores_{wiki}_{line}", feature_names=list(X_COLS),
        description=f"{wiki}: edits; Q = log-odds of 'damaging' minus the '{line}' line; "
                    "Y = undone within 48 hours.",
        citation="TeBlunthuis, Hill and Halfaker (2021), doi:10.7910/DVN/E0RYJ4",
        extras={"score": q, "line": at, "time": d.time.to_numpy(),
                "between": (q > lo) & (q <= hi)})
