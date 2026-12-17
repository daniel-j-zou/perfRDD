"""How far do the errors at the false lines move Chile's best line? (Claude, 2026-12-16)

Reads the saved runs of ``false_line_test``. The marginal effect tau at a false line is an error curve in
the distance from the line. Each one is subtracted from the real line's tau at the same distances; the
best line at cost c is where the corrected tau crosses c from below. Printed: the best line as estimated,
and the lowest and highest one over the false lines. A rough guide to the model error, not an interval.

    PYTHONPATH=. python -m experiments.scripts.false_line_shift
"""
from __future__ import annotations

import json

import numpy as np

from experiments.scripts.false_line_test import C_OFF, OUT

COSTS = (0.05, 0.10, 0.15, 0.20)


def crossing(tau, c):
    """Where tau crosses c from below on [458 - 60, 458 + 60]; nan if it does not."""
    g = np.linspace(C_OFF[0], C_OFF[-1], 1201)
    t = np.interp(g, C_OFF, tau) - c
    k = np.flatnonzero((t[:-1] < 0) & (t[1:] >= 0))
    return 458 + g[k[0] + 1] if len(k) == 1 else np.nan


def main():
    for outcome in ("same", "next"):
        for name, files, width in (("all scores on each side", [f"chile_{outcome}_s1"], None),
                                   ("58 below, 52 above", [f"chile_narrow_{outcome}_s1", f"chile_narrow_{outcome}_s2"], None),
                                   ("40 each side", [f"chile_widths_{outcome}_s1"], 80),
                                   ("80 each side", [f"chile_widths_{outcome}_s1"], 160)):
            for f in files:
                rows = [r for r in json.loads((OUT / f"{f}.json").read_text()) if r["level"] == 0
                        and (width is None or r["hi"] - r["lo"] == width)]
                tau = lambda r: np.array(r["models"]["level 0"]["tau"])
                real = next(r for r in rows if r["line"] == 458)
                false = [r for r in rows if r["line"] != 458]
                out = []
                for c in COSTS:
                    v = [crossing(tau(real) - tau(r), c) for r in false]
                    s = "/".join("none" if np.isnan(x) else f"{x:.0f}" for x in (crossing(tau(real), c), np.min(v), np.max(v)))
                    out.append(s)
                err = np.array([tau(r) for r in false]) * 100
                print(f"{outcome:5s}{name:26s} best/lowest/highest at c = 5, 10, 15, 20: " + "  ".join(out)
                      + f" | largest error {np.abs(err[:, 2]).max():.1f} at the line, {np.abs(err[:, [1, 3]]).max():.1f} at 30,"
                      f" {np.abs(err[:, [0, 4]]).max():.1f} at 60; {len(false)} false lines")


if __name__ == "__main__":
    main()
