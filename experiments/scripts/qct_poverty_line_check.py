"""Quick look at the housing tax credit rule at the 25 percent poverty line.

Uses files already in hand for `us_tracts_lic`: tract poverty (ACS 2011-2015) and HUD's LIHTC
project file. A census tract with poverty at or above 25 percent is a Qualified Census Tract
(the population cap, the income route and the two-of-three-releases test make it fuzzy), and a
project there earns a 30 percent larger credit. Outcome: at least one project placed in service.
Local linear fits with a triangular kernel and robust standard errors; no bootstrap.

    PYTHONPATH=. python experiments/scripts/qct_poverty_line_check.py
"""
import numpy as np
import pandas as pd

from experiments.datasets.us_tracts_lic import adapter

RAW = adapter.__file__.rsplit("/", 1)[0] + "/data/raw/lihtc_hud.csv"
CUT = 25.0


def jump(q, y, h, cut=CUT):
    """Local linear jump at `cut` (at or above minus below), its standard error, the level just
    below and the number of units within `h`."""
    u = q - cut
    k = np.abs(u) < h
    u, y = u[k], y[k]
    d, w = (u >= 0) * 1.0, 1 - np.abs(u) / h
    X = np.column_stack([d, np.ones_like(u), u, u * d])
    A = np.linalg.inv((X * w[:, None]).T @ X)
    b = A @ (X.T @ (w * y))
    r = (w * (y - X @ b))[:, None] * X
    return b[0], np.sqrt((A @ (r.T @ r) @ A)[0, 0]), b[1], int(k.sum())


def main():
    p = pd.read_csv(RAW, low_memory=False)
    code = [pd.to_numeric(p[c], errors="coerce") for c in ("STATE2KX", "CNTY2KX", "TRACT2KX")]
    ok = code[0].notna() & code[1].notna() & code[2].notna()
    p = p[ok].assign(geoid=[f"{int(s):02d}{int(c):03d}{int(t):06d}" for s, c, t in
                            zip(*(x[ok] for x in code))])
    df = adapter.build()
    df = df[df.state.isin(adapter.STATE_FIPS) & df.pov.notna() & df.mfi_ratio.notna()].copy()
    df["geoid"] = df.geoid.astype(str).str.zfill(11)
    print(f"projects {len(ok)}, with tract code {ok.mean():.3f}, "
          f"code found among 2010 tracts {p.geoid.isin(df.geoid).mean():.3f}; tracts {len(df)}")
    q = df.pov.to_numpy(float)
    metro = (df.metro == 1).to_numpy()
    inc = (df.mfi_ratio > 70).to_numpy()      # unlikely to qualify through income

    late = p[p.YR_PIS.between(2017, 2020)].merge(df[["geoid", "pov"]], on="geoid")
    late = late[late.QCT.isin([1, 2])]
    for h in (5, 10):
        b = jump(late["pov"].to_numpy(float), (late.QCT == 1).to_numpy(float), h)
        print(f"projects 2017-2020 flagged as in a qualified tract, h={h}: jump {b[0]:.3f} "
              f"({b[1]:.3f}), just below {b[2]:.3f}, projects {b[3]}")

    for lo, hi in ((2017, 2020), (2018, 2020), (2005, 2012)):
        y = df.geoid.isin(p.geoid[p.YR_PIS.between(lo, hi)]).to_numpy(float)
        for name, s in (("all", np.ones(len(df), bool)), ("metro", metro), ("metro, income ratio > 70", metro & inc)):
            out = [jump(q[s], y[s], h) for h in (5, 10)]
            print(f"any project {lo}-{hi}, {name}: " + "; ".join(
                f"h={h} jump {100*b[0]:+.2f} ({100*b[1]:.2f}) points, below {100*b[2]:.2f}, n {b[3]}"
                for h, b in zip((5, 10), out)))
    y = df.geoid.isin(p.geoid[p.YR_PIS.between(2017, 2020)]).to_numpy(float)
    for c in (15, 20, 30, 35):
        b = jump(q[metro], y[metro], 5, c)
        print(f"placebo line {c}, metro, h=5: {100*b[0]:+.2f} ({100*b[1]:.2f})")
    x = df[adapter.BASE_X].to_numpy(float)
    g = np.isfinite(x).all(1)
    X = np.column_stack([np.ones(g.sum()), x[g]])
    e = q[g] - X @ np.linalg.lstsq(X, q[g], rcond=None)[0]
    print(f"R2 of poverty on 2010 census counts {1 - e.var() / q[g].var():.3f}, n {g.sum()}")
    n, _ = np.histogram(q[metro], np.arange(20, 30.5, 1))
    print("tracts per point of poverty, 20 to 30:", n.tolist())


if __name__ == "__main__":
    main()
