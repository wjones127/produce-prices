"""Pass/fail check of the shared trend g(t) against the BLS CPI-U fresh fruits and vegetables index.

Series: CUSR0000SAF113 (seasonally adjusted; primary, since g carries no seasonality) and
CUUR0000SAF113 (not adjusted), U.S. city average, from FRED (data/raw/cpi/, git-ignored).
October 2025 is missing (federal shutdown) and is dropped.

g is averaged over the report dates in each month (posterior draws, then quantiles); both series
are on the log scale, rebased to their mean over the first 3 months (Dec 2018 - Feb 2019).

Gate, fixed before looking at the result:
  PASS if corr(monthly log levels) >= 0.8 AND corr(12-month log changes) >= 0.5.
Levels alone would pass for any two upward-trending series; the 12-month change correlation is
the part that tests whether g tracks the timing of produce inflation.

    uv run --group model python -I model/cpi_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import common as C
from summarize import load_fit

SERIES = {"SA": "CUSR0000SAF113", "NSA": "CUUR0000SAF113"}


def load_cpi(sid: str) -> pd.Series:
    d = pd.read_csv(C.ROOT / f"data/raw/cpi/{sid}.csv", parse_dates=["observation_date"])
    s = pd.to_numeric(d.set_index("observation_date")[sid], errors="coerce").dropna()
    return np.log(s)


def monthly_g_draws(tag="full") -> pd.DataFrame:
    panel = C.load_panel()
    design = C.make_design(panel, C.report_dates())
    draws = C.stan_draws(load_fit(tag))
    g = C.forward(draws, design)["g"]  # (S, T)
    df = pd.DataFrame(g.T, index=design.dates)
    return df.groupby(df.index.to_period("M")).mean()  # (months, S)


def gate(g_month: pd.DataFrame, cpi: pd.Series) -> dict:
    cpi = cpi.copy()
    cpi.index = cpi.index.to_period("M")
    common = g_month.index.intersection(cpi.index)
    gm, cp = g_month.loc[common], cpi.loc[common]
    base = common[:3]
    gm = gm - gm.loc[base].mean()
    cp = cp - cp.loc[base].mean()
    gmed = gm.median(axis=1)
    lvl_r = float(np.corrcoef(gmed, cp)[0, 1])
    # 12-month changes on months where both t and t-12 exist
    idx = [p for p in common if (p - 12) in common]
    dg = pd.Series([gmed[p] - gmed[p - 12] for p in idx], index=idx)
    dc = pd.Series([cp[p] - cp[p - 12] for p in idx], index=idx)
    chg_r = float(np.corrcoef(dg, dc)[0, 1])
    # posterior distribution of the level correlation (per draw)
    r_draws = np.array([np.corrcoef(gm.iloc[:, s], cp)[0, 1] for s in range(0, gm.shape[1], 10)])
    inside = float(((gm.quantile(0.05, axis=1) <= cp) & (cp <= gm.quantile(0.95, axis=1))).mean())
    return dict(months=len(common), level_r=lvl_r, level_r_q05=float(np.quantile(r_draws, 0.05)),
                level_r_q95=float(np.quantile(r_draws, 0.95)), change12_r=chg_r, n_change=len(idx),
                cum_change_g_pct=float(100 * (np.exp(gmed.iloc[-1]) - 1)),
                cum_change_cpi_pct=float(100 * (np.exp(cp.iloc[-1]) - 1)),
                share_cpi_inside_g90=inside,
                passed=bool(lvl_r >= 0.8 and chg_r >= 0.5),
                first=str(common[0]), last=str(common[-1]))


def main():
    gmd = monthly_g_draws()
    out = {}
    frames = {}
    for k, sid in SERIES.items():
        cpi = load_cpi(sid)
        out[k] = gate(gmd, cpi)
        cpi.index = cpi.index.to_period("M")
        frames[k] = cpi
    C.save_json(out, C.OUT / "summary" / "cpi_gate.json")
    q = gmd.quantile([0.05, 0.5, 0.95], axis=1).T
    q.columns = ["g_q05", "g_med", "g_q95"]
    for k, s in frames.items():
        q[f"cpi_{k}"] = s.reindex(q.index)
    q.index = q.index.astype(str)
    q.to_csv(C.OUT / "summary" / "cpi_monthly.csv")
    for k, v in out.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
