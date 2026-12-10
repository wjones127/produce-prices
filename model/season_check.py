"""Model-free check of which Produce Items have a season that repeats from year to year.

For each item:
1. Detrend log price with a centred 52-week rolling median (min 26 reports).
2. Average the detrended series by calendar month within each year -> one 12-month profile per year
   (years need >= 9 months present).
3. Repeatability r = mean over years of corr(year's profile, mean profile of the other years).
4. Null: circularly shift each year's profile by a random number of months (keeps within-year
   smoothness and amplitude, breaks the alignment across years); 2000 shifts -> p-value.
Also reports the amplitude: half the peak-to-trough of the all-years mean profile, in %.

    uv run --group model python -I model/season_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import common as C


def year_profiles(s: pd.Series) -> pd.DataFrame:
    s = s.sort_index()
    trend = s.rolling("364D", center=True, min_periods=26).median()
    det = (s - trend).dropna()
    prof = det.groupby([det.index.year, det.index.month]).mean().unstack()
    prof = prof.reindex(columns=range(1, 13))
    return prof[prof.notna().sum(axis=1) >= 9]


def loyo_r(prof: np.ndarray) -> float:
    rs = []
    for k in range(len(prof)):
        others = np.nanmean(np.delete(prof, k, axis=0), axis=0)
        ok = ~np.isnan(prof[k]) & ~np.isnan(others)
        if ok.sum() >= 6:
            rs.append(np.corrcoef(prof[k][ok], others[ok])[0, 1])
    return float(np.mean(rs)) if rs else np.nan


def check(panel: pd.DataFrame, n_null: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for item, g in panel.groupby("item", observed=True):
        prof = year_profiles(g.set_index("report_date")["y"]).to_numpy()
        if len(prof) < 3:
            rows.append(dict(item=item, years=len(prof)))
            continue
        r = loyo_r(prof)
        null = np.empty(n_null)
        for b in range(n_null):
            sh = np.stack([np.roll(p, rng.integers(12)) for p in prof])
            null[b] = loyo_r(sh)
        mean_prof = np.nanmean(prof, axis=0)
        rows.append(dict(item=item, years=len(prof), r=r, p=(1 + (null >= r).sum()) / (1 + n_null),
                         amp_pct=100 * (np.exp((np.nanmax(mean_prof) - np.nanmin(mean_prof)) / 2) - 1),
                         peak_month=int(np.nanargmax(mean_prof) + 1),
                         trough_month=int(np.nanargmin(mean_prof) + 1)))
    out = pd.DataFrame(rows).set_index("item")
    # Benjamini-Hochberg at q = 0.05
    p = out["p"].dropna().sort_values()
    m = len(p)
    thresh = (np.arange(1, m + 1) / m) * 0.05
    passed = p.values <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    out["bh_q05"] = out.index.isin(p.index[:k])
    return out.sort_values("r", ascending=False)


if __name__ == "__main__":
    res = check(C.load_panel())
    C.OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.OUT / "season_check.csv")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string())
    print("repeatable (BH q<0.05):", int(res.bh_q05.sum()),
          "| r>0.5:", int((res.r > 0.5).sum()), "| r>0.5 & amp>=5%:",
          int(((res.r > 0.5) & (res.amp_pct >= 5)).sum()))
