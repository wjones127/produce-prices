"""Prior predictive check: do the priors in decomp.stan produce price series like the real ones?

Simulates full-size datasets (all 45 Produce Items on the real report dates, with the real ads
and missing-report pattern) from the priors, using the same simulator as SBC (sbc.draw_prior +
sbc.simulate), and compares per-item summary statistics with the observed prices:

- noise:  weekly noise, 1.4826 * MAD of week-on-week log changes / sqrt(2), in % of price
- season: seasonal half-range, half of max - min of the mean month-of-year profile of the
          series detrended by a 52-week rolling median, in %
- trend:  total change, mean log price in the last 52 weeks minus the first 52 weeks, in %
- level:  spread of item price levels, sd across items of the item mean log price
- tails:  share of week-on-week changes beyond 4 robust sds (a Gaussian gives ~0.006%)

For each statistic, the report shows the prior predictive distribution of the cross-item median
(and of the 10% / 90% quantiles across items) with the observed value, and the observed value's
percentile in it. A prior is "comfortable" if observed values sit in the central ~80%.

    uv run --group model python -I model/ppc.py current   # first-prototype priors (PRIORS_V0)
    uv run --group model python -I model/ppc.py tuned     # the model's priors (PRIORS)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import common as C
import sbc

OUT = C.OUT / "ppc"
STATS = ["noise", "season", "trend", "tails"]


def item_stats(dates: pd.DatetimeIndex, y: np.ndarray) -> dict:
    """Statistics for one item's series (dates sorted, y log price)."""
    s = pd.Series(y, index=dates)
    d = np.diff(y)
    mad = 1.4826 * np.median(np.abs(d - np.median(d)))
    noise = 100 * mad / np.sqrt(2)
    tails = float(np.mean(np.abs(d - np.median(d)) > 4 * mad)) if mad > 0 else np.nan
    trend_ = s.rolling("364D", center=True, min_periods=26).median()
    det = (s - trend_).dropna()
    prof = det.groupby(det.index.month).mean()
    season = 100 * (np.exp((prof.max() - prof.min()) / 2) - 1) if len(prof) >= 9 else np.nan
    first = s[s.index < s.index[0] + pd.Timedelta(days=364)].mean()
    last = s[s.index > s.index[-1] - pd.Timedelta(days=364)].mean()
    return dict(noise=noise, season=season, trend=100 * (np.exp(last - first) - 1), tails=100 * tails,
                level=s.mean())


def dataset_stats(panel_like: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for it, g in panel_like.groupby("item", observed=True):
        g = g.sort_values("report_date")
        if len(g) < 60:
            continue
        rows.append(dict(item=it, **item_stats(pd.DatetimeIndex(g["report_date"]), g["y"].to_numpy())))
    return pd.DataFrame(rows).set_index("item")


def summarise(st: pd.DataFrame) -> dict:
    out = {}
    for k in STATS:
        v = st[k].dropna()
        out[f"{k}_q10"], out[f"{k}_med"], out[f"{k}_q90"] = np.quantile(v, [0.1, 0.5, 0.9])
    out["level_sd"] = st["level"].std()
    return out


def run(tag: str, priors: dict | None, n_sims: int = 300, seed: int = 0) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = C.load_panel()
    dates = C.report_dates()
    design = C.make_design(panel, dates)
    data = C.stan_data(design, panel)
    obs_rows = dict(ii=data["item"] - 1, tt=data["tt"] - 1, lads=data["lads"])
    rng = np.random.default_rng(seed)
    sim_panel = panel[["item", "report_date"]].copy()
    rows = []
    for k in range(n_sims):
        truth = sbc.draw_prior(rng, design, priors)
        sim_panel["y"] = sbc.simulate(rng, design, obs_rows, truth)
        rows.append(dict(sim=k, **summarise(dataset_stats(sim_panel))))
    sims = pd.DataFrame(rows)
    sims.to_parquet(OUT / f"ppc_{tag}.parquet")
    return sims


def observed() -> dict:
    panel = C.load_panel()
    st = dataset_stats(panel)
    st.to_csv(OUT / "observed_item_stats.csv")
    return summarise(st)


def table(sims: pd.DataFrame, obs: dict) -> pd.DataFrame:
    rows = []
    for k, v in obs.items():
        x = sims[k].dropna()
        rows.append(dict(statistic=k, observed=v, prior_q05=x.quantile(0.05), prior_q10=x.quantile(0.1),
                         prior_med=x.median(), prior_q90=x.quantile(0.9), prior_q95=x.quantile(0.95),
                         obs_percentile=100 * (x < v).mean()))
    return pd.DataFrame(rows).set_index("statistic")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "current"
    priors = C.PRIORS_V0 if tag == "current" else C.PRIORS
    OUT.mkdir(parents=True, exist_ok=True)
    obs = observed()
    sims = run(tag, priors)
    t = table(sims, obs)
    t.to_csv(OUT / f"ppc_table_{tag}.csv")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())
