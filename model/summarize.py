"""Post-process the full fit into the tables and component draws the report needs.

    uv run --group model python -I model/summarize.py [tag]

Writes under model/output/summary/:
- components.npz: posterior quantiles of g(t), d_i(t), s_i(t) on the report grid, and of the
  trend-adjusted Seasonal Profile on a 52-point day-of-year grid.
- seasonality.csv: per-item seasonal amplitude posterior and the "has a repeatable season" call.
- dashboard.csv: per item for the latest report: Current Price, expected price, 80% band,
  percentile of the Current Price, Seasonal Norm.
- anomalies.parquet: standardized residuals per observation.
- params.csv: item-level ν, σ_item, drift amplitude.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmdstanpy
import numpy as np
import pandas as pd

import common as C
from fit import latest_pred_rows

SUM = C.OUT / "summary"
QS = [0.05, 0.1, 0.5, 0.9, 0.95]

# A Produce Item "has a repeatable season" when the posterior 5% quantile of its seasonal
# half-range (half of peak-to-trough of s_i over the year, in % of price) is at least 2%.
# Fixed before looking at results; the horseshoe never gives exact zeros, so a threshold is needed.
SEASON_LO_PCT = 2.0


def load_fit(tag="full"):
    files = sorted(str(p) for p in (C.OUT / "fits" / tag).glob("decomp-*_[0-9].csv"))
    return cmdstanpy.from_csv(files)


def main(tag="full", frozen=None, fit=None):
    """Summaries of a fit (default: the cached fit `tag`). `frozen` must match its design."""
    SUM.mkdir(parents=True, exist_ok=True)
    panel = C.load_panel()
    dates = C.report_dates()
    items = list(panel["item"].cat.categories)
    pred = latest_pred_rows(panel, dates[-1], items)
    design = C.make_design(panel, dates, frozen=frozen)
    fit = fit or load_fit(tag)
    draws = C.stan_draws(fit)
    comp = C.forward(draws, design)
    sig, nu = C.item_params(draws)
    T = len(design.dates)

    # Seasonal Profile on a day-of-year grid, and seasonal amplitude
    grid = C.doy_grid(52)
    prof = C.forward(draws, design, phi=design.phi[:1], four=design.four_at(grid))["S"]  # (S, 52, I)
    half_range = 100 * (np.exp((prof.max(axis=1) - prof.min(axis=1)) / 2) - 1)  # (S, I) in %
    level_now = draws["a"] + comp["g"][:, [T - 1]] + comp["D"][:, T - 1, :]  # (S, I)
    profile_price = np.exp(level_now[:, None, :] + prof)  # trend-adjusted Seasonal Profile
    # Posterior predictive price for each week of the year at today's level, in a week with the
    # item's typical ad count (log ads at its mean, so the ads effect on the noise scale is 1).
    rng = np.random.default_rng(20261211)
    t_draw = rng.standard_t(np.broadcast_to(nu[:, None, :], profile_price.shape))
    predictive_price = profile_price * np.exp(sig[:, None, :] * t_draw)
    season = pd.DataFrame({
        "item": items,
        "half_range_med": np.median(half_range, axis=0),
        "half_range_q05": np.quantile(half_range, 0.05, axis=0),
        "half_range_q95": np.quantile(half_range, 0.95, axis=0),
        "scale_med": np.median(draws["season_scale"], axis=0),
        "lambda_med": np.median(draws["lambda_s"], axis=0),
        "peak_doy": [int(grid[np.argmax(np.median(prof[:, :, i], axis=0))].day_of_year) for i in range(len(items))],
        "trough_doy": [int(grid[np.argmin(np.median(prof[:, :, i], axis=0))].day_of_year) for i in range(len(items))],
    }).set_index("item")
    season["has_season"] = season["half_range_q05"] >= SEASON_LO_PCT
    season.to_csv(SUM / "seasonality.csv")

    # Dashboard: latest report
    yp = fit.stan_variable("y_p")
    mup = fit.stan_variable("mu_p")
    cur = panel[panel.report_date == dates[-1]].set_index("item")
    doy_now = int(np.argmin(np.abs((grid.day_of_year - dates[-1].day_of_year))))
    rows = []
    for j, it in enumerate(items):
        y = cur["y"].get(it, np.nan)
        x = yp[:, j]
        rows.append(dict(
            item=it, unit=C.item_units(panel)[it],
            current_price=float(np.exp(y)) if np.isfinite(y) else np.nan,
            expected_price=float(np.exp(np.median(mup[:, j]))),
            band_lo=float(np.exp(np.quantile(x, 0.1))), band_hi=float(np.exp(np.quantile(x, 0.9))),
            percentile=float(100 * (x < y).mean()) if np.isfinite(y) else np.nan,
            seasonal_norm=float(np.median(profile_price[:, doy_now, j])),
            profile_min=float(np.median(profile_price[:, :, j], axis=0).min()),
            profile_max=float(np.median(profile_price[:, :, j], axis=0).max()),
            has_season=bool(season.loc[it, "has_season"]),
            last_report=str(panel.loc[panel.item == it, "report_date"].max().date()),
        ))
    dash = pd.DataFrame(rows).set_index("item")
    dash.to_csv(SUM / "dashboard.csv")

    # Anomalies: standardized residuals at the posterior median of the location and scale
    obs = panel.copy()
    ii = obs["item"].cat.codes.to_numpy()
    tt = obs["report_date"].map({d: k for k, d in enumerate(design.dates)}).to_numpy()
    loc = draws["a"][:, ii] + comp["g"][:, tt] + comp["D"][:, tt, ii] + comp["S"][:, tt, ii]
    lads = obs["log_ads"].to_numpy() - design.lads_mean[ii]
    scale = sig[:, ii] * np.exp(draws["beta"][:, None] * lads)
    obs["fitted"] = np.median(loc, axis=0)
    obs["resid"] = obs["y"] - obs["fitted"]
    obs["z"] = np.median((obs["y"].to_numpy() - loc) / scale, axis=0)
    obs.to_parquet(SUM / "anomalies.parquet")

    params = pd.DataFrame({
        "item": items,
        "nu_med": np.median(nu, axis=0),
        "sigma_item_med": np.median(sig, axis=0),
        "drift_amp_med": np.median(comp["alpha_d"], axis=0),
        "a_med": np.median(draws["a"], axis=0),
    }).set_index("item")
    params.to_csv(SUM / "params.csv")
    scal = {k: np.quantile(draws[k], [0.05, 0.5, 0.95]).tolist() for k in C.SCALARS}
    C.save_json(scal, SUM / "scalars.json")

    np.savez_compressed(
        SUM / "components.npz",
        dates=design.dates.values.astype("datetime64[D]").astype(str), items=np.array(items),
        g=np.quantile(comp["g"], QS, axis=0),
        D=np.quantile(comp["D"], QS, axis=0),
        S=np.quantile(comp["S"], QS, axis=0),
        a=np.quantile(draws["a"], QS, axis=0),
        grid=grid.values.astype("datetime64[D]").astype(str),
        profile=np.quantile(profile_price, QS, axis=0),
        predictive=np.quantile(predictive_price, QS, axis=0),
        season_rel=np.quantile(100 * (np.exp(prof) - 1), QS, axis=0),
        qs=np.array(QS),
    )
    print(season.sort_values("half_range_med", ascending=False).round(2).to_string())
    print("items with a repeatable season:", int(season.has_season.sum()))
    print(dash.round(2).to_string())


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["full"]))
