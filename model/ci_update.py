"""Cheap weekly-update strategies vs a full refit, for the CI cost question (tickets/0002).

Scenario: last week's fit (data through the previous report) is cached. A new report arrives.
Each strategy produces the latest-report predictive distribution for every item; we compare its
expected price, 80% band and Current Price percentile with the full fit on the same data.

Strategies:
- full:        4 chains x 1000 warmup + 1000 draws (the reference; the cached fit from fit.py).
- full_half_vs_half: chains 1-2 vs 3-4 of the reference, the Monte Carlo noise floor.
- short:       4 chains x 300 warmup + 250 draws, cold start.
- warm:        4 chains x 150 warmup + 250 draws, inits = last week's final draw per chain,
               step size and diagonal metric = last week's adapted values.
- warm_noadapt: as warm but 0 warmup (no adaptation at all).
- pathfinder:  multi-path Pathfinder (8 paths), 1000 approximate draws.

    uv run --group model python -I model/ci_update.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmdstanpy
import numpy as np
import pandas as pd

import common as C
from fit import latest_pred_rows

OUT = C.OUT / "ci"
PARAMS = ["u", "ell_g", "alpha_g", "ell_d", "log_alpha_d_mu", "log_alpha_d_sd", "log_alpha_d",
          "s_raw", "tau_n", "tau_ig", "lambda_n", "lambda_ig", "c2_s", "log_sigma_mu",
          "log_sigma_sd", "log_sigma_item", "beta", "log_nu_mu", "log_nu_sd", "log_nu_m1"]


def build(panel, dates, upto: int, fixed=None):
    """Stan data for reports dates[:upto], predicting every item at dates[upto-1].

    `fixed` pins the HSGP domain (centre, L, m) and Fourier centring so that parameters mean the
    same thing from one week to the next; a CI job would fix these for a year at a time."""
    train = dates[:upto]
    items = list(panel["item"].cat.categories)
    design = C.make_design(panel, train)
    if fixed is not None:
        design.mid_years, design.L, design.m, design.four_mean = fixed
        design.phi = design.phi_at(design.dates)
        _, design.sqrt_lam = C.hsgp_basis(np.zeros(1), design.L, design.m)
        design.four = design.four_at(design.dates)
    obs = panel[panel.report_date.isin(train)]
    pred = latest_pred_rows(panel, train[-1], items)
    means = dict(zip(design.items, design.lads_mean))
    pred["log_ads"] = pred["log_ads"].fillna(pred["item"].map(means))
    return design, C.stan_data(design, obs, pred), pred


def band_table(fit_or_draws, pred, panel) -> pd.DataFrame:
    yp = fit_or_draws if isinstance(fit_or_draws, np.ndarray) else fit_or_draws.stan_variable("y_p")
    mu = None if isinstance(fit_or_draws, np.ndarray) else fit_or_draws.stan_variable("mu_p")
    cur = panel.set_index(["item", "report_date"])["y"]
    rows = []
    for j, r in pred.reset_index(drop=True).iterrows():
        x = yp[:, j]
        y = cur.get((r["item"], r["report_date"]), np.nan)
        q10, q50, q90 = np.quantile(x, [0.1, 0.5, 0.9])
        rows.append(dict(item=r["item"], q10=q10, q50=q50, q90=q90,
                         expected=np.median(mu[:, j]) if mu is not None else q50,
                         pct=100 * (x < y).mean() if np.isfinite(y) else np.nan))
    return pd.DataFrame(rows).set_index("item")


def compare(ref: pd.DataFrame, alt: pd.DataFrame) -> dict:
    """Differences in percent of price (log-scale differences x 100) and in percentile points."""
    return dict(
        expected_max_abs_pct=float(100 * np.abs(alt.expected - ref.expected).max()),
        expected_mean_abs_pct=float(100 * np.abs(alt.expected - ref.expected).mean()),
        q10_max_abs_pct=float(100 * np.abs(alt.q10 - ref.q10).max()),
        q90_max_abs_pct=float(100 * np.abs(alt.q90 - ref.q90).max()),
        pct_max_abs_pts=float(np.nanmax(np.abs(alt.pct - ref.pct))),
        pct_mean_abs_pts=float(np.nanmean(np.abs(alt.pct - ref.pct))),
    )


def diag(fit) -> dict:
    s = fit.summary()
    s = s[~s.index.str.startswith(("mu_p", "y_p", "lp__"))]
    return dict(divergences=int(fit.method_variables()["divergent__"].sum()),
                rhat_max=float(s["R_hat"].max()), ess_bulk_min=float(s["ESS_bulk"].min()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = C.load_panel()
    dates = C.report_dates()
    model = cmdstanpy.CmdStanModel(exe_file=str(C.MODEL_DIR / "decomp"))
    d_new, data_new, pred_new = build(panel, dates, len(dates))
    fixed = (d_new.mid_years, d_new.L, d_new.m, d_new.four_mean)
    _, data_old, _ = build(panel, dates, len(dates) - 1, fixed=fixed)
    res = {}

    def timed(name, fn):
        t = time.perf_counter()
        out = fn()
        res[name] = dict(wall=time.perf_counter() - t)
        print(name, f"{res[name]['wall']:.1f}s", flush=True)
        (OUT / "ci_update.json").write_text(json.dumps(res, indent=2, default=float))
        return out

    common = dict(adapt_delta=0.95, show_progress=False, chains=4, parallel_chains=4)
    # Reference: the cached full fit of model/fit.py on the same data (4 x 1000 + 1000).
    from summarize import load_fit
    full = load_fit("full")
    res["full"] = dict(wall=json.loads((C.OUT / "diag_full.json").read_text())["wall_seconds"], **diag(full))
    ref = band_table(full, pred_new, panel)
    # Monte Carlo noise floor: chains 1-2 against chains 3-4 of the same fit (2000 draws each).
    yp, mup = full.stan_variable("y_p"), full.stan_variable("mu_p")
    halves = []
    for sl in (slice(0, 2000), slice(2000, 4000)):
        t = band_table(yp[sl], pred_new, panel)
        t["expected"] = np.median(mup[sl], axis=0)
        halves.append(t)
    res["full_half_vs_half"] = dict(wall=np.nan, **compare(halves[0], halves[1]))
    (C.OUT / "fits" / "last_week").mkdir(parents=True, exist_ok=True)
    last = timed("last_week_full", lambda: model.sample(data=data_old, iter_warmup=1000,
                                                        iter_sampling=1000, seed=23,
                                                        output_dir=str(C.OUT / "fits" / "last_week"),
                                                        **common))
    res["last_week_full"].update(diag(last))

    # inits: last draw of each chain; metric and step size: last week's adaptation
    inits = []
    for ch in range(1, 5):
        init = {}
        for p in PARAMS:
            v = last.stan_variable(p)
            init[p] = (v[ch * 1000 - 1]).tolist() if np.ndim(v) > 1 else float(v[ch * 1000 - 1])
        inits.append(init)
    metric = [{"inv_metric": m.tolist()} for m in last.metric]
    step = [float(s) for s in last.step_size]

    short = timed("short", lambda: model.sample(data=data_new, iter_warmup=300, iter_sampling=250,
                                                seed=24, **common))
    res["short"].update(diag(short), **compare(ref, band_table(short, pred_new, panel)))
    (OUT / "ci_update.json").write_text(json.dumps(res, indent=2, default=float))

    warm = timed("warm", lambda: model.sample(data=data_new, iter_warmup=150, iter_sampling=250, seed=25,
                                              inits=inits, metric=metric, step_size=step,
                                              adapt_init_phase=25, adapt_metric_window=75,
                                              adapt_step_size=50, **common))
    res["warm"].update(diag(warm), **compare(ref, band_table(warm, pred_new, panel)))
    (OUT / "ci_update.json").write_text(json.dumps(res, indent=2, default=float))

    no_adapt = {k: v for k, v in common.items() if k != "adapt_delta"}
    warm0 = timed("warm_noadapt", lambda: model.sample(data=data_new, iter_warmup=0, iter_sampling=250,
                                                       seed=26, inits=inits, metric=metric,
                                                       step_size=step, adapt_engaged=False, **no_adapt))
    res["warm_noadapt"].update(diag(warm0), **compare(ref, band_table(warm0, pred_new, panel)))

    try:
        pf = timed("pathfinder", lambda: model.pathfinder(data=data_new, num_paths=8, draws=1000,
                                                          seed=27, show_console=False))
        yp = pf.stan_variable("y_p")
        tab = band_table(yp, pred_new, panel)
        tab["expected"] = np.median(pf.stan_variable("mu_p"), axis=0)
        res["pathfinder"].update(**compare(ref, tab))
    except Exception as e:  # noqa: BLE001
        res["pathfinder"] = dict(error=str(e)[:300])

    (OUT / "ci_update.json").write_text(json.dumps(res, indent=2, default=float))
    ref.to_csv(OUT / "latest_full.csv")
    print(pd.DataFrame(res).T.round(3).to_string())


if __name__ == "__main__":
    main()
