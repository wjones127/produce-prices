"""Rolling-origin evaluation of decomp.stan against two baselines.

At each origin O (a report date), every model sees only reports dated before O and forecasts the
next 4 reports (step 1 = O itself). Stan refits use 4 chains x (500 warmup + 500 draws).
Scores are on log price:
- CRPS (sample estimator), PIT = P(pred <= actual), 80% interval (10-90%) coverage.

Models:
- decomp: the hierarchical model (decomp.stan).
- nopool: per-item trend + Fourier, nothing shared. A conjugate Bayesian linear regression per
  item on the same basis as decomp (intercept; pinned HSGP trend basis with a fixed GP prior,
  lengthscale 2.1 years and amplitude 0.3; K = 4 Fourier terms with prior sd 0.2/k), Normal-
  Inverse-Gamma, so the predictive is Student-t. (A Stan version, nopool.stan, with per-item
  lengthscales and Student-t errors mixed too slowly to refit 8 times; it is kept for reference.)
- snaive: seasonal-naive. Point = log price at the report nearest (O-side) to target - 364 days,
  plus the recent trend ratio: mean log price over the 28 days before O minus the mean over the
  same 28 days a year earlier. Its predictive distribution is the item's empirical error of this
  same rule at the same step, over pseudo-origins in the 3 years before O (training data only).

    uv run --group model python -I model/rolling.py fit     # refits (expensive, cached)
    uv run --group model python -I model/rolling.py score   # scores + tables
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmdstanpy
import numpy as np
import pandas as pd

import common as C

OUT = C.OUT / "rolling"
# Spread through the calendar over the last two years. A mid-August 2025 origin would have
# straddled the 70-day 2025-07-18 -> 2025-09-26 gap in the archive, so October is used instead.
TARGET_ORIGINS = ["2025-02-14", "2025-05-09", "2025-10-10", "2025-12-12",
                  "2026-03-13", "2026-06-26", "2026-09-25", "2026-11-06"]
STEPS = 4


def origins(dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
    out = []
    for s in TARGET_ORIGINS:
        k = int(np.argmin(np.abs((dates - pd.Timestamp(s)).days)))
        assert k + STEPS <= len(dates), s
        out.append(dates[k])
    return out


def pred_rows(panel, dates, origin, items):
    k = dates.get_loc(origin)
    rows = []
    for h in range(STEPS):
        d = dates[k + h]
        for it in items:
            rows.append(dict(item=it, report_date=d, step=h + 1, log_ads=np.nan))
    return pd.DataFrame(rows)


# Non-item-block parameters (the whitened u depends on the training data, so it starts at Stan's
# default random inits).
INIT_PARAMS = ["ell_g", "alpha_g", "ell_d", "log_alpha_d_mu", "log_alpha_d_sd", "log_alpha_d",
               "s_raw", "tau_n", "tau_ig", "lambda_n", "lambda_ig", "c2_s", "log_sigma_mu",
               "log_sigma_sd", "log_sigma_item", "beta", "log_nu_mu", "log_nu_sd", "log_nu_m1"]


def fit_one(args):
    name, origin = args
    panel = C.load_panel()
    dates = C.report_dates()
    items = list(panel["item"].cat.categories)
    train = dates[dates < origin]
    pred = pred_rows(panel, dates, origin, items)
    design = C.make_design(panel, train, pred.report_date.unique())
    obs = panel[panel.report_date.isin(train)]
    means = dict(zip(design.items, design.lads_mean))
    # ads at a future report are unknown: use the item's last observed log ads before O
    last = obs.sort_values("report_date").groupby("item", observed=True)["log_ads"].last()
    pred["log_ads"] = pred["item"].map(last.to_dict()).fillna(pred["item"].map(means))
    data = C.stan_data(design, obs, pred)
    model = cmdstanpy.CmdStanModel(exe_file=str(C.MODEL_DIR / name))
    # Initialise each chain from a random draw of the cached full fit. Some cold-started chains got
    # stuck in early warmup for over an hour. Initial values do not change the posterior that
    # converged chains target, and R-hat across the 4 chains still checks convergence.
    from summarize import load_fit
    full = load_fit("full")
    rng = np.random.default_rng(int(origin.value % 2**31))
    picks = rng.choice(len(full.stan_variable("ell_g")), 4, replace=False)
    inits = [{p: (np.asarray(full.stan_variable(p))[k].tolist()) for p in INIT_PARAMS if p != "u"}
             for k in picks]
    t = time.perf_counter()
    fit = model.sample(data=data, chains=4, parallel_chains=4, iter_warmup=500, iter_sampling=500,
                       adapt_delta=0.95, seed=11, show_progress=False, inits=inits)
    wall = time.perf_counter() - t
    yp = fit.stan_variable("y_p")
    mv = fit.method_variables()
    s = fit.summary()
    s = s[~s.index.str.startswith(("mu_p", "y_p", "lp__"))]
    tag = f"{name}_{origin.date()}"
    np.save(OUT / f"{tag}_yp.npy", yp.astype(np.float32))
    pred.to_parquet(OUT / f"{tag}_rows.parquet")
    C.save_json(dict(model=name, origin=str(origin.date()), wall=wall,
                     divergences=int(mv["divergent__"].sum()), rhat_max=float(s["R_hat"].max()),
                     ess_bulk_min=float(s["ESS_bulk"].min())), OUT / f"{tag}_diag.json")
    return tag, wall


NOPOOL_PRIOR = dict(ell=2.1, alpha=0.3, a_sd=0.5, four_sd=0.2, ig_a=2.0, ig_b=0.02)


def nopool_forecast(panel, dates, origin, items, rng, ndraw=1000):
    """Per-item conjugate Normal-Inverse-Gamma regression; returns rows and (ndraw, nrow) samples."""
    p = NOPOOL_PRIOR
    train = dates[dates < origin]
    k = dates.get_loc(origin)
    targets = dates[k:k + STEPS]
    design = C.make_design(panel, train, targets)
    t_index = {d: j for j, d in enumerate(design.dates)}
    sd_w = C.spd_se(p["alpha"], p["ell"], design.sqrt_lam)
    prior_sd = np.concatenate([[p["a_sd"]], sd_w, p["four_sd"] * design.harm_scale])
    X_all = np.column_stack([np.ones(len(design.dates)), design.phi, design.four])
    rows, samples = [], []
    for it in items:
        obs = panel[(panel.item == it) & (panel.report_date < origin)]
        X = X_all[obs["report_date"].map(t_index).to_numpy()]
        y = obs["y"].to_numpy()
        m0 = np.zeros(X.shape[1])
        m0[0] = y.mean() if len(y) else 0.0
        V0inv = np.diag(1 / prior_sd**2)
        Vn_inv = V0inv + X.T @ X
        Vn = np.linalg.inv(Vn_inv)
        mn = Vn @ (V0inv @ m0 + X.T @ y)
        an = p["ig_a"] + len(y) / 2
        bn = p["ig_b"] + 0.5 * (y @ y + m0 @ V0inv @ m0 - mn @ Vn_inv @ mn)
        for h, tgt in enumerate(targets, start=1):
            x = X_all[t_index[tgt]]
            scale = np.sqrt(bn / an * (1 + x @ Vn @ x))
            draws = x @ mn + scale * rng.standard_t(2 * an, ndraw)
            rows.append(dict(item=it, report_date=tgt, step=h))
            samples.append(draws)
    return pd.DataFrame(rows), np.column_stack(samples)


def snaive_point(series: pd.Series, origin: pd.Timestamp, target: pd.Timestamp) -> float:
    """series: log price indexed by date, containing only data before origin."""
    ly = target - pd.Timedelta(days=364)
    near = series[(series.index >= ly - pd.Timedelta(days=10)) & (series.index <= ly + pd.Timedelta(days=10))]
    if near.empty:
        return np.nan
    base = near.iloc[np.argmin(np.abs((near.index - ly).days))]
    rec = series[series.index >= origin - pd.Timedelta(days=28)]
    lo, hi = origin - pd.Timedelta(days=28 + 364), origin - pd.Timedelta(days=364)
    prev = series[(series.index >= lo) & (series.index < hi)]
    ratio = rec.mean() - prev.mean() if len(rec) and len(prev) else 0.0
    return base + ratio


def snaive_forecast(panel, dates, origin, items, rng):
    """Returns rows (item, report_date, step) and an (ndraw, nrow) sample matrix."""
    k = dates.get_loc(origin)
    targets = [dates[k + h] for h in range(STEPS)]
    rows, samples = [], []
    for it in items:
        s = panel[(panel.item == it) & (panel.report_date < origin)].set_index("report_date")["y"]
        # pseudo-origins: report dates in the 3 years before O with STEPS reports after them before O
        tr_dates = dates[(dates < origin) & (dates >= origin - pd.Timedelta(days=3 * 365))]
        errs = {h: [] for h in range(1, STEPS + 1)}
        for j in range(len(tr_dates) - STEPS):
            po = tr_dates[j]
            sp = s[s.index < po]
            for h in range(1, STEPS + 1):
                tgt = tr_dates[j + h - 1]
                if tgt in s.index:
                    f = snaive_point(sp, po, tgt)
                    if np.isfinite(f):
                        errs[h].append(s[tgt] - f)
        for h, tgt in enumerate(targets, start=1):
            f = snaive_point(s, origin, tgt)
            e = np.asarray(errs[h])
            if not np.isfinite(f) or len(e) < 10:
                draws = np.full(1000, np.nan)
            else:
                draws = f + rng.choice(e, 1000, replace=True)
            rows.append(dict(item=it, report_date=tgt, step=h))
            samples.append(draws)
    return pd.DataFrame(rows), np.column_stack(samples)


def crps_sample(x: np.ndarray, y: float) -> float:
    """CRPS from samples x (1-D): E|X - y| - 0.5 E|X - X'| (sorted O(n log n) form)."""
    x = np.sort(x[np.isfinite(x)])
    n = len(x)
    if n == 0 or not np.isfinite(y):
        return np.nan
    term1 = np.mean(np.abs(x - y))
    i = np.arange(1, n + 1)
    term2 = np.sum((2 * i - n - 1) * x) / n**2
    return term1 - term2


def score(rows: pd.DataFrame, draws: np.ndarray, panel: pd.DataFrame, model: str, origin) -> pd.DataFrame:
    actual = panel.set_index(["item", "report_date"])["y"]
    rows = rows.copy()
    rows["item"] = rows["item"].astype(str)
    out = []
    for j, r in rows.iterrows():
        key = (r["item"], r["report_date"])
        if key not in actual.index:
            continue
        y = actual[key]
        x = draws[:, j]
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        lo, med, hi = np.quantile(x, [0.1, 0.5, 0.9])
        out.append(dict(model=model, origin=origin, item=r["item"], report_date=r["report_date"],
                        step=r["step"], y=y, median=med, crps=crps_sample(x, y),
                        pit=(x < y).mean() + 0.5 * (x == y).mean(), in80=bool(lo <= y <= hi),
                        abs_err=abs(y - med), width80=hi - lo))
    return pd.DataFrame(out)


def season_of(d: pd.Timestamp) -> str:
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA"}.get(d.month, "SON")


def run_scores():
    panel = C.load_panel()
    dates = C.report_dates()
    items = list(panel["item"].cat.categories)
    rng = np.random.default_rng(7)
    frames = []
    for o in origins(dates):
        tag = f"decomp_{o.date()}"
        f = OUT / f"{tag}_yp.npy"
        if f.exists():
            frames.append(score(pd.read_parquet(OUT / f"{tag}_rows.parquet"), np.load(f), panel, "decomp", o))
        r, d = nopool_forecast(panel, dates, o, items, rng)
        frames.append(score(r, d, panel, "nopool", o))
        r, d = snaive_forecast(panel, dates, o, items, rng)
        frames.append(score(r, d, panel, "snaive", o))
    sc = pd.concat(frames, ignore_index=True)
    sc["season"] = sc["report_date"].map(season_of)
    sc.to_parquet(OUT / "scores.parquet")
    # compare only on (origin, item, step) cells every model scored
    key = ["origin", "item", "step"]
    common = sc.groupby(key).model.nunique()
    common = common[common == sc.model.nunique()].index
    sc_c = sc.set_index(key).loc[common].reset_index()
    tab = (sc_c[sc_c.step.isin([1, 4])].groupby(["step", "model"])
           .agg(n=("crps", "size"), crps=("crps", "mean"), mae=("abs_err", "mean"),
                cover80=("in80", "mean"), width80=("width80", "mean")).round(4))
    print(tab.to_string())
    tab.to_csv(OUT / "summary.csv")


def run_fits(models=("decomp",), workers=7):
    OUT.mkdir(parents=True, exist_ok=True)
    dates = C.report_dates()
    jobs = [(m, o) for o in origins(dates) for m in models
            if not (OUT / f"{m}_{o.date()}_yp.npy").exists()]
    print(f"{len(jobs)} fits to run")
    with ProcessPoolExecutor(workers) as ex:
        for tag, wall in ex.map(fit_one, jobs):
            print(tag, f"{wall:.0f}s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "score"
    if cmd == "fit":
        run_fits(tuple(sys.argv[2:]) or ("decomp",))
    else:
        run_scores()
