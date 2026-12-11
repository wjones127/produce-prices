"""Weekly model update for CI: a cheap warm start from last week's fit, with a full refit fallback.

State (in --state, the `data` branch checkout in CI):
  model_state.npz   frozen design fields, whitening (CEN, LCOV), step sizes, inverse metrics
  model_state.json  items, inits (last draw of each chain), and dates of the last fits

Modes:
  warm  last week's draws, step size and metric; no adaptation; 4 x 250 draws (~75 s on 4 cores)
  full  4 x (1000 + 1000) with adaptation, started from last week's draws when the items match.
        Runs when asked (--full), when there is no usable state, every FULL_EVERY_DAYS, or when the
        warm fit fails its checks. Refreezes the design and whitening on the current data.

After a successful fit it writes the draws to model/output/fits/full, the summary outputs
(summarize.py) and the new state. Exits non-zero if no fit passes its checks.

    uv run --group model python model/weekly.py --state DIR [--full] [--save-state-only]

--save-state-only writes a state from the existing full fit (for bootstrapping the data branch).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmdstanpy
import numpy as np
import pandas as pd

import common as C
import summarize
from fit import latest_pred_rows

FULL_EVERY_DAYS = 42
RHAT_MAX = 1.05  # on this week's expected prices and predictive draws
FULL_DIVERGENCE_FRAC = 0.002  # a full fit may have a handful of divergences, not more
PARAMS = ["u", "ell_g", "alpha_g", "ell_d", "log_alpha_d_mu", "log_alpha_d_sd", "log_alpha_d",
          "s_raw", "tau_n", "tau_ig", "lambda_n", "lambda_ig", "c2_s", "log_sigma_mu",
          "log_sigma_sd", "log_sigma_item", "beta", "log_nu_mu", "log_nu_sd", "log_nu_m1"]
FIT_DIR = C.OUT / "fits" / "full"


# --- state -------------------------------------------------------------------------------------


def load_state(state_dir: Path) -> dict | None:
    npz, js = state_dir / "model_state.npz", state_dir / "model_state.json"
    if not (npz.exists() and js.exists()):
        return None
    arrays = dict(np.load(npz, allow_pickle=False))
    meta = json.loads(js.read_text())
    frozen = {k: arrays[k] for k in ("four_mean", "lads_mean", "ybar")}
    frozen.update(t0=pd.Timestamp(meta["t0"]), mid_years=float(arrays["mid_years"]),
                  L=float(arrays["L"]), c=float(arrays["c"]), m=int(arrays["m"]))
    return dict(meta=meta, frozen=frozen, whiten=dict(CEN=arrays["CEN"], LCOV=arrays["LCOV"]),
                step=arrays["step"].tolist(), metric=arrays["metric"])


def save_state(state_dir: Path, fit, design: C.Design, whiten: dict, meta: dict) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    chains = fit.chains
    n = fit.num_draws_sampling
    inits = []
    for ch in range(chains):
        init = {}
        for p in PARAMS:
            v = fit.stan_variable(p)[(ch + 1) * n - 1]
            init[p] = v.tolist() if np.ndim(v) else float(v)
        inits.append(init)
    np.savez_compressed(
        state_dir / "model_state.npz",
        mid_years=design.mid_years, L=design.L, c=design.c, m=design.m,
        four_mean=design.four_mean, lads_mean=design.lads_mean, ybar=design.ybar,
        CEN=whiten["CEN"], LCOV=whiten["LCOV"],
        step=np.asarray(fit.step_size, dtype=float), metric=np.asarray(fit.metric, dtype=float),
    )
    meta = dict(meta, t0=str(design.t0.date()), items=design.items, inits=inits)
    (state_dir / "model_state.json").write_text(json.dumps(meta))


def with_ads(pred: pd.DataFrame, design: C.Design) -> pd.DataFrame:
    """Items not advertised this week are predicted at their usual ad count."""
    means = dict(zip(design.items, design.lads_mean))
    return pred.assign(log_ads=pred["log_ads"].fillna(pred["item"].map(means)))


# --- fitting ------------------------------------------------------------------------------------


def checks(fit, mode: str) -> tuple[bool, dict]:
    s = fit.summary(sig_figs=4)
    pred_rhat = float(s.loc[s.index.str.startswith(("mu_p", "y_p")), "R_hat"].max())
    div = int(fit.method_variables()["divergent__"].sum())
    total = fit.chains * fit.num_draws_sampling
    ok = pred_rhat <= RHAT_MAX and (div == 0 if mode == "warm" else div <= FULL_DIVERGENCE_FRAC * total)
    return ok, dict(mode=mode, divergences=div, pred_rhat_max=pred_rhat,
                    rhat_max=float(s.loc[~s.index.str.startswith(("mu_p", "y_p", "lp__")), "R_hat"].max()))


def run(model, data: dict, mode: str, state: dict | None, seed: int):
    common = dict(data=data, chains=4, parallel_chains=4, seed=seed, show_progress=False,
                  output_dir=str(FIT_DIR))
    inits = state["meta"]["inits"] if state else None
    if mode == "warm":
        return model.sample(iter_warmup=0, iter_sampling=250, adapt_engaged=False, inits=inits,
                            step_size=state["step"],
                            metric=[{"inv_metric": m.tolist()} for m in state["metric"]], **common)
    return model.sample(iter_warmup=1000, iter_sampling=1000, adapt_delta=0.95, inits=inits, **common)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--save-state-only", action="store_true")
    args = ap.parse_args()

    panel = C.load_panel()
    dates = C.report_dates()
    items = list(panel["item"].cat.categories)
    pred = latest_pred_rows(panel, dates[-1], items)
    latest = dates[-1].date()

    if args.save_state_only:
        design = C.make_design(panel, dates)
        data = C.stan_data(design, panel, with_ads(pred, design))
        fit = summarize.load_fit("full")
        save_state(args.state, fit, design, dict(CEN=data["CEN"], LCOV=data["LCOV"]),
                   dict(last_fit=str(latest), last_full=str(latest), last_mode="full"))
        print(f"saved state for {latest} from the existing full fit")
        return

    state = load_state(args.state)
    usable = state is not None and state["meta"]["items"] == items
    days_since_full = (latest - dt.date.fromisoformat(state["meta"]["last_full"])).days if usable else None
    modes = ["full"] if args.full or not usable or days_since_full >= FULL_EVERY_DAYS else ["warm", "full"]
    print(f"state usable: {usable}; days since full refit: {days_since_full}; plan: {modes}")

    model = cmdstanpy.CmdStanModel(stan_file=str(C.MODEL_DIR / "decomp.stan"))
    for mode in modes:
        frozen = state["frozen"] if mode == "warm" else None
        design = C.make_design(panel, dates, frozen=frozen)
        data = C.stan_data(design, panel, with_ads(pred, design), whiten=state["whiten"] if mode == "warm" else None)
        shutil.rmtree(FIT_DIR, ignore_errors=True)
        FIT_DIR.mkdir(parents=True)
        t = time.perf_counter()
        fit = run(model, data, mode, state if usable else None, seed=int(dates[-1].strftime("%Y%m%d")))
        ok, diag = checks(fit, mode)
        diag["wall_seconds"] = round(time.perf_counter() - t, 1)
        print(json.dumps(diag))
        if ok:
            break
    else:
        sys.exit("no fit passed its checks; keeping last week's site and state")

    whiten = state["whiten"] if mode == "warm" else dict(CEN=data["CEN"], LCOV=data["LCOV"])
    meta = dict(last_fit=str(latest), last_mode=mode,
                last_full=str(latest) if mode == "full" else state["meta"]["last_full"])
    C.save_json(dict(diag, report=str(latest)), C.OUT / "diag_weekly.json")
    summarize.main("full", frozen=C.freeze_design(design), fit=fit)
    save_state(args.state, fit, design, whiten, meta)


if __name__ == "__main__":
    main()
