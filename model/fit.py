"""Full fit of decomp.stan on all National data. Caches draws and a diagnostics summary.

    uv run --group model python -I model/fit.py [--chains 4 --warmup 1000 --draws 1000]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmdstanpy
import numpy as np
import pandas as pd

import common as C

MODEL = C.MODEL_DIR / "decomp.stan"


def compile_model(path=MODEL):
    return cmdstanpy.CmdStanModel(stan_file=str(path))


def latest_pred_rows(panel: pd.DataFrame, date: pd.Timestamp, items: list[str]) -> pd.DataFrame:
    """Prediction rows at `date` for every item, with that week's log ads where observed.

    Where the item has no report that week, use its training mean (log ads centred to 0)."""
    cur = panel[panel.report_date == date].set_index("item")["log_ads"]
    rows = pd.DataFrame({"item": items, "report_date": date})
    rows["log_ads"] = rows["item"].map(cur.to_dict())
    return rows


def run_fit(panel, train_dates, pred=None, out_dir: Path | None = None, chains=4, warmup=1000,
            draws=1000, adapt_delta=0.95, seed=1, design_kw=None, model=None, **sample_kw):
    """Fit decomp.stan on panel rows within train_dates. pred rows may be at dates outside."""
    pred_dates = [] if pred is None else list(pred["report_date"].unique())
    design = C.make_design(panel, train_dates, pred_dates, **(design_kw or {}))
    obs = panel[panel.report_date.isin(design.dates[: design.n_train_dates])
                & panel.item.isin(design.items)]
    if pred is not None:
        pred = pred.copy()
        # unknown ads at a future date: use the item's training mean (centred value 0)
        means = dict(zip(design.items, design.lads_mean))
        pred["log_ads"] = pred["log_ads"].fillna(pred["item"].map(means))
    data = C.stan_data(design, obs, pred)
    model = model or compile_model()
    t = time.perf_counter()
    fit = model.sample(data=data, chains=chains, parallel_chains=chains, iter_warmup=warmup,
                       iter_sampling=draws, adapt_delta=adapt_delta, seed=seed, show_progress=False,
                       output_dir=str(out_dir) if out_dir else None, **sample_kw)
    wall = time.perf_counter() - t
    return fit, design, data, wall


def diagnostics(fit) -> dict:
    s = fit.summary(sig_figs=4)
    s = s[~s.index.str.startswith(("mu_p", "y_p", "lp__"))]
    div = fit.method_variables()["divergent__"]
    tree = fit.method_variables()["treedepth__"]
    return dict(
        divergences=int(div.sum()),
        max_treedepth_hits=int((tree >= fit.metadata.cmdstan_config.get("max_depth", 10)).sum()),
        rhat_max=float(s["R_hat"].max()),
        rhat_n_over_1_01=int((s["R_hat"] > 1.01).sum()),
        ess_bulk_min=float(s["ESS_bulk"].min()),
        ess_tail_min=float(s["ESS_tail"].min()),
        worst_rhat=s["R_hat"].sort_values(ascending=False).head(8).round(4).to_dict(),
        worst_ess=s["ESS_bulk"].sort_values().head(8).round(0).to_dict(),
        n_params=int(len(s)),
        step_size=[float(x) for x in np.atleast_1d(fit.step_size)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--adapt-delta", type=float, default=0.95)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--K", type=int, default=4)
    args = ap.parse_args()

    panel = C.load_panel()
    dates = C.report_dates()
    items = list(panel["item"].cat.categories)
    pred = latest_pred_rows(panel, dates[-1], items)
    out = C.OUT / "fits" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    design_kw = dict(K=args.K)
    fit, design, data, wall = run_fit(panel, dates, pred, out, args.chains, args.warmup, args.draws,
                                      args.adapt_delta, design_kw=design_kw)
    diag = diagnostics(fit)
    diag.update(wall_seconds=wall, chains=args.chains, warmup=args.warmup, draws=args.draws,
                adapt_delta=args.adapt_delta, N=int(data["N"]), I=int(data["I"]), T=int(data["T"]),
                M=int(data["M"]), c=design.c, L=design.L, K=design.K)
    C.save_json(diag, C.OUT / f"diag_{args.tag}.json")
    print({k: v for k, v in diag.items() if k not in ("worst_rhat", "worst_ess")})
    print(diag["worst_rhat"], diag["worst_ess"])


if __name__ == "__main__":
    main()
