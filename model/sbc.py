"""Simulation-based calibration (Talts et al. 2018) for decomp.stan on a reduced problem.

Reduced problem: 8 items on all real report dates (Dec 2018 - Dec 2026), with the real log-ads of
8 real items (so beta acts on realistic covariates) and the real missing-report pattern.

Scenarios:
- prior: every parameter drawn from the prior (proper SBC; ranks should be uniform).
- zero_season: drawn from the prior, then the seasonal coefficients of items 3..8 are set to 0.
  Not proper SBC (the truth is off the prior's typical set for those items); it checks that the
  horseshoe shrinks absent seasons and still finds present ones.

Each fit: 2 chains x (500 warmup + 500 draws), thinned to 100 draws -> ranks in 0..100.

    uv run --group model python -I model/sbc.py run [n_prior n_zero]
    uv run --group model python -I model/sbc.py summary
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cmdstanpy
import numpy as np
import pandas as pd

import common as C

OUT = C.OUT / "sbc"
SBC_ITEMS = ["Strawberries (1 lb)", "Asparagus", "Cauliflower", "Green Cabbage", "Broccoli Crowns",
             "Bananas", "Tomatoes", "Lemons"]
N_THIN = 100


def setup():
    panel = C.load_panel()
    dates = C.report_dates()
    # The full 8-year window, so the HSGP design (c = 2, m = 7) matches the real fit. A 4-year
    # window gives c = 4, whose near-collinear basis the sampler cannot handle (all 16 probe
    # simulations ran at tree depth 10 with R-hat ~3).
    sub = panel[panel.item.isin(SBC_ITEMS) & panel.report_date.isin(dates)].copy()
    sub["item"] = sub["item"].cat.remove_unused_categories().cat.reorder_categories(SBC_ITEMS)
    design = C.make_design(sub, dates, items=SBC_ITEMS)
    design.ybar = np.zeros(len(SBC_ITEMS))
    return sub, design


def trunc_lognormal(rng, mu, sd, lo):
    while True:
        x = rng.lognormal(mu, sd)
        if x > lo:
            return x


def halfnormal(rng, sd):
    return abs(rng.normal(0, sd))


def draw_prior(rng, design, priors: dict | None = None) -> dict:
    """One draw of the natural parameters from the priors in decomp.stan."""
    p = priors or C.PRIORS
    I, M, K2 = len(design.items), design.m, 2 * design.K
    hs = C.HSGPConfig()
    sl = design.sqrt_lam
    ell_g = trunc_lognormal(rng, np.log(hs.ell_prior_median), hs.ell_prior_sdlog, hs.ell_floor)
    alpha_g = halfnormal(rng, p["alpha_g_sd"])
    ell_d = trunc_lognormal(rng, np.log(hs.ell_prior_median), hs.ell_prior_sdlog, hs.ell_floor)
    la_mu = rng.normal(p["log_alpha_d_mu"], p["log_alpha_d_mu_sd"])
    la_sd = halfnormal(rng, p["log_alpha_d_sd_sd"])
    log_alpha_d = rng.normal(la_mu, la_sd, size=I)
    # w_d[j] ~ normal(0, spd_j * alpha_d) restricted to sum(w_d[j]) = 0: a Gaussian conditioned on
    # the sum, x - s^2 * sum(x) / sum(s^2) (what a sum_to_zero_vector with these priors implies).
    sd = C.spd_se(1.0, ell_d, sl)[:, None] * np.exp(log_alpha_d)[None, :]  # (M, I)
    x = rng.normal(0, sd)
    w_d = x - sd**2 * x.sum(axis=1, keepdims=True) / (sd**2).sum(axis=1, keepdims=True)
    tau_s = abs(p["tau0"] * rng.standard_cauchy())
    lambda_s = np.abs(rng.standard_cauchy(I))
    c2_s = 1 / rng.gamma(0.5 * p["slab_df"], 1 / (0.5 * p["slab_df"] * p["slab_scale"] ** 2))
    season_scale = tau_s * np.sqrt(c2_s * lambda_s**2 / (c2_s + tau_s**2 * lambda_s**2))
    B = rng.normal(size=(K2, I)) * design.harm_scale[:, None] * season_scale[None, :]
    ls_mu = rng.normal(p["log_sigma_mu"], p["log_sigma_mu_sd"])
    ls_sd = halfnormal(rng, p["log_sigma_sd_sd"])
    ln_mu = rng.normal(p["log_nu_mu"], p["log_nu_mu_sd"])
    ln_sd = halfnormal(rng, p["log_nu_sd_sd"])
    return dict(
        a=rng.normal(design.ybar, p["a_sd"]), ell_g=ell_g, alpha_g=alpha_g,
        b_g=rng.normal(0, C.spd_se(alpha_g, ell_g, sl)),
        ell_d=ell_d, log_alpha_d_mu=la_mu, log_alpha_d_sd=la_sd, log_alpha_d=log_alpha_d, w_d=w_d,
        tau_s=tau_s, lambda_s=lambda_s, c2_s=c2_s, season_scale=season_scale, B=B,
        log_sigma_mu=ls_mu, log_sigma_sd=ls_sd, log_sigma_item=rng.normal(ls_mu, ls_sd, size=I),
        beta=rng.normal(0, p["beta_sd"]),
        log_nu_mu=ln_mu, log_nu_sd=ln_sd, log_nu_m1=rng.normal(ln_mu, ln_sd, size=I),
    )


def derived(draws: dict, design: C.Design) -> dict:
    """Quantities ranked in SBC, from a dict of draws with a leading axis."""
    comp = C.forward(draws, design)
    sig, nu = C.item_params(draws)
    T = design.n_train_dates
    out = {k: draws[k] for k in ["ell_g", "alpha_g", "ell_d", "log_alpha_d_mu", "log_alpha_d_sd",
                                 "log_sigma_mu", "log_sigma_sd", "beta", "log_nu_mu", "log_nu_sd"]}
    out["log_tau_s"] = np.log(draws["tau_s"])
    out["a[1]"] = draws["a"][:, 0]
    out["a[5]"] = draws["a"][:, 4]
    out["g[end]"] = comp["g"][:, T - 1]
    out["g[mid]"] = comp["g"][:, T // 2]
    out["d1[end]"] = comp["D"][:, T - 1, 0]
    out["d5[mid]"] = comp["D"][:, T // 2, 4]
    for i in (0, 2, 4):
        out[f"season_sd[{i + 1}]"] = comp["S"][:, :T, i].std(axis=1)
        out[f"s{i + 1}[mid]"] = comp["S"][:, T // 2, i]
    out["log_sigma_item[1]"] = np.log(sig[:, 0])
    out["log_nu[1]"] = np.log(nu[:, 0] - 1)
    return out


def simulate(rng, design, obs_rows, truth):
    comp = C.forward({k: np.asarray(v)[None] for k, v in truth.items()}, design)
    sig, nu = C.item_params({k: np.asarray(v)[None] for k, v in truth.items()})
    ii = obs_rows["ii"]
    tt = obs_rows["tt"]
    mu = truth["a"][ii] + comp["g"][0, tt] + comp["D"][0, tt, ii] + comp["S"][0, tt, ii]
    s = sig[0, ii] * np.exp(truth["beta"] * obs_rows["lads"])
    return mu + s * rng.standard_t(nu[0, ii])


def one(args):
    scenario, k = args
    rng = np.random.default_rng(1000 * (scenario == "zero_season") + k)
    sub, design = setup()
    data = C.stan_data(design, sub)
    obs_rows = dict(ii=data["item"] - 1, tt=data["tt"] - 1, lads=data["lads"])
    truth = draw_prior(rng, design)
    if scenario == "zero_season":
        truth["B"][:, 2:] = 0.0
    data["y"] = simulate(rng, design, obs_rows, truth)
    # The per-item whitening is computed from y, so recompute it for the simulated prices. Its
    # nominal hyperparameters are set from this simulation's true values: the whitening is a
    # bijection, so this changes sampling efficiency only, not the posterior or the SBC ranks.
    # (With the fixed real-data nominal values, every probe simulation ran at tree depth 10.)
    nominal = dict(ell=truth["ell_d"], alpha_g=truth["alpha_g"], alpha_d=float(np.exp(truth["log_alpha_d_mu"])))
    data.update(C.whitening(design, data["item"], data["tt"], data["y"], C.PRIORS, nominal))
    model = cmdstanpy.CmdStanModel(exe_file=str(C.MODEL_DIR / "decomp"))
    try:
        fit = model.sample(data=data, chains=2, parallel_chains=2, iter_warmup=500, iter_sampling=500,
                           adapt_delta=0.95, seed=k + 1, show_progress=False)
    except Exception as e:  # noqa: BLE001 - record failed fits rather than abort the batch
        return dict(scenario=scenario, sim=k, error=str(e)[:200])
    draws = C.stan_draws(fit)
    thin = np.linspace(0, len(draws["a"]) - 1, N_THIN).astype(int)
    post = derived({k2: v[thin] for k2, v in draws.items()}, design)
    true = derived({k2: np.asarray(v)[None] for k2, v in truth.items()}, design)
    mv = fit.method_variables()
    row = dict(scenario=scenario, sim=k, divergences=int(mv["divergent__"].sum()),
               treedepth_mean=float(mv["treedepth__"].mean()),
               rhat_max=float(fit.summary()["R_hat"].drop(["lp__"], errors="ignore").max()))
    for name in post:
        row[f"rank:{name}"] = int((post[name] < true[name][0]).sum())
        row[f"true:{name}"] = float(true[name][0])
        row[f"med:{name}"] = float(np.median(post[name]))
        row[f"q05:{name}"] = float(np.quantile(post[name], 0.05))
        row[f"q95:{name}"] = float(np.quantile(post[name], 0.95))
    # all items' seasonal sd (for the zero-season scenario)
    comp_p = C.forward({k2: v[thin] for k2, v in draws.items()}, design)
    comp_t = C.forward({k2: np.asarray(v)[None] for k2, v in truth.items()}, design)
    T = design.n_train_dates
    for i in range(len(design.items)):
        sd_p = comp_p["S"][:, :T, i].std(axis=1)
        row[f"ssd_true[{i + 1}]"] = float(comp_t["S"][0, :T, i].std())
        row[f"ssd_med[{i + 1}]"] = float(np.median(sd_p))
        row[f"ssd_q05[{i + 1}]"] = float(np.quantile(sd_p, 0.05))
        row[f"ssd_q95[{i + 1}]"] = float(np.quantile(sd_p, 0.95))
    return row


def run(n_prior=100, n_zero=50, workers=14):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("prior", k) for k in range(n_prior)] + [("zero_season", k) for k in range(n_zero)]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for j, r in enumerate(ex.map(one, jobs, chunksize=1)):
            rows.append(r)
            if j % 10 == 0:
                print(j, flush=True)
    pd.DataFrame(rows).to_parquet(OUT / "sbc_results.parquet")


def chi2_uniform(ranks: np.ndarray, bins: int = 10) -> tuple[float, float]:
    from scipy import stats
    counts = np.histogram(ranks, bins=bins, range=(0, N_THIN + 1))[0]
    chi2, p = stats.chisquare(counts)
    return chi2, p


def summary():
    df = pd.read_parquet(OUT / "sbc_results.parquet")
    pri = df[df.scenario == "prior"]
    names = [c.split(":", 1)[1] for c in pri.columns if c.startswith("rank:")]
    rows = []
    for n in names:
        r = pri[f"rank:{n}"].dropna().to_numpy()
        chi2, p = chi2_uniform(r)
        rows.append(dict(quantity=n, sims=len(r), chi2=chi2, p=p, mean_rank=r.mean() / N_THIN,
                         cover90=np.mean((pri[f"q05:{n}"] <= pri[f"true:{n}"]) & (pri[f"true:{n}"] <= pri[f"q95:{n}"]))))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "sbc_summary.csv", index=False)
    print(tab.round(3).to_string())
    print("fits:", len(df), "with divergences:", int((df.divergences > 0).sum()),
          "rhat>1.01:", int((df.rhat_max > 1.01).sum()))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "run":
        a = [int(x) for x in sys.argv[2:]]
        run(*a)
    else:
        summary()
