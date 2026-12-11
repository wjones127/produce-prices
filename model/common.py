"""Shared data prep, basis construction and forward model for the seasonal decomposition model.

Vocabulary follows GLOSSARY.md. The model is described in tickets/0002.

The numpy forward model (`forward`) mirrors decomp.stan exactly. It is used both to simulate
data for SBC and to rebuild g, d_i, s_i from posterior draws, so a mismatch between it and the
Stan program shows up as SBC miscalibration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
OUT = MODEL_DIR / "output"
DAYS_PER_YEAR = 365.25
EPOCH = pd.Timestamp("2000-01-01")  # Fourier phase reference (day of year)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#6b6b6b"


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def load_panel() -> pd.DataFrame:
    """National weekly advertised prices for every Produce Item: one row per (item, report_date)."""
    obs = pd.read_parquet(ROOT / "data/usda_observations.parquet")
    mapping = pd.read_csv(ROOT / "items.csv", keep_default_na=False)
    mapping = mapping[mapping.region == "National"]
    nat = obs[obs.region == "National"]
    df = nat.merge(mapping[["item", "region", "commodity", "variety", "unit"]],
                   on=["region", "commodity", "variety", "unit"])
    df["report_date"] = pd.to_datetime(df["report_date"])
    assert not df.duplicated(["item", "report_date"]).any(), "expected one row per item per report"
    df = df[["item", "report_date", "unit", "wtd_avg", "ads"]].copy()
    df["y"] = np.log(df["wtd_avg"])
    df["log_ads"] = np.log(df["ads"])
    order = list(dict.fromkeys(mapping["item"]))
    df["item"] = pd.Categorical(df["item"], categories=order, ordered=True)
    return df.sort_values(["item", "report_date"]).reset_index(drop=True)


def report_dates() -> pd.DatetimeIndex:
    """All National report dates (the time grid), including dates where an item is missing."""
    obs = pd.read_parquet(ROOT / "data/usda_observations.parquet", columns=["report_date", "region"])
    d = pd.to_datetime(obs.loc[obs.region == "National", "report_date"]).drop_duplicates()
    return pd.DatetimeIndex(sorted(d))


def item_units(panel: pd.DataFrame) -> dict[str, str]:
    return panel.drop_duplicates("item").set_index("item")["unit"].astype(str).to_dict()


# ---------------------------------------------------------------------------------------------
# Bases
# ---------------------------------------------------------------------------------------------


@dataclass
class HSGPConfig:
    """Hilbert-space GP settings, checked against the lengthscale floor (Riutort-Mayol et al. 2023).

    For a squared-exponential kernel with normalised lengthscale l/S (S = half-range of the
    inputs), the paper's rule of thumb is c >= 3.2 * l/S and m >= 1.75 * c / (l/S). c is sized
    for lengthscales up to `ell_check_hi` and m for the floor.

    The basis functions are sines on [-L, L]; the data only cover [-S, S], 1/c of it. A large c
    makes the sines near-collinear over the data and the posterior of their coefficients badly
    conditioned for a diagonal metric. Sizing c for l <= 8 years (c = 6.4, m = 23) gave tree
    depth 10 and no samples after an hour; c = 2.5 (l <= 3.1 years) still ran at tree depth ~10
    (Hessian at a posterior draw: correlation condition number ~1e7, the stiff directions mixing
    drift coefficients of different basis functions). The posterior lengthscales sit at ~2.1
    years, so c is sized for l <= 2.5 years: c = 2.0, m = 8 on the full data, kernel error
    <= 0.005 for l <= 2.5 years and 0.026 at 3 years. The report checks posterior l against this.
    """

    ell_floor: float = 2.0  # years
    # Lengthscale prior matched to what the basis can represent (c = 2, m = 7: accurate for
    # l <= 2.5 years, kernel error 0.03 at 3 years): 95% of the mass in [2, 3.1] years. The first
    # prototype used lognormal(log 3, 0.5) (tail to ~8 years); in SBC the posterior wandered to
    # large l, where the centred high-frequency drift coefficients have prior sd ~1e-5 and the
    # sampler's step size collapsed (Hessian curvature ~4e7 in the whitened coordinates).
    ell_prior_median: float = 2.3
    ell_prior_sdlog: float = 0.15
    ell_check_hi: float = 2.5  # years; c is sized so lengthscales up to here are well approximated

    def c_and_m(self, half_range: float) -> tuple[float, int]:
        c = max(1.2, 3.2 * self.ell_check_hi / half_range)
        m = int(np.ceil(1.75 * c / (self.ell_floor / half_range)))
        return c, m


def hsgp_basis(x: np.ndarray, L: float, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Eigenfunctions phi_j(x) on [-L, L] and sqrt eigenvalues (frequencies)."""
    j = np.arange(1, m + 1)
    sqrt_lam = j * np.pi / (2 * L)
    phi = np.sin(np.outer(x + L, sqrt_lam)) / np.sqrt(L)
    return phi, sqrt_lam


def spd_se(alpha: float | np.ndarray, ell, sqrt_lam: np.ndarray) -> np.ndarray:
    """sqrt of the SE spectral density: alpha * (2 pi)^(1/4) * sqrt(ell) * exp(-ell^2 w^2 / 4)."""
    ell = np.asarray(ell)[..., None]
    alpha = np.asarray(alpha)[..., None]
    return alpha * (2 * np.pi) ** 0.25 * np.sqrt(ell) * np.exp(-0.25 * (ell * sqrt_lam) ** 2)


def fourier_basis(dates: pd.DatetimeIndex, K: int) -> np.ndarray:
    """[cos(2 pi k t), sin(2 pi k t)] for k = 1..K, t in years since EPOCH. Shape (T, 2K)."""
    t = (dates - EPOCH).days.to_numpy() / DAYS_PER_YEAR
    cols = []
    for k in range(1, K + 1):
        cols += [np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)]
    return np.column_stack(cols)


def doy_grid(n: int = 52) -> pd.DatetimeIndex:
    """A one-year grid of dates for drawing Seasonal Profiles (phase only matters)."""
    return pd.date_range("2025-01-01", periods=n, freq=pd.Timedelta(days=DAYS_PER_YEAR / n))


# ---------------------------------------------------------------------------------------------
# Stan data
# ---------------------------------------------------------------------------------------------


@dataclass
class Design:
    """Everything needed to go between Stan parameters and the time grid."""

    items: list[str]
    dates: pd.DatetimeIndex  # grid: training report dates + any prediction dates
    n_train_dates: int
    t0: pd.Timestamp
    mid_years: float
    L: float
    c: float
    m: int
    K: int
    phi: np.ndarray  # (T, m), pinned at t0
    sqrt_lam: np.ndarray
    four: np.ndarray  # (T, 2K), centred over training dates
    four_mean: np.ndarray  # (2K,), centring constants
    harm_scale: np.ndarray  # (2K,)
    lads_mean: np.ndarray  # (I,) within-item centring for log ads
    ybar: np.ndarray  # (I,)
    extra: dict = field(default_factory=dict)

    def years(self, dates) -> np.ndarray:
        return (pd.DatetimeIndex(dates) - self.t0).days.to_numpy() / DAYS_PER_YEAR - self.mid_years

    def phi_at(self, dates) -> np.ndarray:
        phi, _ = hsgp_basis(self.years(dates), self.L, self.m)
        phi0, _ = hsgp_basis(self.years([self.t0]), self.L, self.m)
        return phi - phi0

    def four_at(self, dates) -> np.ndarray:
        return fourier_basis(pd.DatetimeIndex(dates), self.K) - self.four_mean


# Design fields estimated from the data. Freezing them (with the whitening) between full refits
# keeps every Stan parameter's meaning fixed, so last week's draws are valid starting points.
FROZEN_FIELDS = ("t0", "mid_years", "L", "c", "m", "four_mean", "lads_mean", "ybar")


def freeze_design(design: "Design") -> dict:
    return {k: getattr(design, k) for k in FROZEN_FIELDS}


def make_design(panel: pd.DataFrame, train_dates: pd.DatetimeIndex, pred_dates=(),
                K: int = 4, hs: HSGPConfig | None = None, items: list[str] | None = None,
                frozen: dict | None = None) -> Design:
    """Basis and centring for a fit. `frozen` (from freeze_design) pins the data-derived fields."""
    hs = hs or HSGPConfig()
    items = items or list(panel["item"].cat.categories)
    train_dates = pd.DatetimeIndex(sorted(train_dates))
    pred_dates = pd.DatetimeIndex(sorted(set(pred_dates) - set(train_dates)))
    dates = train_dates.append(pred_dates)
    t0 = train_dates[0]
    span = (train_dates[-1] - t0).days / DAYS_PER_YEAR
    half = span / 2
    c, m = hs.c_and_m(half)
    L = c * half
    tr = panel[panel.report_date.isin(train_dates) & panel.item.isin(items)]
    four_raw = fourier_basis(train_dates, K)
    four_mean = four_raw.mean(axis=0)
    d = Design(
        items=items, dates=dates, n_train_dates=len(train_dates), t0=t0, mid_years=half, L=L, c=c,
        m=m, K=K, phi=np.empty(0), sqrt_lam=np.empty(0), four=np.empty(0), four_mean=four_mean,
        harm_scale=np.repeat(1.0 / np.arange(1, K + 1), 2),
        lads_mean=tr.groupby("item", observed=False)["log_ads"].mean().reindex(items).fillna(0).to_numpy(),
        ybar=tr.groupby("item", observed=False)["y"].mean().reindex(items).to_numpy(),
    )
    if frozen is not None:
        for k in FROZEN_FIELDS:
            setattr(d, k, frozen[k])
    d.phi = d.phi_at(dates)
    _, d.sqrt_lam = hsgp_basis(np.zeros(1), d.L, d.m)
    d.four = d.four_at(dates)
    return d


# Priors of the first prototype, before the prior predictive check.
PRIORS_V0 = dict(
    alpha_g_sd=0.2,
    log_alpha_d_mu=np.log(0.1), log_alpha_d_mu_sd=0.5, log_alpha_d_sd_sd=0.5,
    a_sd=0.5,
    tau0=0.01, slab_scale=0.3, slab_df=4.0,
    log_sigma_mu=np.log(0.08), log_sigma_mu_sd=1.0, log_sigma_sd_sd=0.5,
    beta_sd=0.1,
    log_nu_mu=np.log(6.0), log_nu_mu_sd=0.75, log_nu_sd_sd=0.5,
)


# Priors tightened after the prior predictive check (model/ppc.py; report section "Prior
# predictive check"). Each change is justified by where the observed statistic fell in the
# prior predictive distribution under PRIORS, not by the posterior.
TUNED_PRIORS = dict(
    a_sd=0.25,  # item level spread: observed sd 0.65 was at the 1st percentile (prior added +-0.5)
    alpha_g_sd=0.3,  # total trend change: observed +24% (item median) was at the 91st percentile
    log_sigma_mu=np.log(0.1), log_sigma_mu_sd=0.5,  # weekly noise: observed central, but 10% of
    log_sigma_sd_sd=0.3,  # prior datasets had median weekly noise above 33%
)


PRIORS = {**PRIORS_V0, **TUNED_PRIORS}  # the model's priors


def stan_data(design: Design, obs: pd.DataFrame, pred: pd.DataFrame | None = None,
              priors: dict | None = None, season_centred: bool = False,
              whiten: dict | None = None) -> dict:
    """obs: rows with item, report_date, y, log_ads. pred: rows with item, report_date, log_ads.

    `whiten` reuses a stored whitening (CEN, LCOV) so that parameters keep their meaning from one
    week to the next; by default it is computed from `obs`."""
    pr = {**PRIORS, **(priors or {})}
    T = len(design.dates)
    I = len(design.items)
    t_index = {d: k + 1 for k, d in enumerate(design.dates)}
    i_index = {it: k + 1 for k, it in enumerate(design.items)}

    def idx(df):
        ii = df["item"].astype(str).map(i_index).to_numpy().astype(int)
        tt = df["report_date"].map(t_index).to_numpy().astype(int)
        lads = df["log_ads"].to_numpy() - design.lads_mean[ii - 1]
        return ii, tt, lads

    ii, tt, lads = idx(obs)
    if pred is None or len(pred) == 0:
        pi, pt, pl = np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    else:
        pi, pt, pl = idx(pred)
    return dict(
        N=len(obs), I=I, T=T, M=design.m, K2=2 * design.K,
        item=ii, tt=tt, y=obs["y"].to_numpy(), lads=lads,
        PHI=design.phi, sqrt_lambda=design.sqrt_lam, FOUR=design.four, harm_scale=design.harm_scale,
        ybar=design.ybar, ell_floor=HSGPConfig().ell_floor,
        ell_mu=np.log(HSGPConfig().ell_prior_median), ell_sd=HSGPConfig().ell_prior_sdlog,
        **(whiten or whitening(design, ii, tt, obs["y"].to_numpy(), pr)),
        Np=len(pi), item_p=pi, tt_p=pt, lads_p=pl,
        prior_only=0, season_centred=int(season_centred),
        **{"pr_" + k: float(v) for k, v in pr.items()},
    )


# Nominal hyperparameters for the whitening only (roughly the full-data posterior). They set a
# reparameterisation, not the model: any values give the same posterior, good ones mix faster.
WHITEN_NOMINAL = dict(ell=2.1, alpha_g=0.1, alpha_d=0.15)


def whitening(design: Design, ii: np.ndarray, tt: np.ndarray, y: np.ndarray, pr: dict,
              nominal: dict | None = None) -> dict:
    """Per-item affine map (a_i, V_i) = CEN_i + LCOV_i u_i whitening an approximate posterior.

    Approximate posterior for item i's block theta = (a_i, V[:, i]) under a Gaussian likelihood:
    precision  X'X / s^2 + diag(1 / prior_sd^2),  mean  precision^-1 (X'y / s^2 + prior_mean / prior_sd^2),
    with X = [1, PHI rows of the item's observations], s a robust noise scale (MAD of the item's
    week-on-week log changes / sqrt 2), and prior sds from the priors at WHITEN_NOMINAL.
    """
    M = design.m
    I = len(design.items)
    nom = nominal or WHITEN_NOMINAL
    v_sd = np.sqrt(spd_se(nom["alpha_g"], nom["ell"], design.sqrt_lam) ** 2
                   + spd_se(nom["alpha_d"], nom["ell"], design.sqrt_lam) ** 2)
    prior_sd = np.concatenate([[pr["a_sd"]], v_sd])
    cen = np.zeros((I, M + 1))
    lcov = np.zeros((I, M + 1, M + 1))
    for i in range(I):
        rows = ii == i + 1
        prior_mean = np.concatenate([[design.ybar[i]], np.zeros(M)])
        if rows.sum() < 3:
            cen[i] = prior_mean
            lcov[i] = np.diag(prior_sd)
            continue
        order = np.argsort(tt[rows])
        yi = y[rows][order]
        s = max(1.4826 * np.median(np.abs(np.diff(yi) - np.median(np.diff(yi)))) / np.sqrt(2), 0.02)
        X = np.column_stack([np.ones(rows.sum()), design.phi[tt[rows] - 1]])
        prec = X.T @ X / s**2 + np.diag(1 / prior_sd**2)
        cov = np.linalg.inv(prec)
        cen[i] = cov @ (X.T @ y[rows] / s**2 + prior_mean / prior_sd**2)
        lcov[i] = np.linalg.cholesky((cov + cov.T) / 2)
    return dict(CEN=cen, LCOV=lcov)


# ---------------------------------------------------------------------------------------------
# Forward model (mirrors decomp.stan)
# ---------------------------------------------------------------------------------------------

SCALARS = ["ell_g", "alpha_g", "ell_d", "log_alpha_d_mu", "log_alpha_d_sd", "tau_s", "c2_s",
           "log_sigma_mu", "log_sigma_sd", "beta", "log_nu_mu", "log_nu_sd"]
# Natural (centred) parameters the forward model needs. B is the seasonal coefficient matrix,
# a generated quantity in Stan so it means the same thing whichever seasonal parameterisation ran.
DRAW_NAMES = SCALARS + ["a", "b_g", "log_alpha_d", "w_d", "B", "lambda_s", "season_scale",
                        "log_sigma_item", "log_nu_m1"]


def forward(draws: dict, design: Design, phi=None, four=None):
    """Rebuild components from (stacked) parameter draws.

    draws: dict of arrays with a leading draw axis, Stan shapes: b_g (S, M), w_d (S, M, I),
    B (S, K2, I). Returns g (S, T'), D (S, T', I), S (S, T', I) on the design's grid, or on other
    dates if phi/four are given (phi_at(...), four_at(...)).
    """
    phi = design.phi if phi is None else phi
    four = design.four if four is None else four
    g = draws["b_g"] @ phi.T
    D = np.einsum("tm,smi->sti", phi, draws["w_d"])
    Sea = np.einsum("tk,ski->sti", four, draws["B"])
    return dict(g=g, D=D, S=Sea, alpha_d=np.exp(draws["log_alpha_d"]))


def item_params(draws: dict):
    """Per-item sigma_item and nu, each (S, I)."""
    return np.exp(draws["log_sigma_item"]), 1 + np.exp(draws["log_nu_m1"])


def stan_draws(fit, names=None) -> dict:
    """Stacked draws from a CmdStanMCMC/CmdStanPathfinder as numpy arrays with a leading draw axis."""
    return {n: np.asarray(fit.stan_variable(n)) for n in (names or DRAW_NAMES)}


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
