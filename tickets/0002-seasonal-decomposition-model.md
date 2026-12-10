# 0002 — Hierarchical model: trend, seasonality, anomaly

Opened 2026-12-09. Follows [0001](0001-v0-prototype-design.md).

## Decision

v0 is a Stan model of USDA **National** weekly advertised prices for the curated Produce Items, on the log scale:

```
log μ[i,t] = a[i] + g(t) + d[i](t) + s[i](day of year)
y[i,t] ~ Student-t(ν, log μ[i,t], σ[i,t]),   σ[i,t]² = σ_item[i]² + τ² / ads[i,t]^α
```

- `g(t)` is a shared secular trend (produce inflation), learned rather than deflated. The BLS CPI produce index is used only as an outside check.
- `d[i](t)` is each item's slow drift around `g`, with a partially pooled amplitude.
- `s[i]` is the annual seasonality: periodic, with partially pooled amplitude.
- The **anomaly** is the residual. Heavy tails absorb loss-leader ads.
- Approximate GPs: HSGP for the trends, Fourier terms for the season. Fit with CmdStanPy.
- No holiday terms in v0. We look at whether anomalies cluster on holiday weeks.
- Dashboard outputs (prototype):
  - The trend-adjusted Seasonal Profile, as the sparkline.
  - This week's predictive band, as the expected price distribution.
  - The current price's percentile in that band, as the score.
  - Relative Price is to be redefined against the model's expected price once results are in.
- Validation:
  1. Recover parameters from simulated data.
  2. Hold out the last 12 weeks.
  3. Compare against a no-pooling per-item baseline (trend + Fourier) on held-out error.
  4. Check that 80% intervals cover about 80%.

## Revisions after skeptic review (2026-12-09)

- **Identifiability.**
  - Sum-to-zero across items on the `d` HSGP coefficients.
  - `g` pinned to 0 at its origin.
  - Lengthscale floor of at least 2 years on `g` and `d`.
  - Centred Fourier terms.
  - Check the HSGP boundary factor and basis count against that floor.
- **Noise.** `log σ[i,t] = log σ_item[i] + β·log ads[i,t]`, with β shrunk toward 0. This replaces `τ²/ads^α`: the empirical within-item α is about 0.26 and the effect is not monotone.
- **Tails.** Student-t with ν partially pooled per item. Excess kurtosis ranges from about 0 to about 17 across items.
- **Seasonality.** A regularized-horseshoe prior on the seasonal amplitude. Only about 12–16 of 45 items have a season that repeats. Items that shrink to zero show no Seasonal Profile.
- **Time.** Use actual report dates (gaps run 3–21 days), not a week index.
- **Data.**
  - Map each item to both report layouts' names.
  - The archive had a date-labelling bug (fixed): 335 of 411 files were mislabelled, and 35 were the same 2025-09-26 report.
- **Validation.**
  - Rolling origin: about 8 refits spread through the calendar, scored on 1-week and 4-week horizons.
  - CRPS, PIT, and coverage by item and by season.
  - Baselines: no-pooling, and seasonal-naive (same week last year × trend).
  - SBC, including a zero-season scenario.
  - A pass/fail check of `g` against the CPI produce index.
- **Cost.** An expensive fit on the local machine is fine. The weekly CI run must be cheap, so the prototype measures fit time and proposes a CI strategy.

## Status

Revised model agreed 2026-12-09. Prototype built 2026-12-09 under `model/` (report: `model/report.qmd`).

- Real-data fit: 0 divergences, 12.4 min on 4 cores. The trend and latest-week expected prices are converged; one combination of shared-trend coefficients mixes slowly (max R-hat 1.022, min ESS 146).
- CPI check: **pass** (level r 0.99, 12-month-change r 0.84; thresholds 0.8 / 0.5).
- SBC: the first, all-non-centred version passed. The final version, changed so it samples the real data, **fails to sample simulated data drawn from the priors, so its calibration is unverified**. Suspected cause: priors too wide.
- Rolling-origin, 8 origins: beats seasonal-naive by 5–7 SE. **Ties the no-pooling per-item baseline** (within ±1.5 SE). 80% intervals cover about 74% (too narrow).
- Seasonality: 30/45 items have a detectable season, 16 a large one. Cauliflower has none (half-range 2.8%). Cabbage has a real season (7.5%), lowest in early April.
- Weekly CI: warm start from last week's fit, no adaptation, 4×250 draws: 74 s, matches the full fit within Monte Carlo noise (tested for one week). Fall back to a full refit on divergences or R-hat > 1.05; full refit every 4–8 weeks.
- Prior predictive check + tuning (2026-12-10): priors tightened (level sd 0.25, log σ ~ N(log .10, .5), item-noise spread 0.3, ℓ ~ lognormal(log 2.3, .15) above the 2-year floor; α_g sd 0.3). Observed statistics now sit at the 40th–81st percentile of prior simulations; spread of item levels at the 7th. SBC re-run: **22/25 pass**, including every quantity the dashboard uses (g, d_i, seasonality, σ, ν). Fail: drift lengthscale (overestimated), drift-amplitude spread, and log τ_s (marginal). Diagnosed as sampler geometry (divergences in 135/150 fits; funnel in centred high-frequency drift coefficients), not priors. Untried fix: make those coefficients and the amplitudes non-centred. Refit: CPI gate still passes; seasonality conclusions unchanged; 80% coverage still about 73%, worst in Dec–Feb. CI warm start still 74 s.
- Open: trend lengthscales sit at the 2-year floor; seasons extrapolated in months with no ads; holiday leakage; the prior predictive check that should precede any re-run of SBC.

## Options and criteria

The criteria were: does it separate inflation, season and anomaly; is it honest about uncertainty; does it fit in minutes; can it be explained on a dashboard.

- Learned `g(t)` vs deflating by CPI: chose learned, with CPI as a check.
- GP vs random-walk trends: chose HSGP. A random walk is the fallback if the lengthscales misbehave.
- National-only vs regional rows as an observation level: National for v0. Regional is v1 and needs the older regional layout parsed.

## Rejected, with the reason and when it was tried

- **Individual ad prices as observations** (2026-12-09). The reports only publish per-row summaries: store count, weighted average, and a range for regional rows only.
- **Ad counts as a dashboard signal** (2026-12-09). They're a detail of the data, not something to show. They're used only as a noise scale.

## Open questions

- What does the cheap weekly CI update look like: a full refit with fewer draws, a warm start, Pathfinder/VI, or fixing the hyperparameters and refitting only the latent states?
- Holiday effects in v1?
- Regional rows as a within-week level in v1.
