# 0001 — v0 prototype: data sources and design

Opened 2026-12-09. Vocabulary is in [GLOSSARY.md](../GLOSSARY.md).

## Decision

- **Goal.** A weekly-rebuilt static page that ranks Portland-area **Produce Items** by **Relative Price** (Current Price ÷ Typical Price), with a **Price Range** bar and a **Seasonal Profile** sparkline. It should remind you what is seasonally cheap.
- **The prototype is a data-science experiment, not a dashboard.** It pulls data into Parquet and explores it in a Quarto notebook (`ibis` on DuckDB) to decide whether the dashboard would be useful and where its data should come from.
- **Public data is USDA-only.** It comes from the AMS National Retail Report – Specialty Crops (FVWRETAIL), using the **Region** (Northwest) and National tables. Current Price is this week's advertised price.
- **Typical Price** is the median of the item's history. **Price Range** is its 5th–95th percentile.
- **Seasonal Profile.** We pull both Northwest and National. The notebook decides between Northwest-only, a National shape at the Northwest level, or partial pooling, based on how sparse Northwest turns out to be. Ad counts are also explored as an "in season" signal.
- "Cheap even for the season" (Current Price ÷ Seasonal Norm) is notebook-only for now, with no dashboard column.
- **No defensive unit model.** This is a throwaway prototype, so we take USDA units as given and identify a series by commodity + variety + unit.
- **BLS** average prices (West and US, monthly, collected in stores) are used as a check on how far ad prices are biased low.
- **One Kroger snapshot.** A single snapshot from a Portland Fred Meyer is kept in git-ignored `local/` and deleted after the comparison. It measures the gap between card price and ad price. It is never committed or published.
- Stack: `uv`, `httpx`, `ibis-framework[duckdb]`, Parquet, Quarto.

## Status

Settled for the prototype. The USDA and BLS pulls and the first notebook (`analysis.qmd`) are done. The Kroger snapshot is waiting on credentials.

First findings (2026-12-09, from 406 weekly reports, Dec 2018 – Dec 2026):

- National coverage is close to complete: 95–100% of weeks for most items, including seasonal fruit. Northwest coverage is patchy, with a median around 57%. Cauliflower is at 21% and bananas at 26%, and seasonal items disappear in their off-months.
- Northwest prices swing ±50% from week to week. That fits a single chain's flyer per row.
- Northwest and National seasonal shapes agree for strongly seasonal items (cherries r 0.94, sweet corn 0.88). They don't agree for items with little seasonality, where there is no shape to match.
- Compared with BLS in-store prices, ads run 7–15% lower (bananas, oranges, tomatoes), with a p10–p90 spread of about ±10%. The ads do not flatten the seasonal swing; for navel oranges the ad swing is larger.
- The seasonal swing in ad prices is small for most vegetables (cauliflower about ±5%). Holiday promotions show up, e.g. cabbage dips in March for St. Patrick's Day. Ad counts show seasons much more clearly than prices do.
- Prices drift upward over 8 years, so a median over all history makes recent prices look expensive.

## Options and criteria

The criteria were: fidelity to what a Portland shopper pays, history depth for seasonality, freedom to store and republish, and cost to run.

| Source | Fidelity | History | Republishable | Notes |
|---|---|---|---|---|
| USDA FVWRETAIL Northwest | Regional ad (promo) prices | Weekly archive (depth TBD) | Yes (public domain) | Sparse; often one chain per row; off-season weeks missing |
| USDA FVWRETAIL National | National ad prices | Same | Yes | Dense; shape only |
| BLS average prices | In-store prices, monthly, West | 1980– | Yes | Only ~5 West produce series still published |
| Kroger API | Store card price | None | **No** | See Rejected |
| Open Prices (OFF) | Crowd receipts | — | Yes (ODbL) | ~1 cauliflower and 4 cabbage prices in the US |

## Rejected, with the reason and when it was tried

- **Storing Kroger price history, or showing Kroger prices publicly** (2026-12-09). Kroger developer terms §5(e) forbid "build databases, or otherwise create permanent copies" and "publicly display". §4(b) says credentials "may not be embedded in open source projects". The acceptable-use page also bans "Comparing products/prices among other retailers" (quoted second-hand).
- **Calibrating USDA history to Kroger prices from overlapping weeks** (2026-12-09). It needs stored Kroger history, and Northwest rows are too noisy, often a single chain's flyer.
- **Instacart, Walmart, Albertsons, Flipp** (2026-12-09).
  - Instacart's public API doesn't expose prices, and its terms forbid scraping and showing prices from several retailers together.
  - Walmart's affiliate API has no store-level price.
  - Albertsons has no price API.
  - Flipp is unofficial-only and covers sale prices only.
- **A weekly Seasonal Profile from Northwest alone, without checking** (2026-12-09). A three-week sample showed only 15 of about 100 Northwest rows present in all weeks. Superseded by "measure it in the notebook".

## Open questions

- Kroger's long-term role: drop it, live personal lookups only, or outbound links. Deferred until after the snapshot.
- Display unit per item where USDA uses several.
- Future: crowd-sourced Portland prices via Open Prices; a Bayesian hierarchical GP (Stan) to split seasonal from residual variation; CSS-only re-sorting; Cloudflare + GitHub Actions build.
- Scraping Kroger's public website without accepting terms is a legal grey area (cf. *hiQ v. LinkedIn*, *Meta v. Bright Data*). Not pursued.
