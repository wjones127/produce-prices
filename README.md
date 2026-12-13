# Is produce cheap right now?

**[produce.datawill.io](https://produce.datawill.io)**

A weekly-updated page that shows, for about 50 kinds of fresh produce, whether this week's grocery-ad price is low, normal or high for the time of year, and how the price usually moves across the year. It's backed by a Bayesian model of eight years of USDA retail ad prices, updated weekly.

## Reading a row

Each item gets one row. This is the row for cherries in the week of December 4, 2026:

![An annotated row for cherries: this week's price of $6.05 per lb, a seasonal line that dips to about $3.90 in July, the bands around it, and the dot for this week's price in December](docs/example-row.svg)

- **This week's price** is the national store-weighted average of advertised prices.
- **The tag** (low, normal or high for the season) says whether that price falls below, inside or above the expected range.
- **The expected range** ("Usually $5.58–$8.19 now") is where the model expects this week's price to fall four times in five, given today's general price level and the time of year.
- **The line** is the item's usual price for each week of the year, at today's price level. Cherries are cheapest in July and dearest around the turn of the year. Items without a detectable season show "No seasonal pattern" in place of a line.
- **The dark band** is the model's uncertainty about that usual price. It widens in months when the item is rarely advertised.
- **The light band** is where 8 in 10 weeks' ad prices fall, sales included. For most produce it is much wider than the seasonal swing: weekly sales move the price more than the season does.
- **The gray line** marks today, and **the dot** is this week's price.

The list is sorted by **Relative Price**: the percentile of this week's price among the prices expected for this week, cheapest first.

## The data

All prices come from the USDA Agricultural Marketing Service's weekly [National Retail Report – Specialty Crops](https://www.ams.usda.gov/market-news/retail). Each week USDA reads the printed and online ads of a few hundred grocery chains and reports, for each item, how many stores advertised it and the store-weighted average price. The report is published only as a PDF.

- **Archive.** [`src/fetch_usda_archive.py`](src/fetch_usda_archive.py) downloads every report since December 2018 (about 400 weeks) from USDA's ESMIS archive, with a public mirror for the gaps. Each file is dated from the date printed inside it, not from the listing. Pairing links by page order had mislabelled 335 of 411 files.
- **Parsing.** [`src/parse_usda_pdf.py`](src/parse_usda_pdf.py) turns `pdftotext -layout` output into a long Parquet table with one row per report, region, commodity, variety and unit. Anything it cannot place is logged, not dropped silently.
- **Items.** [`items.csv`](items.csv) maps USDA's commodity, variety and unit names to the **Produce Items** shown on the page: whole, fresh, conventional produce. Each item is shown in the unit Portland, Oregon stores most often advertise it in. [`GLOSSARY.md`](GLOSSARY.md) defines the terms.
- **National, not regional.** Regional tables are often a single chain's flyer and miss many weeks. The national table covers 95–100% of weeks for most items.
- **Ad prices, not shelf prices.** Compared with BLS in-store average prices ([`src/load_bls.py`](src/load_bls.py)), ads run 7–15% lower, but they follow the same seasonal swings.

Ticket [0001](tickets/0001-v0-prototype-design.md) records the sources considered and rejected. Retailer APIs, for example, either expose no prices or forbid storing and republishing them.

## The model

[`model/decomp.stan`](model/decomp.stan) splits each item's log price into a shared trend, the item's own drift, a season and noise:

```
log price[i,t] ~ Student-t(ν[i], a[i] + g(t) + d[i](t) + s[i](day of year), σ[i,t])
log σ[i,t]     = log σ[i] + β · log(ads[i,t])
```

- **`g(t)` is the general price level:** one slow trend shared by all items. It is learned from the data, not taken from the CPI. As an outside check, [`model/cpi_gate.py`](model/cpi_gate.py) compares it with the BLS fresh fruit and vegetable CPI, against pass thresholds fixed in advance. It tracks the CPI closely: r = 0.99 in level and 0.84 in 12-month change.
- **`d[i](t)` is each item's drift around the shared trend**, for example after a bad harvest. The drifts sum to zero across items, so `g` is the average trend. Both trends are Hilbert-space approximate Gaussian processes with lengthscales of two years or more, so they cannot soak up the season.
- **`s[i]` is the season:** four yearly Fourier harmonics with a regularized-horseshoe prior on each item's amplitude. An item starts with no season and keeps one only if the data show it clearly. 30 of 45 items modelled at that stage kept one.
- **The noise is Student-t** with partially pooled degrees of freedom, because loss-leader sales produce very large jumps. Its scale depends on how many stores advertised the item that week.

The sampler needed some help. Each item's level and trend coefficients are whitened with a fixed, data-derived Cholesky factor. Without it, a near-collinear direction in the pinned GP basis left R-hat at 1.12 after 4,000 draws. The comment block at the top of `decomp.stan` explains this and the other parameterisation choices.

### Checking it

[`model/report.qmd`](model/report.qmd) holds the validation:

- **Prior predictive checks** ([`ppc.py`](model/ppc.py)) were used to tune the priors until the observed statistics sat inside what the priors simulate.
- **Simulation-based calibration** ([`sbc.py`](model/sbc.py)): 22 of 25 quantities pass, including every one the page uses. The three that fail are drift hyperparameters. The cause is sampler geometry in the centred drift block, not the priors.
- **Rolling-origin forecasts** ([`rolling.py`](model/rolling.py)): 8 refits spread through the calendar, scored by CRPS on 1- and 4-week horizons. The model beats a seasonal-naive baseline by 5–7 standard errors and ties a per-item model with no pooling.
- **Known weakness:** the 80% ranges cover about 73% of held-out prices, worst in December–February. The page treats "low" and "high" as hints, not verdicts.

The design decisions and what was rejected along the way are recorded in [`tickets/`](tickets/).

## How it runs

[`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) runs every Saturday, the day after the report date, with a re-check on Monday for late reports:

1. [`src/update_usda.py`](src/update_usda.py) fetches any new report and appends it to the observations table, which lives on the `data` branch.
2. [`model/weekly.py`](model/weekly.py) warm-starts the sampler from last week's draws, step size and metric: 4 × 250 draws with no adaptation, about 90 seconds. In testing, this matched a full refit within Monte Carlo noise. A full refit runs instead every six weeks, or when the warm fit diverges or fails its R-hat check.
3. [`site/build.py`](site/build.py) renders a static page with Jinja and inline SVG sparklines, with no JavaScript framework.
4. The new data and model state are committed back to the `data` branch.
5. The page is deployed as an assets-only Cloudflare Worker ([`wrangler.jsonc`](wrangler.jsonc)). If any step fails, the workflow opens an issue and leaves the live site as it was.

## License

[MIT](LICENSE). The USDA data is public domain. This project is not affiliated with or endorsed by USDA.
