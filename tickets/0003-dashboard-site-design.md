# 0003 — Dashboard site design (v0)

## Decision

Agreed 2026-12-10:

- **Use:** at a local store, look up an item and see whether its shelf price is high or low against national ads, and whether it is cheap now because of the season.
- **Units:** each Produce Item uses the national series in the unit Portland stores advertise most, provided the national series reports that unit in most weeks. This switches three items (cauliflower to per lb, red bell peppers to each, carrots to a 2 lb bag) and keeps celery and honeydew as each. The model must be refitted. National was preferred to Northwest because the national series is present far more weeks and is less noisy; Northwest rows are often a single chain's flyer.
- **No regional prices on the page.**
- **Each row shows:**
  - item and unit;
  - this week's national sale price;
  - the Expected Range for this time of year;
  - a Seasonal Profile sparkline with a "now" marker and the Current Price as a dot;
  - a label: low / normal / high for the season.

  Items with no season get a flat line and the text "no seasonal pattern".
- **Prices are labelled as advertised sale prices.** One line notes that shelf prices usually run higher. No shelf-price adjustment is applied.
- **About page:**
  - the data source, with citation;
  - the methodology, including the model;
  - the data's limitations in plain language.
- **Header:** the USDA report date, plus a warning when the newest report is more than two weeks old.
- **Search and sort:** the server renders the page already sorted by "cheapest for the season", so it works with no script. One deferred script (about 2 KB, no framework) adds a search box that filters by name and an A–Z toggle. The search box appears only once the script has run.
- **Pipeline:**
  - **Build:** Python fills Jinja2 templates and writes static `index.html` and `about.html`, with inline SVG sparklines.
  - **Storage:** parsed history and model state live on a `data` branch; only the CmdStan build goes in the Actions cache.
  - **Schedule:** Saturday morning (Pacific), a Monday re-check, and a manual trigger.
  - **No new report:** do nothing.
  - **Fit checks:** if the warm-start fit fails them, run a full refit started from last week's draws, not a cold start, since cold starts got stuck. If that fails too, keep the old site and open an issue.
  - **Scheduled refit:** a full refit every 6 weeks.
  - **Deploy:** an assets-only Cloudflare Worker at `produce.datawill.io`, deployed from Actions with `wrangler deploy`. Pages was rejected; see https://github.com/wjones127/produce-prices/issues/4.
  - **Repo:** create it once v0 builds end to end locally.
- **Label thresholds:** low below the Expected Range (Relative Price < 10), high above it (> 90), otherwise normal. To be adjusted as needed.
- **Build order:** unit switch and refit, then dashboard data, renderer and templates, About page, Actions workflow, and finally the repo and Cloudflare.
- **Sparkline uncertainty** (2026-12-11):
  - nested bands: a light band for the 80% posterior predictive range of a week's price, assuming a typical number of stores advertise; a darker band for the 80% interval of the Seasonal Profile; the median line on top;
  - minimum and maximum price labels on the left;
  - flatter lines accepted, since that is the data.
- **Glossary:** Typical Price and the all-history median are replaced by Expected Price, Expected Range and percentile Relative Price.

## Status

Design agreed 2026-12-10 apart from the open questions below.

## Options and criteria

- **Sorting and search:** pure CSS (radio buttons, rank stored in a CSS variable) or a small deferred JS file. JS was chosen because search by name needs it. Constraint: the server renders the first view and JS never blocks it.

## Rejected, with the reason and when it was tried

- **Northwest series where its units differ** (2026-12-10): coverage gaps and noise from single-chain rows; the national series carries the same units.
- **This week's Northwest ad price shown next to each item** (2026-12-10): too much complexity for little gain, since the user compares their own store's price against national.
- **Estimating shelf prices from ads** (2026-12-10): the ad-to-shelf ratio is known for only four items.

## Open questions

- Optimization pass on page size, deferred 2026-12-11. The nested-band polygons took the page from 16 KB to 44 KB gzipped; rounding to whole pixels or plotting every other week would roughly halve that.
- Precision rule for showing a season, deferred 2026-12-11. Leeks' season interval runs from ±5% to ±76%.

- Thumbnails per item (later, for fun).
- A box to type in a price you saw and get its percentile (later).
