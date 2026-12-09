# Grocery Prices

A view of local (Portland, OR) produce prices that answers "is this item cheap or expensive right now, compared with what it usually costs?"

## Items

**Produce Item**:
A kind of whole, fresh, conventional produce as a shopper thinks of it, e.g. *Cauliflower* or *Green Cabbage*. One row on the dashboard. Organic, cut, and bagged forms are not Produce Items.
_Avoid_: Product, SKU, commodity

**Product**:
One specific store listing (a SKU) that is pinned to a **Produce Item**. A Produce Item may have several Products.
_Avoid_: Item, listing

**Pricing Unit**:
The single unit a **Produce Item** is shown in, such as per pound or each. Every **Price Observation** for the item must be expressed in it before prices are compared.
_Avoid_: Size, package

## Sources

**Source**:
A provider of **Price Observations**, such as a retailer's catalog or a government price report. Each Source has its own idea of items and units.
_Avoid_: Feed, provider, API

**Price Observation**:
One price reported by a **Source** for one thing on one date, in that Source's own unit, before it is matched to a **Produce Item**.
_Avoid_: Data point, record, row

**Source Unit**:
The unit a **Source** quotes a price in, such as "per lb", "each", or "3 lb bag". It is converted to a **Pricing Unit** only when the conversion is exact.
_Avoid_: Size, soldBy

## Prices

**Current Price**:
The price of a **Produce Item** in this week's grocery ads across the **Region**, in its **Pricing Unit**.
_Avoid_: Shelf price, card price, list price

**Region**:
The area whose grocery ads a price summarizes. The dashboard uses the nation (the contiguous U.S.); the U.S. Northwest is a narrower Region it may add later.
_Avoid_: Market, area, local

**Typical Price**:
The middle price of a **Produce Item** across all seasons of its price history: half its prices are above it and half below.
_Avoid_: Average price, baseline

**Relative Price**:
The **Current Price** divided by the **Typical Price**. Above 1 means more expensive than usual. The dashboard sorts by it.
_Avoid_: Price index, score

**Price Range**:
The usual span of prices for a **Produce Item** across its history, leaving out the rarest highs and lows, with the **Current Price** placed within it.
_Avoid_: Min/max

## Seasonality

**Seasonal Profile**:
The typical price of a **Produce Item** across the year, built from several years of history. Shown as the sparkline.
_Avoid_: Trend, history line

**Seasonal Norm**:
The value of the **Seasonal Profile** for the current week: what a **Produce Item** usually costs at this time of year.
_Avoid_: Seasonal average, expected price
