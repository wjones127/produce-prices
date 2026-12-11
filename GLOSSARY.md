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
The single unit a **Produce Item** is shown in, such as per pound or each: the unit Portland stores most often advertise it in. Every **Price Observation** for the item must be expressed in it before prices are compared.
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

**Expected Price**:
What a **Produce Item** would usually cost in this week's ads, given both the general price level now and the time of year.
_Avoid_: Typical price, average price, baseline, seasonal norm

**Expected Range**:
The span around the **Expected Price** that holds this week's **Current Price** four times in five. A price outside it is unusually low or high for the season.
_Avoid_: Price range, min/max, confidence interval

**Relative Price**:
Where the **Current Price** falls among the prices expected for this week, as a percentile: 10 means cheaper than nine in ten usual weeks at this time of year. The dashboard sorts by it.
_Avoid_: Price index, score, ratio

## Seasonality

**Seasonal Profile**:
The **Expected Price** of a **Produce Item** across the year at today's general price level, so it shows when the item is usually cheaper or dearer than now. Shown as the sparkline. Some items have none: their price does not follow the calendar.
_Avoid_: Trend, history line, seasonal norm
