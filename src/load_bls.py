"""Combine BLS average-price CSVs (downloaded from FRED) into data/bls_observations.parquet.

Only series still published in 2024 or later are kept. Item names come from BLS item codes;
they were not checked against the BLS catalog (download.bls.gov refuses scripted requests),
but the price levels match the expected items.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "bls"
OUT = ROOT / "data" / "bls_observations.parquet"

ITEMS = {
    "711211": ("Bananas", "per lb"),
    "711311": ("Oranges, Navel", "per lb"),
    "711411": ("Grapefruit", "per lb"),
    "711412": ("Lemons", "per lb"),
    "711415": ("Strawberries", "per 12 oz"),
    "712112": ("Potatoes, white", "per lb"),
    "712211": ("Lettuce, iceberg", "per lb"),
    "712311": ("Tomatoes, field grown", "per lb"),
}
AREAS = {"0000": "US", "0400": "West"}


def main() -> None:
    frames = []
    for csv in sorted(RAW.glob("APU*.csv")):
        series = csv.stem
        area, code = series[3:7], series[7:]
        if code not in ITEMS:
            continue
        df = pd.read_csv(csv, na_values=".")
        df.columns = ["date", "price"]
        df = df.dropna()
        if df.empty or pd.to_datetime(df["date"]).max().year < 2024:
            continue
        item, unit = ITEMS[code]
        frames.append(df.assign(series_id=series, area=AREAS[area], item=item, unit=unit))
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out.to_parquet(OUT, index=False)
    print(out.groupby(["area", "item"]).date.agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()
