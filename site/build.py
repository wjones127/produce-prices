"""Render the static dashboard from the model's summary outputs.

Reads model/output/summary/{dashboard.csv, components.npz} and writes
_site/index.html, _site/about.html and _site/search.js.

    uv run python site/build.py [--summary DIR] [--out DIR] [--today YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import jinja2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

LOW_PCT, HIGH_PCT = 10, 90  # Expected Range is the 80% predictive band
STALE_DAYS = 14

# Sparkline geometry (SVG user units)
W, H, PAD = 160, 40, 4


@dataclass
class Row:
    item: str
    unit: str
    current: float | None
    expected: float
    band_lo: float
    band_hi: float
    percentile: float | None
    label: str  # "low" | "normal" | "high" | "missing"
    has_season: bool
    spark: str  # inline SVG
    rank: int = 0

    @property
    def name(self) -> str:
        """Item name without a size already given by the unit, e.g. "Clementines (3 lb)"."""
        m = re.fullmatch(r"(.*?)\s*\((.*)\)", self.item)
        return m.group(1) if m and m.group(2) in self.unit else self.item

    @property
    def label_text(self) -> str:
        return {
            "low": "Low for the season",
            "normal": "Normal for the season",
            "high": "High for the season",
            "missing": "Not advertised this week",
        }[self.label]


def label_for(pct: float | None) -> str:
    if pct is None:
        return "missing"
    if pct < LOW_PCT:
        return "low"
    if pct > HIGH_PCT:
        return "high"
    return "normal"


def money(x: float) -> str:
    return f"${x:,.2f}"


def sparkline(profile: np.ndarray, grid: pd.DatetimeIndex, today: pd.Timestamp,
              has_season: bool, band_lo: float, band_hi: float, current: float | None,
              item: str, unit: str) -> str:
    """Seasonal Profile across a calendar year, with this week's Expected Range and price."""
    if not has_season:
        profile = np.full_like(profile, np.median(profile))
    vals = [*profile, band_lo, band_hi] + ([current] if current is not None else [])
    lo, hi = min(vals), max(vals)
    span = hi - lo or 1.0
    lo, hi = lo - 0.08 * span, hi + 0.08 * span

    def x_of(doy: float) -> float:
        return PAD + (W - 2 * PAD) * (doy - 1) / 365

    def y_of(v: float) -> float:
        return PAD + (H - 2 * PAD) * (1 - (v - lo) / (hi - lo))

    # Close the year: repeat the first point at the end so Jan connects to Dec.
    doys = [d.day_of_year for d in grid] + [366]
    pts = [*profile, profile[0]]
    path = " ".join(f"{x_of(d):.1f},{y_of(v):.1f}" for d, v in zip(doys, pts))
    xn = x_of(today.day_of_year)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # One hover target per month, showing that month's usual price.
    month_of = np.array([d.month for d in grid])
    tips = "".join(
        f'<rect x="{x_of(pd.Timestamp(2025, m, 1).day_of_year):.1f}" y="0" '
        f'width="{(W - 2 * PAD) / 12:.1f}" height="{H}" class="hit">'
        f"<title>{months[m - 1]}: usually {money(float(np.mean(profile[month_of == m])))} {unit}</title></rect>"
        for m in range(1, 13)
    )
    cur = ""
    if current is not None:
        cur = (f'<circle cx="{xn:.1f}" cy="{y_of(current):.1f}" r="3.5" class="cur">'
               f"<title>This week: {money(current)} {unit}</title></circle>")
    desc = (f"Seasonal Profile for {item}" if has_season else f"{item} has no seasonal pattern")
    return (
        f'<svg viewBox="0 0 {W} {H}" class="spark" role="img" aria-label="{desc}">'
        f'<polyline points="{path}" class="prof"/>'
        f'<line x1="{xn:.1f}" x2="{xn:.1f}" y1="0" y2="{H}" class="now"/>'
        f"{tips}"
        f'<rect x="{xn - 3:.1f}" y="{y_of(band_hi):.1f}" width="6" '
        f'height="{max(y_of(band_lo) - y_of(band_hi), 1):.1f}" rx="3" class="band">'
        f"<title>Expected this week: {money(band_lo)}–{money(band_hi)} {unit}</title></rect>"
        f"{cur}</svg>"
    )


def load_rows(summary: Path, today: pd.Timestamp) -> tuple[list[Row], pd.Timestamp]:
    dash = pd.read_csv(summary / "dashboard.csv")
    comp = np.load(summary / "components.npz")
    items = list(comp["items"])
    grid = pd.DatetimeIndex(comp["grid"])
    q50 = list(comp["qs"]).index(0.5)
    profile = comp["profile"][q50]  # (52, I)
    report = pd.Timestamp(dash["last_report"].max())

    rows = []
    for r in dash.itertuples(index=False):
        cur = None if pd.isna(r.current_price) or r.last_report != str(report.date()) else float(r.current_price)
        pct = None if cur is None else float(r.percentile)
        j = items.index(r.item)
        rows.append(Row(
            item=r.item, unit=r.unit, current=cur, expected=float(r.expected_price),
            band_lo=float(r.band_lo), band_hi=float(r.band_hi), percentile=pct,
            label=label_for(pct), has_season=bool(r.has_season),
            spark=sparkline(profile[:, j], grid, report, bool(r.has_season), float(r.band_lo),
                            float(r.band_hi), cur, r.item, r.unit),
        ))
    # Default order: cheapest for the season first; items not advertised go last.
    rows.sort(key=lambda r: (r.percentile is None, r.percentile or 0, r.item))
    for k, r in enumerate(rows):
        r.rank = k
    return rows, report


def build(summary: Path, out: Path, today: dt.date) -> None:
    rows, report = load_rows(summary, pd.Timestamp(today))
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(HERE / "templates"),
                             autoescape=jinja2.select_autoescape(["html"]))
    env.filters["money"] = money
    age = (today - report.date()).days
    ctx = dict(rows=rows, report=report, age_days=age, stale=age > STALE_DAYS,
               built=today, low_pct=LOW_PCT, high_pct=HIGH_PCT)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "about.html"):
        (out / name).write_text(env.get_template(name).render(**ctx))
    shutil.copy(HERE / "static" / "search.js", out / "search.js")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=ROOT / "model" / "output" / "summary")
    ap.add_argument("--out", type=Path, default=ROOT / "_site")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=dt.date.today())
    args = ap.parse_args()
    build(args.summary, args.out, args.today)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
