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
    y_lo: float  # lowest and highest price drawn in the sparkline
    y_hi: float
    rank: int = 0  # position in the default "cheapest for the season" order
    az: int = 0  # position in A–Z order, so search.js can re-sort without comparing names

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


@dataclass
class Bands:
    """Quantiles across the year for one item, each shape (52,)."""
    line: np.ndarray  # median Seasonal Profile
    line_lo: np.ndarray  # 80% interval of the Seasonal Profile
    line_hi: np.ndarray
    pred_lo: np.ndarray  # 80% posterior predictive range of a week's price
    pred_hi: np.ndarray


def tenths(v: float) -> int:
    """v on the sparkline's 0.1-unit grid, rounded exactly as "%.1f" rounds it, in integer tenths."""
    return round(float(f"{v:.1f}") * 10)


def num(t: int) -> str:
    """Integer tenths as the shortest SVG number: 25 -> "2.5", 30 -> "3", -5 -> "-.5"."""
    i, f = divmod(abs(t), 10)
    s = (str(i) if i else "") + (f".{f}" if f else "")
    return ("-" if t < 0 else "") + (s or "0")


def path_d(pts: list[tuple[int, int]]) -> str:
    """SVG path data through pts (in tenths) using relative moves.

    Draws the same shape as a polyline through the same rounded points, in about half the bytes:
    each step is a small relative offset, and runs along one horizontal line (flat profiles) merge
    into a single "h". Zero-length steps are dropped.
    """
    cmds: list[tuple[str, list[int]]] = []
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        dx, dy = xb - xa, yb - ya
        if dx == dy == 0:
            continue
        if dy == 0 and cmds and cmds[-1][0] == "h" and (cmds[-1][1][0] > 0) == (dx > 0):
            cmds[-1][1][0] += dx
        elif dy == 0:
            cmds.append(("h", [dx]))
        elif dx == 0:
            cmds.append(("v", [dy]))
        else:
            cmds.append(("l", [dx, dy]))
    out = f"M{num(pts[0][0])} {num(pts[0][1])}"
    prev = "M"
    for c, ns in cmds:
        if c != prev:
            out += c
        for n in ns:
            s = num(n)
            if out[-1] not in "MhvlZz" and not s.startswith("-"):
                out += " "
            out += s
        prev = c
    return out


def sparkline(b: Bands, grid: pd.DatetimeIndex, today: pd.Timestamp, has_season: bool,
              current: float | None, item: str, unit: str) -> tuple[str, float, float]:
    """Seasonal Profile across a calendar year with its uncertainty and the usual range of prices.

    Returns the SVG and the lowest and highest prices drawn, for the y-axis labels.
    """
    if not has_season:
        flat = lambda v: np.full_like(v, np.median(v))  # noqa: E731
        b = Bands(flat(b.line), flat(b.line), flat(b.line), flat(b.pred_lo), flat(b.pred_hi))
    vals = [*b.pred_lo, *b.pred_hi] + ([current] if current is not None else [])
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        lo, hi = lo * 0.95, hi * 1.05

    def x_of(doy: float) -> float:
        return PAD + (W - 2 * PAD) * (doy - 1) / 365

    def y_of(v: float) -> float:
        return PAD + (H - 2 * PAD) * (1 - (v - lo) / (hi - lo))

    # Close the year: repeat the first point at the end so Jan connects to Dec.
    xs = [x_of(d.day_of_year) for d in grid] + [x_of(366)]
    loop = lambda v: [*v, v[0]]  # noqa: E731

    def pts(v) -> list[tuple[int, int]]:
        return [(tenths(x), tenths(y_of(y))) for x, y in zip(xs, loop(v))]

    def line(v) -> str:
        return path_d(pts(v))

    def area(lo_v, hi_v) -> str:
        return path_d(pts(hi_v) + pts(lo_v)[::-1]) + "z"

    xn = x_of(today.day_of_year)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # One hover target per month, showing that month's usual price and range.
    month_of = np.array([d.month for d in grid])

    def tip(m: int) -> str:
        sel = month_of == m
        usual, rlo, rhi = (money(float(np.mean(v[sel]))) for v in (b.line, b.pred_lo, b.pred_hi))
        return (f'<rect x="{num(tenths(x_of(pd.Timestamp(2025, m, 1).day_of_year)))}" '
                f'width="{(W - 2 * PAD) / 12:.1f}" height="{H}">'
                f"<title>{months[m - 1]}: usually {usual} {unit} (80% between {rlo}–{rhi})</title></rect>")

    cur = ""
    if current is not None:
        cur = (f'<circle cx="{num(tenths(xn))}" cy="{num(tenths(y_of(current)))}" r="3.5" class="cur">'
               f"<title>This week: {money(current)} {unit}</title></circle>")
    inner = f'<path d="{area(b.line_lo, b.line_hi)}" class="unc"/>' if has_season else ""
    desc = (f"Seasonal Profile for {item}" if has_season else f"{item} has no seasonal pattern")
    svg = (
        f'<svg viewBox="0 0 {W} {H}" class="spark" role="img" aria-label="{desc}">'
        f'<path d="{area(b.pred_lo, b.pred_hi)}" class="rng"/>'
        f"{inner}"
        f'<path d="{line(b.line)}" class="prof"/>'
        f'<line x1="{num(tenths(xn))}" x2="{num(tenths(xn))}" y2="{H}" class="now"/>'
        f'<g class="hit">{"".join(tip(m) for m in range(1, 13))}</g>'
        f"{cur}</svg>"
    )
    return svg, lo, hi


def load_rows(summary: Path, today: pd.Timestamp) -> tuple[list[Row], pd.Timestamp]:
    dash = pd.read_csv(summary / "dashboard.csv")
    comp = np.load(summary / "components.npz")
    items = list(comp["items"])
    grid = pd.DatetimeIndex(comp["grid"])
    qi = {q: k for k, q in enumerate(np.round(comp["qs"], 2))}
    prof, pred = comp["profile"], comp["predictive"]  # (Q, 52, I)
    report = pd.Timestamp(dash["last_report"].max())

    rows = []
    for r in dash.itertuples(index=False):
        cur = None if pd.isna(r.current_price) or r.last_report != str(report.date()) else float(r.current_price)
        pct = None if cur is None else float(r.percentile)
        j = items.index(r.item)
        bands = Bands(prof[qi[0.5], :, j], prof[qi[0.1], :, j], prof[qi[0.9], :, j],
                      pred[qi[0.1], :, j], pred[qi[0.9], :, j])
        svg, y_lo, y_hi = sparkline(bands, grid, report, bool(r.has_season), cur, r.item, r.unit)
        rows.append(Row(
            item=r.item, unit=r.unit, current=cur, expected=float(r.expected_price),
            band_lo=float(r.band_lo), band_hi=float(r.band_hi), percentile=pct,
            label=label_for(pct), has_season=bool(r.has_season), spark=svg, y_lo=y_lo, y_hi=y_hi,
        ))
    # Default order: cheapest for the season first; items not advertised go last.
    rows.sort(key=lambda r: (r.percentile is None, r.percentile or 0, r.item))
    for k, r in enumerate(rows):
        r.rank = k
    for k, r in enumerate(sorted(rows, key=lambda r: f"{r.item} {r.unit}".casefold())):
        r.az = k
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
