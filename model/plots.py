"""Matplotlib helpers for model/report.qmd. Blue = primary series, orange = second, gray = reference."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BLUE, GRAY, ORANGE

plt.rcParams.update({
    "figure.figsize": (8, 3), "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "axes.edgecolor": "#9c9c9c", "font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
})


def gapped(x: pd.Series, max_gap_days: int = 21) -> pd.Series:
    """Insert NaN where consecutive dates are more than max_gap_days apart, so lines break."""
    x = x.sort_index()
    gaps = x.index.to_series().diff() > pd.Timedelta(days=max_gap_days)
    filler = pd.Series(np.nan, index=x.index[gaps] - pd.Timedelta(days=1))
    return pd.concat([x, filler]).sort_index()


def band(ax, dates, lo, hi, color=BLUE, alpha=0.2, max_gap_days=21):
    lo = gapped(pd.Series(lo, index=pd.DatetimeIndex(dates)), max_gap_days)
    hi = gapped(pd.Series(hi, index=pd.DatetimeIndex(dates)), max_gap_days)
    ax.fill_between(lo.index, lo.values, hi.values, color=color, alpha=alpha, linewidth=0)


def line(ax, dates, y, color=BLUE, max_gap_days=21, **kw):
    s = gapped(pd.Series(y, index=pd.DatetimeIndex(dates)), max_gap_days)
    ax.plot(s.index, s.values, color=color, **kw)


def pct_axis(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}%"))
