"""Append new weekly USDA reports to the observations table.

The current report comes from USDA AMS. Missed Fridays between the last stored report and the
current one are backfilled from the Barchart mirror the archive fetch also uses.

    uv run python src/update_usda.py [--obs data/usda_observations.parquet]

Prints the new report dates. When GITHUB_OUTPUT is set, also writes `new=true|false` and
`latest=YYYY-MM-DD` there for the workflow.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_usda_archive import MIRROR, fetch_pdf, printed_date  # noqa: E402
from parse_usda_pdf import parse_report, to_frame, to_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CURRENT = "https://www.ams.usda.gov/mnreports/fvwretail.pdf"


def parse_pdf_bytes(content: bytes, date: dt.date, work: Path) -> pd.DataFrame:
    pdf = work / f"{date.isoformat()}.pdf"
    pdf.write_bytes(content)
    rows, rejects = parse_report(to_text(pdf, work), date.isoformat())
    print(f"{date}: {len(rows)} rows, {len(rejects)} rejected lines", file=sys.stderr)
    return to_frame(rows)


def fetch_new(last: dt.date, client: httpx.Client) -> dict[dt.date, bytes]:
    """Reports dated after `last`: the current one from USDA, gaps from the mirror."""
    found: dict[dt.date, bytes] = {}
    if (content := fetch_pdf(client, CURRENT)) and (date := printed_date(content)) and date > last:
        found[date] = content
    newest = max(found, default=dt.date.today())
    day = last + dt.timedelta(days=7)
    while day < newest:
        if day not in found:
            for candidate in (day, day - dt.timedelta(days=1), day + dt.timedelta(days=1)):
                content = fetch_pdf(client, MIRROR.format(ymd=candidate.strftime("%Y%m%d")))
                if content and (date := printed_date(content)) and date > last:
                    found[date] = content
                    break
                time.sleep(1)
            else:
                print(f"{day}: not found on the mirror", file=sys.stderr)
        day += dt.timedelta(days=7)
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", type=Path, default=ROOT / "data" / "usda_observations.parquet")
    args = ap.parse_args()

    obs = pd.read_parquet(args.obs)
    last = obs["report_date"].max().date()
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        found = fetch_new(last, client)
    if found:
        with tempfile.TemporaryDirectory() as tmp:
            new = [parse_pdf_bytes(found[d], d, Path(tmp)) for d in sorted(found)]
        obs = pd.concat([obs, *new], ignore_index=True)
        obs.to_parquet(args.obs, index=False)
    latest = max(found, default=last)
    print(f"last stored {last}; new: {[d.isoformat() for d in sorted(found)] or 'none'}")
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            f.write(f"new={'true' if found else 'false'}\nlatest={latest.isoformat()}\n")


if __name__ == "__main__":
    main()
