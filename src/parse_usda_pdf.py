"""Parse USDA FVWRETAIL weekly PDFs into a long Parquet table of conventional produce prices.

Throwaway prototype parser: it relies on `pdftotext -layout` column positions and reports
anything it could not place rather than raising.

Output: data/usda_observations.parquet, one row per
  (report_date, region, category, commodity, variety, unit)
with columns ads (number of stores advertising), wtd_avg (store-weighted average price),
price_lo/price_hi (regional tables only), pct_local, and, for National rows, the report's own
"last year" figures for validation.
"""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "raw" / "usda_pdf"
TXT_DIR = ROOT / "data" / "raw" / "usda_txt"
OUT = ROOT / "data" / "usda_observations.parquet"

REGIONS = ["NORTHEAST U.S.", "SOUTHEAST U.S.", "MIDWEST U.S.", "SOUTH CENTRAL U.S.",
           "SOUTHWEST U.S.", "NORTHWEST U.S.", "ALASKA U.S.", "HAWAII U.S."]
CATEGORIES = {"FRUIT", "FRUITS", "SEASONAL ITEMS", "VEGETABLES", "ONIONS AND POTATOES", "ONIONS & POTATOES", "HERBS",
              "ORNAMENTALS", "HEMP", "HONEY", "NUTS", "MISCELLANEOUS"}

NUM = r"\d+\.\d\d"
REGIONAL_GROUP = re.compile(
    rf"(?P<lo>{NUM})(?:\s*-\s*(?P<hi>{NUM}))?\s+(?P<ads>[\d,]+)\s+(?P<avg>{NUM})(?:\s+(?P<local>\d{{1,3}})(?![\d.]))?"
)
NATIONAL_PAIR = re.compile(rf"(?P<ads>[\d,]+)\s+(?P<avg>{NUM})")
PAGE_FURNITURE = re.compile(r"Page \d+ of \d+|National Retail Report|Specialty Crops|^\s*(Friday|Thursday|Monday|Tuesday|Wednesday),")


def to_text(pdf: Path, txt_dir: Path = TXT_DIR) -> str:
    txt = txt_dir / (pdf.stem + ".txt")
    if not txt.exists():
        subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=True)
    return txt.read_text(errors="replace")


def split_label(prefix: str) -> tuple[str, str, str]:
    """Split 'Apples   Fuji   3 lb bag' into commodity, variety, unit.

    Fields are separated by runs of 2+ spaces; when variety and unit run together the unit
    is taken as the trailing 'per lb' / 'each' / '<n> <unit> <container>' phrase.
    """
    fields = [f for f in re.split(r"\s{2,}", prefix.strip()) if f]
    if not fields:
        return "", "", ""
    commodity, rest = fields[0], fields[1:]
    tail = " ".join(rest)
    m = re.search(r"((?:\d+(?:\.\d+)?\s*(?:-\s*\d+(?:\.\d+)?\s*)?(?:lb|oz|ct|pt|qt|count)\.?\s*\w*)|per \w+|each|bunch)\s*$", tail, re.I)
    if m:
        return commodity, tail[: m.start()].strip(), m.group(1).strip()
    if len(rest) >= 2:
        return commodity, " ".join(rest[:-1]), rest[-1]
    return commodity, "", tail


def parse_report(text: str, report_date: str) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    rejects: list[str] = []
    section = None          # "national" | "regional" | None (organic and everything else)
    category = None
    region_cols: list[tuple[int, str]] = []
    week_cols: list[tuple[int, str]] = []
    last_rows: list[dict] = []   # rows emitted by the previous data line, for wrapped varieties

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        upper = stripped.upper()
        # Reports from mid-2023 on: separate conventional and organic sections.
        # Older reports: "NATIONAL SUMMARY" with an "ORGANIC" sub-heading inside each category,
        # and a "REGIONAL DETAILS" layout that wraps each row over three lines (not parsed).
        if "NATIONAL CONVENTIONAL SUMMARY" in upper or upper == "NATIONAL SUMMARY":
            section = "national"; continue
        if upper == "REGIONAL DETAILS":
            section = None; continue
        if upper == "ORGANIC" and section == "national":
            section = "national_organic"; continue
        if section == "national_organic" and upper in CATEGORIES:
            section = "national"
        if "REGIONAL CONVENTIONAL DETAILS" in upper:
            section = "regional"; continue
        if "ORGANIC" in upper and ("SUMMARY" in upper or "DETAILS" in upper):
            section = None; continue
        if "REGIONAL DEFINITIONS" in upper:
            section = None; continue
        if section is None or section == "national_organic":
            continue
        if any(r in line for r in REGIONS) and section == "regional":
            region_cols = sorted((line.index(r), r.removesuffix(" U.S.").title()) for r in REGIONS if r in line)
            last_rows = []; continue
        if "THIS WEEK" in line:
            week_cols = [(line.index(w), w) for w in ("THIS WEEK", "LAST WEEK", "LAST YEAR") if w in line]
            last_rows = []; continue
        if upper in CATEGORIES:
            category = upper.title(); last_rows = []; continue
        if PAGE_FURNITURE.search(line) or stripped.startswith(("Commodity", "Range", "Ads", "of Ads", "(not including", "Wtd Avg", "Note", "*")):
            last_rows = []; continue

        group_re = NATIONAL_PAIR if section == "national" else REGIONAL_GROUP
        m = group_re.search(line)
        if not m:
            # A wrapped variety name continues the previous row(s).
            if line.startswith(" ") and last_rows:
                for r in last_rows:
                    r["variety"] = (r["variety"] + " " + stripped).strip()
            continue
        prefix, rest_start = line[: m.start()], m.start()
        commodity, variety, unit = split_label(prefix)
        if not commodity:
            rejects.append(f"{report_date} {section}: {line}"); continue
        unit = re.sub(r"\bpound\b", "lb", unit)
        commodity, variety = commodity.rstrip(","), variety.title()
        base = dict(report_date=report_date, category=category, commodity=commodity,
                    variety=variety, unit=unit)

        emitted: list[dict] = []
        if section == "national":
            pairs = {}
            for pm in NATIONAL_PAIR.finditer(line, rest_start):
                if not week_cols:
                    break
                col = min(week_cols, key=lambda c: abs(c[0] - pm.start()))[1]
                pairs[col] = (int(pm["ads"].replace(",", "")), float(pm["avg"]))
            if "THIS WEEK" in pairs:
                ads, avg = pairs["THIS WEEK"]
                ly = pairs.get("LAST YEAR", (None, None))
                emitted.append(dict(base, region="National", ads=ads, wtd_avg=avg,
                                    price_lo=None, price_hi=None, pct_local=None,
                                    last_year_ads=ly[0], last_year_wtd_avg=ly[1]))
            elif not pairs:
                rejects.append(f"{report_date} national: {line}")
        else:
            for gm in REGIONAL_GROUP.finditer(line, rest_start):
                if not region_cols:
                    break
                region = min(region_cols, key=lambda c: abs(c[0] - gm.start()))[1]
                lo = float(gm["lo"])
                emitted.append(dict(base, region=region, ads=int(gm["ads"].replace(",", "")),
                                    wtd_avg=float(gm["avg"]), price_lo=lo,
                                    price_hi=float(gm["hi"]) if gm["hi"] else lo,
                                    pct_local=int(gm["local"]) if gm["local"] else None,
                                    last_year_ads=None, last_year_wtd_avg=None))
            if not emitted:
                rejects.append(f"{report_date} regional: {line}")
        rows.extend(emitted)
        last_rows = emitted
    return rows, rejects


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["report_date"] = pd.to_datetime(df["report_date"])
    df["variety"] = df["variety"].str.title()  # wrapped lines are appended after per-row casing
    return df


def main() -> None:
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows, all_rejects = [], []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        rows, rejects = parse_report(to_text(pdf), pdf.stem)
        all_rows += rows
        all_rejects += rejects
        nw = sum(r["region"] == "Northwest" for r in rows)
        nat = sum(r["region"] == "National" for r in rows)
        print(f"{pdf.stem}: national={nat} northwest={nw} rejects={len(rejects)}", file=sys.stderr)
    df = to_frame(all_rows)
    df.to_parquet(OUT, index=False)
    (ROOT / "data" / "usda_rejects.txt").write_text("\n".join(all_rejects))
    print(f"wrote {len(df)} rows to {OUT}; {len(all_rejects)} rejected lines", file=sys.stderr)


if __name__ == "__main__":
    main()
