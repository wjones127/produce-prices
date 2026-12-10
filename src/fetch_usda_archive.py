"""Download the archive of USDA AMS weekly National Retail Report (FVWRETAIL) PDFs.

Sources, in order:
  1. ESMIS (esmis.nal.usda.gov), the official archive, which lists releases ten per page.
  2. The Barchart S3 mirror, for weeks after the last ESMIS release.

Each PDF is saved as data/raw/usda_pdf/YYYY-MM-DD.pdf using the report date printed inside
it. Dates from the listing page or URL are not trusted: ESMIS listing pages put a
"current release" link at the top of every page, and a PDF link precedes its date link, so
pairing by page order mislabels reports.
"""

import datetime as dt
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ESMIS = "https://esmis.nal.usda.gov"
LISTING = ESMIS + "/concern/publications/vq27zn46v?page={page}"
MIRROR = "https://s3.amazonaws.com/barchart-news-store-prod/external_links/USDA/{ymd}-fvwretail.pdf"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "usda_pdf"

PDF_LINK = re.compile(r'(/sites/default/release-files/vq27zn46v/[^"]+?\.(?:PDF|pdf))')
PRINTED_DATE = re.compile(
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+([A-Z][a-z]+ \d{1,2}, \d{4})"
)


def printed_date(pdf_bytes: bytes) -> dt.date | None:
    """The report date printed on the first pages of the PDF."""
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(pdf_bytes)
        f.flush()
        text = subprocess.run(["pdftotext", "-l", "2", "-layout", f.name, "-"],
                              capture_output=True, text=True).stdout
    m = PRINTED_DATE.search(text)
    return dt.datetime.strptime(m.group(1), "%B %d, %Y").date() if m else None


def save(pdf_bytes: bytes, source: str) -> dt.date | None:
    date = printed_date(pdf_bytes)
    if date is None:
        print(f"{source}: no printed date, skipped", file=sys.stderr)
        return None
    dest = OUT / f"{date.isoformat()}.pdf"
    if not dest.exists():
        dest.write_bytes(pdf_bytes)
        print(f"{date} from {source}", file=sys.stderr)
    return date


def fetch_pdf(client: httpx.Client, url: str) -> bytes | None:
    r = client.get(url)
    return r.content if r.status_code == 200 and r.content.startswith(b"%PDF") else None


def esmis_pdf_urls(client: httpx.Client) -> list[str]:
    urls: list[str] = []
    page = 1
    while True:
        found = [ESMIS + p for p in PDF_LINK.findall(client.get(LISTING.format(page=page)).text)]
        new = [u for u in dict.fromkeys(found) if u not in urls]
        print(f"page {page}: {len(new)} new PDF links", file=sys.stderr)
        if not new:
            break
        urls += new
        page += 1
        time.sleep(1)
    return urls


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        dates = []
        for url in esmis_pdf_urls(client):
            if (content := fetch_pdf(client, url)) and (d := save(content, "esmis")):
                dates.append(d)
            time.sleep(1)

        # Weeks after the last ESMIS release, from the mirror (reports come out on Fridays).
        day = max(dates) + dt.timedelta(days=7)
        while day <= dt.date.today():
            if not (OUT / f"{day.isoformat()}.pdf").exists():
                for candidate in (day, day - dt.timedelta(days=1), day + dt.timedelta(days=1)):
                    if content := fetch_pdf(client, MIRROR.format(ymd=candidate.strftime("%Y%m%d"))):
                        save(content, "mirror")
                        break
                else:
                    print(f"{day}: missing from mirror", file=sys.stderr)
                time.sleep(1)
            day += dt.timedelta(days=7)


if __name__ == "__main__":
    main()
