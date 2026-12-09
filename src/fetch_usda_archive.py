"""Download the archive of USDA AMS weekly National Retail Report (FVWRETAIL) PDFs.

Sources, in order:
  1. ESMIS (esmis.nal.usda.gov), the official archive, which lists releases ten per page.
  2. The Barchart S3 mirror, for weeks ESMIS is missing (e.g. after its last listed release).

PDFs are saved as data/raw/usda_pdf/YYYY-MM-DD.pdf, keyed by report date. Existing files
are skipped, so the script can be re-run to pick up new weeks.
"""

import datetime as dt
import re
import sys
import time
from pathlib import Path

import httpx

ESMIS = "https://esmis.nal.usda.gov"
LISTING = ESMIS + "/concern/publications/vq27zn46v?page={page}"
MIRROR = "https://s3.amazonaws.com/barchart-news-store-prod/external_links/USDA/{ymd}-fvwretail.pdf"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "usda_pdf"

# Each release on a listing page: a link to its dated publication page, then its PDF link(s).
RELEASE_RE = re.compile(
    r'/publication/national-retail-report-fruits-and-vegetables/(\d{4}-\d{2}-\d{2})'
    r'|(/sites/default/release-files/vq27zn46v/[^"]+?\.(?:PDF|pdf))'
)


def esmis_releases(client: httpx.Client) -> dict[str, str]:
    """Map report date -> PDF URL across every ESMIS listing page."""
    releases: dict[str, str] = {}
    page = 1
    while True:
        html = client.get(LISTING.format(page=page)).text
        pending_date = None
        found = 0
        for date, pdf in RELEASE_RE.findall(html):
            if date:
                pending_date = date
            elif pdf and pending_date and pending_date not in releases:
                releases[pending_date] = ESMIS + pdf
                found += 1
        print(f"page {page}: {found} releases", file=sys.stderr)
        if found == 0:
            break
        page += 1
        time.sleep(1)
    return releases


def download(client: httpx.Client, url: str, dest: Path) -> bool:
    r = client.get(url)
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        return False
    dest.write_bytes(r.content)
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        releases = esmis_releases(client)
        print(f"ESMIS lists {len(releases)} releases", file=sys.stderr)
        for date, url in sorted(releases.items()):
            dest = OUT / f"{date}.pdf"
            if not dest.exists():
                ok = download(client, url, dest)
                print(f"{date} esmis {'ok' if ok else 'FAILED'}", file=sys.stderr)
                time.sleep(1)

        # Fill weeks after the last ESMIS release from the mirror (reports come out on Fridays).
        last = max(dt.date.fromisoformat(d) for d in releases) if releases else dt.date(2020, 1, 3)
        day = last + dt.timedelta(days=7)
        while day <= dt.date.today():
            dest = OUT / f"{day.isoformat()}.pdf"
            if not dest.exists():
                for candidate in (day, day - dt.timedelta(days=1), day + dt.timedelta(days=1)):
                    if download(client, MIRROR.format(ymd=candidate.strftime("%Y%m%d")), OUT / f"{candidate.isoformat()}.pdf"):
                        print(f"{candidate} mirror ok", file=sys.stderr)
                        break
                else:
                    print(f"{day} mirror MISSING", file=sys.stderr)
                time.sleep(1)
            day += dt.timedelta(days=7)


if __name__ == "__main__":
    main()
