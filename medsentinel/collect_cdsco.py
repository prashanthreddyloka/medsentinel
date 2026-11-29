"""India CDSCO "Not of Standard Quality" (NSQ) drug alerts: monthly PDF tables of failed batches.

    python -m medsentinel.collect_cdsco                # try the CDSCO website, then the folder
    python -m medsentinel.collect_cdsco --manual-only  # only PDFs you saved by hand

The CDSCO website is often unreachable from outside India. If it fails, save the monthly
NSQ alert PDFs in data/raw/manual/cdsco_nsq/ (keep the month and year in the file name,
e.g. "NSQ Alert For The Month of March-2025.pdf") and run with --manual-only.

Each table row (one failed batch) becomes a short document, mapped by rules (structured.py).
A row is dated the first day of the month AFTER the alert month: alerts are published the
following month, so this never uses information before it was public.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from . import config
from .documents import Document, make_id, upsert_documents
from .months import add_months
from .web import session

LIST_PAGES = ["https://cdsco.gov.in/opencms/opencms/en/Notifications/Alerts/",
              "https://cdsco.gov.in/opencms/opencms/en/Latest-Alerts"]
BASE = "https://cdsco.gov.in"
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                      "august", "september", "october", "november", "december"], 1)}


def alert_month(name: str) -> str | None:
    """'NSQ Alert For The Month of March-2025.pdf' -> '2025-03'."""
    text = name.lower().replace("%20", " ")
    for word, num in MONTHS.items():
        m = re.search(rf"{word[:3]}[a-z]*[\s\-_,]*((?:19|20)\d\d)", text)
        if m:
            return f"{m.group(1)}-{num:02d}"
    return None


def pdf_rows(path: Path) -> list[dict]:
    """Pull rows that look like (serial, product, batch, mfg date, expiry, manufacturer, result)."""
    import pdfplumber

    rows = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for cells in table:
                    cells = [re.sub(r"\s+", " ", c or "").strip() for c in cells]
                    if len(cells) < 6 or not re.match(r"^\d+\.?$", cells[0]):
                        continue
                    rows.append({"product": cells[1], "batch": cells[2], "manufacturer": cells[5],
                                 "result": cells[6] if len(cells) > 6 else ""})
    return rows


def documents_from_pdf(path: Path, since: str) -> list[Document]:
    month = alert_month(path.name)
    if not month:
        print(f"  skipped (no month in file name): {path.name}")
        return []
    public = f"{add_months(month, 1)}-01"
    if public < since:
        return []
    docs = []
    for i, r in enumerate(pdf_rows(path)):
        text = (f"CDSCO Not of Standard Quality alert ({month}): {r['product']}, batch {r['batch']}, "
                f"manufactured by {r['manufacturer']}. Result: {r['result']}")
        docs.append(Document(
            doc_id=make_id("cdsco", path.name, str(i), r["batch"]), source="cdsco_nsq",
            title=f"CDSCO NSQ: {r['product'][:60]}", date=public, url="", text=text,
            meta={"product": r["product"], "manufacturer": r["manufacturer"], "alert_month": month},
        ))
    return docs


def download_recent(folder: Path, limit: int = 12) -> list[Path]:
    from bs4 import BeautifulSoup

    import requests
    s = requests.Session()  # no retries: CDSCO is often unreachable, so fail fast
    s.headers["User-Agent"] = config.USER_AGENT
    saved = []
    for page in LIST_PAGES:
        try:
            html = s.get(page, timeout=20).text
        except Exception as e:
            print(f"  CDSCO list page failed ({type(e).__name__}); use --manual-only with saved PDFs")
            continue
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            href, label = a["href"], a.get_text(" ", strip=True)
            if ".pdf" not in href.lower() or "standard quality" not in (label + href).lower().replace("%20", " "):
                continue
            url = href if href.startswith("http") else BASE + href
            target = folder / Path(url).name.replace("%20", " ")
            if not target.exists():
                try:
                    target.write_bytes(s.get(url, timeout=120).content)
                except Exception as e:
                    print(f"  download failed {url}: {e}")
                    continue
            saved.append(target)
            if len(saved) >= limit:
                return saved
    return saved


def collect(since: str = "2025-01-01", manual_only: bool = False) -> list[Document]:
    folder = config.RAW_MANUAL / "cdsco_nsq"
    folder.mkdir(parents=True, exist_ok=True)
    if not manual_only:
        download_recent(folder)
    docs = []
    for pdf in sorted(folder.glob("*.pdf")):
        try:
            docs += documents_from_pdf(pdf, since)
        except Exception as e:
            print(f"  could not read {pdf.name}: {e}")
    print(f"  CDSCO NSQ: {len(docs)} failed batches since {since}")
    return docs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since", default="2025-01-01")
    p.add_argument("--manual-only", action="store_true")
    args = p.parse_args(argv)
    config.ensure_dirs()
    added, replaced = upsert_documents(config.DOCUMENTS, collect(args.since, args.manual_only))
    print(f"Documents: {added} added, {replaced} updated -> {config.DOCUMENTS}")


if __name__ == "__main__":
    main()
