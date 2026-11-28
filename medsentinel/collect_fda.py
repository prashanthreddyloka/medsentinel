"""Collect FDA warning letters about drug manufacturing (CGMP) problems.

Two steps:

  1. LISTING - which letters exist (date, company, issuing office, subject, URL).
       Option A (easiest, recommended): on the FDA Warning Letters page, filter the
       table and click "Export Excel". Save the file in data/raw/fda/ and run
           python -m medsentinel.collect_fda listing --from-export data/raw/fda/<file>.xlsx
       Option B: read the same table straight from fda.gov
           python -m medsentinel.collect_fda listing --from-web --since 2025-01-01

  2. FETCH - download each letter's full text and save it as Documents
           python -m medsentinel.collect_fda fetch --since 2025-01-01 --limit 300

Only drug CGMP letters are kept (issued by CDER, subject mentions CGMP), because those are
the letters about factories that make medicines.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from . import config
from .documents import Document, make_id, upsert_documents

LISTING_CSV = config.RAW_FDA / "listing.csv"
LETTER_CACHE = config.RAW_FDA / "letters"
FDA_BASE = "https://www.fda.gov"

# The JSON feed behind the table on the FDA Warning Letters page.
# It is not a documented API, so it can change; if it fails, use Option A (Excel export).
DATATABLE_URL = (
    "https://www.fda.gov/datatables/views/ajax"
    "?search_api_fulltext=&field_letter_issue_datetime=All&field_change_date_2=All"
    "&view_display_id=warning_letter_solr_block&view_name=warning_letter_solr_index"
)

DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------

def _session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = config.USER_AGENT
    return s


def _to_iso(value) -> str:
    """Turn '03/14/2026', a pandas Timestamp or a datetime into '2026-03-14'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return pd.Timestamp(value).date().isoformat()
    text = str(value).strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    return ""


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z]+", "_", str(name).lower()).strip("_")


def is_drug_cgmp(issuing_office: str, subject: str) -> bool:
    office = (issuing_office or "").lower()
    subj = (subject or "").lower()
    from_cder = "cder" in office or "drug evaluation" in office
    return from_cder and "cgmp" in subj


# ----------------------------------------------------------------------------------------
# Step 1: listing
# ----------------------------------------------------------------------------------------

def listing_from_export(path: Path) -> pd.DataFrame:
    """Read the Excel/CSV you exported from the FDA Warning Letters page."""
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    df.columns = [_norm_col(c) for c in df.columns]

    def pick(*candidates):
        for c in candidates:
            if c in df.columns:
                return df[c]
        return pd.Series([""] * len(df))

    out = pd.DataFrame({
        "letter_date": pick("letter_issue_date", "letter_issued", "issue_date").map(_to_iso),
        "posted_date": pick("posted_date", "posted").map(_to_iso),
        "company": pick("company_name", "company", "legal_name").astype(str).str.strip(),
        "issuing_office": pick("issuing_office", "office").astype(str).str.strip(),
        "subject": pick("subject").astype(str).str.strip(),
        "url": pick("url", "link", "letter_url").fillna("").astype(str).str.strip(),
    })
    return out


def _parse_datatable_row(cells: list[str]) -> dict:
    """The feed returns each row as a list of HTML snippets. Pick the parts out by shape,
    not by position, so a re-ordered table still works."""
    from bs4 import BeautifulSoup

    row = {"letter_date": "", "posted_date": "", "company": "", "issuing_office": "", "subject": "", "url": ""}
    dates, texts = [], []
    for cell in cells:
        soup = BeautifulSoup(str(cell), "html.parser")
        link = soup.find("a", href=re.compile(r"/warning-letters/"))
        text = soup.get_text(" ", strip=True)
        if link and not row["url"]:
            href = link["href"]
            row["url"] = href if href.startswith("http") else FDA_BASE + href
            row["company"] = link.get_text(" ", strip=True)
            continue
        m = DATE_RE.search(text)
        if m and len(text) <= 30:
            dates.append(_to_iso(m.group(1)))
        elif text:
            texts.append(text)
    # On the FDA page the posted date comes before the letter issue date.
    if len(dates) >= 2:
        row["posted_date"], row["letter_date"] = dates[0], dates[1]
    elif dates:
        row["letter_date"] = dates[0]
    for t in texts:
        if not row["issuing_office"] and ("center for" in t.lower() or "office of" in t.lower()):
            row["issuing_office"] = t
        elif not row["subject"]:
            row["subject"] = t
    return row


def listing_from_web(since: str, page_size: int = 100, max_pages: int = 60) -> pd.DataFrame:
    """Read the FDA table page by page, newest first, until letters are older than `since`."""
    s = _session()
    rows, stop = [], False
    for page in range(max_pages):
        url = f"{DATATABLE_URL}&draw={page + 1}&start={page * page_size}&length={page_size}"
        resp = s.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        if not data:
            break
        for cells in data:
            row = _parse_datatable_row(cells)
            if row["letter_date"] and row["letter_date"] < since:
                stop = True
            rows.append(row)
        print(f"  page {page + 1}: {len(data)} rows (total {len(rows)})")
        if stop:
            break
        time.sleep(config.REQUEST_DELAY_S)
    return pd.DataFrame(rows)


def save_listing(df: pd.DataFrame, since: str | None) -> pd.DataFrame:
    before = len(df)
    df = df[[is_drug_cgmp(o, s) for o, s in zip(df["issuing_office"], df["subject"])]]
    if since:
        df = df[df["letter_date"] >= since]
    df = df.drop_duplicates(subset=["company", "letter_date", "subject"]).sort_values("letter_date")
    LISTING_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LISTING_CSV, index=False)
    missing_url = int((df["url"] == "").sum())
    print(f"Kept {len(df)} drug CGMP letters out of {before}. Saved {LISTING_CSV}")
    if missing_url:
        print(f"  Note: {missing_url} letters have no URL. Add them in listing.csv, "
              f"or run the listing with --from-web, before fetching.")
    return df


# ----------------------------------------------------------------------------------------
# Step 2: fetch full letters
# ----------------------------------------------------------------------------------------

def html_to_text(html: str) -> str:
    """Keep the letter body, drop menus, scripts and footers."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    letter = soup.select_one("article#main-content > div.col-md-8")
    title = soup.select_one("article#main-content > header.content-header")
    if letter is not None and title is not None and "WARNING LETTER" in title.get_text(" ", strip=True).upper():
        for tag in letter(["script", "style", "nav", "footer", "noscript", "form"]):
            tag.decompose()
        heading = title.get_text(" ", strip=True)
        content = letter.get_text("\n", strip=True)
        return f"{heading}\n\n{content}"

    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.body or soup
    text = body.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_letters(since: str | None, limit: int | None) -> list[Document]:
    if not LISTING_CSV.exists():
        sys.exit(f"No listing yet. Run the 'listing' step first ({LISTING_CSV} is missing).")
    df = pd.read_csv(LISTING_CSV, dtype=str).fillna("")
    if since:
        df = df[df["letter_date"] >= since]
    df = df[df["url"] != ""]
    if limit:
        df = df.tail(limit)  # the most recent N

    LETTER_CACHE.mkdir(parents=True, exist_ok=True)
    s = _session()
    docs = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        doc_id = make_id("fda", r.url)
        cache = LETTER_CACHE / f"{doc_id}.html"
        text_cache = cache.with_suffix(".txt")
        if cache.exists():
            text = html_to_text(cache.read_text(encoding="utf-8"))
        elif text_cache.exists():
            text = text_cache.read_text(encoding="utf-8")
        else:
            try:
                resp = s.get(r.url, timeout=60)
                resp.raise_for_status()
            except Exception as e:  # keep going; one bad page shouldn't stop the run
                print(f"  [{i}/{len(df)}] FAILED {r.url}: {e}")
                continue
            html = resp.text
            cache.write_text(html, encoding="utf-8")
            time.sleep(config.REQUEST_DELAY_S)
            text = html_to_text(html)
        docs.append(Document(
            doc_id=doc_id,
            source="fda_warning_letter",
            title=f"FDA warning letter: {r.company}",
            date=r.letter_date,
            url=r.url,
            text=text,
            meta={"company": r.company, "issuing_office": r.issuing_office, "subject": r.subject},
        ))
        print(f"  [{i}/{len(df)}] {r.letter_date} {r.company} ({len(text):,} chars)")
    return docs


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("listing", help="build data/raw/fda/listing.csv")
    src = pl.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-export", type=Path, help="Excel/CSV exported from the FDA page")
    src.add_argument("--from-web", action="store_true", help="read the table from fda.gov")
    pl.add_argument("--since", default="2023-01-01", help="keep letters issued on/after this date")

    pf = sub.add_parser("fetch", help="download letter text into data/processed/documents.jsonl")
    pf.add_argument("--since", default=None)
    pf.add_argument("--limit", type=int, default=None, help="only the most recent N letters")

    args = p.parse_args(argv)
    config.ensure_dirs()

    if args.cmd == "listing":
        df = listing_from_export(args.from_export) if args.from_export else listing_from_web(args.since)
        save_listing(df, args.since)
    else:
        docs = fetch_letters(args.since, args.limit)
        added, replaced = upsert_documents(config.DOCUMENTS, docs)
        print(f"Documents: {added} added, {replaced} updated -> {config.DOCUMENTS}")


if __name__ == "__main__":
    main()
