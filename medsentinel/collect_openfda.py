"""US FDA drug shortages and drug recalls, from the free openFDA API (no key needed).

    python -m medsentinel.collect_openfda --since 2025-01-01

Shortages: one document per drug and posting date (the FDA lists each pack separately; they are
grouped). Dated by when the shortage was first posted, so the backtest never uses later news.

Recalls: only recalls that openFDA links to an approved product (this drops most one-off
recalls by US compounding pharmacies, which say nothing about UK supply). Dated by the day FDA
published the recall.

Both are mapped to the extraction schema by rules (see structured.py), not read by the LLM.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime

from . import config
from .documents import Document, make_id, upsert_documents
from .web import get_json, session

SHORTAGES = "https://api.fda.gov/drug/shortages.json"
RECALLS = "https://api.fda.gov/drug/enforcement.json"
PAGE = 100


def us_date(s: str) -> str:
    """'09/18/2026' -> '2026-09-18'; '20261111' -> '2026-11-11'."""
    s = (s or "").strip()
    for fmt in ("%m/%d/%Y", "%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return ""


def fetch_all(s, url: str, search: str | None = None, max_records: int = 25_000) -> list[dict]:
    out, skip = [], 0
    while skip < max_records:
        params = {"limit": PAGE, "skip": skip}
        if search:
            params["search"] = search
        data = get_json(s, url, params)
        results = data.get("results", [])
        out.extend(results)
        total = data.get("meta", {}).get("results", {}).get("total", 0)
        skip += PAGE
        if not results or skip >= total:
            break
    return out


def shortage_documents(records: list[dict], since: str) -> list[Document]:
    groups = defaultdict(list)
    for r in records:
        posted = us_date(r.get("initial_posting_date") or r.get("update_date"))
        if not posted or posted < since:
            continue
        groups[((r.get("generic_name") or "").strip().lower(), posted)].append(r)
    docs = []
    for (generic, posted), rs in groups.items():
        first = rs[0]
        subs = sorted({x for r in rs for x in (r.get("openfda", {}).get("substance_name") or [])})
        status = first.get("status", "")
        reasons = sorted({r.get("shortage_reason") or r.get("related_info") or "" for r in rs} - {""})
        lines = [f"FDA drug shortage: {first.get('generic_name', '')} ({status}), first posted {posted}.",
                 f"Company: {first.get('company_name', '')}. Reason: {'; '.join(reasons) or 'not given'}.",
                 "Presentations: " + "; ".join(sorted({r.get('presentation', '') for r in rs})[:12])]
        docs.append(Document(
            doc_id=make_id("fdash", generic, posted),
            source="fda_shortage", title=f"FDA shortage: {first.get('generic_name', '')}",
            date=posted, url="https://dps.fda.gov/drugshortages", text="\n".join(lines),
            meta={"generic_name": first.get("generic_name", ""), "substances": subs,
                  "company": first.get("company_name", ""), "status": status,
                  "update_type": first.get("update_type", ""),
                  "discontinued_date": first.get("discontinued_date", ""), "presentations": len(rs)},
        ))
    return docs


def recall_documents(records: list[dict], since: str) -> list[Document]:
    docs = []
    for r in records:
        of = r.get("openfda") or {}
        if not of.get("generic_name") and not of.get("substance_name"):
            continue  # not linked to an approved product (mostly compounding pharmacies)
        reported = us_date(r.get("report_date"))
        if not reported or reported < since:
            continue
        text = (f"FDA {r.get('classification', '')} drug recall {r.get('recall_number', '')}, published {reported}.\n"
                f"Firm: {r.get('recalling_firm', '')} ({r.get('city', '')}, {r.get('country', '')}).\n"
                f"Product: {r.get('product_description', '')}\n"
                f"Reason for recall: {r.get('reason_for_recall', '')}\n"
                f"Quantity: {r.get('product_quantity', '')}. Status: {r.get('status', '')}.")
        docs.append(Document(
            doc_id=make_id("fdarc", r.get("recall_number", ""), reported),
            source="fda_recall",
            title=f"FDA recall: {(of.get('generic_name') or [''])[0]} ({r.get('recalling_firm', '')})",
            date=reported, url="https://www.accessdata.fda.gov/scripts/ires/index.cfm", text=text,
            meta={"firm": r.get("recalling_firm", ""), "country": r.get("country", ""),
                  "classification": r.get("classification", ""), "reason": r.get("reason_for_recall", ""),
                  "product": r.get("product_description", "")[:300],
                  "substances": sorted({x for x in (of.get("substance_name") or of.get("generic_name") or [])})},
        ))
    return docs


def collect(since: str = "2025-01-01") -> list[Document]:
    s = session()
    shortages, recalls = [], []
    try:
        shortages = shortage_documents(fetch_all(s, SHORTAGES), since)
        print(f"  openFDA shortages: {len(shortages)} documents since {since}")
    except Exception as e:  # one feed failing must not lose the other
        print(f"  openFDA shortages failed ({type(e).__name__}: {str(e)[:200]})")
    # A space, not '+': requests encodes '+' as %2B, which openFDA rejects with HTTP 500.
    start, end = since.replace("-", ""), datetime.now().strftime("%Y%m%d")
    try:
        recalls = recall_documents(fetch_all(s, RECALLS, f"report_date:[{start} TO {end}]"), since)
        print(f"  openFDA recalls: {len(recalls)} documents since {since}")
    except Exception as e:
        print(f"  openFDA recalls failed ({type(e).__name__}: {str(e)[:200]})")
    return shortages + recalls


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since", default="2025-01-01")
    args = p.parse_args(argv)
    config.ensure_dirs()
    added, replaced = upsert_documents(config.DOCUMENTS, collect(args.since))
    print(f"Documents: {added} added, {replaced} updated -> {config.DOCUMENTS}")


if __name__ == "__main__":
    main()
