"""UK MHRA medicines recalls and defect notifications, from the GOV.UK search API.

    python -m medsentinel.collect_mhra --since 2025-01-01

These are short, unstructured notices ("Class 2 Medicines Recall: <company>, <product>, ..."),
so the LLM reads them like the warning letters. The full notice text is fetched from the
GOV.UK content API when available.
"""

from __future__ import annotations

import argparse

from . import config
from .collect_fda import html_to_text
from .documents import Document, make_id, upsert_documents
from .web import get_json, session

SEARCH = "https://www.gov.uk/api/search.json"
CONTENT = "https://www.gov.uk/api/content"
FIELDS = "title,link,public_timestamp,description,issued_date"


def search_alerts(s, since: str, max_records: int = 2000) -> list[dict]:
    out, start = [], 0
    while start < max_records:
        data = get_json(s, SEARCH, {
            "filter_format": "medical_safety_alert",
            "filter_alert_type": "medicines-recall-notification",
            "order": "-public_timestamp", "count": 100, "start": start, "fields": FIELDS,
        })
        results = data.get("results", [])
        if not results:
            break
        for r in results:
            day = (r.get("issued_date") or r.get("public_timestamp") or "")[:10]
            if day and day < since:
                return out  # newest first, so everything after this is older
            out.append(r)
        start += 100
    return out


def body_text(s, link: str) -> str:
    try:
        data = get_json(s, CONTENT + link, pause=0.2)
    except Exception:
        return ""
    html = (data.get("details") or {}).get("body") or ""
    return html_to_text(html) if html else ""


def collect(since: str = "2025-01-01", known: set[str] | None = None) -> list[Document]:
    s = session()
    known = known or set()
    docs = []
    for r in search_alerts(s, since):
        doc_id = make_id("mhra", r["link"])
        day = (r.get("issued_date") or r.get("public_timestamp") or "")[:10]
        body = "" if doc_id in known else body_text(s, r["link"])
        text = f"{r.get('title', '').strip()}\n\n{r.get('description', '').strip()}"
        if body:
            text += "\n\n" + body
        docs.append(Document(doc_id=doc_id, source="uk_mhra_alert", title=r.get("title", "").strip(),
                             date=day, url="https://www.gov.uk" + r["link"], text=text, meta={}))
    print(f"  MHRA alerts: {len(docs)} since {since}")
    return docs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since", default="2025-01-01")
    args = p.parse_args(argv)
    config.ensure_dirs()
    from .documents import read_documents

    known = {d.doc_id for d in read_documents(config.DOCUMENTS)}
    new = [d for d in collect(args.since, known) if d.doc_id not in known]
    added, _ = upsert_documents(config.DOCUMENTS, new)
    print(f"Documents: {added} added -> {config.DOCUMENTS}")


if __name__ == "__main__":
    main()
