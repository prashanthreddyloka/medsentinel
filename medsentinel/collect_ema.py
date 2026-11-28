"""European Medicines Agency (EMA) shortages catalogue, from its nightly Excel download.

    python -m medsentinel.collect_ema --since 2025-01-01

The column names of the download are not documented, so the reader finds them by meaning
(medicine, active substance, status, dates) and prints what it found. Check that line in the log.
Each shortage counts as a warning on the date it was first published.
"""

from __future__ import annotations

import argparse
import io
import re

import pandas as pd

from . import config
from .documents import Document, make_id, upsert_documents
from .web import session

URL = "https://www.ema.europa.eu/en/documents/report/medicines-output-shortages-report_en.xlsx"

ROLES = {
    "medicine": r"^(medicine|name of medicine|medicine name|product)",
    "substance": r"(active substance|international non-proprietary|inn|substance)",
    "status": r"(shortage status|^status)",
    "first_published": r"(first published|publication date|date of first publication|start date|first_published)",
    "updated": r"(last updated|revision date|last_updated)",
    "url": r"(url|link)",
    "company": r"(marketing authorisation holder|company|mah)",
}


def find_header(raw: pd.DataFrame) -> int:
    for i in range(min(30, len(raw))):
        cells = [str(c).lower() for c in raw.iloc[i].tolist()]
        if any(re.search(ROLES["medicine"], c) for c in cells) and any("status" in c for c in cells):
            return i
    return 0


def map_columns(columns: list[str]) -> dict[str, str]:
    found = {}
    for role, pattern in ROLES.items():
        for c in columns:
            if re.search(pattern, str(c).strip().lower()) and c not in found.values():
                found[role] = c
                break
    return found


def to_iso(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    try:
        return pd.Timestamp(value).date().isoformat()
    except Exception:
        try:
            return pd.to_datetime(str(value), dayfirst=True).date().isoformat()
        except Exception:
            return ""


def read_rows(content: bytes) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(io.BytesIO(content), header=None, dtype=object)
    h = find_header(raw)
    df = pd.read_excel(io.BytesIO(content), header=h, dtype=object)
    cols = map_columns(list(df.columns))
    return df, cols


def documents(df: pd.DataFrame, cols: dict, since: str) -> list[Document]:
    docs = []
    for _, r in df.iterrows():
        get = lambda role: "" if role not in cols or pd.isna(r[cols[role]]) else str(r[cols[role]]).strip()
        medicine, substance = get("medicine"), get("substance")
        posted = to_iso(r[cols["first_published"]]) if "first_published" in cols else ""
        if not (medicine or substance) or not posted or posted < since:
            continue
        text = (f"EMA medicine shortage: {medicine} ({substance}), first published {posted}. "
                f"Status: {get('status') or 'not given'}.")
        docs.append(Document(
            doc_id=make_id("emash", medicine, substance, posted), source="ema_shortage",
            title=f"EMA shortage: {medicine}", date=posted, url=get("url") or URL, text=text,
            meta={"medicine": medicine, "company": get("company"),
                  "substances": [s.strip() for s in re.split(r"[;,/]", substance) if s.strip()],
                  "status": get("status")},
        ))
    return docs


def collect(since: str = "2025-01-01") -> list[Document]:
    s = session()
    resp = s.get(URL, timeout=120)
    resp.raise_for_status()
    df, cols = read_rows(resp.content)
    print(f"  EMA columns found: {cols}")
    docs = documents(df, cols, since)
    print(f"  EMA shortages: {len(docs)} since {since} (of {len(df)} rows)")
    return docs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since", default="2025-01-01")
    args = p.parse_args(argv)
    config.ensure_dirs()
    added, replaced = upsert_documents(config.DOCUMENTS, collect(args.since))
    print(f"Documents: {added} added, {replaced} updated -> {config.DOCUMENTS}")


if __name__ == "__main__":
    main()
