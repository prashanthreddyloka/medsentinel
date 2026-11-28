"""Turn EU and UK notices that you saved by hand into Documents.

Some sources have no easy download (EudraGMDP non-compliance reports, UK Medicine Supply
Notifications, pharmacy trade news). Save each one as a PDF, HTML or TXT file in a sub-folder
named after its source:

    data/raw/manual/eu_gmp_noncompliance/<anything>.pdf
    data/raw/manual/uk_supply_notice/<anything>.html
    data/raw/manual/news/<anything>.txt

Optional: put a file called index.csv in the same sub-folder with columns
    filename,date,title,url
to record the issue date, a title and the web address. Files not listed in index.csv
still load, using the file's name as title and an empty date (fill dates in later:
the backtest needs them).

Run:
    python -m medsentinel.collect_local
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from . import config
from .collect_fda import html_to_text
from .documents import Document, make_id, upsert_documents

SUPPORTED = {".pdf", ".html", ".htm", ".txt", ".md"}


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(pages).strip()
    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        return html_to_text(raw)
    return raw.strip()


def load_index(folder: Path) -> dict[str, dict]:
    index = folder / "index.csv"
    if not index.exists():
        return {}
    with index.open(encoding="utf-8-sig", newline="") as f:
        return {row["filename"].strip(): row for row in csv.DictReader(f)}


def collect(root: Path | None = None) -> list[Document]:
    root = root or config.RAW_MANUAL
    if not root.exists():
        return []
    docs = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        source = folder.name
        index = load_index(folder)
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in SUPPORTED or path.name == "index.csv":
                continue
            info = index.get(path.name, {})
            text = read_text(path)
            if not text:
                print(f"  skipped (no text found, maybe a scanned PDF): {path}")
                continue
            docs.append(Document(
                doc_id=make_id(source[:6], source, path.name),
                source=source,
                title=(info.get("title") or path.stem).strip(),
                date=(info.get("date") or "").strip(),
                url=(info.get("url") or "").strip(),
                text=text,
                meta={"file": str(path.relative_to(config.ROOT))},
            ))
            if not info.get("date"):
                print(f"  no date for {path.name}: add it to {folder / 'index.csv'}")
        print(f"{source}: {sum(1 for d in docs if d.source == source)} documents")
    return docs


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    config.ensure_dirs()
    docs = collect()
    added, replaced = upsert_documents(config.DOCUMENTS, docs)
    print(f"Documents: {added} added, {replaced} updated -> {config.DOCUMENTS}")


if __name__ == "__main__":
    main()
