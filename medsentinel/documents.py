"""One common document format for every source, stored as JSON Lines (one JSON object per line).

Every later stage (labelling, extraction, risk assessment) reads documents.jsonl,
so new sources only need to produce Document objects.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Document:
    doc_id: str            # stable id, e.g. "fda-3f2a9c1e5b"
    source: str            # "fda_warning_letter" | "eu_gmp_noncompliance" | "uk_supply_notice" | ...
    title: str
    date: str              # ISO date the document was issued, "YYYY-MM-DD" ("" if unknown)
    url: str               # where it came from ("" for files saved by hand)
    text: str              # plain text of the whole document
    meta: dict = field(default_factory=dict)  # anything source-specific (company, office, subject ...)


def make_id(prefix: str, *parts: str) -> str:
    """Stable short id: the same inputs always give the same id, so re-runs don't duplicate."""
    h = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{h}"


def read_documents(path: Path) -> list[Document]:
    if not path.exists():
        return []
    return list(iter_documents(path))


def iter_documents(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield Document(**json.loads(line))


def upsert_documents(path: Path, new_docs: Iterable[Document]) -> tuple[int, int]:
    """Add documents to the JSONL file, replacing any with the same doc_id.

    Returns (added, replaced)."""
    existing = {d.doc_id: d for d in read_documents(path)}
    added = replaced = 0
    for d in new_docs:
        if d.doc_id in existing:
            replaced += 1
        else:
            added += 1
        existing[d.doc_id] = d
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(existing.values(), key=lambda d: (d.date, d.doc_id))
    with path.open("w", encoding="utf-8") as f:
        for d in ordered:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
    return added, replaced
