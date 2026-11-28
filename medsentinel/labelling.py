"""Create the hand-labelling set: 100 documents, sampled fairly across sources.

    python -m medsentinel.labelling --n 100

Makes:
    data/labels/labels.csv        one row per document, blank columns for you to fill in
    data/labels/to_read/*.txt     the text of each sampled document, easy to open side by side

Read LABELLING_GUIDE.md before you start. Label without looking at any LLM output,
otherwise your labels are biased towards the model and the accuracy score means nothing.

Running it again does NOT overwrite labels you have already typed: it stops unless you pass --force.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict

from . import config
from .documents import read_documents
from .prompts import FEW_SHOT_EXAMPLES
from .schema import LABELLED_FIELDS

INFO_COLUMNS = ["doc_id", "source", "date", "title", "url"]
COLUMNS = INFO_COLUMNS + LABELLED_FIELDS + ["notes"]


def stratified_sample(docs, n: int, seed: int = 42):
    """Take roughly the same share from every source, so FDA letters don't crowd out the rest."""
    rng = random.Random(seed)
    by_source = defaultdict(list)
    example_urls = {example["url"] for example in FEW_SHOT_EXAMPLES}
    for d in docs:
        if d.url not in example_urls:
            by_source[d.source].append(d)
    for group in by_source.values():
        rng.shuffle(group)
    picked, sources = [], sorted(by_source)
    while len(picked) < n and any(by_source.values()):
        for s in sources:
            if by_source[s] and len(picked) < n:
                picked.append(by_source[s].pop())
    return sorted(picked, key=lambda d: (d.source, d.date))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42, help="change only if you need a fresh sample")
    p.add_argument("--force", action="store_true", help="overwrite an existing labels.csv")
    args = p.parse_args(argv)
    config.ensure_dirs()

    if config.LABEL_SHEET.exists() and not args.force:
        raise SystemExit(f"{config.LABEL_SHEET} already exists; not overwriting your labels. Use --force to replace it.")
    docs = [d for d in read_documents(config.DOCUMENTS) if d.text.strip()]
    if not docs:
        raise SystemExit("No documents yet. Run the collect_* steps first.")

    sample = stratified_sample(docs, args.n, args.seed)
    to_read = config.LABELS / "to_read"
    to_read.mkdir(parents=True, exist_ok=True)
    with config.LABEL_SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for d in sample:
            w.writerow({"doc_id": d.doc_id, "source": d.source, "date": d.date, "title": d.title, "url": d.url})
            (to_read / f"{d.doc_id}.txt").write_text(
                f"{d.title}\n{d.date}  {d.url}\n{'=' * 80}\n\n{d.text}", encoding="utf-8")

    counts = defaultdict(int)
    for d in sample:
        counts[d.source] += 1
    print(f"Sampled {len(sample)} documents -> {config.LABEL_SHEET}")
    for s, c in sorted(counts.items()):
        print(f"  {s}: {c}")
    print(f"Texts to read: {to_read}")


if __name__ == "__main__":
    main()
