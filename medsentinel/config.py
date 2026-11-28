"""Folder layout and shared settings. Change paths here, not inside the other modules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

RAW = DATA / "raw"                     # files exactly as downloaded
RAW_FDA = RAW / "fda"                  # FDA listing export + cached letter HTML
RAW_MANUAL = RAW / "manual"            # EU / UK notices you saved by hand (pdf, html, txt)
RAW_CONCESSIONS = RAW / "concessions"  # CPE price concession archive spreadsheet

PROCESSED = DATA / "processed"
DOCUMENTS = PROCESSED / "documents.jsonl"    # every document in one common format
CONCESSIONS = PROCESSED / "concessions.csv"  # month, drug, pack_size, price_gbp

LABELS = DATA / "labels"
LABEL_SHEET = LABELS / "labels.csv"          # the 100 documents you label by hand

OUTPUTS = ROOT / "outputs"
EXTRACTIONS = OUTPUTS / "extractions"        # one JSONL per run (model + prompt)
SCORES = OUTPUTS / "scores"

# Character budget for the document excerpt, including the omission marker.
# Small local models have short context windows; raise it for API models.
MAX_DOC_CHARS = 12_000

# Be polite to public websites: seconds to wait between requests.
REQUEST_DELAY_S = 1.5
USER_AGENT = "MedSentinel student research project (Teesside University, CIS4049-N)"


def ensure_dirs() -> None:
    for d in (RAW_FDA, RAW_MANUAL, RAW_CONCESSIONS, PROCESSED, LABELS, EXTRACTIONS, SCORES):
        d.mkdir(parents=True, exist_ok=True)
