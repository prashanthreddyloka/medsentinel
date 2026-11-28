"""Rule-based mapping for sources whose data is already structured.

openFDA shortages, openFDA recalls, EMA shortages and India's CDSCO tables already state the
ingredient, company, recall class and so on in named fields. Reading them with the LLM would
be slow and could only add mistakes, so they are mapped to the extraction schema by fixed,
documented rules instead. The LLM still reads every unstructured document (warning letters,
inspection reports, supply notices, MHRA alerts) and does all the risk assessment.

Each mapped record is written into the chosen extraction run file with "method": "structured",
so the extraction step skips those documents and later stages treat them like any other.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .documents import Document

STRUCTURED_SOURCES = {"fda_shortage", "fda_recall", "ema_shortage", "cdsco_nsq"}

# Words that describe the form of a product rather than the ingredient.
FORM_WORDS = {
    "tablet", "tablets", "capsule", "capsules", "injection", "injectable", "solution", "suspension",
    "oral", "for", "powder", "cream", "ointment", "gel", "drops", "eye", "ear", "nasal", "spray",
    "inhaler", "syrup", "extended", "release", "delayed", "modified", "film", "coated", "usp", "ip",
    "bp", "ep", "sterile", "vial", "vials", "ampoule", "ampoules", "kit", "and", "with", "in",
    "premix", "prefilled", "pre-filled", "syringe", "infusion", "concentrate",
    "lyophilized", "chewable", "dispersible", "orally", "disintegrating", "er", "xr", "sr", "dr", "hcl",
}


def ingredient_from_name(name: str) -> str:
    """'Lorazepam Tablets I.P (1 mg)' -> 'lorazepam'; 'Rivaroxaban For Suspension' -> 'rivaroxaban'."""
    words = []
    for w in re.findall(r"[A-Za-z][A-Za-z\-]+|\d[\d.,/]*", name):
        lw = w.lower()
        if lw[0].isdigit() or lw in FORM_WORDS:
            break
        words.append(lw)
    return " ".join(words[:4])


def ingredients_from(record_substances: list[str] | None, fallback_name: str) -> list[str]:
    subs = [s.strip().lower() for s in (record_substances or []) if s and s.strip()]
    if subs:
        return sorted(set(subs))
    ing = ingredient_from_name(fallback_name or "")
    return [ing] if ing else []


RECALL_PROBLEMS = [
    ("contamination_or_sterility", r"steril|microb|contamin|particul|bacteria|fung|endotoxin|foreign"),
    ("data_integrity", r"data integrity|falsif"),
    ("testing_or_quality_control", r"specification|impurit|dissolution|subpotent|superpotent|assay|"
                                   r"stability|out of spec|oos|nitrosamine|degrad"),
    ("process_or_validation", r"cgmp|good manufacturing|process control|deviation|validation"),
    ("equipment_or_facility", r"equipment|facility|water system|cleaning"),
]


def recall_problem(reason: str) -> str:
    text = (reason or "").lower()
    for problem, pattern in RECALL_PROBLEMS:
        if re.search(pattern, text):
            return problem
    return "other"


def map_document(doc: Document) -> dict | None:
    """Return an extraction dict for a structured document, or None if it is not structured."""
    m = doc.meta or {}
    if doc.source == "fda_shortage":
        # Counted as a warning on the date it was first posted. Its current status (for example
        # "Resolved") is not used: that would be knowledge from after the posting date.
        discontinued = "discontinu" in (m.get("status", "") + m.get("update_type", "")).lower() or bool(m.get("discontinued_date"))
        return {
            "company": m.get("company", ""), "site_country": "",
            "ingredients": ingredients_from(m.get("substances"), m.get("generic_name", "")),
            "problem_type": "discontinuation" if discontinued else "supply_disruption",
            "severity": "high", "supply_risk_signal": True,
            "evidence_quote": doc.text.splitlines()[0] if doc.text else "",
        }
    if doc.source == "fda_recall":
        cls = m.get("classification", "")
        return {
            "company": m.get("firm", ""), "site_country": m.get("country", ""),
            "ingredients": ingredients_from(m.get("substances"), m.get("product", "")),
            "problem_type": recall_problem(m.get("reason", "")),
            "severity": {"Class I": "high", "Class II": "medium"}.get(cls, "low"),
            "supply_risk_signal": cls in ("Class I", "Class II"),
            "evidence_quote": f"Reason for recall: {m.get('reason', '')}".strip(),
        }
    if doc.source == "ema_shortage":
        return {
            "company": m.get("company", ""), "site_country": "",
            "ingredients": ingredients_from(m.get("substances"), m.get("medicine", "")),
            "problem_type": "supply_disruption", "severity": "high", "supply_risk_signal": True,
            "evidence_quote": doc.text.splitlines()[0] if doc.text else "",
        }
    if doc.source == "cdsco_nsq":
        return {
            "company": m.get("manufacturer", ""), "site_country": "India",
            "ingredients": ingredients_from(None, m.get("product", "")),
            "problem_type": "testing_or_quality_control", "severity": "medium",
            "supply_risk_signal": False,  # one failed batch is a quality signal, not a supply stop
            "evidence_quote": doc.text.splitlines()[0] if doc.text else "",
        }
    return None


def write_structured(run: Path, docs: list[Document]) -> int:
    """Append mapped records for structured documents not yet in the run. Returns how many."""
    done = set()
    if run.exists():
        with run.open(encoding="utf-8") as f:
            done = {json.loads(line)["doc_id"] for line in f if line.strip()}
    run.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with run.open("a", encoding="utf-8") as f:
        for d in docs:
            if d.doc_id in done or d.source not in STRUCTURED_SOURCES:
                continue
            ex = map_document(d)
            if ex is None:
                continue
            f.write(json.dumps({"doc_id": d.doc_id, "method": "structured", "json_ok": True,
                                "schema_problems": [], "extraction": ex}, ensure_ascii=False) + "\n")
            n += 1
    return n
