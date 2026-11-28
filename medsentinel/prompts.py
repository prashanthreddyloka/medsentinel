"""Prompt variants for the extraction stage. Comparing them is one of your experiments.

  zero_shot - instructions and schema only
  few_shot  - the same, plus worked examples

The examples use excerpts from two FDA letters issued in 2022, before the 2023
collection start date. The labelling sampler also excludes their source URLs.
"""

from __future__ import annotations

import json

from . import config
from .documents import Document
from .schema import describe_for_prompt

SYSTEM = (
    "You are a pharmaceutical regulatory analyst. You read regulatory documents about medicine "
    "manufacturers and extract facts into JSON. You only use information stated in the document. "
    "If a fact is not stated, use an empty string, an empty list or false. "
    "Reply with one JSON object and nothing else."
)

INSTRUCTIONS = """Extract the following fields from the document.

Fields:
{fields}

Rules:
- "evidence_quote" must be one continuous quote copied exactly from the supplied text.
- Use generic ingredient names in lower case, without strengths (e.g. "metformin", not "Metformin 500 mg").
- Return JSON with exactly these keys: {keys}.
"""

FEW_SHOT_EXAMPLES = [
    {
        "url": (
            "https://www.fda.gov/inspections-compliance-enforcement-and-criminal-investigations/"
            "warning-letters/nortec-quimica-sa-639894-12082022"
        ),
        "document": (
            "FDA warning letter 639894, December 8, 2022\n"
            "Nortec Quimica SA, Xerem Duque de Caxias-RJ, Brazil\n\n"
            "Your firm did not have system security and access control over its electronic data\n"
            "Your analysts had access to delete and overwrite data."
        ),
        "answer": {
            "company": "Nortec Quimica SA",
            "site_country": "Brazil",
            "ingredients": [],
            "problem_type": "data_integrity",
            "severity": "medium",
            "supply_risk_signal": False,
            "evidence_quote": "Your analysts had access to delete and overwrite data.",
        },
    },
    {
        "url": (
            "https://www.fda.gov/inspections-compliance-enforcement-and-criminal-investigations/"
            "warning-letters/indiana-chem-port-618173-02022022"
        ),
        "document": (
            "FDA warning letter 618173, February 2, 2022\n"
            "Indiana Chem-Port, Makarpura, Vadodara, Gujarat, India\n\n"
            "Rust-like residues were observed on product contact surfaces of your equipment labeled as clean\n"
            "[...]\n"
            "FDA placed your firm on Import Alert 66-40 on December 13, 2021."
        ),
        "answer": {
            "company": "Indiana Chem-Port",
            "site_country": "India",
            "ingredients": [],
            "problem_type": "equipment_or_facility",
            "severity": "high",
            "supply_risk_signal": True,
            "evidence_quote": "FDA placed your firm on Import Alert 66-40 on December 13, 2021.",
        },
    },
]

VARIANTS = ("zero_shot", "few_shot")
OMITTED_MIDDLE = "\n\n[... middle omitted ...]\n\n"


def document_excerpt(text: str) -> str:
    """Keep the opening and conclusion within the document character budget."""
    limit = config.MAX_DOC_CHARS
    if len(text) <= limit or limit <= len(OMITTED_MIDDLE) + 1:
        return text[:limit]
    available = limit - len(OMITTED_MIDDLE)
    head = available // 2
    tail = available - head
    return text[:head] + OMITTED_MIDDLE + text[-tail:]


def _instructions() -> str:
    from .schema import FIELDS

    return INSTRUCTIONS.format(fields=describe_for_prompt(), keys=", ".join(f'"{k}"' for k in FIELDS))


def build(doc: Document, variant: str = "zero_shot") -> tuple[str, str]:
    """Return (system prompt, user message) for one document."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; choose from {VARIANTS}")
    text = document_excerpt(doc.text)
    parts = [_instructions()]
    if variant == "few_shot":
        for i, ex in enumerate(FEW_SHOT_EXAMPLES, start=1):
            parts.append(f"Example {i}:\n<document>\n{ex['document']}\n</document>\n"
                         f"Answer:\n{json.dumps(ex['answer'], ensure_ascii=False)}")
    parts.append(f"Now the real document ({doc.source}, dated {doc.date or 'unknown'}):\n<document>\n{text}\n</document>")
    return SYSTEM, "\n\n".join(parts)


RETRY_NUDGE = "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object."
