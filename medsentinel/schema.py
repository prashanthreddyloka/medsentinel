"""The extraction schema: the facts we want from every document.

The same definition is used by the hand-labelling sheet, the LLM prompt and the scorer,
so the three can never drift apart. If you change a field here, re-create the label sheet.
"""

from __future__ import annotations

PROBLEM_TYPES = {
    "data_integrity": "records falsified, deleted, missing or not reliable",
    "contamination_or_sterility": "microbial, particulate or cross contamination; sterility failures",
    "testing_or_quality_control": "inadequate testing, out-of-specification results not investigated",
    "process_or_validation": "manufacturing process not validated or not controlled",
    "equipment_or_facility": "equipment, cleaning, building or water system problems",
    "discontinuation": "a supplier is stopping a product",
    "supply_disruption": "a supplier reports a shortage, delay or interruption",
    "other": "a problem that fits none of the above",
    "none": "the document reports no problem",
}

SEVERITIES = {
    "low": "paperwork or minor issues; production very unlikely to stop",
    "medium": "serious quality failures that could lead to recalls or a slowdown",
    "high": "production stopped or blocked: import alert, recall, shutdown, discontinuation, shortage",
}

# name -> (type, description). Types: "str", "list", "enum:<NAME>", "bool"
FIELDS = {
    "company": ("str", "manufacturer or supplier the document is about (legal name as written)"),
    "site_country": ("str", "country of the manufacturing site, in English (e.g. India, China, United States)"),
    "ingredients": ("list", "active ingredients or medicines named as made at the site or affected; "
                            "generic names only, no strengths; empty list if none named"),
    "problem_type": ("enum:PROBLEM_TYPES", "main problem, one value from the list"),
    "severity": ("enum:SEVERITIES", "how likely the problem is to stop supply, one value from the list"),
    "supply_risk_signal": ("bool", "true if the document says or clearly implies supply could be "
                                   "interrupted (import alert, recall, halted production, "
                                   "discontinuation, shortage)"),
    "evidence_quote": ("str", "ONE sentence copied word for word from the document that best supports "
                              "problem_type and severity"),
}

LABELLED_FIELDS = [f for f in FIELDS if f != "evidence_quote"]  # evidence is checked automatically


def enum_values(field: str) -> list[str]:
    kind = FIELDS[field][0]
    return list({"enum:PROBLEM_TYPES": PROBLEM_TYPES, "enum:SEVERITIES": SEVERITIES}[kind])


def describe_for_prompt() -> str:
    lines = []
    for name, (kind, desc) in FIELDS.items():
        if kind.startswith("enum:"):
            options = "; ".join(f'"{k}" = {v}' for k, v in
                                {"enum:PROBLEM_TYPES": PROBLEM_TYPES, "enum:SEVERITIES": SEVERITIES}[kind].items())
            lines.append(f'- "{name}": {desc}. Options: {options}')
        else:
            json_type = {"str": "string", "list": "list of strings", "bool": "true or false"}[kind]
            lines.append(f'- "{name}" ({json_type}): {desc}')
    return "\n".join(lines)


def validate(obj: dict) -> tuple[dict, list[str]]:
    """Coerce an LLM answer into the schema. Returns (clean record, list of problems found)."""
    problems, clean = [], {}
    for name, (kind, _) in FIELDS.items():
        v = obj.get(name)
        if v is None:
            problems.append(f"missing {name}")
        if kind == "str":
            clean[name] = "" if v is None else str(v).strip()
        elif kind == "list":
            if isinstance(v, str):
                v = [x for x in v.replace(",", ";").split(";")]
            clean[name] = sorted({str(x).strip() for x in (v or []) if str(x).strip()})
        elif kind == "bool":
            if isinstance(v, str):
                v = v.strip().lower() in {"true", "yes", "y", "1"}
            clean[name] = bool(v)
        else:
            allowed = enum_values(name)
            val = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
            if val not in allowed:
                problems.append(f"{name}={v!r} not allowed")
                val = "other" if "other" in allowed else ""
            clean[name] = val
    return clean, problems
