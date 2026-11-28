"""Score LLM extraction runs against your hand labels.

    python -m medsentinel.score                 # every run in outputs/extractions/
    python -m medsentinel.score --run outputs/extractions/zero_shot__mock-mock.jsonl

Writes:
    outputs/scores/summary.csv             one row per run: the table for your report
    outputs/scores/<run>__per_doc.csv      one row per document: use it to find and discuss errors

Metrics (all simple counting, no machine learning):
    coverage            share of labelled documents the run produced a record for
    json_valid          share of replies that were valid JSON (after at most one retry)
    company_acc         company matches (case, punctuation and Ltd/Inc/Pvt endings ignored)
    country_acc         site country matches (USA = United States, UK = United Kingdom)
    ingr_precision/recall/f1   ingredient names, counted over all documents (micro average)
    ingr_f1_lenient     the same F1, ignoring strengths and salt words (report both)
    problem_acc         problem_type matches
    severity_acc        severity matches exactly; severity_within1 also accepts a neighbour (low/medium)
    signal_acc/precision/recall  supply_risk_signal (true is the class we care about)
    grounded            share of evidence quotes found in the text supplied to the model.
    latency_s, tokens   mean seconds and tokens per document (cost and speed)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

from . import config, prompts
from .documents import read_documents

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}
COMPANY_ENDINGS = r"\b(private|pvt|limited|ltd|inc|incorporated|llc|co|company|corp|corporation|plc|gmbh|s\.?a|ag|sl|srl|bv)\b"
COUNTRY_ALIASES = {"usa": "united states", "us": "united states", "u.s.": "united states",
                   "united states of america": "united states", "uk": "united kingdom",
                   "great britain": "united kingdom", "prc": "china", "people's republic of china": "china"}


# ----------------------------------------------------------------------------------------
# Normalisers
# ----------------------------------------------------------------------------------------

def norm_text(s: str) -> str:
    s = (s or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def norm_company(s: str) -> str:
    s = re.sub(COMPANY_ENDINGS, " ", norm_text(s))
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def norm_country(s: str) -> str:
    s = norm_text(s).strip(" .")
    return COUNTRY_ALIASES.get(s, s)


def norm_ingredients(value) -> set[str]:
    if isinstance(value, str):
        value = value.split(";")
    return {re.sub(r"\s+", " ", str(x).lower()).strip(" .") for x in (value or []) if str(x).strip()}


def parse_bool(s) -> bool | None:
    if isinstance(s, bool):
        return s
    t = str(s or "").strip().lower()
    if t in {"true", "yes", "y", "1"}:
        return True
    if t in {"false", "no", "n", "0"}:
        return False
    return None


def lenient_ingredient(name: str) -> str:
    from .link import core_ingredient

    return " ".join(core_ingredient(name))


def f1(p, r):
    return round(2 * p * r / (p + r), 3) if p and r else 0.0


def is_grounded(quote: str, doc_text: str) -> bool:
    q = norm_text(quote).strip(" \"'")
    return bool(q) and any(q in norm_text(part) for part in doc_text.split(prompts.OMITTED_MIDDLE))


# ----------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------

def load_labels(path: Path | None = None) -> dict[str, dict]:
    """Only rows you have actually labelled (problem_type and severity filled in) count."""
    path = path or config.LABEL_SHEET
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["doc_id"]: r for r in rows if r.get("problem_type", "").strip() and r.get("severity", "").strip()}


def load_run(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return {r["doc_id"]: r for r in recs}  # a later line for the same doc wins


def score_run(run: dict[str, dict], labels: dict[str, dict], texts: dict[str, str]) -> tuple[dict, list[dict]]:
    per_doc = []
    tp = fp = fn = 0  # ingredients, micro-averaged
    ltp = lfp = lfn = 0  # lenient: strengths and salt words ignored ("Quetiapine 50mg" = "quetiapine")
    sig_tp = sig_fp = sig_fn = 0
    for doc_id, gold in labels.items():
        rec = run.get(doc_id)
        ex = (rec or {}).get("extraction") or {}
        row = {"doc_id": doc_id, "has_record": rec is not None, "json_ok": bool(rec and rec["json_ok"])}

        row["company_ok"] = bool(ex) and norm_company(ex.get("company", "")) == norm_company(gold["company"])
        row["country_ok"] = bool(ex) and norm_country(ex.get("site_country", "")) == norm_country(gold["site_country"])

        pred_i, gold_i = norm_ingredients(ex.get("ingredients", [])), norm_ingredients(gold["ingredients"])
        tp += len(pred_i & gold_i)
        fp += len(pred_i - gold_i)
        fn += len(gold_i - pred_i)
        row["ingredients_pred"], row["ingredients_gold"] = "; ".join(sorted(pred_i)), "; ".join(sorted(gold_i))
        row["ingredients_exact"] = pred_i == gold_i
        lp, lg = {lenient_ingredient(x) for x in pred_i}, {lenient_ingredient(x) for x in gold_i}
        ltp += len(lp & lg)
        lfp += len(lp - lg)
        lfn += len(lg - lp)

        row["problem_pred"], row["problem_gold"] = ex.get("problem_type", ""), gold["problem_type"].strip().lower()
        row["problem_ok"] = row["problem_pred"] == row["problem_gold"]

        sp, sg = ex.get("severity", ""), gold["severity"].strip().lower()
        row["severity_pred"], row["severity_gold"] = sp, sg
        row["severity_ok"] = sp == sg
        row["severity_within1"] = sp in SEVERITY_ORDER and sg in SEVERITY_ORDER and abs(SEVERITY_ORDER[sp] - SEVERITY_ORDER[sg]) <= 1

        pg, gg = (ex.get("supply_risk_signal") if ex else None), parse_bool(gold["supply_risk_signal"])
        row["signal_pred"], row["signal_gold"] = pg, gg
        row["signal_ok"] = pg is not None and pg == gg
        if gg is True and pg is True:
            sig_tp += 1
        elif gg is not True and pg is True:
            sig_fp += 1
        elif gg is True and pg is not True:
            sig_fn += 1

        quote = ex.get("evidence_quote", "")
        row["evidence_quote"] = quote
        row["grounded"] = is_grounded(quote, texts.get(doc_id, ""))
        row["latency_s"] = (rec or {}).get("latency_s")
        row["tokens"] = ((rec or {}).get("input_tokens") or 0) + ((rec or {}).get("output_tokens") or 0)
        per_doc.append(row)

    def share(key):
        return round(mean(r[key] for r in per_doc), 3) if per_doc else None

    def safe_div(a, b):
        return round(a / b, 3) if b else None

    p, r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    with_rec = [d for d in per_doc if d["has_record"]]
    summary = {
        "n_labelled": len(per_doc),
        "coverage": share("has_record"),
        "json_valid": share("json_ok"),
        "company_acc": share("company_ok"),
        "country_acc": share("country_ok"),
        "ingr_precision": p,
        "ingr_recall": r,
        "ingr_f1": round(2 * p * r / (p + r), 3) if p and r else 0.0,
        "ingr_f1_lenient": f1(safe_div(ltp, ltp + lfp), safe_div(ltp, ltp + lfn)),
        "problem_acc": share("problem_ok"),
        "severity_acc": share("severity_ok"),
        "severity_within1": share("severity_within1"),
        "signal_acc": share("signal_ok"),
        "signal_precision": safe_div(sig_tp, sig_tp + sig_fp),
        "signal_recall": safe_div(sig_tp, sig_tp + sig_fn),
        "grounded": share("grounded"),
        "latency_s": round(mean(d["latency_s"] for d in with_rec if d["latency_s"] is not None), 2) if with_rec else None,
        "tokens": round(mean(d["tokens"] for d in with_rec)) if with_rec else None,
    }
    return summary, per_doc


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, action="append", help="a run file; default: all runs")
    args = p.parse_args(argv)
    config.ensure_dirs()

    labels = load_labels()
    if not labels:
        raise SystemExit("No labelled rows yet: fill in problem_type and severity in labels.csv first.")
    texts = {d.doc_id: prompts.document_excerpt(d.text) for d in read_documents(config.DOCUMENTS)}
    # The oracle run is built from the labels themselves, so scoring it would be meaningless.
    runs = args.run or sorted(r for r in config.EXTRACTIONS.glob("*.jsonl") if not r.name.startswith("oracle__"))
    if not runs:
        raise SystemExit("No extraction runs found. Run `python -m medsentinel.extract` first.")

    table = []
    for path in runs:
        summary, per_doc = score_run(load_run(path), labels, texts)
        write_csv(config.SCORES / f"{path.stem}__per_doc.csv", per_doc)
        table.append({"run": path.stem, **summary})
    write_csv(config.SCORES / "summary.csv", table)

    print(f"Scored {len(table)} run(s) on {len(labels)} labelled documents -> {config.SCORES / 'summary.csv'}\n")
    keys = ["coverage", "json_valid", "company_acc", "country_acc", "ingr_f1", "problem_acc",
            "severity_acc", "signal_recall", "grounded", "latency_s"]
    width = max(len(r["run"]) for r in table)
    print("run".ljust(width), *[k[:12].rjust(12) for k in keys])
    for r in table:
        print(r["run"].ljust(width), *[str(r[k]).rjust(12) for k in keys])


if __name__ == "__main__":
    main()
