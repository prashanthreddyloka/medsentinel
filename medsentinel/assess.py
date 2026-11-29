"""Stages 4 and 5: the LLM risk agent and the monthly watchlist.

For every forecast month M, the agent only sees documents dated BEFORE the first day of M
(and no older than --lookback months). For each UK product linked to that evidence it asks
the LLM: how likely is this product to face supply problems in M and the next two months?
The answer is low / medium / high, with reasons and the documents it relied on.

Every cited document is checked: a citation that is not in the evidence given to the model
is counted as invalid (a hallucination). Answers are cached, so a product whose evidence has
not changed since last month is not sent to the model again.

    python -m medsentinel.assess --run outputs/extractions/few_shot__local-qwen2.5_7b.jsonl \
        --provider local --model qwen2.5:7b

Writes outputs/watchlists/<run>__<model>.csv: one row per (month, product) assessed.
The watchlist for a month = its rows with risk "high" (or "high" and "medium").
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from . import config
from .link import link_path
from .llm import LLM, parse_json
from .months import add_months, month_range

def watch_dir() -> Path:
    return config.OUTPUTS / "watchlists"


def cache_dir() -> Path:
    return config.OUTPUTS / "assessments"
PROMPT_VERSION = "v1"
RISKS = ("low", "medium", "high")

SYSTEM = (
    "You are a medicines supply analyst for the NHS in England. You judge whether a UK generic "
    "medicine is likely to face supply problems soon, using ONLY the evidence given to you. "
    "Do not use any knowledge of events after the forecast date. "
    "Reply with one JSON object and nothing else."
)

USER = """Forecast date: 1 {month_name}.
UK product: {product}
Question: how likely is this product to face supply problems in England (for example being
granted an NHS price concession) during {window}?

Evidence available before the forecast date ({n} documents):
{evidence}

Guidance:
- "high": evidence that production is stopped or blocked (import alert, recall, suspended
  manufacturing authorisation, discontinuation) or a UK supply notice for this product.
- "medium": serious quality failures at a manufacturer of this ingredient, without a stop.
- "low": weak, old or indirect evidence.
- Newer evidence matters more than older evidence.

Return JSON: {{"risk": "low" | "medium" | "high", "reasons": "at most two sentences",
"cited_doc_ids": ["the doc_id values you relied on"]}}"""

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


def month_name(month: str) -> str:
    return f"{MONTH_NAMES[int(month[5:7]) - 1]} {month[:4]}"


def load_links(run: Path) -> list[dict]:
    path = link_path(run)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python -m medsentinel.link --run {run}` first.")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_extractions(run: Path) -> dict[str, dict]:
    with run.open(encoding="utf-8") as f:
        return {r["doc_id"]: r.get("extraction") or {} for r in map(json.loads, filter(str.strip, f))}


def evidence_by_product(links: list[dict], month: str, lookback: int) -> dict[str, list[dict]]:
    """Products -> evidence rows dated in [month - lookback, month)."""
    start, end = f"{add_months(month, -lookback)}-01", f"{month}-01"
    out = defaultdict(dict)
    for r in links:
        if r["date"] and start <= r["date"] < end:
            out[r["product"]][r["doc_id"]] = r
    return {p: sorted(rows.values(), key=lambda r: r["date"]) for p, rows in out.items()}


def format_evidence(rows: list[dict], extractions: dict[str, dict]) -> str:
    lines = []
    for r in rows:
        ex = extractions.get(r["doc_id"], {})
        lines.append(
            f'- doc_id {r["doc_id"]} | {r["source"]} | dated {r["date"]} | ingredient "{r["ingredient"]}" | '
            f'company {ex.get("company") or "unknown"} ({ex.get("site_country") or "unknown"}) | '
            f'problem {ex.get("problem_type", "")} | severity {ex.get("severity", "")} | '
            f'supply risk signal {ex.get("supply_risk_signal", "")}\n'
            f'  quote: "{(ex.get("evidence_quote") or "")[:400]}"'
        )
    return "\n".join(lines)


def cache_key(llm: LLM, product: str, rows: list[dict]) -> str:
    ids = ",".join(sorted(r["doc_id"] for r in rows))
    return hashlib.sha1(f"{PROMPT_VERSION}|{llm.name}|{product}|{ids}".encode()).hexdigest()


def assess_product(llm: LLM, month: str, product: str, rows: list[dict], extractions: dict) -> dict:
    window = f"{month_name(month)} to {month_name(add_months(month, 2))}"
    user = USER.format(month_name=month_name(month), product=product, window=window,
                       n=len(rows), evidence=format_evidence(rows, extractions))
    reply = llm.chat(SYSTEM, user)
    obj = parse_json(reply.text)
    if obj is None:
        reply = llm.chat(SYSTEM, user + "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object.")
        obj = parse_json(reply.text)
    obj = obj or {}
    risk = str(obj.get("risk", "")).strip().lower()
    cited = [str(c).strip() for c in (obj.get("cited_doc_ids") or []) if str(c).strip()]
    given = {r["doc_id"] for r in rows}
    return {
        "risk": risk if risk in RISKS else "invalid",
        "reasons": str(obj.get("reasons", "")).strip(),
        "cited_doc_ids": ";".join(cited),
        "citations_valid": bool(cited) and all(c in given for c in cited),
        "json_ok": bool(obj),
        "latency_s": reply.latency_s,
        "raw": reply.text,
    }


def priority(rows: list[dict], extractions: dict[str, dict]) -> tuple:
    """Rate the strongest evidence first: supply-risk signals, high severity, then newest."""
    signals = sum(bool(extractions.get(r["doc_id"], {}).get("supply_risk_signal")) for r in rows)
    high = sum(extractions.get(r["doc_id"], {}).get("severity") == "high" for r in rows)
    try:
        newest = date.fromisoformat(rows[-1]["date"]).toordinal()
    except ValueError:
        newest = 0
    return (-signals, -high, -newest)


def strongest(rows: list[dict], extractions: dict[str, dict], n: int | None) -> list[dict]:
    """The n strongest evidence items (supply-risk signal, high severity, newest), in date order."""
    if n is None or len(rows) <= n:
        return rows

    def strength(r):
        ex = extractions.get(r["doc_id"], {})
        return (bool(ex.get("supply_risk_signal")), ex.get("severity") == "high", r["date"])

    return sorted(sorted(rows, key=strength, reverse=True)[:n], key=lambda r: r["date"])


def run_assessment(run: Path, llm: LLM, months: list[str], lookback: int, out_path: Path | None = None,
                   max_calls: int | None = None, max_per_month: int | None = None,
                   max_evidence: int | None = None) -> Path:
    """max_calls caps new model calls per run (a slow server's daily budget). Products past the
    cap are written as risk "pending" and rated on a later run, strongest evidence first.
    max_per_month rates only each month's top products by evidence strength (the rest are
    "pending", i.e. no alert); max_evidence shows the model only each product's strongest items."""
    links, extractions = load_links(run), load_extractions(run)
    cache_dir().mkdir(parents=True, exist_ok=True)
    watch_dir().mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir() / f"{run.stem}__{llm.name}.jsonl"
    cache = {}
    if cache_file.exists():
        with cache_file.open(encoding="utf-8") as f:
            for line in filter(str.strip, f):
                rec = json.loads(line)
                cache[rec["key"]] = rec

    out_rows, calls = [], 0
    with cache_file.open("a", encoding="utf-8") as cf:
        for month in months:
            ev = evidence_by_product(links, month, lookback)
            ranked = sorted(ev.items(), key=lambda kv: (priority(kv[1], extractions), kv[0]))
            for rank, (product, full) in enumerate(ranked):
                rows = strongest(full, extractions, max_evidence)
                key = cache_key(llm, product, rows)
                if max_per_month is not None and rank >= max_per_month:
                    out_rows.append({
                        "month": month, "product": product, "risk": "pending",
                        "reasons": f"Not rated: outside this month's top {max_per_month} products by evidence strength.",
                        "cited_doc_ids": "", "citations_valid": False, "n_evidence": len(full),
                        "evidence_doc_ids": ";".join(r["doc_id"] for r in full), "newest_evidence": full[-1]["date"],
                    })
                    continue
                if key not in cache and max_calls is not None and calls >= max_calls:
                    out_rows.append({
                        "month": month, "product": product, "risk": "pending",
                        "reasons": "Not rated yet: today's model budget was used on stronger evidence.",
                        "cited_doc_ids": "", "citations_valid": False, "n_evidence": len(rows),
                        "evidence_doc_ids": ";".join(r["doc_id"] for r in rows), "newest_evidence": rows[-1]["date"],
                    })
                    continue
                if key not in cache:
                    res = assess_product(llm, month, product, rows, extractions)
                    cache[key] = {"key": key, "first_month": month, **res}
                    cf.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
                    cf.flush()
                    calls += 1
                res = cache[key]
                out_rows.append({
                    "month": month, "product": product, "risk": res["risk"], "reasons": res["reasons"],
                    "cited_doc_ids": res["cited_doc_ids"], "citations_valid": res["citations_valid"],
                    "n_evidence": len(rows), "evidence_doc_ids": ";".join(r["doc_id"] for r in rows),
                    "newest_evidence": rows[-1]["date"],
                })
            print(f"  {month}: {len(ev)} products assessed ({calls} model calls so far)")

    out = out_path or watch_dir() / f"{run.stem}__{llm.name}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]) if out_rows else ["month", "product", "risk"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"{len(out_rows)} assessments, {calls} new model calls -> {out}")
    return out


def default_months(run: Path, horizon: int) -> list[str]:
    """First month after the earliest evidence, to the last month whose outcome window is complete."""
    links = load_links(run)
    dates = sorted(r["date"] for r in links if r["date"])
    with config.CONCESSIONS.open(encoding="utf-8") as f:
        last_concession = max(row["month"] for row in csv.DictReader(f))
    if not dates:
        return []
    return month_range(add_months(dates[0][:7], 1), add_months(last_concession, -(horizon - 1)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="the extraction run used for linking")
    p.add_argument("--provider", default="local")
    p.add_argument("--model", default=None)
    p.add_argument("--lookback", type=int, default=6, help="months of evidence the agent may use")
    p.add_argument("--horizon", type=int, default=3, help="months ahead each forecast covers")
    p.add_argument("--start", default=None, help="first forecast month, YYYY-MM")
    p.add_argument("--end", default=None, help="last forecast month, YYYY-MM")
    p.add_argument("--max-calls", type=int, default=None, help="cap on new model calls this run")
    args = p.parse_args(argv)

    months = default_months(args.run, args.horizon)
    if args.start:
        months = [m for m in months if m >= args.start]
    if args.end:
        months = [m for m in months if m <= args.end]
    print(f"Forecast months: {months[0] if months else '-'} to {months[-1] if months else '-'}")
    run_assessment(args.run, LLM(args.provider, args.model), months, args.lookback, max_calls=args.max_calls)


if __name__ == "__main__":
    main()
