"""Run every stage after data collection, in order, for one model.

    python -m medsentinel.pipeline --provider local --model qwen2.5:7b

Steps:
  1. extract   all documents, zero-shot and few-shot prompts (resumes if stopped)
  2. score     every extraction run against your hand labels
  3. link      ingredients -> UK products (for the chosen prompt's run)
  4. assess    LLM risk agent -> monthly watchlists
  5. backtest  watchlists vs real price concessions, with baselines
  6. results   tables and charts in outputs/results/

Also builds an "oracle" run from your hand labels and backtests it with the same agent.
It answers: how good would forecasting be if extraction were perfect? Note that the oracle
only covers the 100 labelled documents, so compare it with care.

Use --skip-extract to reuse extraction runs you already have.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import assess, backtest, config, extract, link, prices, results, score, structured
from .documents import read_documents
from .llm import LLM

def oracle_run() -> Path:
    return config.EXTRACTIONS / "oracle__hand-labels.jsonl"


def build_oracle_run() -> Path:
    """Turn labels.csv into an extraction run file, so later stages can use it."""
    with config.LABEL_SHEET.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("problem_type", "").strip()]
    oracle_run().parent.mkdir(parents=True, exist_ok=True)
    with oracle_run().open("w", encoding="utf-8") as f:
        for r in rows:
            ex = {
                "company": r["company"], "site_country": r["site_country"],
                "ingredients": [i.strip() for i in r["ingredients"].split(";") if i.strip()],
                "problem_type": r["problem_type"].strip().lower(), "severity": r["severity"].strip().lower(),
                "supply_risk_signal": r["supply_risk_signal"].strip().lower() == "true",
                "evidence_quote": r.get("notes", ""),
            }
            f.write(json.dumps({"doc_id": r["doc_id"], "json_ok": True, "extraction": ex}) + "\n")
    return oracle_run()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", default="local")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default="few_shot", help="which extraction run feeds stages 3-5")
    p.add_argument("--skip-extract", action="store_true")
    p.add_argument("--no-oracle", action="store_true")
    p.add_argument("--lookback", type=int, default=6)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--max-per-month", type=int, default=None,
                   help="risk-rate only each month's top N products by evidence strength")
    p.add_argument("--max-evidence", type=int, default=12,
                   help="show the model at most N evidence items per product (strongest first)")
    args = p.parse_args(argv)
    config.ensure_dirs()
    llm = LLM(args.provider, args.model)
    common = ["--provider", args.provider] + (["--model", args.model] if args.model else [])

    if not args.skip_extract:
        for variant in ("zero_shot", "few_shot"):
            n = structured.write_structured(extract.run_path(variant, llm), read_documents(config.DOCUMENTS))
            print(f"\n== 1. extract ({variant}): {n} structured records mapped by rules; the LLM reads the rest ==")
            extract.main(common + ["--prompt", variant])

    print("\n== 2. score ==")
    score.main([])

    runs = [extract.run_path(args.prompt, llm)]
    if not args.no_oracle:
        runs.append(build_oracle_run())
    for run in runs:
        if not run.exists():
            raise SystemExit(f"{run} not found: run the extraction first (drop --skip-extract).")
        print(f"\n== 3. link: {run.name} ==")
        link.main(["--run", str(run)])
        print(f"\n== 4. assess: {run.name} ==")
        months = assess.default_months(run, args.horizon)
        watch = assess.run_assessment(run, llm, months, args.lookback, max_per_month=args.max_per_month,
                                      max_evidence=args.max_evidence)
        print(f"\n== 5. backtest: {run.name} ==")
        backtest.main(["--run", str(run), "--watchlist", str(watch),
                       "--lookback", str(args.lookback), "--horizon", str(args.horizon)])

    print("\n== 6. prices and results ==")
    try:
        prices.main([])
    except Exception as e:  # price context is optional; results still build
        print(f"  prices skipped: {e}")
    results.main([])


if __name__ == "__main__":
    main()
