"""Daily update: keep the live watchlist current as new documents appear.

Forecasts stay monthly, because NHS price concessions (the thing we predict and check
against) are granted per calendar month. But new evidence can arrive on any day, so this
runs daily: it reads any new documents and re-rates next month's risk straight away.

    python -m medsentinel.daily --provider local --model qwen2.5:7b
    python -m medsentinel.daily --provider local --model qwen2.5:7b --collect   # also look for new documents

Steps:
  1. collect  (only with --collect) new FDA letters from fda.gov and any EU/UK notices you
              saved in data/raw/manual/. Failures are logged and the run carries on.
  2. extract  new documents only (documents already read are skipped)
  3. link     ingredients -> UK products
  4. assess   next month, using every document dated before it
              -> outputs/watchlists/live__<model>.csv
  5. history  today's watchlist appended to outputs/watchlists/live_history.csv,
              so you can see how the watchlist changed day by day

Progress goes to outputs/logs/status.json and outputs/logs/daily.log; the dashboard reads both.
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from datetime import date, datetime
from pathlib import Path

from . import assess, config, extract, link, prices, structured
from .documents import read_documents
from .llm import LLM
from .months import add_months


def logs_dir() -> Path:
    return config.OUTPUTS / "logs"


def status_path() -> Path:
    return logs_dir() / "status.json"


def live_path(llm: LLM) -> Path:
    return assess.watch_dir() / f"live__{llm.name}.csv"


def history_path() -> Path:
    return assess.watch_dir() / "live_history.csv"


class Status:
    """Writes outputs/logs/status.json after every change, for the dashboard to show."""

    def __init__(self, steps: list[str], meta: dict):
        self.data = {"state": "running", "started": now(), "finished": None, "meta": meta,
                     "steps": [{"name": s, "status": "waiting", "detail": "", "time": None} for s in steps]}
        self.save()

    def step(self, name: str, status: str, detail: str = "") -> None:
        for s in self.data["steps"]:
            if s["name"] == name:
                s.update(status=status, detail=detail, time=now())
        self.save()

    def finish(self, state: str) -> None:
        self.data.update(state=state, finished=now())
        self.save()

    def save(self) -> None:
        logs_dir().mkdir(parents=True, exist_ok=True)
        status_path().write_text(json.dumps(self.data, indent=2), encoding="utf-8")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def forecast_month(today: date | None = None) -> str:
    """The live forecast covers next month: all evidence up to today counts."""
    today = today or date.today()
    return add_months(f"{today.year:04d}-{today.month:02d}", 1)


def collect_new(since: str = "2025-01-01") -> str:
    """Best effort for every source: a failing website is logged and the run carries on."""
    import pandas as pd

    from . import collect_cdsco, collect_ema, collect_fda, collect_local, collect_mhra, collect_openfda
    from .documents import read_documents, upsert_documents

    notes = []

    def add(label: str, fetch) -> None:
        try:
            docs = fetch()
            added, _ = upsert_documents(config.DOCUMENTS, docs)
            notes.append(f"{label}: {added} new")
        except Exception as e:
            notes.append(f"{label} failed ({type(e).__name__}: {str(e)[:120]})")
        print(f"  {notes[-1]}")

    def fda_letters():
        old = pd.read_csv(collect_fda.LISTING_CSV, dtype=str).fillna("") if collect_fda.LISTING_CSV.exists() else pd.DataFrame()
        start = old["letter_date"].max() if len(old) else since
        new = collect_fda.listing_from_web(start)
        merged = pd.concat([old, new], ignore_index=True) if len(old) else new
        collect_fda.save_listing(merged, since=None)
        return collect_fda.fetch_letters(since=start, limit=None)

    known = {d.doc_id for d in read_documents(config.DOCUMENTS)}
    add("FDA warning letters", fda_letters)
    add("openFDA shortages and recalls", lambda: collect_openfda.collect(since))
    add("MHRA alerts", lambda: [d for d in collect_mhra.collect(since, known) if d.doc_id not in known])
    add("EMA shortages", lambda: collect_ema.collect(since))
    add("India CDSCO alerts", lambda: collect_cdsco.collect(since))
    add("saved notices", collect_local.collect)
    return "; ".join(notes)


def append_history(run_day: str, month: str, live_file: Path) -> int:
    with live_file.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["month"] == month]
    path = history_path()
    # Re-running on the same day replaces that day's snapshot rather than duplicating it.
    keep = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            keep = [r for r in csv.DictReader(f) if r["run_date"] != run_day]
    fields = ["run_date", "month", "product", "risk", "reasons", "cited_doc_ids", "n_evidence", "newest_evidence"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep)
        for r in rows:
            w.writerow({"run_date": run_day, **{k: r.get(k, "") for k in fields[1:]}})
    return len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", default="local")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default="few_shot")
    p.add_argument("--collect", action="store_true", help="look for new documents first")
    p.add_argument("--lookback", type=int, default=6)
    p.add_argument("--max-evidence", type=int, default=12,
                   help="show the model at most N evidence items per product (strongest first)")
    p.add_argument("--since", default="2025-01-01", help="oldest documents to collect")
    p.add_argument("--max-extract", type=int, default=None,
                   help="most new documents the LLM reads this run (the rest wait for the next run)")
    p.add_argument("--max-calls", type=int, default=None,
                   help="most new risk ratings this run (the rest are 'pending' until the next run)")
    p.add_argument("--reuse-run", type=Path, default=None,
                   help="use an existing extraction run (e.g. the Qwen run from Colab) and skip reading "
                        "new documents; useful on a laptop that cannot run the extraction model quickly")
    args = p.parse_args(argv)
    config.ensure_dirs()

    llm = LLM(args.provider, args.model)
    month = forecast_month()
    steps = ((["collect"] if args.collect else []) + ["map"] + (["extract"] if not args.reuse_run else [])
             + ["link", "assess", "prices", "history"])
    status = Status(steps, {"provider": args.provider, "model": llm.model, "prompt": args.prompt, "forecast_month": month,
                            "extraction": str(args.reuse_run.name) if args.reuse_run else "new"})
    current = None
    try:
        if args.collect:
            current = "collect"
            status.step(current, "running")
            status.step(current, "done", collect_new(args.since))

        current = "map"
        status.step(current, "running", "structured sources mapped by rules")
        run_for_map = args.reuse_run or extract.run_path(args.prompt, llm)
        n = structured.write_structured(run_for_map, read_documents(config.DOCUMENTS))
        status.step(current, "done", f"{n} structured records mapped (no LLM needed)")

        if args.reuse_run:
            run = args.reuse_run
            print(f"Reusing extraction run {run} (new documents are not read in this mode)")
        else:
            current = "extract"
            status.step(current, "running", "reading new documents")
            run = extract.run_path(args.prompt, llm)
            before = len(extract.already_done(run))
            extract.main(["--provider", args.provider, "--prompt", args.prompt]
                         + (["--model", args.model] if args.model else [])
                         + (["--limit", str(args.max_extract)] if args.max_extract else []))
            status.step(current, "done", f"{len(extract.already_done(run)) - before} new documents read")

        current = "link"
        status.step(current, "running")
        link.main(["--run", str(run)])
        with link.link_path(run).open(encoding="utf-8") as f:
            links = list(csv.DictReader(f))
        status.step(current, "done", f"{len({r['doc_id'] for r in links})} documents linked to "
                                     f"{len({r['product'] for r in links})} UK products")

        current = "assess"
        status.step(current, "running", f"rating risk for {month}")
        out = assess.run_assessment(run, llm, [month], args.lookback, out_path=live_path(llm),
                                    max_calls=args.max_calls, max_evidence=args.max_evidence)
        with out.open(encoding="utf-8") as f:
            rated = list(csv.DictReader(f))
        high = sum(r["risk"] == "high" for r in rated)
        pending = sum(r["risk"] == "pending" for r in rated)
        status.step(current, "done", f"{len(rated)} products for {month}: {high} high"
                                     + (f", {pending} pending (next run)" if pending else ""))

        current = "prices"
        status.step(current, "running", "concession history and NHS cost impact")
        try:
            prices.main([])
            status.step(current, "done", "price_impact.csv updated")
        except Exception as e:  # prices are extra context; never fail the run over them
            status.step(current, "failed", f"{type(e).__name__}: {e}")

        current = "history"
        status.step(current, "running")
        n = append_history(date.today().isoformat(), month, out)
        status.step(current, "done", f"snapshot of {n} products saved")
        status.finish("done")
        print(f"\nDaily update finished: watchlist for {month} -> {out}")
    except Exception as e:
        traceback.print_exc()
        if current:
            status.step(current, "failed", f"{type(e).__name__}: {e}")
        status.finish("failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
