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

from . import assess, config, extract, link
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


def collect_new() -> str:
    """Best effort: new FDA letters since the newest one we have, plus hand-saved notices."""
    import pandas as pd

    from . import collect_fda, collect_local
    from .documents import upsert_documents

    notes = []
    try:
        old = pd.read_csv(collect_fda.LISTING_CSV, dtype=str).fillna("") if collect_fda.LISTING_CSV.exists() else pd.DataFrame()
        since = old["letter_date"].max() if len(old) else "2025-01-01"
        new = collect_fda.listing_from_web(since)
        merged = pd.concat([old, new], ignore_index=True) if len(old) else new
        collect_fda.save_listing(merged, since=None)
        docs = collect_fda.fetch_letters(since=since, limit=None)
        added, _ = upsert_documents(config.DOCUMENTS, docs)
        notes.append(f"FDA: {added} new letters")
    except Exception as e:  # the FDA site sometimes refuses automated requests
        notes.append(f"FDA collection failed ({type(e).__name__}: {e}); continuing with existing letters")
    try:
        added, _ = upsert_documents(config.DOCUMENTS, collect_local.collect())
        notes.append(f"saved notices: {added} new")
    except Exception as e:
        notes.append(f"saved notices failed ({type(e).__name__}: {e})")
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
    p.add_argument("--reuse-run", type=Path, default=None,
                   help="use an existing extraction run (e.g. the Qwen run from Colab) and skip reading "
                        "new documents; useful on a laptop that cannot run the extraction model quickly")
    args = p.parse_args(argv)
    config.ensure_dirs()

    llm = LLM(args.provider, args.model)
    month = forecast_month()
    steps = (["collect"] if args.collect else []) + (["extract"] if not args.reuse_run else []) + ["link", "assess", "history"]
    status = Status(steps, {"provider": args.provider, "model": llm.model, "prompt": args.prompt, "forecast_month": month,
                            "extraction": str(args.reuse_run.name) if args.reuse_run else "new"})
    current = None
    try:
        if args.collect:
            current = "collect"
            status.step(current, "running")
            status.step(current, "done", collect_new())

        if args.reuse_run:
            run = args.reuse_run
            print(f"Reusing extraction run {run} (new documents are not read in this mode)")
        else:
            current = "extract"
            status.step(current, "running", "reading new documents")
            run = extract.run_path(args.prompt, llm)
            before = len(extract.already_done(run))
            extract.main(["--provider", args.provider, "--prompt", args.prompt] + (["--model", args.model] if args.model else []))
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
        out = assess.run_assessment(run, llm, [month], args.lookback, out_path=live_path(llm))
        with out.open(encoding="utf-8") as f:
            rated = list(csv.DictReader(f))
        high = sum(r["risk"] == "high" for r in rated)
        status.step(current, "done", f"{len(rated)} products rated for {month}, {high} high")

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
