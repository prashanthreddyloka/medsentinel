"""Backtest: would MedSentinel's monthly watchlists have warned about real price concessions?

For each forecast month M (evidence strictly before M), a product counts as:
    positive      it is on the concession list in M, M+1 or M+2 (the 3-month horizon)
    new positive  positive, and NOT on the list in any of the 3 months before M.
                  These are the shortages nobody could see from the concession list itself,
                  so they are where an early warning adds value.

Methods compared (all use exactly the same evidence and months):
    llm_high          LLM risk agent, products rated "high"
    llm_high_medium   LLM risk agent, products rated "high" or "medium"
    signal_rule       no agent: products with any evidence whose extraction says
                      supply_risk_signal = true or severity = high
    mention_rule      no agent: every product with any linked evidence
    persistence       no evidence: last month's concession list (the obvious baseline)

    python -m medsentinel.backtest --run outputs/extractions/<run>.jsonl --watchlist outputs/watchlists/<file>.csv

Writes outputs/backtest/<watchlist>__summary.csv, __by_month.csv and __episodes.csv.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from . import config
from .assess import default_months, evidence_by_product, load_extractions, load_links
from .months import add_months

def bt_dir() -> Path:
    """Resolved at call time, so tests and config changes take effect."""
    return config.OUTPUTS / "backtest"
METHODS = ["llm_high", "llm_high_medium", "signal_rule", "mention_rule", "persistence"]


def load_concessions() -> dict[str, set[str]]:
    by_month = defaultdict(set)
    with config.CONCESSIONS.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_month[row["month"]].add(row["drug"])
    return by_month


def load_watchlist(path: Path) -> dict[str, dict[str, str]]:
    """month -> {product: risk}"""
    out = defaultdict(dict)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["month"]][row["product"]] = row["risk"]
    return out


def flagged_sets(month, watch, ev, extractions, conc) -> dict[str, set[str]]:
    risks = watch.get(month, {})

    def risky(rows):
        for r in rows:
            ex = extractions.get(r["doc_id"], {})
            if ex.get("supply_risk_signal") is True or ex.get("severity") == "high":
                return True
        return False

    return {
        "llm_high": {p for p, r in risks.items() if r == "high"},
        "llm_high_medium": {p for p, r in risks.items() if r in ("high", "medium")},
        "signal_rule": {p for p, rows in ev.items() if risky(rows)},
        "mention_rule": set(ev),
        "persistence": set(conc.get(add_months(month, -1), set())),
    }


def backtest(run: Path, watchlist: Path, lookback: int = 6, horizon: int = 3):
    conc = load_concessions()
    universe = set().union(*conc.values())
    watch = load_watchlist(watchlist)
    links, extractions = load_links(run), load_extractions(run)
    # Every forecast month counts, including months with no evidence at all (where the
    # evidence-based methods flag nothing): dropping them would flatter those methods.
    months = sorted(set(default_months(run, horizon)) | set(watch))

    by_month, totals = [], {m: defaultdict(float) for m in METHODS}
    flagged_by_method_month = {m: {} for m in METHODS}
    for month in months:
        ev = evidence_by_product(links, month, lookback)
        outcome = set().union(*(conc.get(add_months(month, k), set()) for k in range(horizon)))
        prior = set().union(*(conc.get(add_months(month, -k), set()) for k in range(1, 4)))
        new = outcome - prior
        eligible_new = universe - prior
        sets = flagged_sets(month, watch, ev, extractions, conc)
        for method, flagged in sets.items():
            flagged_by_method_month[method][month] = flagged
            t = totals[method]
            not_prior = flagged - prior
            row = {
                "month": month, "method": method,
                "flagged": len(flagged),
                "hits_any": len(flagged & outcome),
                "flagged_not_prior": len(not_prior),
                "hits_new": len(not_prior & new),
                "new_total": len(new),
                "outcome_total": len(outcome),
                "eligible_new": len(eligible_new),
            }
            by_month.append(row)
            for k in ("flagged", "hits_any", "flagged_not_prior", "hits_new", "new_total", "outcome_total", "eligible_new"):
                t[k] += row[k]
            t["universe"] += len(universe)
            t["months"] += 1

    def div(a, b):
        return round(a / b, 4) if b else None

    summary = []
    for method in METHODS:
        t = totals[method]
        base_any = div(t["outcome_total"], t["universe"])
        base_new = div(t["new_total"], t["eligible_new"])
        p_any = div(t["hits_any"], t["flagged"])
        p_new = div(t["hits_new"], t["flagged_not_prior"])
        summary.append({
            "method": method,
            "months": int(t["months"]),
            "flagged_per_month": round(t["flagged"] / t["months"], 1) if t["months"] else 0,
            "precision_any": p_any,
            "base_rate_any": base_any,
            "lift_any": round(p_any / base_any, 2) if p_any is not None and base_any else None,
            "precision_new": p_new,
            "base_rate_new": base_new,
            "lift_new": round(p_new / base_new, 2) if p_new is not None and base_new else None,
            "new_caught": int(t["hits_new"]),
            "new_total": int(t["new_total"]),
            "recall_new": div(t["hits_new"], t["new_total"]),
        })

    # Episodes: each time a product goes onto the list after 3 months off it.
    episodes = []
    first, last = (months[0], add_months(months[-1], horizon - 1)) if months else ("", "")
    for p in sorted(universe):
        for s in sorted(m for m in conc if first <= m <= last and p in conc[m]):
            if any(p in conc.get(add_months(s, -k), set()) for k in range(1, 4)):
                continue
            row = {"product": p, "concession_month": s}
            for method in METHODS:
                lead = None
                for k in range(horizon - 1, -1, -1):  # earliest warning first
                    t_month = add_months(s, -k)
                    if p in flagged_by_method_month[method].get(t_month, set()):
                        lead = k
                        break
                row[f"{method}_lead_months"] = "" if lead is None else lead
            episodes.append(row)
    for srow in summary:
        leads = [e[f"{srow['method']}_lead_months"] for e in episodes if e[f"{srow['method']}_lead_months"] != ""]
        srow["episodes_warned"] = len(leads)
        srow["episodes_total"] = len(episodes)
        srow["mean_lead_months"] = round(sum(leads) / len(leads), 2) if leads else None
    return summary, by_month, episodes


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--watchlist", type=Path, required=True)
    p.add_argument("--lookback", type=int, default=6)
    p.add_argument("--horizon", type=int, default=3)
    args = p.parse_args(argv)

    summary, by_month, episodes = backtest(args.run, args.watchlist, args.lookback, args.horizon)
    bt_dir().mkdir(parents=True, exist_ok=True)
    stem = args.watchlist.stem
    write_csv(bt_dir() / f"{stem}__summary.csv", summary)
    write_csv(bt_dir() / f"{stem}__by_month.csv", by_month)
    write_csv(bt_dir() / f"{stem}__episodes.csv", episodes)

    keys = ["flagged_per_month", "precision_any", "lift_any", "precision_new", "lift_new",
            "new_caught", "recall_new", "episodes_warned", "mean_lead_months"]
    print(f"Backtest of {stem} ({summary[0]['months'] if summary else 0} months) -> {bt_dir()}\n")
    print("method".ljust(16), *[k[:14].rjust(14) for k in keys])
    for s in summary:
        print(s["method"].ljust(16), *[str(s[k]).rjust(14) for k in keys])


if __name__ == "__main__":
    main()
