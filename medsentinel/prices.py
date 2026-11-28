"""Price signals for watched products: concession history and estimated NHS cost impact.

    python -m medsentinel.prices

For every product on any watchlist it writes data/processed/price_impact.csv with:

  concession history (from the CPE archive, no network needed)
    months_on_concession_24m   how many of the last 24 months it had a price concession
    last_concession_month / last_concession_price_gbp / pack_size

  cost impact (from the NHS Business Services Authority English Prescribing Dataset)
    epd_month                  latest month of national prescribing data used
    monthly_quantity           units dispensed in England that month (tablets, capsules, ml ...)
    normal_unit_price_gbp      cost per unit in the latest month WITHOUT a concession
    concession_unit_price_gbp  last concession price per unit
    est_extra_cost_per_month_gbp
        = (concession unit price - normal unit price) x monthly quantity
        The NHS's likely extra spend per month if a concession at the last concession price
        were granted again. An estimate, not a forecast of the price.

The prescribing data is public and queried through the NHSBSA open data API (no key needed).
If it cannot be reached, the history columns are still written.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict

from . import config
from .months import add_months

EPD_API = "https://opendata.nhsbsa.net/api/3/action"
EPD_PACKAGES = [("english-prescribing-dataset-epd-with-snomed-code", "BNF_PRESENTATION_NAME"),
                ("english-prescribing-data-epd", "BNF_DESCRIPTION")]


def price_path():
    return config.PROCESSED / "price_impact.csv"


def load_concessions() -> dict[str, dict[str, tuple[float, str]]]:
    """product -> {month: (price_gbp, pack_size)}"""
    out = defaultdict(dict)
    with config.CONCESSIONS.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["drug"]][r["month"]] = (float(r["price_gbp"]), r["pack_size"])
    return out


def pack_units(pack: str) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(pack or ""))
    return float(m.group(1)) if m and float(m.group(1)) > 0 else None


def history(product: str, conc: dict, as_of: str) -> dict:
    months = conc.get(product, {})
    window = {add_months(as_of, -k) for k in range(24)}
    last = max(months) if months else ""
    price, pack = months.get(last, (None, ""))
    return {"months_on_concession_24m": sum(m in window for m in months),
            "last_concession_month": last, "last_concession_price_gbp": price, "pack_size": pack}


# ----------------------------------------------------------------------------------------
# NHSBSA English Prescribing Dataset
# ----------------------------------------------------------------------------------------

def epd_resources(s) -> list[tuple[str, str, str]]:
    """[(resource name, month 'YYYY-MM', product column)], newest first."""
    from .web import get_json

    found = []
    for package, column in EPD_PACKAGES:
        try:
            data = get_json(s, f"{EPD_API}/package_show", {"id": package})
        except Exception as e:
            print(f"  EPD package {package} unavailable: {e}")
            continue
        for r in (data.get("result") or {}).get("resources", []):
            m = re.search(r"(\d{4})(\d{2})$", r.get("name", ""))
            if m:
                found.append((r["name"], f"{m.group(1)}-{m.group(2)}", column))
    best = {}
    for name, month, column in found:  # prefer the SNOMED package when both have a month
        best.setdefault(month, (name, month, column))
    return [best[m] for m in sorted(best, reverse=True)]


def epd_month_totals(s, resource: str, column: str, products: list[str]) -> dict[str, tuple[float, float]]:
    """product -> (total quantity, total NIC) nationally for one month."""
    from .web import get_json

    out = {}
    for i in range(0, len(products), 40):
        chunk = products[i:i + 40]
        names = ",".join("'" + p.replace("'", "''") + "'" for p in chunk)
        sql = (f"SELECT {column} AS product, SUM(TOTAL_QUANTITY) AS qty, SUM(NIC) AS nic "
               f"FROM `{resource}` WHERE {column} IN ({names}) GROUP BY {column}")
        data = get_json(s, f"{EPD_API}/datastore_search_sql", {"resource_id": resource, "sql": sql}, pause=0.5)
        records = ((data.get("result") or {}).get("result") or {}).get("records", [])
        for r in records:
            out[r["product"]] = (float(r["qty"] or 0), float(r["nic"] or 0))
    return out


def cost_impact(products: list[str], conc: dict, months_back: int = 4) -> dict[str, dict]:
    from .web import session

    s = session()
    resources = epd_resources(s)[:months_back]
    if not resources:
        return {}
    latest_name, latest_month, latest_col = resources[0]
    totals = {month: epd_month_totals(s, name, col, products) for name, month, col in resources}
    print(f"  EPD months used: {', '.join(m for _, m, _ in resources)}")
    out = {}
    for p in products:
        qty = totals[latest_month].get(p, (0.0, 0.0))[0]
        normal = None
        for _, month, _ in resources:  # latest month in which the product had no concession
            q, nic = totals[month].get(p, (0.0, 0.0))
            if q > 0 and month not in conc.get(p, {}):
                normal = nic / q
                break
        out[p] = {"epd_month": latest_month, "monthly_quantity": round(qty), "normal_unit_price_gbp":
                  round(normal, 4) if normal is not None else None}
    return out


def watched_products() -> list[str]:
    products = set()
    for f in (config.OUTPUTS / "watchlists").glob("*.csv"):
        with f.open(encoding="utf-8") as fh:
            products |= {r["product"] for r in csv.DictReader(fh) if r.get("product")}
    return sorted(products)


def build(as_of: str | None = None, online: bool = True) -> list[dict]:
    conc = load_concessions()
    as_of = as_of or max(m for months in conc.values() for m in months)
    products = watched_products()
    impact = {}
    if online and products:
        try:
            impact = cost_impact(products, conc)
        except Exception as e:
            print(f"  cost impact skipped ({type(e).__name__}: {e}); history columns still written")
    rows = []
    for p in products:
        row = {"product": p, **history(p, conc, as_of), **impact.get(p, {})}
        units = pack_units(row["pack_size"])
        price = row["last_concession_price_gbp"]
        normal = row.get("normal_unit_price_gbp")
        row["concession_unit_price_gbp"] = round(price / units, 4) if price and units else None
        if row["concession_unit_price_gbp"] is not None and normal is not None and row.get("monthly_quantity"):
            extra = (row["concession_unit_price_gbp"] - normal) * row["monthly_quantity"]
            row["est_extra_cost_per_month_gbp"] = round(max(extra, 0.0))
        else:
            row["est_extra_cost_per_month_gbp"] = None
        rows.append(row)
    return rows


FIELDS = ["product", "months_on_concession_24m", "last_concession_month", "last_concession_price_gbp",
          "pack_size", "epd_month", "monthly_quantity", "normal_unit_price_gbp", "concession_unit_price_gbp",
          "est_extra_cost_per_month_gbp"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offline", action="store_true", help="history only, no prescribing data")
    args = p.parse_args(argv)
    config.ensure_dirs()
    rows = build(online=not args.offline)
    with price_path().open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k) for k in FIELDS} for r in rows)
    costed = sum(r["est_extra_cost_per_month_gbp"] is not None for r in rows)
    print(f"Price signals for {len(rows)} products ({costed} with a cost estimate) -> {price_path()}")


if __name__ == "__main__":
    main()
