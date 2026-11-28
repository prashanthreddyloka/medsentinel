"""Normalise the Community Pharmacy England (CPE) price concession archive.

This is MedSentinel's ground truth: if a medicine is on the concession list in a month,
pharmacies could not buy it at the normal NHS price, a sign of supply stress.

Download the "Price concession archive spreadsheet" from the CPE price concessions archive
page, save it in data/raw/concessions/, then run:

    python -m medsentinel.collect_concessions data/raw/concessions/<file>.xlsx

Output: data/processed/concessions.csv with columns month (YYYY-MM), drug, pack_size, price_gbp.

The spreadsheet layout has changed over the years, so the reader copes with three layouts:
  1. a Month (or Date) column next to Drug / Pack size / Price
  2. one sheet per month, with the month as the sheet name
  3. one long sheet where a row holding just a month name starts each month's block
Check the printed summary (concessions per month) against the CPE dashboard to confirm.
"""

from __future__ import annotations

import argparse
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from . import config

MONTH_FORMATS = ("%B %Y", "%b %Y", "%B-%Y", "%b-%Y", "%b-%y", "%B %y", "%Y-%m", "%m/%Y")


def parse_month(value) -> str | None:
    """'November 2026', 'Nov-26', a datetime ... -> '2026-11'. None if it isn't a month."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return pd.Timestamp(value).strftime("%Y-%m")
    text = re.sub(r"\s+", " ", str(value)).strip()
    text = re.sub(r"(?i)^(price concessions?|concessions?)\s*[-:]?\s*", "", text)
    for fmt in MONTH_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m")
        except ValueError:
            pass
    return None


def parse_price(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"(\d+(?:,\d{3})*(?:\.\d+)?)", str(value))
    return float(m.group(1).replace(",", "")) if m else None


def _find_header(rows: list[list]) -> tuple[int, dict] | None:
    """Return (row index, {role: column index}) for the first row that looks like a header."""
    for i, row in enumerate(rows[:50]):
        cols = {}
        for j, cell in enumerate(row):
            t = str(cell).strip().lower() if cell is not None else ""
            if not t or t == "nan":
                continue
            if "drug" in t or "medicine" in t or "product" in t:
                cols.setdefault("drug", j)
            elif "pack" in t:
                cols.setdefault("pack_size", j)
            elif "price" in t or "concession" in t:
                cols.setdefault("price", j)
            elif "month" in t or t == "date":
                cols.setdefault("month", j)
        if "drug" in cols and "price" in cols:
            return i, cols
    return None


def read_sheet(rows: list[list], sheet_name: str) -> list[dict]:
    found = _find_header(rows)
    if not found:
        return []
    start, cols = found
    sheet_month = parse_month(sheet_name)
    current_month = sheet_month
    out = []
    for row in rows[start + 1:]:
        get = lambda role: row[cols[role]] if role in cols and cols[role] < len(row) else None
        drug, price = get("drug"), parse_price(get("price"))
        first = next((c for c in row if c is not None and str(c).strip() not in ("", "nan")), None)

        # Layout 3: a row that is only a month name starts a new block.
        if price is None and first is not None and parse_month(first):
            current_month = parse_month(first)
            continue
        if drug is None or str(drug).strip() in ("", "nan") or price is None:
            continue
        month = parse_month(get("month")) if "month" in cols else current_month
        if not month:
            continue
        pack = get("pack_size")
        out.append({
            "month": month,
            "drug": re.sub(r"\s+", " ", str(drug)).strip(),
            "pack_size": "" if pack is None or str(pack) == "nan" else str(pack).strip().removesuffix(".0"),
            "price_gbp": round(price, 2),
        })
    return out


def normalise(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        sheets = {"csv": pd.read_csv(path, header=None, dtype=object)}
    else:
        sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    records = []
    for name, df in sheets.items():
        rows = df.where(pd.notna(df), None).values.tolist()
        got = read_sheet(rows, str(name))
        print(f"  sheet '{name}': {len(got)} concessions")
        records.extend(got)
    out = pd.DataFrame(records, columns=["month", "drug", "pack_size", "price_gbp"])
    return out.drop_duplicates().sort_values(["month", "drug"]).reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spreadsheet", type=Path, help="the CPE archive file (.xlsx or .csv)")
    args = p.parse_args(argv)
    config.ensure_dirs()

    df = normalise(args.spreadsheet)
    if df.empty:
        raise SystemExit("No concessions found. Open the file and check the header row has "
                         "'Drug' and 'Price' columns; adjust _find_header if the names differ.")
    df.to_csv(config.CONCESSIONS, index=False)
    per_month = df.groupby("month").size()
    print(f"\nSaved {len(df):,} concessions across {len(per_month)} months -> {config.CONCESSIONS}")
    print("Last 12 months (compare with the CPE dashboard):")
    print(per_month.tail(12).to_string())


if __name__ == "__main__":
    main()
