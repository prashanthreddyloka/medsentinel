"""Stage 3: link extracted ingredients to UK medicines.

The UK product list is every product that has ever appeared in the price concession archive
(data/processed/concessions.csv). Those are the products the backtest can check, so linking
to anything else would add nothing measurable.

Matching is done in two passes:
  1. rule  - the ingredient's words appear as whole words in the product name, after removing
             salt and hydrate words ("lincomycin hydrochloride" -> "lincomycin") and mapping a
             few US names to UK names ("acetaminophen" -> "paracetamol").
  2. llm   - optional (--llm). For ingredients with no rule match, the LLM picks the matching
             products from a short candidate list, or none.

    python -m medsentinel.link --run outputs/extractions/few_shot__local-qwen2.5_7b.jsonl
    python -m medsentinel.link --run ... --llm --provider local --model qwen2.5:7b

Writes outputs/linking/<run>.csv: doc_id, date, source, ingredient, product, method.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from . import config
from .documents import read_documents

def link_dir() -> Path:
    """Resolved at call time, so tests and config changes take effect."""
    return config.OUTPUTS / "linking"

SALT_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride", "sodium", "potassium", "calcium", "magnesium",
    "maleate", "besilate", "besylate", "mesilate", "mesylate", "fumarate", "succinate", "tartrate",
    "citrate", "phosphate", "sulfate", "sulphate", "acetate", "bromide", "hydrobromide", "nitrate",
    "dihydrate", "monohydrate", "trihydrate", "hemihydrate", "anhydrous", "hyclate", "trometamol",
    "dipropionate", "propionate", "valerate", "furoate", "disodium", "pamoate", "embonate", "base",
    "usp", "bp", "ep", "api", "micronised", "micronized", "sterile",
}
ANION_WORDS = {"chloride", "iodide", "fluoride", "carbonate", "bicarbonate", "oxide", "hydroxide",
               "lactate", "gluconate", "salicylate", "subsalicylate", "subnitrate"}
US_TO_UK = {
    "acetaminophen": "paracetamol", "albuterol": "salbutamol", "glyburide": "glibenclamide",
    "epinephrine": "adrenaline", "norepinephrine": "noradrenaline", "cyclosporine": "ciclosporin",
    "cephalexin": "cefalexin", "cefuroxime axetil": "cefuroxime", "divalproex": "valproate",
    "valproic acid": "valproate", "levothyroxine sodium": "levothyroxine", "meperidine": "pethidine",
    "isoproterenol": "isoprenaline", "rifampin": "rifampicin", "furosemide": "furosemide",
    "lidocaine": "lidocaine", "estradiol": "estradiol", "simethicone": "simeticone",
}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def core_ingredient(name: str) -> list[str]:
    """'Lincomycin Hydrochloride USP' -> ['lincomycin']. Keeps the name if nothing is left."""
    text = " ".join(words(name))
    for us, uk in US_TO_UK.items():
        text = re.sub(rf"\b{us}\b", uk, text)
    # Drop salts, and strengths such as "50mg" or "0" (any word starting with a digit).
    w = [t for t in text.split() if t not in SALT_WORDS and not t[0].isdigit() and t not in {"mg", "ml", "mcg"}]
    # "sodium chloride" must not shrink to "chloride" (which would match "trospium chloride").
    if not w or (len(w) == 1 and w[0] in ANION_WORDS):
        return text.split()
    return w


def load_products(path: Path | None = None) -> list[str]:
    path = path or config.CONCESSIONS
    with path.open(encoding="utf-8") as f:
        return sorted({row["drug"] for row in csv.DictReader(f)})


def rule_match(ingredient: str, products: list[str], product_words: dict[str, set[str]]) -> list[str]:
    core = core_ingredient(ingredient)
    if not core or all(len(t) < 4 for t in core):
        return []  # too short to match safely (e.g. "tp", "102")
    return [p for p in products if all(t in product_words[p] for t in core)]


def candidates_for(ingredient: str, products: list[str], limit: int = 25) -> list[str]:
    """Products sharing a 5-letter word start with the ingredient: the shortlist the LLM picks from."""
    stems = {t[:5] for t in core_ingredient(ingredient) if len(t) >= 5}
    found = [p for p in products if any(w[:5] in stems for w in words(p))]
    return found[:limit]


LLM_SYSTEM = ("You match pharmaceutical ingredient names to UK medicine product names. "
              "Reply with one JSON object and nothing else.")


def llm_match(llm, ingredient: str, candidates: list[str]) -> list[str]:
    from .llm import parse_json

    listing = "\n".join(f"{i}. {p}" for i, p in enumerate(candidates, start=1))
    user = (f'Ingredient: "{ingredient}"\n\nUK products:\n{listing}\n\n'
            'Which products contain this ingredient as an active ingredient? '
            'Return {"matches": [numbers]} using the numbers above, or {"matches": []} if none.')
    obj = parse_json(llm.chat(LLM_SYSTEM, user).text) or {}
    picked = []
    for n in obj.get("matches", []) or []:
        try:
            i = int(n)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(candidates):
            picked.append(candidates[i - 1])
    return picked


def load_extractions(run: Path) -> dict[str, dict]:
    out = {}
    with run.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["doc_id"]] = rec.get("extraction") or {}
    return out


def link(run: Path, llm=None) -> list[dict]:
    products = load_products()
    product_words = {p: set(words(p)) for p in products}
    docs = {d.doc_id: d for d in read_documents(config.DOCUMENTS)}
    rows, cache = [], {}
    for doc_id, ex in load_extractions(run).items():
        doc = docs.get(doc_id)
        if doc is None:
            continue
        for ingredient in ex.get("ingredients", []) or []:
            key = ingredient.lower().strip()
            if key not in cache:
                matched, method = rule_match(ingredient, products, product_words), "rule"
                if not matched and llm is not None:
                    cands = candidates_for(ingredient, products)
                    matched, method = (llm_match(llm, ingredient, cands), "llm") if cands else ([], "llm")
                cache[key] = (matched, method)
            matched, method = cache[key]
            for product in matched:
                rows.append({"doc_id": doc_id, "date": doc.date, "source": doc.source,
                             "ingredient": ingredient, "product": product, "method": method})
    return rows


def link_path(run: Path) -> Path:
    return link_dir() / f"{run.stem}.csv"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="an extraction run (.jsonl)")
    p.add_argument("--llm", action="store_true", help="use the LLM for ingredients the rules can't match")
    p.add_argument("--provider", default="local")
    p.add_argument("--model", default=None)
    args = p.parse_args(argv)

    llm = None
    if args.llm:
        from .llm import LLM

        llm = LLM(args.provider, args.model)
    rows = link(args.run, llm)
    link_dir().mkdir(parents=True, exist_ok=True)
    out = link_path(args.run)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "date", "source", "ingredient", "product", "method"])
        w.writeheader()
        w.writerows(rows)
    ex = load_extractions(args.run)
    with_ingr = sum(1 for e in ex.values() if e.get("ingredients"))
    linked_docs = len({r["doc_id"] for r in rows})
    print(f"{len(ex)} documents, {with_ingr} with ingredients, {linked_docs} linked to "
          f"{len({r['product'] for r in rows})} UK products ({len(rows)} links) -> {out}")


if __name__ == "__main__":
    main()
