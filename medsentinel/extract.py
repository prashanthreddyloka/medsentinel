"""Stage 2: LLM extraction. Turns each document into one structured JSON record.

Examples:
    # test the pipeline without any model
    python -m medsentinel.extract --provider mock --labelled-only

    # a local model on the labelling set, both prompt variants
    python -m medsentinel.extract --provider local --prompt zero_shot --labelled-only
    python -m medsentinel.extract --provider local --prompt few_shot --labelled-only

    # a model served over HTTPS
    python -m medsentinel.extract --provider hosted --prompt zero_shot --labelled-only

Each run writes outputs/extractions/<prompt>__<provider>-<model>.jsonl, one line per document.
A run that stops halfway can be restarted: documents already done are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from . import config, prompts
from .documents import read_documents
from .llm import LLM, PROVIDERS, parse_json
from .schema import validate


def run_path(variant: str, llm: LLM) -> Path:
    return config.EXTRACTIONS / f"{variant}__{llm.name}.jsonl"


def labelled_ids() -> set[str]:
    if not config.LABEL_SHEET.exists():
        raise SystemExit(f"{config.LABEL_SHEET} not found. Run `python -m medsentinel.labelling` first.")
    with config.LABEL_SHEET.open(encoding="utf-8-sig", newline="") as f:
        return {row["doc_id"] for row in csv.DictReader(f)}


def already_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["doc_id"] for line in f if line.strip()}


def extract_one(llm: LLM, doc, variant: str) -> dict:
    system, user = prompts.build(doc, variant)
    reply = llm.chat(system, user)
    obj, attempts = parse_json(reply.text), 1
    raw = reply.text
    if obj is None:  # one retry with a firm reminder; count it, it's part of the results
        reply2 = llm.chat(system, user + prompts.RETRY_NUDGE)
        raw += "\n---RETRY---\n" + reply2.text
        obj, attempts = parse_json(reply2.text), 2
        reply.latency_s += reply2.latency_s
    clean, problems = validate(obj) if obj is not None else ({}, ["no valid JSON"])
    return {
        "doc_id": doc.doc_id,
        "provider": llm.provider,
        "model": llm.model,
        "prompt": variant,
        "json_ok": obj is not None,
        "attempts": attempts,
        "schema_problems": problems,
        "extraction": clean,
        "raw": raw,
        "latency_s": reply.latency_s,
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "doc_chars_sent": len(prompts.document_excerpt(doc.text)),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", default="local", choices=PROVIDERS)
    p.add_argument("--model", default=None, help="model identifier (defaults to MEDSENTINEL_MODEL)")
    p.add_argument("--prompt", default="zero_shot", choices=prompts.VARIANTS)
    p.add_argument("--labelled-only", action="store_true", help="only the documents in labels.csv")
    p.add_argument("--limit", type=int, default=None, help="stop after N documents (for a quick try)")
    args = p.parse_args(argv)
    config.ensure_dirs()

    docs = read_documents(config.DOCUMENTS)
    if args.labelled_only:
        wanted = labelled_ids()
        docs = [d for d in docs if d.doc_id in wanted]
    try:
        llm = LLM(args.provider, args.model)
    except ValueError as error:
        p.error(str(error))
    out = run_path(args.prompt, llm)
    done = already_done(out)
    todo = [d for d in docs if d.doc_id not in done][: args.limit]
    print(f"{llm.name} / {args.prompt}: {len(todo)} to do, {len(done)} already done -> {out}")

    with out.open("a", encoding="utf-8") as f:
        for i, doc in enumerate(todo, start=1):
            try:
                rec = extract_one(llm, doc, args.prompt)
            except Exception as e:  # network or model error: log it and carry on
                print(f"  [{i}/{len(todo)}] ERROR {doc.doc_id}: {e}")
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            flag = "ok" if rec["json_ok"] and not rec["schema_problems"] else f"issues: {rec['schema_problems']}"
            print(f"  [{i}/{len(todo)}] {doc.doc_id} {rec['latency_s']}s {flag}")


if __name__ == "__main__":
    main()
