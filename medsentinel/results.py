"""Turn the outputs into report-ready tables (Markdown + CSV) and charts (PNG).

    python -m medsentinel.results

Reads whatever exists in outputs/ and writes outputs/results/:
    table1_corpus.md              documents per source, date range
    table2_extraction.md          extraction scores per run (from outputs/scores/summary.csv)
    table3_backtest.md            backtest per watchlist and method
    examples_watchlist.md         the latest month's high-risk products with reasons and sources
    fig1_concessions_per_month.png
    fig2_extraction_scores.png
    fig3_backtest_lift.png
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import config
from .documents import read_documents

def res_dir() -> Path:
    """Resolved at call time, so tests and config changes take effect."""
    return config.OUTPUTS / "results"

# Reference palette (dataviz skill): categorical slots in fixed order, recessive ink and grid.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def short_name(run: str) -> str:
    """'few_shot__local-qwen2.5_7b__local-qwen2.5_7b' -> 'few-shot, qwen2.5_7b'."""
    parts = run.split("__")
    prompt = parts[0].replace("_", "-")
    model = parts[1].replace("local-", "").replace("hosted-", "") if len(parts) > 1 else ""
    if prompt == "oracle":
        return "hand labels (oracle)"
    return f"{prompt}, {model}" if model else prompt


def read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def md_table(rows: list[dict], cols: list[str], headers: list[str] | None = None) -> str:
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) in (None, "None") else str(r.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _style(ax, title: str, subtitle: str = ""):
    import matplotlib.pyplot as plt  # noqa: F401

    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------------------

def corpus_table() -> str:
    docs = read_documents(config.DOCUMENTS)
    by = defaultdict(list)
    for d in docs:
        by[d.source].append(d)
    rows = []
    for s, ds in sorted(by.items(), key=lambda kv: -len(kv[1])):
        dates = sorted(d.date for d in ds if d.date)
        lens = sorted(len(d.text) for d in ds)
        rows.append({"source": s, "documents": len(ds), "from": dates[0] if dates else "",
                     "to": dates[-1] if dates else "", "median_chars": lens[len(lens) // 2]})
    rows.append({"source": "**total**", "documents": len(docs)})
    return md_table(rows, ["source", "documents", "from", "to", "median_chars"],
                    ["Source", "Documents", "From", "To", "Median length (chars)"])


def fig_concessions():
    import matplotlib.pyplot as plt

    per_month = Counter(r["month"] for r in read_csv(config.CONCESSIONS))
    if not per_month:
        return None
    months = sorted(per_month)
    values = [per_month[m] for m in months]
    peak = max(range(len(values)), key=values.__getitem__)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    ax.plot(range(len(months)), values, color=SERIES[0], linewidth=2)
    ax.plot([peak], [values[peak]], "o", color=SERIES[0], markersize=6, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"{values[peak]} ({months[peak]})", (peak, values[peak]), textcoords="offset points",
                xytext=(-8, 6), ha="right", fontsize=9, color=INK)
    ticks = [i for i, m in enumerate(months) if m.endswith("-01")]
    ax.set_xticks(ticks, [months[i][:4] for i in ticks])
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("Concessions granted", fontsize=9, color=INK_2)
    _style(ax, "NHS price concessions per month more than doubled in 2026",
           f"Community Pharmacy England archive, {months[0]} to {months[-1]}")
    fig.tight_layout()
    path = res_dir() / "fig1_concessions_per_month.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


EXTRACTION_METRICS = [("json_valid", "Valid JSON"), ("company_acc", "Company"), ("country_acc", "Country"),
                      ("ingr_f1", "Ingredients F1 (strict)"),
                      ("ingr_f1_lenient", "Ingredients F1 (lenient)"), ("problem_acc", "Problem type"),
                      ("severity_acc", "Severity"), ("signal_recall", "Supply-signal recall"),
                      ("grounded", "Quote grounded")]


def extraction_table_and_fig():
    import matplotlib.pyplot as plt
    import numpy as np

    rows = read_csv(config.SCORES / "summary.csv")
    if not rows:
        return "", None
    table = md_table(rows, ["run"] + [k for k, _ in EXTRACTION_METRICS] + ["latency_s", "tokens"],
                     ["Run"] + [n for _, n in EXTRACTION_METRICS] + ["Seconds/doc", "Tokens/doc"])
    runs = rows[:4]  # at most four series: the palette's validated adjacent set
    y = np.arange(len(EXTRACTION_METRICS))
    h = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(EXTRACTION_METRICS) + 1.4), dpi=200)
    for i, r in enumerate(runs):
        vals = [float(r[k]) if r.get(k) not in ("", None, "None") else 0 for k, _ in EXTRACTION_METRICS]
        bars = ax.barh(y + (i - (len(runs) - 1) / 2) * h, vals, height=h * 0.9, color=SERIES[i],
                       label=short_name(r["run"]), edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center",
                    fontsize=7, color=INK_2)
    ax.set_yticks(y, [n for _, n in EXTRACTION_METRICS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=2, fontsize=8, frameon=False)
    _style(ax, "Extraction accuracy against 100 hand-labelled documents", "Share correct (higher is better)")
    fig.tight_layout()
    path = res_dir() / "fig2_extraction_scores.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return table, path


METHOD_NAMES = {"llm_high": "LLM agent: high", "llm_high_medium": "LLM agent: high + medium",
                "signal_rule": "Rule: supply signal", "mention_rule": "Rule: any mention",
                "persistence": "Last month's list"}


def backtest_table_and_fig():
    import matplotlib.pyplot as plt
    import numpy as np

    files = sorted((config.OUTPUTS / "backtest").glob("*__summary.csv"))
    if not files:
        return "", None
    parts, series = [], []
    for f in files:
        rows = read_csv(f)
        name = f.name.replace("__summary.csv", "")
        for r in rows:
            r["method"] = METHOD_NAMES.get(r["method"], r["method"])
        parts.append(f"**{name}**\n\n" + md_table(
            rows, ["method", "flagged_per_month", "precision_any", "lift_any", "precision_new", "lift_new",
                   "new_caught", "new_total", "episodes_warned", "mean_lead_months"],
            ["Method", "Flagged/month", "Precision (any)", "Lift (any)", "Precision (new)", "Lift (new)",
             "New caught", "New total", "Episodes warned", "Mean lead (months)"]))
        series.append((name, rows))

    methods = list(METHOD_NAMES.values())
    y = np.arange(len(methods))
    shown = series[:4]
    h = 0.8 / len(shown)
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.6 * len(methods) + 1.9), dpi=200, sharey=True)
    panels = [("lift_any", "Any concession in the next 3 months"),
              ("lift_new", "NEW concessions only")]
    for ax, (key, panel_title) in zip(axes, panels):
        top = 0.0
        for i, (name, rows) in enumerate(shown):
            lift = {r["method"]: float(r[key]) if r.get(key) not in ("", None, "None") else None for r in rows}
            raw = [lift.get(m) for m in methods]
            vals = [v or 0 for v in raw]
            top = max([top] + vals)
            bars = ax.barh(y + (i - (len(shown) - 1) / 2) * h, vals, height=h * 0.9, color=SERIES[i],
                           label=short_name(name), edgecolor="white", linewidth=1)
            for b, v in zip(bars, raw):
                ax.text(b.get_width() + 0.05, b.get_y() + b.get_height() / 2,
                        "n/a" if v is None else f"{v:.1f}x", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, max(1.3, top * 1.25))
        ax.axvline(1, color=INK_2, linewidth=1, linestyle="--")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(panel_title, loc="left", fontsize=9.5, color=INK, pad=6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, methods)
    axes[0].invert_yaxis()
    fig.suptitle("Lift over chance: precision divided by the base rate (dashed line = chance)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(shown), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    path = res_dir() / "fig3_backtest_lift.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return "\n".join(parts), path


def example_watchlist(n: int = 10) -> str:
    out = []
    for f in sorted((config.OUTPUTS / "watchlists").glob("*.csv")):
        rows = read_csv(f)
        if not rows:
            continue
        last = max(r["month"] for r in rows)
        top = [r for r in rows if r["month"] == last and r["risk"] == "high"][:n]
        out.append(f"### {f.stem}: forecast for {last}\n")
        if not top:
            out.append("No products rated high this month.\n")
            continue
        out.append(md_table(top, ["product", "risk", "reasons", "cited_doc_ids", "citations_valid", "newest_evidence"],
                            ["Product", "Risk", "Reasons", "Sources", "Citations valid", "Newest evidence"]))
        valid = [r for r in rows if r.get("cited_doc_ids")]
        share = sum(r["citations_valid"] == "True" for r in valid) / len(valid) if valid else 0
        out.append(f"\nCitation validity across all months: {share:.0%} of {len(valid)} assessments with citations.\n")
    return "\n".join(out)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    res_dir().mkdir(parents=True, exist_ok=True)
    written = []
    (res_dir() / "table1_corpus.md").write_text(corpus_table(), encoding="utf-8")
    written.append("table1_corpus.md")
    if fig_concessions():
        written.append("fig1_concessions_per_month.png")
    t2, f2 = extraction_table_and_fig()
    if t2:
        (res_dir() / "table2_extraction.md").write_text(t2, encoding="utf-8")
        written += ["table2_extraction.md", f2.name]
    t3, f3 = backtest_table_and_fig()
    if t3:
        (res_dir() / "table3_backtest.md").write_text(t3, encoding="utf-8")
        written += ["table3_backtest.md", f3.name]
    ex = example_watchlist()
    if ex:
        (res_dir() / "examples_watchlist.md").write_text(ex, encoding="utf-8")
        written.append("examples_watchlist.md")
    print(f"Results in {res_dir()}:")
    for w in written:
        print("  " + w)


if __name__ == "__main__":
    main()
