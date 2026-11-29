"""MedSentinel dashboard: see what the system is, what it found, and watch it run.

    streamlit run app.py

Opens in your browser at http://localhost:8501. It only reads files in data/ and outputs/,
except the "Run daily update" button, which starts `python -m medsentinel.daily`.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from medsentinel import config
from medsentinel.months import add_months

ROOT = Path(__file__).resolve().parent
OUT = config.OUTPUTS
LOG = OUT / "logs" / "daily.log"
STATUS = OUT / "logs" / "status.json"
# On Streamlit Cloud the app is read-only: the daily update runs in GitHub Actions instead,
# because the free cloud server is far too small for the AI model.
IS_CLOUD = os.environ.get("MEDSENTINEL_CLOUD") == "1" or Path("/mount/src").exists()
SCHEDULE = "every day at 06:17 UTC"
RISK_ORDER = {"high": 0, "medium": 1, "low": 2, "invalid": 3}
SOURCE_NAMES = {"fda_warning_letter": "FDA warning letter", "eu_gmp_noncompliance": "EU inspection failure",
                "uk_supply_notice": "UK supply notice", "fda_shortage": "FDA drug shortage",
                "fda_recall": "FDA drug recall", "uk_mhra_alert": "MHRA recall/alert",
                "ema_shortage": "EMA shortage", "cdsco_nsq": "India CDSCO failed batch"}
# How each source is collected and read; shown on the Sources & coverage tab.
SOURCE_INFO = {
    "fda_warning_letter": ("Automatic (fda.gov), daily", "Read by the LLM"),
    "fda_shortage": ("Automatic (openFDA API), daily", "Mapped by rules"),
    "fda_recall": ("Automatic (openFDA API), daily", "Mapped by rules"),
    "uk_mhra_alert": ("Automatic (GOV.UK API), daily", "Read by the LLM"),
    "ema_shortage": ("Automatic (EMA download), daily", "Mapped by rules"),
    "cdsco_nsq": ("Automatic when the site allows; or PDFs saved by hand", "Mapped by rules"),
    "eu_gmp_noncompliance": ("Saved by hand", "Read by the LLM"),
    "uk_supply_notice": ("Saved by hand", "Read by the LLM"),
}
NOT_COVERED = [
    ("China NMPA notices", "Published in Chinese only, with no data download."),
    ("Health Canada / Drug Shortages Canada", "The data API needs a registered login."),
    ("Australia TGA shortages", "Not added yet."),
    ("Trade and shipping disruptions", "No free, reliable data source."),
    ("Which factory supplies which UK product", "Not published anywhere; the main limit on linking."),
]
ACTIONS = {"high": "Check stock and line up alternatives", "medium": "Monitor",
           "low": "No action", "pending": "Awaiting rating", "invalid": "Check manually"}

st.set_page_config(page_title="MedSentinel", page_icon=":pill:", layout="wide")


# ----------------------------------------------------------------------------------------
# Loading (cached, and reloaded automatically when a file changes)
# ----------------------------------------------------------------------------------------

def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def file_key(path: Path) -> str:
    """Cache key for a data file: modification time plus size. (On Streamlit Cloud a git pull
    can leave the timestamp unchanged, so the size makes sure updated data is reloaded.)"""
    if not path.exists():
        return "missing"
    stat = path.stat()
    return f"{stat.st_mtime}-{stat.st_size}"


@st.cache_data(show_spinner=False)
def load_jsonl(path: str, _key: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@st.cache_data(show_spinner=False)
def load_csv(path: str, _key: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")


def documents() -> pd.DataFrame:
    rows = load_jsonl(str(config.DOCUMENTS), file_key(config.DOCUMENTS))
    df = pd.DataFrame([{k: d[k] for k in ("doc_id", "source", "title", "date", "url")} for d in rows])
    return df


def extraction_runs() -> list[Path]:
    runs = [p for p in config.EXTRACTIONS.glob("*.jsonl") if not p.name.startswith("oracle__")]
    # Prefer the best prompt (few-shot) and the most recently updated run.
    return sorted(runs, key=lambda p: ("few_shot" not in p.name, -mtime(p)))


def extractions(run: Path) -> dict[str, dict]:
    return {r["doc_id"]: r.get("extraction") or {} for r in load_jsonl(str(run), file_key(run))}


def watchlist_files() -> list[Path]:
    files = [p for p in (OUT / "watchlists").glob("*.csv") if p.name != "live_history.csv"]
    return sorted(files, key=lambda p: (not p.name.startswith("live__"), "oracle" in p.name, -mtime(p)))


def label_for(path: Path) -> str:
    if path.name.startswith("live__"):
        return f"Live (updated daily): {path.stem.removeprefix('live__')}"
    if path.name.startswith("oracle__"):
        return "Backtest with hand labels (oracle)"
    return f"Backtest: {path.stem.split('__')[0].replace('_', '-')}, {path.stem.split('__')[-1]}"


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%d %b %Y, %H:%M") if ts else "never"


# ----------------------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------------------

docs = documents()
runs = extraction_runs()
wl_files = watchlist_files()

st.title("MedSentinel")
st.caption("An LLM early-warning system for generic medicine shortages in England. "
           "It reads public regulatory documents and flags NHS medicines at risk of supply problems.")

latest_watch = load_csv(str(wl_files[0]), file_key(wl_files[0])) if wl_files else pd.DataFrame()
latest_month = latest_watch["month"].max() if len(latest_watch) else ""
current = latest_watch[latest_watch["month"] == latest_month] if len(latest_watch) else latest_watch
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Documents read", f"{len(docs):,}")
c2.metric("Newest document", docs["date"].max() if len(docs) else "none")
c3.metric(f"Products on watch ({latest_month or '-'})", len(current))
c4.metric("High-risk alerts", int((current["risk"] == "high").sum()) if len(current) else 0)
def last_update() -> str:
    try:
        state = json.loads(STATUS.read_text(encoding="utf-8"))
        if state.get("finished"):
            return datetime.fromisoformat(state["finished"]).strftime("%d %b %Y, %H:%M")
    except Exception:
        pass
    return fmt_time(max([mtime(p) for p in wl_files] + [0]))


c5.metric("Last pipeline update", last_update())

tab_about, tab_watch, tab_feed, tab_sources, tab_monitor, tab_results = st.tabs(
    ["What is this?", "Watchlist", "Evidence feed", "Sources & coverage", "Pipeline monitor", "Results"])


# ----------------------------------------------------------------------------------------
# 1. What is this?
# ----------------------------------------------------------------------------------------

with tab_about:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("The problem")
        st.markdown(
            "Pharmacies in England keep finding generic medicines they cannot buy at the normal NHS price. "
            "When that happens the NHS grants a **price concession**. Concessions more than doubled in 2026, "
            "and pharmacists usually only find out when an order fails.\n\n"
            "The warning signs often appear weeks earlier, in public documents: a factory abroad fails an "
            "inspection, a regulator issues a warning letter, a supplier discontinues a product. "
            "Nobody connects them to the medicines used in England.")
        st.subheader("What MedSentinel does")
        st.markdown(
            "1. **Collect** FDA warning letters, shortages and recalls; MHRA recalls; EMA shortages; India's "
            "failed-batch alerts; EU inspection failures and UK supply notices (Sources & coverage tab).\n"
            "2. **Extract.** A large language model reads each document and fills in a fixed form: "
            "company, country, medicine, problem, severity, supply risk, and an exact quote as evidence.\n"
            "3. **Link** each medicine to the UK products it is sold as (\"ramipril\" to \"Ramipril 10mg capsules\").\n"
            "4. **Assess.** The model rates each product's risk for the coming months as low, medium or high, "
            "using only documents published before the forecast date, and cites its sources.\n"
            "5. **Watchlist.** The high-risk products, with reasons, for a pharmacist to check.\n\n"
            "No model is trained: every AI step is an LLM following instructions (prompting).")
        st.subheader("Daily updates, monthly forecasts")
        st.markdown(
            "New documents can appear on any day, so the system can run **daily** (Pipeline monitor tab): "
            "it reads new documents and re-rates the risk at once. The forecast itself is **monthly**, because "
            "the NHS grants concessions per calendar month. That is what the predictions are checked against.")
        st.subheader("How we know if it works")
        st.markdown(
            "- **Extraction** is scored against 100 documents labelled by hand.\n"
            "- **Forecasts** are backtested: would the watchlist have flagged medicines that really did get "
            "price concessions in the next three months? It is compared with simple rules and with chance.\n"
            "- Every cited source is checked, so an alert can never rest on a document that does not exist.")
    with right:
        st.subheader("How it fits together")
        st.graphviz_chart("""
digraph {
  rankdir=TB; bgcolor="transparent";
  node [shape=box style="rounded" fontname="Helvetica" fontsize=11 margin="0.2,0.08"];
  edge [color="#666666" fontname="Helvetica" fontsize=9];
  docs [label="Public documents\\nFDA letters, EU reports,\\nUK supply notices"];
  extract [label="2. Extract (LLM)\\nstructured facts + quote"];
  link [label="3. Link\\nmedicine -> UK products"];
  assess [label="4. Assess (LLM)\\nlow / medium / high + sources"];
  watch [label="5. Monthly watchlist\\npharmacist checks alerts" style="rounded,bold" color="#257de0"];
  truth [label="NHS price concessions\\n(what really happened)" style="rounded,dashed"];
  docs -> extract -> link -> assess -> watch;
  watch -> truth [label=" backtest" style=dashed];
}
""")
        st.info("Every alert shows the documents it relied on. An alert is a prompt for a pharmacist "
                "to check supply, not an instruction to stockpile.")


# ----------------------------------------------------------------------------------------
# 2. Watchlist
# ----------------------------------------------------------------------------------------

with tab_watch:
    if not wl_files:
        st.warning("No watchlist yet. Run the pipeline (Pipeline monitor tab).")
    else:
        a, b, c = st.columns([3, 1, 2])
        chosen = a.selectbox("Watchlist", wl_files, format_func=label_for)
        wl = load_csv(str(chosen), file_key(chosen))
        months = sorted(wl["month"].unique(), reverse=True) if len(wl) else []
        month = b.selectbox("Forecast month", months)
        risks = c.multiselect("Risk", ["high", "medium", "low"], default=["high", "medium"])
        view = wl[(wl["month"] == month) & (wl["risk"].isin(risks))].copy()
        view["order"] = view["risk"].map(RISK_ORDER)
        view = view.sort_values(["order", "newest_evidence"], ascending=[True, False])
        st.caption(f"Forecast for {month} to {add_months(month, 2)}, using only documents dated before "
                   f"1 {pd.Timestamp(month + '-01'):%B %Y}. {len(view)} products shown.")
        price_file = config.PROCESSED / "price_impact.csv"
        price = load_csv(str(price_file), file_key(price_file))
        if len(price):
            view = view.merge(price, on="product", how="left")
        for col in ("months_on_concession_24m", "last_concession_month", "est_extra_cost_per_month_gbp"):
            if col not in view.columns:
                view[col] = ""
        view["action"] = view["risk"].map(ACTIONS).fillna("")
        view["extra_cost"] = pd.to_numeric(view["est_extra_cost_per_month_gbp"], errors="coerce")
        st.dataframe(view[["product", "risk", "action", "reasons", "months_on_concession_24m",
                           "last_concession_month", "extra_cost", "n_evidence", "newest_evidence",
                           "citations_valid"]],
                     hide_index=True, width="stretch",
                     column_config={"product": "Product", "risk": "Risk", "action": "Suggested action",
                                    "reasons": "Why", "months_on_concession_24m": "Concession months (last 24)",
                                    "last_concession_month": "Last concession",
                                    "extra_cost": st.column_config.NumberColumn(
                                        "Est. extra NHS cost per month", format="£%d",
                                        help="If a concession at the last concession price were granted again: "
                                             "(concession price - normal price) x monthly volume in England."),
                                    "n_evidence": "Documents", "newest_evidence": "Newest evidence",
                                    "citations_valid": "Sources checked"})
        st.caption("Suggested actions are prompts for a pharmacist, not instructions to stockpile: "
                   "early bulk ordering can itself cause the shortage it tries to avoid.")

        run_for_evidence = runs[0] if runs else None
        ex = extractions(run_for_evidence) if run_for_evidence else {}
        doc_index = docs.set_index("doc_id") if len(docs) else pd.DataFrame()
        st.subheader("Evidence behind each alert")
        for _, r in view[view["risk"] == "high"].head(15).iterrows():
            with st.expander(f"{r['product']}: {r['risk']}"):
                st.write(r["reasons"])
                for doc_id in [d for d in r["evidence_doc_ids"].split(";") if d]:
                    d = doc_index.loc[doc_id] if doc_id in doc_index.index else None
                    e = ex.get(doc_id, {})
                    cited = doc_id in r["cited_doc_ids"].split(";")
                    title = d["title"] if d is not None else doc_id
                    url = d["url"] if d is not None else ""
                    head = f"[{title}]({url})" if url else title
                    st.markdown(f"- {'**cited** ' if cited else ''}{head} ({d['date'] if d is not None else ''}): "
                                f"{e.get('problem_type', '')}, severity {e.get('severity', '')}")
                    if e.get("evidence_quote"):
                        st.caption(f"“{e['evidence_quote'][:300]}”")

        hist_path = OUT / "watchlists" / "live_history.csv"
        hist = load_csv(str(hist_path), file_key(hist_path))
        if len(hist):
            st.subheader("Day by day")
            counts = (hist.assign(n=1).pivot_table(index="run_date", columns="risk", values="n", aggfunc="sum")
                      .fillna(0).reindex(columns=["high", "medium", "low"], fill_value=0))
            st.line_chart(counts, x_label="Daily run", y_label="Products")
            days = sorted(hist["run_date"].unique())
            if len(days) >= 2:
                prev = hist[hist["run_date"] == days[-2]].set_index("product")["risk"]
                last = hist[hist["run_date"] == days[-1]].set_index("product")["risk"]
                changes = [{"product": p, "before": prev.get(p, "not watched"), "now": last.get(p, "dropped")}
                           for p in sorted(set(prev.index) | set(last.index)) if prev.get(p) != last.get(p)]
                st.caption(f"Changes between {days[-2]} and {days[-1]}")
                st.dataframe(pd.DataFrame(changes) if changes else pd.DataFrame([{"product": "no changes"}]),
                             hide_index=True, width="stretch")
        else:
            st.caption("Day-by-day history appears after the first daily update (Pipeline monitor tab).")


# ----------------------------------------------------------------------------------------
# 3. Evidence feed
# ----------------------------------------------------------------------------------------

with tab_feed:
    if not len(docs):
        st.warning("No documents yet.")
    else:
        run = st.selectbox("Read by", runs, format_func=lambda p: p.stem.replace("__", ", ")) if runs else None
        ex = extractions(run) if run else {}
        feed = docs.copy()
        feed["source_name"] = feed["source"].map(SOURCE_NAMES).fillna(feed["source"])
        for k in ("company", "site_country", "problem_type", "severity"):
            feed[k] = feed["doc_id"].map(lambda i, k=k: ex.get(i, {}).get(k, ""))
        feed["supply_risk"] = feed["doc_id"].map(lambda i: ex.get(i, {}).get("supply_risk_signal", ""))
        feed["medicines"] = feed["doc_id"].map(lambda i: "; ".join(ex.get(i, {}).get("ingredients", []) or []))
        feed = feed.sort_values("date", ascending=False)

        weekly = (feed.assign(week=pd.to_datetime(feed["date"], errors="coerce").dt.to_period("W").dt.start_time)
                  .dropna(subset=["week"]).groupby(["week", "source_name"]).size().unstack(fill_value=0))
        st.subheader("New documents per week")
        st.bar_chart(weekly, x_label="Week", y_label="Documents")

        f1, f2, f3 = st.columns(3)
        srcs = f1.multiselect("Source", sorted(feed["source_name"].unique()), default=sorted(feed["source_name"].unique()))
        sev = f2.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium", "low"])
        only_risk = f3.toggle("Only documents signalling a supply risk")
        shown = feed[feed["source_name"].isin(srcs) & (feed["severity"].isin(sev) | (feed["severity"] == ""))]
        if only_risk:
            shown = shown[shown["supply_risk"] == True]  # noqa: E712
        st.dataframe(shown[["date", "source_name", "company", "site_country", "medicines", "problem_type",
                            "severity", "supply_risk", "url"]],
                     hide_index=True, width="stretch",
                     column_config={"date": "Date", "source_name": "Source", "company": "Company",
                                    "site_country": "Country", "medicines": "Medicines",
                                    "problem_type": "Problem", "severity": "Severity",
                                    "supply_risk": "Supply risk",
                                    "url": st.column_config.LinkColumn("Document", display_text="open")})


# ----------------------------------------------------------------------------------------
# Sources & coverage
# ----------------------------------------------------------------------------------------

with tab_sources:
    st.subheader("Where the evidence comes from")
    if len(docs):
        table = []
        for src, group in docs.groupby("source"):
            how, read = SOURCE_INFO.get(src, ("", ""))
            dates = group["date"][group["date"] != ""]
            table.append({"Source": SOURCE_NAMES.get(src, src), "Documents": len(group),
                          "From": dates.min() if len(dates) else "", "To": dates.max() if len(dates) else "",
                          "Collected": how, "Read": read})
        st.dataframe(pd.DataFrame(table).sort_values("Documents", ascending=False), hide_index=True, width="stretch")
        st.caption("\"Mapped by rules\" sources are already structured data (ingredient, company, recall class), "
                   "so fixed rules convert them; the LLM reads the free-text documents and rates all risk.")

        ex = extractions(runs[0]) if runs else {}
        countries = pd.Series([(ex.get(d, {}).get("site_country") or "").strip() or "Not stated"
                               for d in docs["doc_id"]]).value_counts()
        st.subheader("Countries of the manufacturing sites")
        stated = countries.drop("Not stated", errors="ignore")
        st.bar_chart(stated.head(20), horizontal=True, x_label="Documents", y_label="")
        st.caption(f"{len(stated)} countries named; {int(countries.get('Not stated', 0))} documents do not "
                   "say where the medicine is made (for example shortage notices).")
    st.subheader("Not covered yet")
    st.dataframe(pd.DataFrame(NOT_COVERED, columns=["Source", "Why not"]), hide_index=True, width="stretch")


# ----------------------------------------------------------------------------------------
# 4. Pipeline monitor (refreshes itself every 3 seconds)
# ----------------------------------------------------------------------------------------

def stage_rows() -> list[dict]:
    def rows_in(p: Path) -> int:
        if not p.exists():
            return 0
        with p.open(encoding="utf-8", errors="ignore") as f:
            return max(sum(1 for line in f if line.strip()) - (1 if p.suffix == ".csv" else 0), 0)

    def newest(folder: Path, pattern: str = "*") -> Path | None:
        files = [p for p in folder.glob(pattern) if p.is_file()]
        return max(files, key=mtime) if files else None

    stages = [
        ("1. Collect", config.DOCUMENTS),
        ("2. Extract", newest(config.EXTRACTIONS, "*.jsonl")),
        ("Score", config.SCORES / "summary.csv"),
        ("3. Link", newest(OUT / "linking", "*.csv")),
        ("4-5. Assess / watchlist", newest(OUT / "watchlists", "*.csv")),
        ("Backtest", newest(OUT / "backtest", "*__summary.csv")),
        ("Results", newest(OUT / "results")),
    ]
    out = []
    for name, path in stages:
        ok = path is not None and path.exists()
        out.append({"Stage": name, "Status": "ready" if ok else "not run",
                    "Output": path.relative_to(ROOT).as_posix() if ok else "",
                    "Rows": str(rows_in(path)) if ok and path.suffix in {".jsonl", ".csv"} else "",
                    "Last updated": fmt_time(mtime(path)) if ok else ""})
    return out


def run_state() -> dict:
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def is_running() -> bool:
    pid = st.session_state.get("pid")
    proc = st.session_state.get("proc")
    return bool(proc and proc.poll() is None) if pid else run_state().get("state") == "running"


def run_controls() -> None:
    """Local only: start `python -m medsentinel.daily` in the background."""
    st.subheader("Run the daily update")
    st.caption("Reads any new documents, re-links them and re-rates next month's risk. "
               "Documents already read are skipped, so a daily run is quick.")
    a, b, c, d = st.columns([1, 2, 2, 1])
    provider = a.selectbox("Model runs on", ["local", "hosted", "mock"],
                           help="local = Ollama on this computer; hosted = an API; mock = no model (demo only)")
    model = b.text_input("Model", value=os.environ.get("MEDSENTINEL_MODEL", "qwen2.5:7b"))
    collect = c.checkbox("Look for new documents first", value=False,
                         help="Tries fda.gov and re-reads data/raw/manual. Failures are logged and skipped.")
    reuse_options = ["Read new documents with this model"] + list(runs)
    reuse = c.selectbox("Extraction", reuse_options, index=1 if runs else 0,
                        format_func=lambda p: p if isinstance(p, str) else f"Reuse {p.stem.replace('__', ', ')}",
                        help="On a laptop without a GPU, reuse the extraction made in Colab; "
                             "only the risk rating then needs the model.")
    if d.button("Run daily update", type="primary", disabled=is_running(), width="stretch"):
        LOG.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "medsentinel.daily", "--provider", provider]
        if provider != "mock":
            cmd += ["--model", model]
        if collect:
            cmd.append("--collect")
        if not isinstance(reuse, str):
            cmd += ["--reuse-run", str(reuse)]
        log = LOG.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        st.session_state.update(proc=proc, pid=proc.pid)
        st.toast("Daily update started")


def cloud_notice() -> None:
    st.subheader("Daily updates run automatically")
    st.markdown(f"This online version updates itself **{SCHEDULE}** (GitHub Actions). Each run looks for new "
                "documents, reads them with the AI model, re-rates next month's risk and saves the results. "
                "The page shows the new results as soon as a run finishes. Below is the latest run.")


@st.fragment(run_every="3s")
def live_panel() -> None:
    state = run_state()
    if state:
        label = {"running": "Running", "done": "Finished", "failed": "Failed"}.get(state.get("state"), "")
        meta = state.get("meta", {})
        st.markdown(f"**{label}**, started {state.get('started', '')}"
                    f"{', finished ' + state['finished'] if state.get('finished') else ''}. "
                    f"Model: {meta.get('provider', '')} {meta.get('model', '')}; "
                    f"forecast month {meta.get('forecast_month', '')}.")
        steps = state.get("steps", [])
        done = sum(s["status"] == "done" for s in steps)
        st.progress(done / len(steps) if steps else 0.0, text=f"{done} of {len(steps)} steps done")
        st.dataframe(pd.DataFrame(steps).rename(columns={"name": "Step", "status": "Status",
                                                         "detail": "Detail", "time": "Time"}),
                     hide_index=True, width="stretch")
    else:
        st.caption("No daily update has run yet.")
    if LOG.exists():
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        st.caption("Log of the latest run (last 30 lines)")
        st.code("\n".join(lines[-30:]) or "(empty)", language=None)
    st.subheader("Pipeline stages")
    st.dataframe(pd.DataFrame(stage_rows()), hide_index=True, width="stretch")


with tab_monitor:
    if IS_CLOUD:
        cloud_notice()
    else:
        run_controls()
    live_panel()


# ----------------------------------------------------------------------------------------
# 5. Results
# ----------------------------------------------------------------------------------------

with tab_results:
    res = OUT / "results"
    if not res.exists():
        st.warning("No results yet. Run `python -m medsentinel.results`.")
    else:
        bt = sorted((OUT / "backtest").glob("*__summary.csv"), key=lambda p: ("oracle" in p.name, -mtime(p)))
        if bt:
            s = load_csv(str(bt[0]), file_key(bt[0])).set_index("method")
            hi = s.loc["llm_high"] if "llm_high" in s.index else None
            st.subheader("In short")
            msg = []
            if hi is not None and hi["precision_any"]:
                msg.append(f"- Products the LLM rated **high** were on the concession list within 3 months "
                           f"{float(hi['precision_any']):.0%} of the time: **{hi['lift_any']}x** better than chance, "
                           f"at about {hi['flagged_per_month']} alerts a month.")
            if "llm_high_medium" in s.index and s.loc["llm_high_medium", "lift_new"]:
                msg.append(f"- For **new** concessions (products not already on the list), lift is "
                           f"{s.loc['llm_high_medium', 'lift_new']}x: the documents cover too few products "
                           f"to warn about most new shortages.")
            st.markdown("\n".join(msg) or "See the tables below.")
        for title, fig, table in [("Extraction accuracy", "fig2_extraction_scores.png", "table2_extraction.md"),
                                  ("Backtest", "fig3_backtest_lift.png", "table3_backtest.md"),
                                  ("Concessions over time", "fig1_concessions_per_month.png", None)]:
            st.subheader(title)
            if (res / fig).exists():
                st.image(str(res / fig), width=900)
            if table and (res / table).exists():
                with st.expander("Table"):
                    st.markdown((res / table).read_text(encoding="utf-8"))
