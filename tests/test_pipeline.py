"""Offline tests. Everything here uses SYNTHETIC data (fictional companies), never real documents.

Run:  python -m pytest -q
"""

import csv
import json

import pandas as pd
import pytest
import requests

from medsentinel import config, collect_concessions, collect_fda, collect_local, extract, labelling, prompts, score
from medsentinel.documents import Document, read_documents, upsert_documents
from medsentinel.llm import LLM, LLMReply, parse_json
from medsentinel.schema import validate


@pytest.fixture
def tmp_project(tmp_path, monkeypatch):
    """Point every path in config at a temporary folder."""
    data = tmp_path / "data"
    paths = {
        "ROOT": tmp_path,
        "RAW_FDA": data / "raw" / "fda",
        "RAW_MANUAL": data / "raw" / "manual",
        "RAW_CONCESSIONS": data / "raw" / "concessions",
        "PROCESSED": data / "processed",
        "DOCUMENTS": data / "processed" / "documents.jsonl",
        "CONCESSIONS": data / "processed" / "concessions.csv",
        "LABELS": data / "labels",
        "LABEL_SHEET": data / "labels" / "labels.csv",
        "OUTPUTS": tmp_path / "outputs",
        "EXTRACTIONS": tmp_path / "outputs" / "extractions",
        "SCORES": tmp_path / "outputs" / "scores",
    }
    for k, v in paths.items():
        monkeypatch.setattr(config, k, v)
    monkeypatch.setattr(collect_fda, "LISTING_CSV", paths["RAW_FDA"] / "listing.csv")
    monkeypatch.setattr(collect_fda, "LETTER_CACHE", paths["RAW_FDA"] / "letters")
    config.ensure_dirs()
    return tmp_path


# ---------------------------------------------------------------------------------------
# Concession archive: three layouts
# ---------------------------------------------------------------------------------------

def test_concessions_month_column(tmp_project):
    path = tmp_project / "a.xlsx"
    pd.DataFrame({
        "Month": ["October 2026", "November 2026"],
        "Drug": ["Testamol 500mg tablets", "Fakeprazole 20mg capsules"],
        "Pack size": [32, 28],
        "Price concession": ["£2.67", "£1.05"],
    }).to_excel(path, index=False)
    df = collect_concessions.normalise(path)
    assert df.to_dict("records") == [
        {"month": "2026-10", "drug": "Testamol 500mg tablets", "pack_size": "32", "price_gbp": 2.67},
        {"month": "2026-11", "drug": "Fakeprazole 20mg capsules", "pack_size": "28", "price_gbp": 1.05},
    ]


def test_concessions_sheet_per_month(tmp_project):
    path = tmp_project / "b.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"Drug": ["Testamol 500mg tablets"], "Pack size": [32], "Price": [2.5]}).to_excel(w, sheet_name="Sep 2026", index=False)
        pd.DataFrame({"Drug": ["Testamol 500mg tablets"], "Pack size": [32], "Price": [3.0]}).to_excel(w, sheet_name="Oct 2026", index=False)
    df = collect_concessions.normalise(path)
    assert list(df["month"]) == ["2026-09", "2026-10"]
    assert list(df["price_gbp"]) == [2.5, 3.0]


def test_concessions_month_header_rows(tmp_project):
    path = tmp_project / "c.csv"
    path.write_text(
        "Price concessions archive,,\n"
        "Drug,Pack size,Price concession\n"
        "November 2026,,\n"
        "Testamol 500mg tablets,32,£2.67\n"
        "Fakeprazole 20mg capsules,28,£1.05\n"
        "October 2026,,\n"
        "Testamol 500mg tablets,32,£2.10\n",
        encoding="utf-8",
    )
    df = collect_concessions.normalise(path)
    assert df.groupby("month").size().to_dict() == {"2026-10": 1, "2026-11": 2}


# ---------------------------------------------------------------------------------------
# FDA listing, filtering and text extraction
# ---------------------------------------------------------------------------------------

def test_fda_export_filters_drug_cgmp(tmp_project):
    path = tmp_project / "export.xlsx"
    pd.DataFrame({
        "Posted Date": ["03/20/2026", "03/21/2026", "03/22/2026"],
        "Letter Issue Date": ["03/14/2026", "03/15/2026", "03/16/2026"],
        "Company Name": ["Example Pharma Pvt Ltd", "Sample Devices Inc", "Demo Labs"],
        "Issuing Office": ["Center for Drug Evaluation and Research | CDER",
                           "Center for Devices and Radiological Health",
                           "Center for Drug Evaluation and Research | CDER"],
        "Subject": ["CGMP/Finished Pharmaceuticals/Adulterated", "CGMP/QSR/Medical Devices", "Unapproved New Drug"],
    }).to_excel(path, index=False)
    df = collect_fda.save_listing(collect_fda.listing_from_export(path), since="2026-01-01")
    assert list(df["company"]) == ["Example Pharma Pvt Ltd"]
    assert df.iloc[0]["letter_date"] == "2026-03-14"


def test_fda_datatable_row_parsing():
    cells = [
        "03/20/2026",
        "03/14/2026",
        '<a href="/inspections/warning-letters/example-pharma-123-03142026">Example Pharma Pvt Ltd</a>',
        "Center for Drug Evaluation and Research | CDER",
        "CGMP/Finished Pharmaceuticals/Adulterated",
    ]
    row = collect_fda._parse_datatable_row(cells)
    assert row["company"] == "Example Pharma Pvt Ltd"
    assert row["url"].startswith("https://www.fda.gov/inspections/warning-letters/")
    assert (row["posted_date"], row["letter_date"]) == ("2026-03-20", "2026-03-14")
    assert "Drug Evaluation" in row["issuing_office"]
    assert row["subject"].startswith("CGMP")


def test_html_to_text_drops_navigation():
    html = "<html><nav>Menu Home</nav><article><h1>Warning Letter</h1><p>Your firm failed.</p></article><footer>x</footer></html>"
    text = collect_fda.html_to_text(html)
    assert "Your firm failed." in text and "Menu" not in text


def test_fda_letter_keeps_heading_and_body_without_sidebars():
    html = """
    <article id="main-content">
      <header class="content-header"><p>WARNING LETTER</p><h1>Example Pharma</h1></header>
      <aside>More Warning Letters</aside>
      <div class="col-md-8"><p>Recipient: Example Pharma</p><p>Letter text.</p></div>
      <aside>Content current as of today</aside>
    </article>
    """
    assert collect_fda.html_to_text(html) == (
        "WARNING LETTER Example Pharma\n\nRecipient: Example Pharma\nLetter text."
    )


def test_collect_local_reads_txt_html_and_index(tmp_project):
    folder = config.RAW_MANUAL / "uk_supply_notice"
    folder.mkdir(parents=True)
    (folder / "msn1.txt").write_text("Testamol 500mg tablets are out of stock until March 2027.", encoding="utf-8")
    (folder / "msn2.html").write_text("<html><body><p>Fakeprazole supply delayed.</p></body></html>", encoding="utf-8")
    (folder / "index.csv").write_text("filename,date,title,url\nmsn1.txt,2026-11-02,Testamol shortage notice,\n", encoding="utf-8")
    docs = collect_local.collect(config.RAW_MANUAL)
    by_title = {d.title: d for d in docs}
    assert by_title["Testamol shortage notice"].date == "2026-11-02"
    assert by_title["msn2"].text == "Fakeprazole supply delayed."


# ---------------------------------------------------------------------------------------
# Schema and JSON handling
# ---------------------------------------------------------------------------------------

def test_parse_json_handles_wrapping():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Here you go:\n```json\n{"a": 2}\n```') == {"a": 2}
    assert parse_json('Sure! {"a": 3} hope that helps') == {"a": 3}
    assert parse_json("no json here") is None


@pytest.mark.parametrize("provider", ["local", "hosted"])
def test_configured_model_backends(provider, monkeypatch):
    monkeypatch.setenv("MEDSENTINEL_MODEL", "test-model")
    monkeypatch.setenv("MEDSENTINEL_LOCAL_URL", "http://localhost:11434/")
    monkeypatch.setenv("MEDSENTINEL_HOSTED_URL", "https://models.example.test/messages")
    monkeypatch.setenv("MEDSENTINEL_HOSTED_HEADERS", '{"x-test-key":"test-value"}')

    def post(url, *, json, **options):
        assert json["model"] == "test-model"
        assert json["messages"][-1] == {"role": "user", "content": "Document"}
        if provider == "local":
            assert url == "http://localhost:11434/api/chat"
            assert json["format"] == "json" and json["options"]["temperature"] == 0
            assert json["messages"][0] == {"role": "system", "content": "Rules"}
            body = b'{"message":{"content":"{}"},"prompt_eval_count":5,"eval_count":2}'
        else:
            assert url == "https://models.example.test/messages"
            assert options["headers"] == {"x-test-key": "test-value"}
            assert not options["allow_redirects"]
            assert json["system"] == "Rules" and json["temperature"] == 0
            body = b'{"content":[{"type":"text","text":"{}"}],"usage":{"input_tokens":5,"output_tokens":2}}'
        response = requests.Response()
        response.status_code = 200
        response._content = body
        return response

    monkeypatch.setattr(requests, "post", post)
    reply = LLM(provider).chat("Rules", "Document")
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("{}", 5, 2)


def test_validate_coerces_and_reports():
    clean, problems = validate({
        "company": " Example Pharma ", "site_country": "India", "ingredients": "metformin; amlodipine",
        "problem_type": "Data Integrity", "severity": "HIGH", "supply_risk_signal": "yes",
        "evidence_quote": "x",
    })
    assert clean["ingredients"] == ["amlodipine", "metformin"]
    assert clean["problem_type"] == "data_integrity" and clean["severity"] == "high"
    assert clean["supply_risk_signal"] is True and problems == []

    clean, problems = validate({"problem_type": "made up"})
    assert clean["problem_type"] == "other"
    assert any("not allowed" in p for p in problems) and any("missing" in p for p in problems)


# ---------------------------------------------------------------------------------------
# End to end: documents -> label sheet -> mock extraction -> score
# ---------------------------------------------------------------------------------------

def test_end_to_end_with_mock_llm(tmp_project):
    docs = [
        Document(f"fda-{i:03d}", "fda_warning_letter", f"Letter {i}", f"2026-0{1 + i % 9}-01", "",
                 f"Example Pharma {i} Ltd was inspected. Analysts deleted data for testamol.", {})
        for i in range(6)
    ] + [
        Document("uk_sup-001", "uk_supply_notice", "Notice", "2026-10-01", "",
                 "Fakeprazole capsules are out of stock. Resupply is expected in 2027.", {})
    ]
    upsert_documents(config.DOCUMENTS, docs)
    assert len(read_documents(config.DOCUMENTS)) == 7

    labelling.main(["--n", "4"])
    with config.LABEL_SHEET.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and {r["source"] for r in rows} == {"fda_warning_letter", "uk_supply_notice"}
    with pytest.raises(SystemExit):  # never overwrite labels by accident
        labelling.main(["--n", "4"])

    # Fill the sheet as a person would (these are synthetic labels for the test only).
    for r in rows:
        r.update(company="", site_country="", ingredients="", problem_type="other",
                 severity="medium", supply_risk_signal="false")
    rows[-1]["problem_type"] = ""  # an unfinished row must be ignored by the scorer
    with config.LABEL_SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    extract.main(["--provider", "mock", "--labelled-only"])
    extract.main(["--provider", "mock", "--labelled-only"])  # resume: nothing re-done
    run_file = next(config.EXTRACTIONS.glob("*.jsonl"))
    assert sum(1 for _ in run_file.open()) == 4

    score.main([])
    with (config.SCORES / "summary.csv").open(encoding="utf-8-sig") as f:
        summary = next(csv.DictReader(f))
    assert summary["n_labelled"] == "3"
    assert float(summary["json_valid"]) == 1.0
    assert float(summary["grounded"]) == 1.0          # mock quotes the first sentence
    assert float(summary["problem_acc"]) == 1.0       # mock says "other", labels say "other"
    assert float(summary["severity_acc"]) == 0.0      # mock says "low", labels say "medium"
    assert float(summary["severity_within1"]) == 1.0


def test_long_letter_tail_is_sent_and_accepted_as_evidence(tmp_project, monkeypatch):
    opening = "Example Pharma, London."
    ending = "The firm ceased drug production and recalled the affected batches."
    omitted = "Middle-only sentence."
    letter = Document(
        "fda-long", "fda_warning_letter", "Long letter", "2026-01-01", "",
        opening + " A" * 4000 + omitted + " B" * 4000 + ending,
    )
    upsert_documents(config.DOCUMENTS, [letter])
    labelling.main(["--n", "1"])
    with config.LABEL_SHEET.open(encoding="utf-8-sig", newline="") as f:
        label = next(csv.DictReader(f))
    label.update(problem_type="discontinuation", severity="high", supply_risk_signal="true")
    with config.LABEL_SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=labelling.COLUMNS)
        writer.writeheader()
        writer.writerow(label)

    def reply(_model, _system, user):
        excerpt = user.split("<document>\n", 1)[1].rsplit("\n</document>", 1)[0]
        assert len(excerpt) == config.MAX_DOC_CHARS
        assert excerpt.startswith(opening) and excerpt.endswith(ending)
        assert omitted not in excerpt
        assert prompts.OMITTED_MIDDLE in excerpt
        assert not score.is_grounded(prompts.OMITTED_MIDDLE, excerpt)
        return LLMReply(json.dumps({"evidence_quote": ending}), 0.1)

    monkeypatch.setattr(LLM, "chat", reply)
    extract.main(["--provider", "mock", "--labelled-only"])
    record = next(iter(score.load_run(next(config.EXTRACTIONS.glob("*.jsonl"))).values()))
    assert record["doc_chars_sent"] == config.MAX_DOC_CHARS
    score.main([])
    with (config.SCORES / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        assert float(next(csv.DictReader(f))["grounded"]) == 1.0


def test_grounding_catches_invented_quote():
    text = "Your firm failed to investigate out-of-specification results."
    assert score.is_grounded("your firm  failed to investigate", text)
    assert not score.is_grounded("FDA placed your firm on import alert.", text)
    assert not score.is_grounded("", text)


def test_company_and_country_normalising():
    assert score.norm_company("Example Pharma Private Limited") == score.norm_company("EXAMPLE PHARMA PVT. LTD.")
    assert score.norm_country("USA") == score.norm_country("United States")


# ---------------------------------------------------------------------------------------
# Stages 3-5 and the backtest (synthetic data, mock model)
# ---------------------------------------------------------------------------------------

from medsentinel import assess, backtest, link, pipeline, results  # noqa: E402
from medsentinel.months import add_months, month_range  # noqa: E402


def test_months_helpers():
    assert add_months("2026-01", -1) == "2025-12"
    assert add_months("2025-11", 3) == "2026-02"
    assert month_range("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]


def test_link_core_ingredient_rules():
    assert link.core_ingredient("Lincomycin Hydrochloride USP") == ["lincomycin"]
    assert link.core_ingredient("Quetiapine 50mg") == ["quetiapine"]
    assert link.core_ingredient("sodium chloride") == ["sodium", "chloride"]
    assert link.core_ingredient("acetaminophen") == ["paracetamol"]
    products = ["Sodium chloride 0.9% nebuliser liquid", "Trospium chloride 20mg tablets", "Testamol 500mg tablets"]
    pw = {p: set(link.words(p)) for p in products}
    assert link.rule_match("sodium chloride", products, pw) == ["Sodium chloride 0.9% nebuliser liquid"]
    assert link.rule_match("Testamol sodium", products, pw) == ["Testamol 500mg tablets"]
    assert link.rule_match("tp-102", products, pw) == []


def _write_concessions(rows):
    with config.CONCESSIONS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["month", "drug", "pack_size", "price_gbp"])
        w.writeheader()
        for month, drug in rows:
            w.writerow({"month": month, "drug": drug, "pack_size": "28", "price_gbp": 1.0})


def test_link_assess_backtest_end_to_end(tmp_project):
    # Two fictional products. Testamol: warning letter in Jan, concession from Mar (a NEW one).
    # Fakeprazole: on the list every month (persistence catches it, nothing "new").
    _write_concessions([(m, "Fakeprazole 20mg capsules") for m in month_range("2025-10", "2026-06")]
                       + [("2026-03", "Testamol 500mg tablets"), ("2026-04", "Testamol 500mg tablets")])
    upsert_documents(config.DOCUMENTS, [
        Document("fda-001", "fda_warning_letter", "Letter", "2026-01-15", "", "Import alert for testamol.", {}),
        Document("fda-002", "fda_warning_letter", "Letter", "2025-12-10", "", "Minor issue at fakeprazole site.", {}),
    ])
    run = config.EXTRACTIONS / "few_shot__mock-mock.jsonl"
    run.write_text("\n".join(json.dumps(r) for r in [
        {"doc_id": "fda-001", "json_ok": True, "extraction": {"ingredients": ["testamol sodium"], "severity": "high",
                                                               "supply_risk_signal": True, "evidence_quote": "Import alert"}},
        {"doc_id": "fda-002", "json_ok": True, "extraction": {"ingredients": ["fakeprazole"], "severity": "low",
                                                               "supply_risk_signal": False, "evidence_quote": "Minor"}},
    ]) + "\n", encoding="utf-8")

    rows = link.link(run)
    assert {(r["doc_id"], r["product"]) for r in rows} == {
        ("fda-001", "Testamol 500mg tablets"), ("fda-002", "Fakeprazole 20mg capsules")}
    link.main(["--run", str(run)])

    # Evidence must be strictly before the forecast month.
    ev = assess.evidence_by_product(assess.load_links(run), "2026-01", 6)
    assert set(ev) == {"Fakeprazole 20mg capsules"}

    from medsentinel.llm import LLM

    months = assess.default_months(run, horizon=3)
    assert months[0] == "2026-01" and months[-1] == "2026-04"
    watch = assess.run_assessment(run, LLM("mock"), months, lookback=6)
    wl = list(csv.DictReader(watch.open(encoding="utf-8")))
    feb = {r["product"]: r for r in wl if r["month"] == "2026-02"}
    assert feb["Testamol 500mg tablets"]["risk"] == "high"
    assert feb["Testamol 500mg tablets"]["citations_valid"] == "True"
    assert feb["Fakeprazole 20mg capsules"]["risk"] == "low"

    summary, by_month, episodes = backtest.backtest(run, watch, lookback=6, horizon=3)
    s = {r["method"]: r for r in summary}
    assert s["llm_high"]["new_caught"] >= 1                 # Testamol flagged before March
    assert s["persistence"]["new_caught"] == 0              # last month's list never catches new ones
    testamol = [e for e in episodes if e["product"].startswith("Testamol")]
    assert testamol and testamol[0]["llm_high_lead_months"] == 1  # warned in Feb for March


def test_oracle_and_results(tmp_project):
    with config.LABEL_SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "company", "site_country", "ingredients", "problem_type",
                                          "severity", "supply_risk_signal", "notes"])
        w.writeheader()
        w.writerow({"doc_id": "x1", "company": "A", "site_country": "India", "ingredients": "testamol; fakeprazole",
                    "problem_type": "data_integrity", "severity": "high", "supply_risk_signal": "true", "notes": ""})
    run = pipeline.build_oracle_run()
    rec = json.loads(run.read_text().splitlines()[0])
    assert rec["extraction"]["ingredients"] == ["testamol", "fakeprazole"]
    assert rec["extraction"]["supply_risk_signal"] is True
    _write_concessions([("2026-01", "Testamol 500mg tablets")])
    results.main([])
    assert (config.OUTPUTS / "results" / "fig1_concessions_per_month.png").exists()


# ---------------------------------------------------------------------------------------
# Daily update and dashboard
# ---------------------------------------------------------------------------------------

from medsentinel import daily  # noqa: E402


def test_forecast_month_is_next_month():
    from datetime import date

    assert daily.forecast_month(date(2026, 11, 28)) == "2026-12"
    assert daily.forecast_month(date(2026, 12, 3)) == "2027-01"


def test_daily_update_reusing_a_run_and_history(tmp_project, monkeypatch):
    from datetime import date

    _write_concessions([("2026-10", "Testamol 500mg tablets")])
    upsert_documents(config.DOCUMENTS, [
        Document("fda-001", "fda_warning_letter", "Letter", "2026-11-02", "", "Import alert for testamol.", {})])
    run = config.EXTRACTIONS / "few_shot__local-qwen.jsonl"
    run.write_text(json.dumps({"doc_id": "fda-001", "json_ok": True, "extraction": {
        "ingredients": ["testamol"], "severity": "high", "supply_risk_signal": True}}) + "\n", encoding="utf-8")
    monkeypatch.setattr(daily, "forecast_month", lambda today=None: "2026-12")
    monkeypatch.setattr(daily.prices, "main", lambda argv=None: None)  # no network in tests
    daily.main(["--provider", "mock", "--reuse-run", str(run)])
    daily.main(["--provider", "mock", "--reuse-run", str(run)])  # same day again: replaces, no duplicates

    status = json.loads(daily.status_path().read_text())
    assert status["state"] == "done"
    assert [s["name"] for s in status["steps"]] == ["map", "link", "assess", "prices", "history"]
    with daily.history_path().open(encoding="utf-8") as f:
        hist = list(csv.DictReader(f))
    assert len(hist) == 1 and hist[0]["product"] == "Testamol 500mg tablets" and hist[0]["risk"] == "high"
    assert hist[0]["run_date"] == date.today().isoformat()


def test_dashboard_loads_without_errors(tmp_project):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app), default_timeout=60)
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["What is this?", "Watchlist", "Evidence feed", "Sources & coverage", "Pipeline monitor", "Results"]


def test_dashboard_cloud_mode_has_no_run_button(tmp_project, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MEDSENTINEL_CLOUD", "1")
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not [b for b in at.button if b.label == "Run daily update"]
    assert any("run automatically" in h.value for h in at.subheader)


# ---------------------------------------------------------------------------------------
# New sources, rule-based mapping, budgets and prices (record shapes copied from the real APIs)
# ---------------------------------------------------------------------------------------

from medsentinel import collect_cdsco, collect_ema, collect_mhra, collect_openfda, prices, structured  # noqa: E402

SHORTAGE = {"discontinued_date": "", "update_type": "New", "initial_posting_date": "09/18/2026",
            "package_ndc": "1-1", "generic_name": "Testamol Tablets", "status": "Current",
            "openfda": {"substance_name": ["TESTAMOL"]}, "update_date": "09/20/2026",
            "presentation": "Testamol, Tablet, 500 mg", "company_name": "Example Pharma",
            "shortage_reason": "Demand increase for the drug"}
RECALL = {"status": "Ongoing", "city": "Hyderabad", "country": "India", "classification": "Class II",
          "openfda": {"generic_name": ["FAKEPRAZOLE"], "substance_name": ["FAKEPRAZOLE MAGNESIUM"]},
          "recalling_firm": "Sample Labs", "recall_number": "D-0001-2027",
          "product_description": "Fakeprazole delayed-release capsules 20 mg", "product_quantity": "100 bottles",
          "reason_for_recall": "Failed Dissolution Specifications", "report_date": "20261111"}
COMPOUNDER = {**RECALL, "openfda": {}, "recall_number": "D-0002-2027"}


def test_openfda_shortages_grouped_and_dated_by_first_posting():
    docs = collect_openfda.shortage_documents([SHORTAGE, {**SHORTAGE, "package_ndc": "1-2"},
                                                {**SHORTAGE, "initial_posting_date": "01/02/2024"}], "2025-01-01")
    assert len(docs) == 1 and docs[0].date == "2026-09-18" and docs[0].meta["presentations"] == 2
    ex = structured.map_document(docs[0])
    assert ex["ingredients"] == ["testamol"] and ex["severity"] == "high" and ex["supply_risk_signal"]


def test_openfda_recalls_skip_compounders_and_map_class():
    docs = collect_openfda.recall_documents([RECALL, COMPOUNDER], "2025-01-01")
    assert len(docs) == 1 and docs[0].date == "2026-11-11"
    ex = structured.map_document(docs[0])
    assert ex["problem_type"] == "testing_or_quality_control" and ex["severity"] == "medium"
    assert ex["site_country"] == "India" and ex["ingredients"] == ["fakeprazole magnesium"]


def test_ingredient_from_product_names():
    assert structured.ingredient_from_name("Lorazepam Tablets I.P (1 mg)") == "lorazepam"
    assert structured.ingredient_from_name("Rivaroxaban For Suspension") == "rivaroxaban"
    assert structured.recall_problem("Lack of Assurance of Sterility") == "contamination_or_sterility"
    assert structured.recall_problem("CGMP Deviations") == "process_or_validation"


def test_mhra_collect_from_search_api(monkeypatch):
    pages = [{"results": [
        {"title": "Class 2 Medicines Recall: Example Ltd, Testamol 500mg tablets, EL(26)A/50",
         "link": "/drug-device-alerts/x", "description": "Batch recalled.", "issued_date": "2026-11-20"},
        {"title": "old", "link": "/drug-device-alerts/y", "description": "", "issued_date": "2024-01-01"}]}]
    monkeypatch.setattr(collect_mhra, "get_json", lambda s, url, params=None, pause=0: (
        pages.pop(0) if params and "filter_format" in params else {"details": {"body": "<p>Full notice.</p>"}}))
    monkeypatch.setattr(collect_mhra, "session", lambda: None)
    docs = collect_mhra.collect("2025-01-01")
    assert len(docs) == 1 and docs[0].source == "uk_mhra_alert" and "Full notice." in docs[0].text


def test_ema_reader_finds_columns_by_meaning():
    df = pd.DataFrame({"Medicine": ["Testamol EMA"], "Active substance": ["testamol; fakeprazole"],
                       "Shortage status": ["Ongoing"], "First published date": ["2026-03-04"]})
    cols = collect_ema.map_columns(list(df.columns))
    assert {"medicine", "substance", "status", "first_published"} <= set(cols)
    docs = collect_ema.documents(df, cols, "2025-01-01")
    assert docs[0].date == "2026-03-04"
    assert structured.map_document(docs[0])["ingredients"] == ["fakeprazole", "testamol"]


def test_cdsco_alert_month_from_file_name():
    assert collect_cdsco.alert_month("NSQ Alert For The Month of March-2025.pdf") == "2025-03"
    assert collect_cdsco.alert_month("STATE%20NSQ%20%20June%20-2025.pdf") == "2025-06"
    assert collect_cdsco.alert_month("random.pdf") is None


def test_write_structured_is_idempotent(tmp_project):
    docs = collect_openfda.recall_documents([RECALL], "2025-01-01")
    run = config.EXTRACTIONS / "few_shot__x.jsonl"
    assert structured.write_structured(run, docs) == 1
    assert structured.write_structured(run, docs) == 0
    rec = json.loads(run.read_text().splitlines()[0])
    assert rec["method"] == "structured" and rec["json_ok"]


def test_assessment_budget_marks_pending(tmp_project):
    from medsentinel.llm import LLM

    _write_concessions([("2026-10", "Testamol 500mg tablets"), ("2026-10", "Fakeprazole 20mg capsules")])
    upsert_documents(config.DOCUMENTS, [
        Document("a", "fda_recall", "t", "2026-11-01", "", "x", {}),
        Document("b", "fda_recall", "t", "2026-11-02", "", "x", {})])
    run = config.EXTRACTIONS / "few_shot__y.jsonl"
    run.write_text("\n".join(json.dumps({"doc_id": d, "json_ok": True, "extraction": {"ingredients": [i],
                   "severity": s, "supply_risk_signal": sig}}) for d, i, s, sig in
                   [("a", "testamol", "high", True), ("b", "fakeprazole", "low", False)]) + "\n", encoding="utf-8")
    link.main(["--run", str(run)])
    out = assess.run_assessment(run, LLM("mock"), ["2026-12"], 6, max_calls=1)
    rows = {r["product"]: r["risk"] for r in csv.DictReader(out.open(encoding="utf-8"))}
    assert rows["Testamol 500mg tablets"] == "high"          # strongest evidence rated first
    assert rows["Fakeprazole 20mg capsules"] == "pending"    # over budget: waits for the next run


def test_prices_history_and_cost_impact(tmp_project, monkeypatch):
    _write_concessions([("2026-09", "Testamol 500mg tablets"), ("2026-10", "Testamol 500mg tablets")])
    (config.OUTPUTS / "watchlists").mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / "watchlists" / "w.csv").write_text("month,product,risk\n2026-12,Testamol 500mg tablets,high\n")
    monkeypatch.setattr(prices, "cost_impact", lambda products, conc, months_back=4: {
        "Testamol 500mg tablets": {"epd_month": "2026-08", "monthly_quantity": 1000, "normal_unit_price_gbp": 0.01}})
    row = prices.build(as_of="2026-10")[0]
    assert row["months_on_concession_24m"] == 2 and row["last_concession_month"] == "2026-10"
    assert row["concession_unit_price_gbp"] == round(1.0 / 28, 4)   # £1.00 per 28-pack
    assert row["est_extra_cost_per_month_gbp"] == round((1.0 / 28 - 0.01) * 1000)
