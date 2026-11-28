# MedSentinel

MedSentinel investigates whether regulatory notices can provide early warning of
generic medicine shortages in England. The first phase builds the document
collection and evaluates structured extraction against a hand-labelled sample.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

## Week 1: data

### 1a. FDA warning letters (main source)

Option A (recommended). On the FDA Warning Letters page, export the table to Excel, save it in
`data/raw/fda/`, then:

```bash
python -m medsentinel.collect_fda listing --from-export data/raw/fda/<file>.xlsx --since 2023-01-01
```

The Excel export may not include letter web addresses. If `listing.csv` reports missing URLs,
use Option B, which reads the same table from fda.gov and includes them:

```bash
python -m medsentinel.collect_fda listing --from-web --since 2023-01-01
```

Then download the letters (cached, so re-runs are fast):

```bash
python -m medsentinel.collect_fda fetch --limit 300
```

Only drug manufacturing (CGMP) letters from CDER are kept.

### 1b. EU and UK notices (saved by hand)

Save EudraGMDP non-compliance reports, UK Medicine Supply Notifications or trade news as PDF,
HTML or TXT files in a folder per source, plus an optional `index.csv` (`filename,date,title,url`):

```
data/raw/manual/eu_gmp_noncompliance/
data/raw/manual/uk_supply_notice/
```

```bash
python -m medsentinel.collect_local
```

Dates matter: the backtest later needs the date each notice was issued.

### 1c. Price concession archive (ground truth)

Download the archive spreadsheet from the Community Pharmacy England price concessions archive
page into `data/raw/concessions/`, then:

```bash
python -m medsentinel.collect_concessions data/raw/concessions/<file>.xlsx
```

Compare the printed monthly counts with the CPE dashboard. If they differ, the spreadsheet
layout has probably changed (see the notes at the top of `collect_concessions.py`).

### 1d. Hand-label 100 documents

```bash
python -m medsentinel.labelling --n 100
```

Fill in `data/labels/labels.csv`, following `LABELLING_GUIDE.md`. Each document's text is in
`data/labels/to_read/`. Label **before** you look at any LLM output.

## Week 2: document extraction

The command accepts `--model` or reads the model identifier from `MEDSENTINEL_MODEL`.
Set the model separately for each provider before running the two prompt variants.

- `local` sends requests to `/api/chat` on the service at `MEDSENTINEL_LOCAL_URL`,
  which defaults to `http://localhost:11434`. The service must support JSON output.
- `hosted` uses the HTTPS messages endpoint in `MEDSENTINEL_HOSTED_URL`. Set
  `MEDSENTINEL_HOSTED_HEADERS` to a JSON object containing the authentication and
  version headers required by the endpoint. The response must contain text blocks
  in `content` and can include token counts in `usage`. Keep credentials in your shell environment and out of Git.
- `mock` uses a fixed response to check the pipeline.

```bash
# Dry run
python -m medsentinel.extract --provider mock --labelled-only

# Compare both prompt variants for each configured provider
python -m medsentinel.extract --provider local --prompt zero_shot --labelled-only
python -m medsentinel.extract --provider local --prompt few_shot --labelled-only
python -m medsentinel.extract --provider hosted --prompt zero_shot --labelled-only
python -m medsentinel.extract --provider hosted --prompt few_shot --labelled-only

# Score the saved runs against the hand labels
python -m medsentinel.score
```

`outputs/scores/summary.csv` is your results table. Each `*__per_doc.csv` lists errors document by
document, ready for the discussion in your report.

The few-shot prompts use excerpts from two FDA warning letters issued in 2022.
The sampler excludes both source URLs from the hand-labelling set.

For documents over 12,000 characters, extraction uses the opening and closing
sections with an omission marker between them. The evidence check uses the same excerpt.

## What each metric means

| Metric | Meaning |
| --- | --- |
| `json_valid` | Share of replies that were valid JSON (after one retry) |
| `company_acc`, `country_acc` | Exact match after normalising names |
| `ingr_precision / recall / f1` | Ingredient names found, counted over all documents |
| `problem_acc`, `severity_acc` | Category matches; `severity_within1` also accepts a neighbouring level |
| `signal_precision / recall` | How well it spots documents that signal a supply interruption |
| `grounded` | Share of evidence quotes found word for word in the text sent to the model |
| `latency_s`, `tokens` | Speed and cost per document |

## First live collection on 23 November 2026

- The FDA feed failed from this machine and the browser's Excel export returned an FDA
  site error. The public warning-letter table and individual pages worked in the browser.
  The saved `data/raw/fda/listing.csv` lists the 93 CDER drug CGMP letters that were collected
  from November 2025 through November 2026. The `fetch` command can reuse their cached
  text in `data/raw/fda/letters/`.
- The CPE archive produced 9,628 rows across 82 months. The monthly counts for November
  2025 through October 2026 match the CPE dashboard.
- The sample contains 67 FDA letters, 11 EMA GMP non-compliance statements and 22 UK
  medicine supply notices. All 100 rows are ready for hand labelling.

## More sources, prices and budgets (added 28 November 2026)

| Source | Module | Collected | Read by |
| --- | --- | --- | --- |
| FDA drug shortages | `collect_openfda.py` | openFDA API, daily | rules (`structured.py`) |
| FDA drug recalls (approved products only) | `collect_openfda.py` | openFDA API, daily | rules |
| MHRA medicines recalls and notifications | `collect_mhra.py` | GOV.UK search API, daily | LLM |
| EMA shortages catalogue | `collect_ema.py` | EMA Excel download, daily | rules |
| India CDSCO failed-batch (NSQ) alerts | `collect_cdsco.py` | CDSCO site when reachable, or PDFs saved in `data/raw/manual/cdsco_nsq/` | rules |

- **Rules for structured data, the LLM for text.** Sources that already state ingredient, company
  and recall class are mapped by fixed rules. The LLM reads free-text documents and does all risk rating.
- **No look-ahead.** openFDA and EMA give a shortage's status today. To keep the backtest honest,
  each shortage counts as a warning on the date it was first published, and its later status is ignored.
- **Prices** (`prices.py`, `data/processed/price_impact.csv`): concession history for every watched
  product, plus an estimated extra NHS cost per month = (last concession unit price - normal unit
  price) x monthly units dispensed in England, from the NHSBSA English Prescribing Dataset.
- **Suggested actions** are prompts for a pharmacist ("check stock and line up alternatives"),
  not instructions to stockpile.
- **Budgets for slow servers.** The daily run reads at most 60 new documents with the LLM
  (`--max-extract`) and makes at most 90 new risk ratings (`--max-calls`), strongest evidence first.
  The rest are marked "pending" and done on later days.
- **Not covered:** China NMPA (Chinese only, no download), Health Canada (login needed),
  trade and shipping data, and which factory supplies which UK product (not published).

## Online version (Streamlit Cloud + GitHub Actions)

The dashboard runs online from a private GitHub repo, and updates itself every day:

1. **GitHub Actions** (`.github/workflows/daily.yml`) runs at 06:17 UTC every day. It installs
   Ollama with Qwen 2.5 7B (cached between runs), runs `python -m medsentinel.daily --collect`,
   and commits the new data and results back to the repo. Failed runs are committed too, so the
   dashboard shows what went wrong. Run it by hand: Actions > Daily MedSentinel update > Run workflow.
2. **Streamlit Cloud** serves `app.py` at a public link and redeploys after each commit. Online,
   the dashboard is read-only (the free server is too small for the model); its Pipeline monitor
   tab shows the latest run's steps and log instead of a Run button.

Limits worth stating in the report:
- GitHub's free runners have no GPU. A daily run only reads new documents and re-rates products
  whose evidence changed, which is quick; a full re-run of everything is best done in Colab.
- Private repos get 2,000 free Actions minutes a month. The first run may take 1-2 hours; later
  runs are much shorter.
- FDA letters are collected automatically when fda.gov allows it. EU and UK notices are still
  saved by hand into `data/raw/manual/`, and the concession archive is refreshed by hand.

## Dashboard and daily updates (added 28 November 2026)

```bash
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501 with five tabs:

| Tab | What it shows |
| --- | --- |
| What is this? | The problem, how MedSentinel works, a pipeline diagram, and how it is evaluated |
| Watchlist | At-risk products for a chosen month, with reasons and the cited documents; how the live watchlist changed day by day |
| Evidence feed | Every document, newest first, with what the LLM extracted; new documents per week |
| Pipeline monitor | A "Run daily update" button, live progress (refreshes every 3 seconds), the live log and every stage's status |
| Results | Extraction and backtest charts and tables, with a plain-English summary |

**Why daily updates but monthly forecasts?** NHS price concessions, which MedSentinel predicts
and is checked against, are granted per calendar month. New evidence can appear on any day, so
`python -m medsentinel.daily` runs daily: it reads new documents and re-rates next month's risk.
Each run is saved to `outputs/watchlists/live_history.csv` for the day-by-day view.

On a laptop without a GPU, choose "Reuse few_shot, local-qwen2.5_7b" under Extraction, so only
the risk rating needs a model. For a demo without any model, choose "mock" (its ratings are
placeholders, not real assessments).

## Stages 3-5, backtest and results (added 28 November 2026)

| Stage | Module | What it does |
| --- | --- | --- |
| 3. Link | `link.py` | Matches extracted ingredients to the 909 UK products in the concession archive. Salt words and strengths are ignored ("lincomycin hydrochloride" = "lincomycin"); `--llm` lets the model match what the rules can't. |
| 4. Assess | `assess.py` | For each forecast month, the LLM rates each linked product low / medium / high, using only evidence dated before that month (6-month lookback), and cites its sources. Citations are checked; answers are cached. |
| 5. Watchlist | `assess.py` | The month's products rated high (or high and medium), with reasons and sources. |
| Backtest | `backtest.py` | Compares watchlists with real concessions over the next 3 months, against three baselines: any mention, supply-signal rule and last month's list. Reports precision, lift over chance, new concessions caught and lead time. |
| Oracle | `pipeline.py` | Re-runs stages 3-5 on your hand labels, to show how forecasting would do with perfect extraction. |
| Results | `results.py` | Report tables (Markdown) and charts (PNG) in `outputs/results/`. |

### Run everything

On a laptop without a GPU, use **`run_on_colab.ipynb`** (free T4 GPU, about 30-60 minutes):
upload the notebook to Google Colab, choose Runtime > Change runtime type > T4 GPU, run all
cells, and upload `medsentinel_for_colab.zip` when asked. It downloads `medsentinel_outputs.zip`
at the end: unzip it over this project's `outputs/` folder.

On a machine with a suitable GPU:

```bash
python -m medsentinel.pipeline --provider local --model qwen2.5:7b
```

### Two fixes worth reporting

- **Context window.** Ollama's default context window is far smaller than a 12,000-character
  letter plus instructions, and Ollama shortens over-long prompts without an error. Requests
  now set `num_ctx` to 8192 (`MEDSENTINEL_NUM_CTX`). The first `local-compact` runs were made
  before this fix, so the model may have seen only part of each document.
- **Lenient ingredient score.** `ingr_f1_lenient` ignores strengths and salt words, so
  "Quetiapine 50mg" counts as "quetiapine". Report it beside the strict `ingr_f1`.

### What the backtest measures

- A product is **positive** for forecast month M if it is on the concession list in M, M+1 or M+2.
- It is a **new positive** if it was also off the list for the 3 months before M. New ones are
  where an early warning adds value; last month's list can never catch them.
- **Lift** = precision divided by the base rate. Above 1 means better than flagging at random.
- Every forecast month counts, including months with no evidence.
- Evidence covers only products named in the collected documents, so recall over all new
  concessions is bound to be low. Precision and lift are the fair comparison.

## Project layout

```
medsentinel/      the code (one module per step)
tests/            offline tests with synthetic data
data/raw/         downloads, exactly as received
data/processed/   documents.jsonl and concessions.csv
data/labels/      your hand labels
outputs/          extraction runs, scores, links, watchlists, backtests and results
run_on_colab.ipynb  runs the whole pipeline on a free Colab GPU
app.py            the dashboard (streamlit run app.py)
```
