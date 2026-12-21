# MedSentinel

[Live Dashboard](https://medsentinel-nhs.streamlit.app)

MedSentinel explores whether regulatory notices can provide early warnings of generic medicine supply disruptions in England.

The project uses manufacturing warning letters, regulatory notices, drug recalls and shortage reports to identify medicines that may receive price concessions in the coming months. It combines rule-based processing, large language models (LLMs) and historical price concession data to assess and evaluate these signals.

Price concessions are used as an indicator of supply problems, rather than a complete record of medicine shortages.

## How it works

1. Collect notices from regulatory agencies.
2. Extract information about manufacturers, active ingredients, manufacturing issues and potential supply disruptions.
3. Match the extracted ingredients to medicines in the UK price concession archive.
4. Assess product-level risk using historical regulatory evidence.
5. Generate a monthly watchlist with supporting evidence.
6. Evaluate the watchlist against historical price concessions.

Structured sources are processed using rules. LLMs are used for document extraction and risk assessment.

## Data sources

| Source | Data |
| --- | --- |
| FDA | Drug manufacturing warning letters |
| openFDA | Drug shortages and recalls of approved products |
| EMA EudraGMDP | GMP non-compliance statements |
| EMA | Medicine shortages catalogue |
| UK Medicine Supply Notifications | Medicine supply disruptions |
| MHRA | Medicine recalls and safety notifications |
| CDSCO (India) | Failed-batch and quality alerts |
| Community Pharmacy England | Historical price concessions |
| NHSBSA | English Prescribing Dataset |

### Initial dataset

The initial data collection on 23 November 2026 included:

- 93 FDA drug manufacturing warning letters issued between November 2025 and November 2026.
- 9,628 price concession records covering 82 months.
- 909 products in the price concession archive.
- 100 documents selected for manual labelling.

The 100-document evaluation sample consists of:

| Document type | Count |
| --- | ---: |
| FDA warning letters | 67 |
| EMA GMP non-compliance statements | 11 |
| UK medicine supply notices | 22 |
| Total | 100 |

Price concession counts for November 2025 through October 2026 were checked against the Community Pharmacy England dashboard.

## Installation

Create a virtual environment and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
.venv\Scripts\activate
```

Run the tests:

```bash
python -m pytest -q
```

## Data collection

### FDA warning letters

Download the Excel export from the FDA Warning Letters page and save it in `data/raw/fda/`.

```bash
python -m medsentinel.collect_fda listing --from-export data/raw/fda/<file>.xlsx --since 2023-01-01
```

If the export does not contain the letter URLs, collect the listing directly from the FDA website.

```bash
python -m medsentinel.collect_fda listing --from-web --since 2023-01-01
```

Download the letters:

```bash
python -m medsentinel.collect_fda fetch --limit 300
```

Only CDER warning letters related to drug manufacturing (CGMP) are retained. Previously downloaded documents are cached.

The FDA feed and Excel export failed during the initial collection. The public warning letter table and individual letter pages were accessible, allowing the initial dataset to be collected and saved locally.

### EU and UK regulatory notices

Save downloaded PDF, HTML or TXT files in the corresponding directories:

```text
data/raw/manual/eu_gmp_noncompliance/
data/raw/manual/uk_supply_notice/
```

An optional `index.csv` can contain the following fields:

```text
filename,date,title,url
```

Run the local document collector:

```bash
python -m medsentinel.collect_local
```

Publication dates are required for determining which documents were available at the time of each historical forecast.

CDSCO alert PDFs can be saved in `data/raw/manual/cdsco_nsq/`.

Other data sources are handled by the following modules:

| Module | Source |
| --- | --- |
| `collect_openfda.py` | FDA shortages and recalls |
| `collect_mhra.py` | MHRA notices |
| `collect_ema.py` | EMA shortages |
| `collect_cdsco.py` | CDSCO quality alerts |

### Price concessions

Download the historical price concession archive from Community Pharmacy England and save it in `data/raw/concessions/`.

```bash
python -m medsentinel.collect_concessions data/raw/concessions/<file>.xlsx
```

Compare the imported monthly counts with the CPE dashboard to check that the spreadsheet has been parsed correctly.

## Manual labelling

Generate a sample of 100 documents:

```bash
python -m medsentinel.labelling --n 100
```

Document text is saved in `data/labels/to_read/`, with the corresponding labels in `data/labels/labels.csv`.

The labelling criteria are documented in [LABELLING_GUIDE.md](LABELLING_GUIDE.md).

Manual labelling is performed before reviewing model outputs to avoid introducing bias into the evaluation.

## Document extraction

The extraction stage compares zero-shot and few-shot prompts against manually labelled documents.

Three model providers are supported:

- `local`: Local model inference through Ollama or a compatible service.
- `hosted`: Model inference through a hosted HTTPS API.
- `mock`: Fixed responses for testing without running a model.

### Configuration

| Environment variable | Description |
| --- | --- |
| `MEDSENTINEL_MODEL` | Model identifier |
| `MEDSENTINEL_LOCAL_URL` | Local inference service URL |
| `MEDSENTINEL_HOSTED_URL` | Hosted API endpoint |
| `MEDSENTINEL_HOSTED_HEADERS` | Authentication and API version headers |
| `MEDSENTINEL_NUM_CTX` | Context window size, default 8192 |

The model can also be specified using `--model`.

For hosted inference, the API response must return text blocks in `content`. Token usage can optionally be returned in `usage`.

API credentials should be stored in environment variables and excluded from version control.

### Running extraction

Test the pipeline without a model:

```bash
python -m medsentinel.extract --provider mock --labelled-only
```

Run local models:

```bash
python -m medsentinel.extract --provider local --prompt zero_shot --labelled-only
python -m medsentinel.extract --provider local --prompt few_shot --labelled-only
```

Run hosted models:

```bash
python -m medsentinel.extract --provider hosted --prompt zero_shot --labelled-only
python -m medsentinel.extract --provider hosted --prompt few_shot --labelled-only
```

Evaluate the saved outputs:

```bash
python -m medsentinel.score
```

The few-shot prompt contains examples from two FDA warning letters published in 2022. These documents are excluded from the evaluation sample.

For documents exceeding 12,000 characters, the beginning and ending sections are retained. Evidence quotations are checked against the text supplied to the model.

### Extraction metrics

| Metric | Description |
| --- | --- |
| `json_valid` | Valid JSON response rate after one retry |
| `company_acc` | Manufacturer identification accuracy |
| `country_acc` | Country identification accuracy |
| `ingr_precision` | Ingredient extraction precision |
| `ingr_recall` | Ingredient extraction recall |
| `ingr_f1` | Ingredient extraction F1 score |
| `ingr_f1_lenient` | Ingredient F1 after removing strengths and salt names |
| `problem_acc` | Manufacturing problem classification accuracy |
| `severity_acc` | Severity classification accuracy |
| `severity_within1` | Severity accuracy within one level |
| `signal_precision` | Supply disruption signal precision |
| `signal_recall` | Supply disruption signal recall |
| `grounded` | Proportion of evidence quotations found in the supplied text |
| `latency_s` | Processing time |
| `tokens` | Token usage |

Extraction results are saved in:

```text
outputs/scores/summary.csv
```

Document-level errors are available in the `*__per_doc.csv` files.

## Product matching

Extracted ingredients are matched against products in the UK price concession archive.

The matching process normalises ingredient names by removing strengths and salt names.

For example:

- Quetiapine 50mg → Quetiapine
- Lincomycin hydrochloride → Lincomycin

Rule-based matching is used first. The `--llm` option allows the model to resolve matches that cannot be identified through rules.

Product matching is implemented in `link.py`.

## Risk assessment

Each matched product is assessed using regulatory evidence from the preceding six months.

Products are assigned one of three risk levels:

- Low
- Medium
- High

The assessment includes the reason for the assigned risk level and the relevant source documents.

Only evidence published before the forecast month is used. Model responses are cached, and cited documents are checked against the available evidence.

The watchlist contains high-risk products, with an option to include medium-risk products.

Suggested actions are intended for pharmacist review and are not recommendations to stockpile medicines.

## Backtesting

The backtest evaluates whether regulatory evidence can identify future price concessions before they occur.

For a forecast month M:

- A positive is a product receiving a price concession in M, M+1 or M+2.
- A new positive is a product that receives a concession during this period but was absent from the concession list during the preceding three months.

For openFDA and EMA shortage records, only the original publication date is used. Later shortage status information is excluded to prevent look-ahead bias.

### Baselines

The model-based watchlist is compared against three baselines:

1. Any product mentioned in the collected regulatory documents.
2. Products identified using a rule-based supply disruption signal.
3. Products appearing on the previous month's concession list.

### Evaluation metrics

- Precision
- Lift over the concession base rate
- New concessions identified
- Lead time

Lift is calculated as:

```text
Lift = Precision / Base rate
```

A lift greater than 1 indicates better performance than selection at random.

All forecast months are included in the evaluation, including months without available regulatory evidence.

The pipeline can also use manual extraction labels instead of model-generated labels to evaluate how extraction errors affect forecasting performance.

## Price impact

Historical concession prices and NHSBSA prescribing data are used to estimate the potential additional monthly NHS cost for watched products.

```text
Estimated additional monthly cost =
(Concession unit price - Normal unit price)
× Monthly units dispensed in England
```

These figures are estimates rather than confirmed NHS expenditure.

Results are saved in:

```text
data/processed/price_impact.csv
```

## Running the pipeline

Run the complete pipeline with a local model:

```bash
python -m medsentinel.pipeline --provider local --model qwen2.5:7b
```

The main pipeline modules are:

| Module | Function |
| --- | --- |
| `extract.py` | Document extraction |
| `score.py` | Extraction evaluation |
| `link.py` | Ingredient and product matching |
| `assess.py` | Risk assessment and watchlist generation |
| `backtest.py` | Historical evaluation |
| `prices.py` | Price and cost analysis |
| `pipeline.py` | Pipeline execution |
| `results.py` | Result tables and charts |
| `daily.py` | Daily collection and risk updates |

### Google Colab

The pipeline can also be run using a GPU through [run_on_colab.ipynb](run_on_colab.ipynb).

1. Open the notebook in Google Colab.
2. Select a T4 GPU runtime.
3. Run the notebook cells.
4. Upload `medsentinel_for_colab.zip` when prompted.
5. Download `medsentinel_outputs.zip` after completion.
6. Extract the results into the project's `outputs/` directory.

## Dashboard

The dashboard is available at:

[https://medsentinel-nhs.streamlit.app](https://medsentinel-nhs.streamlit.app)

The Streamlit dashboard contains five sections:

| Section | Description |
| --- | --- |
| What is this? | Project overview and methodology |
| Watchlist | Product risk ratings, supporting evidence and historical changes |
| Evidence feed | Collected regulatory documents and extracted information |
| Pipeline monitor | Pipeline progress, execution logs and status |
| Results | Extraction metrics and historical backtest results |

To run the dashboard locally:

```bash
streamlit run app.py
```

Previously extracted results can be reused by selecting `Reuse few_shot, local-qwen2.5_7b` in the extraction settings.

The mock provider is available for testing the dashboard without model inference. Mock risk ratings should not be interpreted as actual assessments.

## Daily updates

The pipeline collects new regulatory evidence daily and updates product risk assessments.

Forecasts are generated monthly because NHS price concessions are issued by calendar month.

```bash
python -m medsentinel.daily --collect
```

Daily watchlist history is saved in:

```text
outputs/watchlists/live_history.csv
```

The default daily processing limits are:

- 20 new document extractions (`--max-extract`)
- 40 new risk assessments (`--max-calls`)

Documents and assessments exceeding these limits are marked as pending and processed during subsequent runs.

## Deployment

The dashboard is deployed using Streamlit Cloud, with automated updates through GitHub Actions.

The workflow is defined in:

```text
.github/workflows/daily.yml
```

The workflow runs daily at 06:17 UTC.

Each run:

1. Sets up Ollama with Qwen 2.5 7B.
2. Collects new regulatory documents.
3. Processes new evidence.
4. Updates product risk assessments.
5. Saves updated results and execution logs.
6. Commits the changes to the repository.

The workflow can also be triggered manually from GitHub Actions.

The deployed dashboard is read-only. Model inference and daily processing run through GitHub Actions rather than directly on the Streamlit server.

## Limitations

- Price concessions are an indirect indicator of medicine supply problems and do not represent all confirmed shortages.
- Regulatory notices do not cover every medicine or manufacturing facility supplying the UK.
- The relationship between overseas manufacturing facilities and specific UK products is not always publicly available.
- EU and UK notices require manual collection.
- The price concession archive requires manual updates.
- China NMPA, Health Canada, shipping and trade data are not currently included.
- The forecasting coverage is limited to products that can be linked to collected regulatory evidence.
- Earlier `local-compact` extraction runs may have been affected by Ollama's smaller default context window. The context window was subsequently increased to 8192 tokens.

## Repository structure

```text
MedSentinel/
├── medsentinel/           # Data collection, extraction and evaluation
├── tests/                 # Offline tests using synthetic data
├── data/
│   ├── raw/               # Original source documents
│   ├── processed/         # Processed datasets
│   └── labels/            # Manually labelled documents
├── outputs/
│   ├── scores/            # Extraction evaluation
│   ├── watchlists/        # Product watchlists
│   └── results/           # Backtest tables and charts
├── .github/workflows/     # Automated daily updates
├── app.py                 # Streamlit dashboard
├── requirements.txt       # Python dependencies
├── LABELLING_GUIDE.md     # Manual labelling criteria
├── run_on_colab.ipynb     # GPU execution notebook
└── README.md
```
