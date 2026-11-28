# Labelling guide (ground truth for the extraction stage)

You label about 100 documents by hand. The LLM's extraction is then scored against your labels,
so your labels are the "correct answers". Consistency matters more than speed.

## Rules

1. **Label before you look at any LLM output.** Otherwise your labels drift towards the model.
2. **Use only what the document says.** Don't add facts you know from elsewhere.
3. **Keep a log.** When a case is unclear, decide, then write the rule in the `notes` column
   and apply it the same way every time. These decisions are good material for your report.
4. **Time yourself on the first 10.** Report the average minutes per document. It helps
   argue why automating this with an LLM is worthwhile.
5. Open the sheet in Excel and save it as **CSV UTF-8**.

## Columns

| Column | What to write | Example |
| --- | --- | --- |
| `company` | Manufacturer or supplier the document is about, as written | `Example Pharma Private Limited` |
| `site_country` | Country of the manufacturing site, in English | `India` |
| `ingredients` | Active ingredients or medicines named as made at the site or affected. Generic names, no strengths, separated by `;`. Leave blank if none are named | `metformin; amlodipine` |
| `problem_type` | One of the values below | `data_integrity` |
| `severity` | `low`, `medium` or `high` (below) | `medium` |
| `supply_risk_signal` | `true` or `false` (below) | `false` |
| `notes` | Anything unclear, and the rule you applied | `two sites named; used the inspected one` |

### problem_type (pick the main one)

| Value | Use when the document is mainly about |
| --- | --- |
| `data_integrity` | records falsified, deleted, missing or not reliable |
| `contamination_or_sterility` | microbial, particulate or cross contamination; sterility failures |
| `testing_or_quality_control` | inadequate testing; out-of-specification results not investigated |
| `process_or_validation` | manufacturing process not validated or not controlled |
| `equipment_or_facility` | equipment, cleaning, building or water system problems |
| `discontinuation` | a supplier is stopping a product |
| `supply_disruption` | a supplier reports a shortage, delay or interruption |
| `other` | a problem that fits none of the above |
| `none` | the document reports no problem |

If two types apply equally, pick the one listed first in the letter's numbered violations.

### severity

| Value | Meaning |
| --- | --- |
| `low` | paperwork or minor issues; production very unlikely to stop |
| `medium` | serious quality failures that could lead to recalls or a slowdown |
| `high` | production stopped or blocked: import alert, recall, shutdown, discontinuation, shortage |

### supply_risk_signal

`true` only if the document **says or clearly implies** supply could be interrupted: an import
alert, a recall, halted production, a refusal of new approvals tied to supply, a discontinuation
or a shortage. A serious warning letter with none of these is `false`, even if severity is `medium`.

## Tips for FDA warning letters

- The company and site address are at the top; the country is usually in the address.
- Products are often named in the violations or in a list near the end. Many letters name
  no products at all: leave `ingredients` blank rather than guess.
- Phrases such as "placed on Import Alert", "refuse admission" or "recall" point to `high`
  and `supply_risk_signal = true`.

## Optional: check your own consistency

Ask a classmate to label 20 of the same documents. The agreement between you (for example
Cohen's kappa on `severity`) shows how hard the task is, and is a fair ceiling for the LLM.
