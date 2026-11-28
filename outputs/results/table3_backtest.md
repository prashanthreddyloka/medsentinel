**few_shot__local-qwen2.5_7b__local-qwen2.5_7b**

| Method | Flagged/month | Precision (any) | Lift (any) | Precision (new) | Lift (new) | New caught | New total | Episodes warned | Mean lead (months) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLM agent: high | 0.6 | 1.0 | 4.31 |  |  | 0 | 1518 | 0 |  |
| LLM agent: high + medium | 5.6 | 0.45 | 1.94 | 0.0417 | 0.36 | 2 | 1518 | 2 | 1.0 |
| Rule: supply signal | 5.9 | 0.4434 | 1.91 | 0.0566 | 0.49 | 3 | 1518 | 3 | 1.0 |
| Rule: any mention | 5.9 | 0.4434 | 1.91 | 0.0566 | 0.49 | 3 | 1518 | 3 | 1.0 |
| Last month's list | 137.0 | 0.852 | 3.67 |  |  | 0 | 1518 | 0 |  |

**oracle__hand-labels__local-qwen2.5_7b**

| Method | Flagged/month | Precision (any) | Lift (any) | Precision (new) | Lift (new) | New caught | New total | Episodes warned | Mean lead (months) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLM agent: high | 0.0 |  |  |  |  | 0 | 1518 | 0 |  |
| LLM agent: high + medium | 6.0 | 0.4444 | 1.91 | 0.0577 | 0.5 | 3 | 1518 | 3 | 1.0 |
| Rule: supply signal | 6.0 | 0.4444 | 1.91 | 0.0577 | 0.5 | 3 | 1518 | 3 | 1.0 |
| Rule: any mention | 6.2 | 0.4324 | 1.86 | 0.0545 | 0.47 | 3 | 1518 | 3 | 1.0 |
| Last month's list | 137.0 | 0.852 | 3.67 |  |  | 0 | 1518 | 0 |  |
