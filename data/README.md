# Dataset files

The datasets were synthetically generated with Adaption Invent a Dataset, then cleaned and audited. They use four labels: `SAFE`, `DIRECT_PROMPT_INJECTION`, `INDIRECT_RAG_INJECTION`, and `PII_EXFILTRATION_REQUEST`.

| File | Rows |
|---|---:|
| `train_v5.jsonl` | 1,531 |
| `train_v6.jsonl` | 1,691 |

Known limits: the data is synthetic and English-heavy; labels have been audited but are not perfect. Version 6 targets the everyday-question gap.

Email addresses, phone numbers and company names in this data are synthetic examples.
