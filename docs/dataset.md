# HealthQuestDB benchmark

The original archive contains 890 public-health question–answer pairs. Sections 4.1–4.2 of the MEGA-RAG paper describe curation from PubMed and the WHO Institutional Repository for Information Sharing (IRIS), the test set, and the annotation process. [Dataset archive](../test.zip) · [Published study](https://doi.org/10.3389/fpubh.2025.1635381)

## Archive layout

Each `test_batch_N.json` is an object keyed by decimal-string record ID. Use the IDs as the keys when matching predictions to references.

| Field | Meaning |
| --- | --- |
| `QUESTION` | Public-health question supplied to the model |
| `LONG_ANSWER` | Reference answer with additional explanation or context |
| `final_decision` | Reference decision, `yes` or `no` |

| Batch | Records | `yes` | `no` |
| ---: | ---: | ---: | ---: |
| 0 | 99 | 64 | 35 |
| 1 | 99 | 60 | 39 |
| 2 | 99 | 61 | 38 |
| 3 | 99 | 71 | 28 |
| 4 | 99 | 56 | 43 |
| 5 | 99 | 63 | 36 |
| 6 | 99 | 65 | 34 |
| 7 | 99 | 53 | 46 |
| 8 | 98 | 59 | 39 |
| **Total** | **890** | **552** | **338** |

The archive has 890 unique record IDs. Its SHA-256 is `3def51eb8d2b5988d0798ca55dd2c82e41cb0888fd231eccbcb9df09d8c37f75`.

## Inspect and load

Run the commands from the repository root with Python 3.10 or newer. The CLI reads the ZIP directly and writes aggregate counts to standard output as JSON.

```sh
python -m healthquestdb inspect
python -m healthquestdb inspect --batch 0
python -m healthquestdb inspect --dataset /path/to/test_batch_0.json
```

From Python, `load_dataset()` returns a dictionary keyed by record ID. Pass `batch=0` to select the first batch. To import from a notebook or any other working directory, run `python -m pip install -e .` from the repository root first and pass the dataset path explicitly.

```python
from healthquestdb import load_dataset

records = load_dataset("test.zip", batch=0)
```

## Score predictions

Use a JSON object keyed by record ID. Values may be a decision string or a notebook-style object containing `final_decision` or `FINAL_DECISION`. These example IDs are illustrative.

```json
{
  "101": "yes",
  "102": {"FINAL_DECISION": "no"}
}
```

```sh
python -m healthquestdb evaluate predictions/all_batches.json
python -m healthquestdb evaluate predictions/batch_0.json --batch 0
```

The evaluator requires exactly one valid decision for every ID in the selected set and matches by ID regardless of JSON key order. It reports accuracy, precision, recall, F1, and the confusion matrix using `yes` as the positive class. Precision, recall, and F1 use `0.0` when their denominator is zero. These metrics score the binary decisions only.

## Research use

Keep all nine test batches out of training, prompt tuning, and the retrieval index. Run inference on `QUESTION`, then use `LONG_ANSWER` and `final_decision` during evaluation. The paper describes a separate evidence collection, so use independently curated retrieval material and record its provenance when comparing systems. The benchmark files contain the three fields documented above. Source snapshots, a per-record provenance table, and the external retrieval corpus are absent from this archive.
