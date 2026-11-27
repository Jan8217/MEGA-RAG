# Run the MEGA-RAG experiments

The Python implementation supports `mega_rag`, `dense_rag`, and `llm_only`.
All three modes write the same prediction format, which the HealthQuestDB
evaluator matches against the reference decisions by record ID.

## 1. Check the benchmark

Run these commands from the repository root in Python 3.10–3.12. This step uses
the standard library and reads the shipped benchmark ZIP directly.

```console
python -m healthquestdb inspect --batch 0
python -m healthquestdb run --mode mega_rag --batch 0 --limit 3 --output artifacts/preview.json --dry-run
python -m healthquestdb demo
```

The preview selects three questions without loading a model, calling a provider,
or writing predictions. In an actual run, `--limit` is useful for checking the
setup. Omit it when generating the complete batch the evaluator expects.
The offline demo runs the predictor and scorer with two synthetic questions
and fixed responses. Use `python -m healthquestdb demo --output-dir artifacts/demo`
to keep its input and predictions in a new directory.

## 2. Set up a model and evidence

Install the Python dependencies and the English sentence tokenizer.

```console
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab
```

Set `OPENAI_API_KEY` and `MEGARAG_LLM_MODEL` in your shell before running
inference. Set `OPENAI_BASE_URL` for an OpenAI-compatible provider with a custom
endpoint. Use a chat model that supports temperature controls. The paper uses
LLaMA3-70B for all three LLM-based methods. Supply the model ID that your provider
uses for that checkpoint if you are matching the study's choice.

For `mega_rag` and `dense_rag`, place the independent retrieval corpus under
`evidence/` as selectable-text PDFs or JSON arrays of text strings. The
reference answers and labels in `test.zip` belong in evaluation. Build an index
once using the following command.

```console
python -m healthquestdb build-index --corpus-dir evidence --index-dir artifacts/faiss
```

The default embedding model is `BAAI/bge-m3`. To use another model, pass the same
`--embedding-model` when building and running the index. Retrieval models may
download weights on first use. To rebuild an index, choose a new output directory.
An index saved by LangChain contains a pickled document store. Pass
`--allow-index-load` for an index you built or verified. `llm_only` runs with a
chat model and the benchmark archive.

New indexes include `manifest.json` with the embedding model, chunking and
index settings, evidence filenames and checksums, artifact checksums, and
build dependency versions. Retrieval checks the manifest against the selected
embedding model and local files before loading the index. Older trusted
indexes can still be used. Their file checksums identify the bytes used in a
run, while the original build configuration comes from your own records.

Knowledge-graph retrieval is optional. Set `MEGARAG_KG_URL` and `MEGARAG_KG_KEY`
to enable the original service adapter. It sends the query as `query` and the
service key as `sign`, and reads a JSON list of `[id, subject, predicate, object]`
rows. `MEGARAG_TRANSLATION_URL` enables the translation adapter, which expects a
response like `{"data": "translated text"}`.
Set these variables to trusted services. The indexed text branches can run with
the graph variables unset.

## 3. Generate and score a batch

```console
python -m healthquestdb run --mode mega_rag --allow-index-load --batch 0 --output artifacts/mega_rag_batch_0_predictions.json
python -m healthquestdb evaluate artifacts/mega_rag_batch_0_predictions.json --batch 0
```

To compare baselines on the same batch, run `dense_rag` with the same index or
`llm_only` without an index, using different output paths. Omit `--batch` in
both commands to generate and score all 890 records. Set `--seed` to hold
each question's candidate temperature samples fixed across runs and resumes.
Model responses still depend on the provider and model configuration. The
evaluator reports binary accuracy, precision, recall, F1, and the confusion
matrix.

## 4. Resume a model run

Each live CLI run records successful predictions in a SQLite checkpoint beside
its output. If it stops partway through, rerun the command with the same data,
options, and output path and add `--resume`. The runner reuses completed IDs
only when the dataset, selected records, model settings, code, and index match.

```console
python -m healthquestdb run --mode mega_rag --allow-index-load --batch 0 --output artifacts/mega_rag_batch_0_predictions.json --resume
```

For an output named `predictions.json`, the companion files are
`predictions.json.checkpoint.sqlite3` and `predictions.json.run.json`. The run
record contains the prediction file checksum, safe settings, selection, index
identifiers, and software versions. Use a different output path for each
independent run.

## Published results

The Python implementation follows the runnable workflow in the original
experimental notebook. That workflow uses MiniLM cosine similarity to measure
candidate disagreement and evidence coverage, then performs one clarification
and extra retrieval pass when the discrepancy exceeds its threshold. The paper
also describes BERTScore alignment and an iterative clarification schedule.
[MEGA-RAG paper, Sections 3–4](https://doi.org/10.3389/fpubh.2025.1635381)

Reproducing the exact values in Table 2 requires the original PubMed and WHO
IRIS corpus snapshot, index settings, model checkpoint and serving settings,
and knowledge-graph service. The released files include the QA benchmark and
the three LLM-based workflows. The original notebook contains plot values for
PubMedBERT and PubMedGPT, so a full reproduction of Table 2 also requires their
separate baseline implementations. See the [published results](paper-results.md)
for the recorded metrics.

The [archived original notebook](../notebooks/original/RAG.ipynb) preserves earlier
experiments and their evaluation code. Use the
[Table 2 artifact checklist and manifest](paper-artifacts.md) to record the
original corpus, scored cohort, model configuration, and per-record predictions.
