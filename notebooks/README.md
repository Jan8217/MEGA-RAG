# MEGA-RAG research notebook

[RAG.ipynb](RAG.ipynb) adapts the original experimental code for a local Jupyter environment. It retains PDF and JSON evidence indexing, FAISS and BM25 retrieval, optional knowledge graph evidence, cross-encoder reranking, diverse candidate generation, and discrepancy-guided answer refinement. It includes dense RAG and standalone LLM comparisons.

The notebook variant performs one clarification and additional retrieval pass when candidates disagree or have low evidence coverage. Reproducing the published scores requires matching the study's external evidence snapshot, index settings, knowledge graph service, and model versions. The archive contains the benchmark questions and references.

## Setup

From the repository root in a Python 3.10–3.12 environment, install the notebook dependencies and start Jupyter.

```bash
python -m pip install -r notebooks/requirements.txt
python -m nltk.downloader punkt_tab
python -m jupyterlab notebooks/RAG.ipynb
```

Set `OPENAI_API_KEY` and `MEGARAG_LLM_MODEL` in your shell before starting Jupyter. Use a chat model that supports temperature controls. Set `OPENAI_BASE_URL` when using an OpenAI-compatible provider with its own endpoint.

## Evidence and model configuration

| Variable | Purpose |
| --- | --- |
| `MEGARAG_CORPUS_DIR` | Directory of external evidence PDFs and/or JSON arrays of strings. Defaults to `evidence/`. |
| `MEGARAG_INDEX_DIR` | Directory for the LangChain FAISS index. Defaults to `artifacts/faiss/`. |
| `MEGARAG_EMBEDDING_MODEL` | Model for building and querying the index. Defaults to `BAAI/bge-m3`. |
| `MEGARAG_KG_URL` and `MEGARAG_KG_KEY` | Optional HTTPS knowledge graph endpoint and its key. The notebook documents the expected request and response format. |
| `MEGARAG_TRANSLATION_URL` | Optional endpoint for translating graph queries and results. |

The retrieval modes download embedding and reranking models on first use. Enable `BUILD_INDEX` to create an index from your external corpus. To reuse an existing index, set `LOAD_TRUSTED_INDEX` only for one you trust, because LangChain deserializes the saved document store with pickle. The `llm_only` mode needs only the model provider and benchmark archive.

## Generate and evaluate predictions

Choose a mode in the final cell and set `RUN_BATCH = True`. The defaults use the first five records from batch 0. Set `LIMIT = None` to generate predictions for the whole selected batch. Predictions are saved under `artifacts/` with the benchmark IDs and yes/no decisions.

This command evaluates a complete batch-0 prediction file from the `mega_rag` mode. Run it from the repository root.

```bash
python -m healthquestdb evaluate artifacts/mega_rag_batch_0_predictions.json --batch 0
```
