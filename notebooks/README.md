# MEGA-RAG research notebook

[RAG.ipynb](RAG.ipynb) provides a Jupyter walkthrough of the same [Python implementation](../healthquestdb/megarag.py) used by the command line.

From the repository root in a Python 3.10–3.12 environment, install the notebook dependencies and tokenizer. Set the model and evidence options in the [reproduction guide](../docs/reproduce.md), then start Jupyter.

```bash
python -m pip install -r notebooks/requirements.txt
python -m nltk.downloader punkt_tab
python -m jupyterlab notebooks/RAG.ipynb
```

The notebook previews three questions by default. Enable `BUILD_INDEX` to index an independent evidence corpus and `RUN_BATCH` to generate predictions. In retrieval modes, set `LOAD_TRUSTED_INDEX` for an index you built or verified. Set `LIMIT = None` before generation and `SCORE_BATCH = True` after generation to evaluate a complete batch.
