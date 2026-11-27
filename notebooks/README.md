# MEGA-RAG research notebook

[RAG.ipynb](RAG.ipynb) provides a Jupyter walkthrough of the same [Python implementation](../healthquestdb/megarag.py) used by the command line.

From the repository root in a Python 3.10–3.12 environment, install the notebook dependencies and tokenizer. Set the model and evidence options in the [reproduction guide](../docs/reproduce.md), then start Jupyter.

```bash
python -m pip install -r notebooks/requirements.txt
python -m nltk.downloader punkt_tab
python -m jupyterlab notebooks/RAG.ipynb
```

The notebook previews three questions by default. Enable `BUILD_INDEX` to index an independent evidence corpus and `RUN_BATCH` to generate predictions. In retrieval modes, set `LOAD_TRUSTED_INDEX` for an index you built or verified. Set `RESUME = True` with the same settings to continue a saved run. Set `LIMIT = None` before generation and `SCORE_BATCH = True` after generation to evaluate a complete batch.

## Archived source

[original/RAG.ipynb](original/RAG.ipynb) preserves all 49 cells of the original
experiment notebook in their original order. It includes the earlier index
builders, model baselines, binary and long-form evaluation, visualizations,
and iteration diagnostics. The public copy clears recorded outputs and execution
counts, removes Colab session metadata, and substitutes `research_inputs/` and
environment settings for private paths and service addresses.

The historical cells refer to a Colab workspace, external `main_v2.py` through
`main_v8.py` scripts, corpus and index files, `config.yaml`, and services. Use
the current [reproduction guide](../docs/reproduce.md) for setup and runnable
commands.
