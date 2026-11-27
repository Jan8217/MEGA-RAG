# MEGA-RAG

HealthQuestDB is a benchmark of 890 public-health question–answer pairs. Each
record contains a yes/no decision and a long-form reference answer. The
benchmark accompanies MEGA-RAG, a research framework that retrieves evidence
from several sources and refines candidate answers when they disagree.

Shan Xu, Zhaokun Yan, Chengxiao Dai, and Fan Wu published the study in
*Frontiers in Public Health* on 8 October 2025. [Published article and DOI](https://doi.org/10.3389/fpubh.2025.1635381)

## Quick start

From the repository root with Python 3.10 or later, inspect the original archive
without extracting it or installing dependencies.

```console
python -m healthquestdb inspect
```

The archive contains nine JSON batches with 552 `yes` and 338 `no` decisions.
See the [dataset guide](docs/dataset.md) for the record fields, provenance,
archive checksum, and prediction format.

To score yes/no predictions saved as a JSON object keyed by record ID, run

```console
python -m healthquestdb evaluate predictions.json
python -m healthquestdb evaluate batch-0-predictions.json --batch 0
```

The evaluator reports accuracy, precision, recall, F1, and the confusion
matrix, using `yes` as the positive class. Use the QA archive for evaluation
and a separate evidence corpus for retrieval, following the study design.

## Run MEGA-RAG from Python

The [Python implementation](healthquestdb/megarag.py) adapts the authors'
original experimental workflow. It builds an evidence index, retrieves with
FAISS and BM25, can add knowledge-graph evidence, and reranks passages before
generating and refining candidate answers. It includes dense RAG and LLM-only
comparisons and writes batch predictions for the evaluator.

Check the archive and run options without model access or a model download.

```console
python -m healthquestdb run --mode mega_rag --batch 0 --limit 3 --output artifacts/preview.json --dry-run
```

Follow the [reproduction guide](docs/reproduce.md) to install dependencies,
build a FAISS index, generate a complete batch, and score the predictions.
The [Jupyter notebook](notebooks/RAG.ipynb) uses the same Python implementation.

## Paper results

MEGA-RAG achieved 0.7913 accuracy, 0.7541 precision, 0.8304 recall, and 0.7904 F1
in Table 2. The [paper results guide](docs/paper-results.md) includes the full
comparison, framework stages, and evaluation setup. The
[reproduction guide](docs/reproduce.md#published-results) lists the
external inputs and describes the differences between the available code and the paper.

## Citation

Use the following BibTeX entry when citing HealthQuestDB or MEGA-RAG.
GitHub can also export the citation from [CITATION.cff](CITATION.cff).

```bibtex
@article{xu2025megarag,
  title   = {{MEGA-RAG}: a retrieval-augmented generation framework with
             multi-evidence guided answer refinement for mitigating
             hallucinations of {LLMs} in public health},
  author  = {Xu, Shan and Yan, Zhaokun and Dai, Chengxiao and Wu, Fan},
  journal = {Frontiers in Public Health},
  volume  = {13},
  pages   = {1635381},
  year    = {2025},
  doi     = {10.3389/fpubh.2025.1635381}
}
```
