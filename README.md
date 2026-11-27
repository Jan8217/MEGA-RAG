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

## Research notebook

The [MEGA-RAG notebook](notebooks/RAG.ipynb) adapts the authors' original
experimental code into a configurable workflow. It includes evidence index
construction, retrieval and reranking, candidate generation, and answer
refinement. It also includes dense-retrieval and LLM-only comparisons and can
write batch predictions for the evaluator.

Follow the [notebook setup guide](notebooks/README.md) for dependencies, corpus
format, model configuration, and optional knowledge-graph settings. Model runs
require an external evidence corpus and language model access. Reproducing the
paper's results requires the original corpus snapshot, model and service
configuration, and experimental settings.

## Paper results

MEGA-RAG achieved 0.7913 accuracy, 0.7541 precision, 0.8304 recall, and 0.7904 F1
in Table 2. The [paper results guide](docs/paper-results.md) includes the full
comparison, framework stages, and evaluation setup.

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
