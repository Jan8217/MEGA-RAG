# MEGA-RAG

[![Repository checks](https://github.com/Jan8217/MEGA-RAG/actions/workflows/checks.yml/badge.svg)](https://github.com/Jan8217/MEGA-RAG/actions/workflows/checks.yml)

## News

- **5 September 2025.** Our paper, *MEGA-RAG: a retrieval-augmented generation framework with multi-evidence guided answer refinement for mitigating hallucinations of LLMs in public health*, was accepted for publication in *Frontiers in Public Health*. [Read the paper](https://doi.org/10.3389/fpubh.2025.1635381)

## Overview

MEGA-RAG retrieves evidence from multiple sources and refines candidate answers
when they disagree. The study evaluates the framework on HealthQuestDB, a
benchmark of 890 public-health question–answer pairs with yes/no decisions and
long-form reference answers.

Shan Xu, Zhaokun Yan, Chengxiao Dai, and Fan Wu published the study in
*Frontiers in Public Health* on 8 October 2025. [Published article and DOI](https://doi.org/10.3389/fpubh.2025.1635381)

[Quick start](#quick-start) · [Framework](#framework) · [Benchmark](#healthquestdb-benchmark) · [Paper results](#paper-results) · [Case studies](#case-studies) · [Citation](#citation)

## Framework

[![MEGA-RAG architecture showing evidence retrieval, candidate generation, alignment scoring, clarification, and answer fusion](docs/figures/figure-1.jpg)](docs/figures/figure-1.jpg)

**Figure 1. MEGA-RAG architecture.** Multiple evidence sources feed a workflow
that generates candidate answers, checks their grounding, and clarifies
disagreements before producing an answer.

[![Three workflows comparing how a standalone LLM, LLM with RAG, and MEGA-RAG produce an answer](docs/figures/figure-2.jpg)](docs/figures/figure-2.jpg)

**Figure 2. Workflow comparison.** The figure traces the answer path in a
standalone LLM, standard RAG, and MEGA-RAG.

## Quick start

From the repository root with Python 3.10 or later, inspect the original archive
without extracting it or installing dependencies.

```console
python -m healthquestdb inspect
```

Run the offline example to generate and score two synthetic predictions with
fixed responses. It uses the Python standard library.

```console
python -m healthquestdb demo
```

To score yes/no predictions saved as a JSON object keyed by record ID, run

```console
python -m healthquestdb evaluate predictions.json
python -m healthquestdb evaluate batch-0-predictions.json --batch 0
```

The evaluator reports accuracy, precision, recall, F1, and the confusion
matrix, using `yes` as the positive class.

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
build a FAISS index, generate or resume a batch, and score the predictions.
The [Jupyter notebook](notebooks/RAG.ipynb) uses the same Python implementation.
The [original experiment notebook](notebooks/original/RAG.ipynb) preserves the
historical index variants, baseline experiments, text evaluation, and plotting
code. See the [notebook guide](notebooks/README.md#archived-source) for its inputs
and publication edits.

## HealthQuestDB benchmark

The archive contains nine JSON batches with 552 `yes` and 338 `no` decisions.
Use the QA archive for evaluation and a separate evidence corpus for retrieval.
The [dataset guide](docs/dataset.md) documents the fields, provenance, archive
checksum, and prediction format.

[![Six HealthQuestDB examples showing record IDs, questions, reference answers, and yes or no decisions](docs/figures/figure-3.jpg)](docs/figures/figure-3.jpg)

**Figure 3. HealthQuestDB records.** Each row pairs a question with a long-form
reference answer and a binary decision.

## Paper results

MEGA-RAG achieved 0.7913 accuracy, 0.7541 precision, 0.8304 recall, and 0.7904 F1
in Table 2. The [paper results guide](docs/paper-results.md) includes the full
comparison, framework stages, and evaluation setup. The
[reproduction guide](docs/reproduce.md#published-results) lists the
external inputs and describes the differences between the available code and the paper.

[![Line chart comparing accuracy, precision, recall, and F1 across five methods](docs/figures/figure-4.jpg)](docs/figures/figure-4.jpg)

**Figure 4. Benchmark scores by method.** The chart compares MEGA-RAG with
PubMedBERT, PubMedGPT, a standalone LLM, and a standard RAG baseline.

[![Three yes or no confusion matrices for a standalone LLM, standard RAG, and MEGA-RAG](docs/figures/figure-5.jpg)](docs/figures/figure-5.jpg)

**Figure 5. Binary confusion matrices.** The MEGA-RAG panel displays different
class totals from the distributed archive. See [Table 2](docs/paper-results.md#reported-results)
for the benchmark scores reported in the article.

## Case studies

[![Worked example tracing the input question, retrieved evidence, candidate answers, clarification, and final answer](docs/figures/figure-6.jpg)](docs/figures/figure-6.jpg)

**Figure 6. MEGA-RAG in a worked example.** The diagram shows how evidence and
candidate answers are carried through the clarification step.

[![Five model responses to the same public-health question with annotations on unsupported claims](docs/figures/figure-7.jpg)](docs/figures/figure-7.jpg)

**Figure 7. Hallucination comparison.** The case study presents five responses
to the same question and the authors' assessment of their evidence support.

Figures 1–7 are reproduced from Xu, Yan, Dai, and Wu (2025), *Frontiers in
Public Health*, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original publication](https://doi.org/10.3389/fpubh.2025.1635381)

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
