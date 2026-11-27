# MEGA-RAG paper and benchmark results

Shan Xu, Zhaokun Yan, Chengxiao Dai, and Fan Wu published MEGA-RAG on
8 October 2025 in *Frontiers in Public Health*, volume 13, article 1635381.
[Published article and DOI](https://doi.org/10.3389/fpubh.2025.1635381)

## Framework

1. **Evidence retrieval.** Retrieve passages with FAISS and BM25 and add
   structured evidence from CPubMed-KG. Merge candidates and rerank them
   with a cross-encoder.
2. **Candidate generation.** Sample multiple answers from the language model
   with the retrieved evidence in the prompt.
3. **Alignment scoring.** Estimate agreement and evidence coverage using
   BERTScore and cosine similarity.
4. **Clarification and fusion.** When candidates disagree, generate focused
   clarification questions, retrieve additional evidence, and revise the
   answers. Fuse candidates using binary voting and sentence-level clustering.

[Article Section 3 and Figure 1](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2025.1635381/full#sec3)

## Evaluation setup

The paper describes HealthQuestDB as an evaluation benchmark of 890
public-health QA pairs with yes/no decisions and long-form answers. The
experiment keeps QA labels and reference answers in the evaluation set and
uses distinct passages from PubMed and WHO IRIS as retrieval evidence. The
standalone LLM, LLM + standard RAG, and MEGA-RAG experiments use LLaMA3-70B.
[Article Section 4](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2025.1635381/full#sec4)

## Reported results

These are the binary QA scores reported in the article's Table 2.

| Method | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| PubMedBERT | 0.558 | 0.6125 | 0.5789 | 0.5987 |
| LLM + standard RAG | 0.6281 | 0.7387 | 0.6196 | 0.6739 |
| Standalone LLM | 0.6674 | 0.6818 | **0.8696** | 0.7643 |
| PubMedGPT | 0.744 | 0.7210 | 0.7504 | 0.7781 |
| MEGA-RAG | **0.7913** | **0.7541** | 0.8304 | **0.7904** |

MEGA-RAG leads Table 2 in accuracy, precision, and F1. The standalone LLM
has the highest recall in Table 2.
[Article Table 2](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2025.1635381/full#T2)

See the [research notebook guide](../notebooks/README.md) for the code
included in this repository and the external inputs it requires.
