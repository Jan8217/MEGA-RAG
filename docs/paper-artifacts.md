# Artifacts for reproducing Table 2

Use the [example manifest](artifact-manifest.example.json) to record the original
artifacts for the [published Table 2](paper-results.md). The template includes
publication metadata and the checksum of the released test archive. Fill the
`null` fields from historical files or run records as they become available.
Record artifact locations relative to the manifest or use stable source URLs,
and keep service credentials outside the manifest and archive.

## Historical artifacts to record

| Artifact | What to provide |
| --- | --- |
| Labels and scored records | Supply the historical reference labels keyed by record ID, their SHA-256, and a JSON array of the exact scored IDs as strings. Attach a per-method list if the scored IDs differed between methods. |
| Scoring protocol | Supply the scoring command and code revision, the positive label, how failures and missing or invalid decisions were counted, and how per-batch or overall scores were aggregated and rounded. |
| Evidence corpus and index | Supply the dated PubMed and WHO IRIS document manifest, the authorized corpus locator, and either the index and its file checksums or the index build revision and settings. Record document inclusion and exclusions, text normalization and chunking, and the index type and distance metric. |
| Retrieval models and services | Record exact embedding and reranker model IDs and revisions, retrieval depths, and reranking cutoff. Include the knowledge graph snapshot or service version and the translation model or service version. |
| Inference runs | Supply each method's entry point and code revision, the exact checkpoint and tokenizer, software and model serving versions, generation settings, and seeds where recorded. Include prompt files or their revision and input formatting. For PubMedBERT and PubMedGPT, the runners and their evaluation settings allow regeneration, and archived predictions allow rescoring. |
| Predictions | Archive one file per method with one prediction per benchmark ID. Use the [repository prediction format](dataset.md#score-predictions) or provide a conversion script. Include the original outputs and failure statuses when they affect decision extraction or scoring. |

For the document manifest, use one entry per source document with its source
provider, stable identifier or URL, version or retrieval date, and checksum for
the version that was indexed. Record each document's rights statement or access
conditions. Where redistribution permission is unavailable, provide source
identifiers and access or rebuild instructions. See the published study for how
the evaluation data and evidence corpus were separated. [Article Section 4](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2025.1635381/full#sec4)

## Verify the scored cohort

The released archive contains 552 `yes` and 338 `no` labels. The MEGA-RAG
panel of Figure 5 sums to 422 `yes` and 468 `no` true labels. Recover the
historical predictions, reference label snapshot, and scored IDs to resolve the
difference before comparing a new score with the published MEGA-RAG result.
[Dataset counts](dataset.md#archive-layout) · [Published Figure 5](figures/figure-5.jpg)
