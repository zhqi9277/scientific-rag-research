# Scientific RAG: representation and packing under matched budgets

Code and numeric reproduction artifacts for **When Does Structured Evidence Assembly Help Scientific RAG? Representation--Packing Interactions under Matched Context Budgets** (manuscript under revision).

The study asks when structured evidence changes the effect of context packing. SciUnit is one experimental representation. Positive evidence-coverage interactions do not establish better answer quality or a preferred deployment: official scoring gives a small negative historical-reader contrast, while two additional-reader contrasts remain inconclusive. Strong lexical and native-hierarchy systems remain competitive, and measured costs are reported separately.

This is the paper-specific public code repository. The core implementation snapshot is **0.1.0-rc.4**, accompanied by separately archived supplemental analyses and the 6 December 2026 validity checks. A citable persistent archive/DOI has not been created. See `CITATION.cff` for manuscript attribution and `PUBLICATION_PROVENANCE.json` for the source archives and packaging scope.

## Install

Use the existing conda environment `llm-agent` (Python 3.11 or later):

```sh
conda run --no-capture-output -n llm-agent python -m pip install -e ".[dev]"
```

The offline checks below need no benchmark download, provider credentials, model weights or API calls. Dependency installation can access package indexes. Use a new output directory for each replay and retain archived results.

## Quick offline reproduction

```sh
shasum -a 256 -c SHA256SUMS
conda run --no-capture-output -n llm-agent python -m pytest -q
conda run --no-capture-output -n llm-agent python -m scripts.reproduce_tables --output outputs/core-replay
conda run --no-capture-output -n llm-agent python -m scripts.reproduce_sensitivity --output outputs/sensitivity.csv
conda run --no-capture-output -n llm-agent python -m scripts.reproduce_cases --output outputs/cases.json
conda run --no-capture-output -n llm-agent python companions/supplemental/replay_saved_scores.py --data-root companions/supplemental/data --output outputs/supplement-replay
conda run --no-capture-output -n llm-agent python companions/validity/replay_numeric.py
```

The core replay checks 96 factorial cells, 128 factorial contrasts and 24 paired outcome contrasts. The supplemental replay verifies expanded weight/depth, additional-reader and PeerQA numeric records. The validity replay checks the official-score and source-coverage means from the supplied per-query numeric files, plus byte identity of the vendored official evaluator. These checks do not regenerate hosted answers or validate semantic correctness. Confidence intervals retain the archived analysis definitions; verifying a saved mean is not recomputing an interval.

Local verification on 7 December 2026 passed 90 implementation tests and the core, supplemental and validity numeric checks above; counts and scope are recorded in `docs/local_verification_20261207.json`.

## Public datasets

Download the benchmark originals upstream; they are not duplicated in this repository:

| Benchmark | Official source | Recorded study input |
| --- | --- | --- |
| QASPER | [Ai2 dataset card](https://huggingface.co/datasets/allenai/qasper) | v0.3 original JSON; original dev used as validation |
| PeerQA | [MTEB retrieval projection](https://huggingface.co/datasets/mteb/PeerQA) | Recorded corpus/query/qrels files and study preprocessing |
| LitQA2 | [LAB-Bench public release](https://github.com/Future-House/LAB-Bench/tree/main/LitQA2) | 40 official eval IDs; 31 source-mappable evaluable questions |

`DATASET_DOWNLOADS.txt` gives download instructions, and `data/input_checksums.sha256` identifies the archived inputs. `data/litqa2_source_manifest.json` records article access URLs and hashes. Follow `data/README.md` and the `scripts.prepare_*` commands. Upstream main branches and article availability may change; downloading current files does not by itself establish identity with the study inputs.

## Layout

| Path | Contents |
| --- | --- |
| `src/scirag/` | Parsing, unitization, indexing, retrieval, packing, generation adapters and evaluation |
| `configs/paper1/` | Recorded core, baseline and external-comparison configurations |
| `data/replay/` | Text-free candidate memberships, token costs, paired scores and numeric references |
| `results/` | Archived core-study tables, retaining their original score definitions |
| `companions/supplemental/` | Supplemental numeric records, replay and experiment provenance scripts |
| `companions/validity/` | Official answer scoring, actual source-coverage checks, evaluator provenance and numeric results |
| `docs/current_review_status.md` | Scope of model-assisted, recorded human and unrecorded visual reviews |
| `tests/` | Offline implementation checks on local fixtures |

Original first-reference answer scores and legacy any-touched element-ID coverage remain archived. The official rescoring and actual source-text coverage audits are separately labeled under `companions/validity`; they do not overwrite original tables. The query populations and missingness remain specific to each analysis. Saved records are not the complete official QASPER test population. Citation-ID overlap is not claim-support validation.

## Reproduction scope

Public files support code inspection, numeric replay and small implementation tests. They exclude benchmark full texts, original model answers/prompts, source review packets, human review workbooks, secrets, downloaded models, vector indexes and embedding caches. Some provenance scripts require the original directory layout, source documents, retained study outputs or the separate confidential review archives. Downloading a public benchmark alone cannot reconstruct original hosted responses or historical timing measurements. Study-specific source mappings, predictions and complete records are available from the corresponding author on reasonable request, subject to upstream terms.

Human review was completed in two distinct forms: a recorded 96-answer/citation review by two authors, and an author-confirmed visual review of 148 relation/mapping items without itemwise decisions. No human agreement, mapping accuracy or new gold labels are inferred from the latter. Creation-time status files inside historical snapshots may say pending; the current status document explains the later confirmation. No confidential annotation notes or workbooks are published here.

## Optional new retrieval or reader runs

Historical configurations retain their original provider identity, including Bailian embeddings and the archived reader. New chat/reader/annotation calls use TAOTOKEN configured locally through `TAOTOKEN_API_KEY`, `TAOTOKEN_BASEURL` and `TAOTOKEN_CHAT_MODEL`, with `qa.provider: taotoken` in a separate configuration. Never place credentials in tracked files. New outputs belong in a new directory and must not replace frozen study records. Hosted models can change, so new generations need not match historical answers bit for bit.

The incomplete original-encoder and BGE-M3 length/overlap controls are not reported as completed results and are not included in this public deposit.

## Citation and licence status

Use `CITATION.cff` for the associated manuscript and this repository URL. An author-selected code licence has not yet been specified; no new code licence is assigned by this deposit. Third-party benchmark and vendored evaluator terms remain those of their sources. The official evaluator's original licence and commit/hash provenance are retained under `companions/validity/vendor/`.
