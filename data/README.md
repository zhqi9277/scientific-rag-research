# Data provenance and preparation

## Included replay records

The release candidate contains study-derived numeric records. It uses a field allowlist to project frozen runs onto the inputs required by the offline packers and aggregation scripts.

| File | Contents |
| --- | --- |
| replay/qasper_factorial_validation.jsonl.gz | One record per mapped-answerable QASPER validation question, 840 questions from 273 papers. |
| replay/qasper_factorial_test.jsonl.gz | The same schema for QASPER test, 1,234 questions from 402 papers. |
| replay/factorial_reference.json | Archived aggregate factorial cells and contrast statistics for exact comparison. |
| replay/paired_outcomes.csv | One row per eligible query, metric, comparison, and budget. Scores are proportions. |
| replay/paired_reference.json | Archived paired contrast statistics for exact comparison. |

The candidate record contains the public-benchmark-aligned study query and document identifiers, standard and conservative gold membership codes, an indicator for complete conservative mapping, and two representation arms. Each arm stores its ordered candidates as arrays of unit code, retrieval rank, payload token count, and source-element codes, plus the archived coverage-packing scores at each budget. Unit codes are local to the query and representation. Element codes are local to the query and shared across both representations and the gold sets. The integer codes preserve equality and overlap for packing. The package carries no candidate text.

In paired_outcomes.csv, fixed and structured are the two recorded scores. The analysis computes structured minus fixed. PeerQA uses the Atomic SciUnit-family adaptation. The QASPER citation sample requires mapped evidence and paired successful generation, while the answer sample requires paired successful generation among answerable questions. Each document_id gives the source-paper bootstrap cluster. Full prompts, generated answers, annotation review notes, and source article texts are maintained separately from these numeric records.

## Upstream benchmarks

| Dataset | Study input | Upstream terms |
| --- | --- | --- |
| QASPER | Official v0.3 JSON archives. Use the original development split for validation. | [Ai2 dataset card, CC BY 4.0](https://huggingface.co/datasets/allenai/qasper) |
| PeerQA | MTEB retrieval projection with 136 queries over 70 papers. | [MTEB dataset card, CC BY-NC-SA 4.0](https://huggingface.co/datasets/mteb/PeerQA), [original PeerQA release](https://huggingface.co/datasets/UKPLab/PeerQA) |
| LitQA2 | Public LAB-Bench questions and PaperQA evaluation split IDs. Retrieve source papers individually using their recorded access channels. | [LAB-Bench LitQA2](https://github.com/Future-House/LAB-Bench/tree/main/LitQA2), [LAB-Bench license, CC BY-SA 4.0](https://github.com/Future-House/LAB-Bench/blob/main/LICENSE). Individual source articles retain their own terms. |

### QASPER v0.3

Download the [train/dev archive](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) and [test/evaluator archive](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz). Extract the split JSON files and copy them unchanged to data/raw/qasper/train.json, data/raw/qasper/validation.json (dev), and data/raw/qasper/test.json. Validate the official split and check against the archived input hashes in [input_checksums.sha256](input_checksums.sha256).

    conda run --no-capture-output -n llm-agent python -m scripts.prepare_qasper --root data/raw/qasper

### PeerQA/MTEB

Install a Parquet reader, then stage the MTEB corpus, queries, and qrels. The script writes normalized documents.jsonl, queries.jsonl, provenance, and a dataset audit under data/raw/peerqa.

    conda run --no-capture-output -n llm-agent python -m pip install pyarrow
    conda run --no-capture-output -n llm-agent python -m scripts.prepare_peerqa --root data/raw/peerqa

### LitQA2

The first command stages the public benchmark and split identifiers. The second obtains and normalizes available full-text sources. The [source manifest](litqa2_source_manifest.json) records source IDs and access URLs for the archived evaluation. Upstream content and availability may change. Use the original hashes to check whether the reconstructed inputs match those used in the study. The archived evaluation had 31 questions with mapped evidence among the 40 official eval IDs. The retrieval corpus consists of full-text documents, and benchmark key passages are used for evaluation.

    conda run --no-capture-output -n llm-agent python -m scripts.prepare_litqa2 --root data/raw/litqa2
    conda run --no-capture-output -n llm-agent python -m scripts.prepare_litqa2_corpus --root data/raw/litqa2

From the repository root, run the following after preparing all three benchmarks.

    shasum -a 256 -c data/input_checksums.sha256

## Attribution

The release records are derived from the study's archived retrieval outputs and evaluation scores using QASPER (Dasigi et al.), the PeerQA/MTEB projection (Baumgärtner et al.), and LitQA2 (LAB-Bench and PaperQA). The projection retains identifiers and quantitative observations needed for verification. See the linked releases for benchmark citations and terms. The study code has its own licensing status, described in the repository README.
