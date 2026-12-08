# Scientific RAG: representation and packing under matched budgets

Code and numeric reproduction artifacts for **When Does Structured Evidence Assembly Help Scientific RAG? Representation–Packing Interactions under Matched Context Budgets** (manuscript under revision).

The evaluation compares how representation and packing affect delivered evidence, answers, and resource cost under matched context budgets. The core implementation is version **0.1.0-rc.4**. [Publication provenance](PUBLICATION_PROVENANCE.json) identifies the archived inputs.

## Install

Use the conda environment `llm-agent` with Python 3.11 or newer.

```sh
conda run --no-capture-output -n llm-agent python -m pip install -e ".[dev]"
```

## Offline reproduction

Run these checks from the repository root. They use the included numeric records and do not call model providers.

```sh
shasum -a 256 -c SHA256SUMS
conda run --no-capture-output -n llm-agent python -m pytest -q
conda run --no-capture-output -n llm-agent python -m scripts.reproduce_tables --output outputs/core-replay
conda run --no-capture-output -n llm-agent python -m scripts.reproduce_sensitivity --output outputs/sensitivity.csv
conda run --no-capture-output -n llm-agent python -m scripts.reproduce_cases --output outputs/cases.json
conda run --no-capture-output -n llm-agent python companions/supplemental/replay_saved_scores.py --data-root companions/supplemental/data --output outputs/supplement-replay
conda run --no-capture-output -n llm-agent python companions/validity/replay_numeric.py
```

The core replay checks factorial cells, contrasts, paired outcomes, parameter sensitivity and packing examples. The supplemental replay checks weight, retrieval depth, reader and PeerQA results. The validity replay checks saved official-score and source-coverage means and the official evaluator's identity. [Verification record](docs/local_verification_20261207.json)

## Data and files

| Benchmark | Upstream source |
| --- | --- |
| QASPER | [Ai2 dataset card](https://huggingface.co/datasets/allenai/qasper) |
| PeerQA | [MTEB retrieval projection](https://huggingface.co/datasets/mteb/PeerQA) |
| LitQA2 | [LAB-Bench public release](https://github.com/Future-House/LAB-Bench/tree/main/LitQA2) |

See [data preparation and input checksums](data/README.md) and [dataset downloads](DATASET_DOWNLOADS.txt) for the study inputs.

| Path | Contents |
| --- | --- |
| `src/scirag/` | Retrieval, representation, packing, generation and evaluation |
| `configs/paper1/` | Recorded experiment configurations |
| `data/replay/` | Numeric candidate memberships, token costs and paired scores |
| `results/` | Archived primary results |
| `companions/supplemental/` | Supplemental numeric results and replay |
| `companions/validity/` | Official answer scoring and source-text coverage |
| `tests/` | Offline implementation tests |

The deposit provides the implementation and numeric inputs for offline replay. Study-specific source mappings, predictions and complete review records are available from the corresponding author on reasonable request, subject to the benchmark licences. [Review scope](docs/current_review_status.md)

For new retrieval or reader runs, copy the relevant configuration, configure credentials locally and use a separate output directory.

## Citation and licences

Use [CITATION.cff](CITATION.cff) to cite this software artifact. The associated manuscript is under revision. Repository-wide licensing status appears in the [publication provenance](PUBLICATION_PROVENANCE.json). Third-party terms are documented with the upstream datasets and the [vendored evaluator](companions/validity/vendor/LICENSE).
