HISTORICAL SNAPSHOT NOTE: this document describes its creation-time state.
The current code home is https://github.com/zhqi9277/scientific-rag-research.
Use the root README and docs/current_review_status.md for current access and review status.
The archived inner manifest records the original snapshot; root SHA256SUMS covers this public tree.

Paper 1 post-hoc validity checks — 2026-12-06

Every Python command must use conda run --no-capture-output -n llm-agent.
This directory is separate from frozen Paper 1 runs and all Paper 2 outputs.

Completed offline checks:
1. e1_official_answer: unmodified official QASPER evaluator, archived parsed answers,
   all original annotation references, no custom boolean rewriting. 27,022 logical
   saved records; 36 cohort/arm official evaluate() parity checks. This is scoring
   on generated cohorts, not the complete official 1,451-question benchmark.
2. e2_source_coverage: actual payload source-token intervals and uniquely exact
   highlighted-span alignment. Reproduces 41,272 legacy ER values; verifies 97,759
   unit payloads. Not independent human mapping validation.

Do not rerun a completed check in place. To reproduce, unpack the companion into a
separate repository copy with original frozen inputs at their recorded relative paths,
then move completed e1_official_answer/e2_source_coverage results outside that copy
before invoking the scripts. Keep archived results immutable for comparison.
Required imports are the project's src/scirag and scripts audit modules; install
project dependencies in the existing llm-agent environment. No provider calls for E1/E2.
Input SHA-256 manifests are in each summary.json; official source/license/provenance
are in vendor/. verify_official_rescore.py checks parity independently.

Original-encoder length/overlap controls:
e3_length_overlap is incomplete because the embedding-provider quota was exhausted.
Its vectors and checkpoints are retained; its partial results are not reported in the
manuscript.

Second-encoder experiment:
e3_bge_m3.py uses a locally hosted Ollama-compatible BGE-M3 endpoint. It re-encodes
ALL query and document vectors; it does not reuse the original dense vectors. Sparse
retrieval and source payloads retain the construction controls. Protocol was frozen
before retrieval outcomes, including one policy for long embedding inputs. Server
model digest and pinned official tokenizer revision are recorded. Requests explicitly
use truncate=False and num_ctx=4096; complete source text is retained. Embedding-only
segmentation is required for one test SciUnit text according to tokenizer preflight.
The entire payload remains charged for packing. No new reader or annotation calls.

Resume (only if no existing instance is running):
conda run --no-capture-output -n llm-agent python outputs/paper1_validity_checks_20261206_v1/e3_bge_m3.py run

The new SQLite vector cache, query vectors, indexes, and rankings are all within
e3_bge_m3_length_overlap/. Completed query-score checkpoints are reused. Progress is
written after each successful batch; summary.json marks complete factorial analysis.
Do not start another instance while the current run is active. This is an additional
encoder replication and does not finish the original-encoder controls or isolate
pure graph-edge causality. Exclude incomplete BGE results from manuscript tables.
