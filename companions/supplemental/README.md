HISTORICAL SNAPSHOT NOTE: this document describes its creation-time state.
The current code home is https://github.com/zhqi9277/scientific-rag-research.
Use the root README and docs/current_review_status.md for current access and review status.
The archived inner manifest records the original snapshot; root SHA256SUMS covers this public tree.

# Scientific RAG supplemental companion v1

This local review candidate accompanies the 5 December 2026 revision of
"When Does Structured Evidence Assembly Help Scientific RAG?" It supplements
the unchanged primary replay package 0.1.0-rc.4. It is not a published release
or a persistent identifier. The chosen future code home is
https://github.com/zhqi9277/slotground; paper-specific publication is pending.

## Quick offline numeric replay

Use the project's existing llm-agent conda environment (NumPy is required):

    conda run --no-capture-output -n llm-agent python replay_saved_scores.py --data-root data --output replay-checks

The output directory must be new. The replay checks all 80 reader aggregate
metric cells, 44 predeclared reader contrast points and 20,000-resample
paper-cluster intervals, 640 actual-depth metric cells and 32 PeerQA metric
cells, without network/provider calls. It preserves recorded scores and does
not validate their source annotations or semantic correctness. Sampling seed
20261205 and bootstrap seed 20261003 have different roles. Intervals are
pointwise and are not equivalence tests.

## Layout and scope

- data/: aggregate tables, numeric per-query records and archived score arrays.
  Reader text and source passages are excluded from this code/numeric bundle.
- provenance_scripts/: exact experiment/assembly helpers. These require the
  original project layout, source modules, benchmark files and archived inputs;
  they are not all standalone scripts. The confidential workspace overlay adds
  those modules and source inputs for reader rescoring, plus raw responses.
- figures/: vector weight/depth figures produced from these results.
- SHA256_MANIFEST.json: integrity for every included file.

The full contexts, raw responses and human source packets are confidential
review materials in separate archives, subject to benchmark/source licences.
A separate frozen-input archive contains four historical document indexes and
a minimal SQLite cache covering the 2,074 mapped questions (1,916 distinct
cache rows because repeated question texts share entries). It excludes
credentials, unrelated cache rows and all Paper 2 outputs. Overlay it with
the confidential workspace to rerun the original actual-depth script offline.
Use a fresh copy, renaming completed analysis directories before regeneration;
original scripts refuse to overwrite results. No provider fallback is permitted
for offline depth/weight experiments. None of these preparations establishes
that materials have been uploaded to the editor or publicly released.

The new Answer-F1 contrasts are inconclusive. Citation-ID matching is not
claim support. The 148-item annotation queue and 96-answer semantic packet
remain separate with zero new human judgments. Human decisions are never
filled by these replay scripts. Primary results, historical providers and
authorship approval status remain unchanged by this companion.
