# Official scoring and source-coverage companion

Run `conda run --no-capture-output -n llm-agent python companions/validity/replay_numeric.py` from the repository root. It verifies saved official-score and source-coverage means and official evaluator byte identity, with no provider calls or benchmark download. It does not rerun hosted generation, source mapping or confidence-interval estimation.

For raw-answer rescoring or source-text auditing, the original `official_rescore.py`, `verify_official_rescore.py` and `source_coverage_audit.py` require downloaded QASPER inputs and the retained study predictions/units at their recorded relative paths. Those private inputs are not in this public numeric package. Use a fresh workspace and move the completed output folders aside before regeneration, preserving them for comparison. The scripts refuse to overwrite completed results.

The original protocol, input hashes, scoring-population restrictions and evaluator licence/provenance are retained. Historical paths in these records identify the original study layout rather than additional files promised in this public tree. Four no-context outputs fall outside the matched 198-question diagnostic population and are excluded from its reported means.
