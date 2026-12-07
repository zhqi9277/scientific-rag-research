# Review scope

The original relation subset had a model-assisted pass followed by itemwise review by one author. It is not an independent dual-human annotation study.

Two authors independently reviewed 96 answer/citation records (12 questions, four systems, two readers), with recorded judgments. Answer agreement was 89/96 (kappa 0.885); citation agreement was 91/96 (kappa 0.882). This small diagnostic sample is separate from full-test token-F1 scoring.

The supplemental two-model relation/mapping audit (150 relation items and 60 mapping spans) reports model-to-model agreement only. It provides no human labels, human agreement, mapping accuracy or new gold standard.

Source packets and review workbooks are not published in this code deposit. Original study labels and numeric outcomes remain unchanged.

# Notes on recorded field values

Provenance records are kept byte-identical to the files referenced by their SHA-256 freeze records. In these records, "user" refers to the authors.

- `companions/supplemental/data/reader_protocol.json`: the two additional readers were accessed through a local OpenAI-compatible gateway configured by the authors. All 13,574 stored responses report the requested model identifier; the upstream routing of the gateway was not independently verified.
- `companions/supplemental/data/human_semantic_review_plan.json`: `human_records_completed` records the state when the blank review packet was generated. The completed two-author review is summarized above.
- `data/review/annotation_completion_status.json`: a planned expansion of model-assisted relation annotation was deferred and not carried out. No labels from it are used.
