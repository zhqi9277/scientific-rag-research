# AI-assisted annotation review, revision protocol v1

This is a new post-hoc audit. Frozen mappings, historical owner-reviewed relation
labels, predictions, configurations and manuscript results are read-only. No
human review is counted until a person records an actual decision.

## Two separate tasks

Relation review uses the existing 150-query, 114-paper validation packet. Each
AI receives the question and source-ordered normalized paper elements. Historical
labels, benchmark answers/highlights, sampling proxies and retrieval/generation
outputs are excluded. Use the smallest sufficient element set, including an
uncertain option for missing formulas, figures, tables or unresolved context.

Mapping review samples 60 individual original evidence spans across validation
and test. The audit oversamples risky mapping classes: ambiguous, fuzzy and
unmapped spans, alongside unique exact/contained matches. It uses at most one
span per query and two queries per paper. Each AI receives the original span and
all normalized source elements, but no historical mapping assignment, mapping
class, answer, system score or other AI judgment. Sampled-stratum findings are
descriptive; they do not estimate overall mapping precision without weighting
and independent human decisions.

## Relation directions and raw judgments

- evaluates_on: method/result passage -> dataset/evaluation-setting passage.
- uses_metric: method/result passage -> metric-definition passage.
- compares_with: result passage -> comparator/baseline passage.
- reports: evidence passage -> outcome/claim passage, only if both are needed.
- qualifies: result/claim passage -> necessary condition/caveat passage.
- refers_to: referring text -> referenced source element.
- caption_of: caption -> figure/table, only when actually supplied.
- jointly_required: necessary source element -> another jointly necessary
  element if no more specific relation applies; order source-to-target by source
  order for this symmetric fallback only.

For example, if p:2:0 defines a metric and p:2:1 reports a result, uses_metric
has source p:2:1 and target p:2:0. This corrects the historical guide's reversed
example without relabeling historical records. More than one genuinely necessary
element makes an answerable item relation-dependent by definition; this derived
field is not independent evidence of a semantic mechanism. Relations must cover
all selected necessary elements and cannot be inferred merely from adjacency.

## Pilot, freezing and execution

Seed 20261204 selects a technical pilot of four relation queries and six mapping
spans. Two first-pass flows A/B use different conservative instructions and the
same TAOTOKEN_CHAT_MODEL resolved from the project .env. They are two AI review
flows, not two independent models or human annotators. Both are blind to each
other's first judgments. Transport failures may be retried with the identical
request; invalid/inconsistent semantic outputs are retained and flagged, not
silently repaired. Prompt, protocol and input hashes, model identity, timestamps,
raw responses, usage and validation findings are saved separately.

The technical pilot checks transport, schema and input visibility. It cannot
establish annotation validity. Before expansion, record its findings and freeze
the formal sample and human-check rule. The planned formal scope is all 150
relation queries and the 60 sampled mapping spans, if the technical checks pass.
Unchanged pilot first-pass responses may be reused; a changed prompt/protocol
requires a separate version and explicit pilot/formal separation.

## Human review and reporting

All disagreements, uncertainty/low-confidence judgments and schema failures are
queued for human review. Additionally, sample 20% of the remaining agreeing
items separately within each task, rounding up and taking at least five where
available, with seed 20261204. This purposive plus random check is not an
unbiased estimate of full-population error. Keep actual reviewer identity,
decision, rationale and completion status. Unreviewed items remain unverified;
AI agreement is not correctness or human agreement. No human-human kappa is
reported without two genuinely independent human first passes.

Report first-pass completion, schema validity, uncertainty, task-specific AI
agreement, human-reviewed denominators, accepted/changed/unresolved items and
the effect of any discovered error on the limited claims. The audit cannot
establish answer gains, causal use of relations or validity of omitted source
content. New judgments never replace the frozen primary labels or scores.
