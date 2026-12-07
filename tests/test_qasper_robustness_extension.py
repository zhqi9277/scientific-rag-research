import numpy as np

from scripts.audit_qasper_robustness_extension import bootstrap, map_span


def test_mapping_keeps_exact_precedence_and_exposes_ambiguous_containment():
    elements = {"a": "A useful result.", "b": "A useful result. More details."}
    exact = map_span("a useful result", elements)
    assert exact == {"stage": "exact", "mapped": "a", "matches": ["a"]}
    contained = map_span("useful result", elements)
    assert contained["stage"] == "contained"
    assert contained["matches"] == ["a", "b"]
    duplicate = map_span("a useful result", {"a": "A useful result.", "b": "a useful result!"})
    assert duplicate["stage"] == "exact"
    assert len(duplicate["matches"]) == 2


def test_fuzzy_mapping_is_distinct_from_high_confidence_mapping():
    result = map_span("alpha beta gamma delta epsilon", {"a": "alpha beta gamma delta"})
    assert result["stage"] == "fuzzy"
    assert result["mapped"] == "a"
    assert result["matches"] == []
    assert map_span("unrelated words", {"a": "alpha beta"})["stage"] == "unmapped"


def test_paper_bootstrap_preserves_cluster_dependence_and_paired_contrasts():
    queries = {"a:q0": {"document_id": "a"}, "a:q1": {"document_id": "a"},
               "b:q0": {"document_id": "b"}}
    values = np.asarray([[0, 0, 0.5], [0, 0, 0.5], [1, -1, 0.5]])
    positive, negative, constant = bootstrap(values, list(queries), queries)
    assert positive["query_count"] == 3
    assert positive["paper_cluster_count"] == 2
    assert positive["mean_difference"] == 1 / 3
    assert positive["ci95_lower"] == 0
    assert positive["ci95_upper"] == 1
    assert negative["ci95_lower"] == -positive["ci95_upper"]
    assert negative["ci95_upper"] == -positive["ci95_lower"]
    assert constant["ci95_lower"] == constant["ci95_upper"] == 0.5
