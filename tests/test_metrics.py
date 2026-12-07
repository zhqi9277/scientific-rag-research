from scirag.evaluation import (
    aggregate_query_metrics,
    attribution_metrics,
    evaluate_query,
    make_multiple_choice_prompt,
    parse_attribution_response,
    parse_multiple_choice_answer,
    token_f1,
)
from scirag.schemas import Query, RetrievalResult


def test_retrieval_metrics() -> None:
    query = Query(id="q", document_id="d", text="q", gold_element_ids=["e1", "e2"], metadata={"required_relations": [{"source_id": "e1", "target_id": "e2"}]})
    rows = [RetrievalResult(query_id="q", unit_id="u", score=1.0, rank=1, token_count=2, element_ids=["e1", "e2"])]
    metrics = evaluate_query(query, rows, 10)
    assert metrics["evidence_recall"] == 1.0 and metrics["rcr"] == 1.0 and metrics["ces"] == 1.0


def test_unlabeled_relation_metrics_are_missing_not_zero() -> None:
    query = Query(id="q", document_id="d", text="q", gold_element_ids=["e1"])
    rows = [RetrievalResult(query_id="q", unit_id="u", score=1.0, rank=1, token_count=1, element_ids=["e1"])]

    metrics = evaluate_query(query, rows, 10)
    assert metrics["rcr"] is None
    assert metrics["ces"] is None


def test_relation_aggregates_skip_unlabeled_queries() -> None:
    query_level = [
        {"evidence_recall": 1.0, "rcr": 1.0, "ces": 1.0},
        {"evidence_recall": 0.0, "rcr": None, "ces": None},
    ]

    metrics = aggregate_query_metrics(query_level)
    assert metrics["evidence_recall"] == 0.5
    assert metrics["rcr"] == 1.0
    assert metrics["ces"] == 1.0
    assert metrics["rcr_query_count"] == 1.0
    assert metrics["ces_query_count"] == 1.0


def test_no_relation_labels_produce_counts_but_no_scores() -> None:
    metrics = aggregate_query_metrics([{"rcr": None, "ces": None}])

    assert "rcr" not in metrics
    assert "ces" not in metrics
    assert metrics["rcr_query_count"] == 0.0
    assert metrics["ces_query_count"] == 0.0


def test_token_f1() -> None:
    assert token_f1("a b", "a b") == 1.0
    assert 0 < token_f1("a", "a b") < 1


def test_parse_attribution_response() -> None:
    parsed = parse_attribution_response("Answer: The score improved.\nCitations: [E2, E1, E2]")
    assert parsed.answer == "The score improved."
    assert parsed.citation_labels == ("E2", "E1")


def test_attribution_metrics() -> None:
    metrics = attribution_metrics(["e1", "e2"], ["e2", "e3"])
    assert metrics["citation_precision"] == 0.5
    assert metrics["citation_recall"] == 0.5
    assert metrics["citation_f1"] == 0.5


def test_multiple_choice_prompt_is_deterministic_and_tracks_gold() -> None:
    first = make_multiple_choice_prompt(
        "Which method?", ["method A", "method B", "method C"], query_id="q1", seed=42
    )
    second = make_multiple_choice_prompt(
        "Which method?", ["method A", "method B", "method C"], query_id="q1", seed=42
    )
    assert first == second
    assert first.options[first.source_indices[first.gold_index]] == "method A"
    assert parse_multiple_choice_answer(first.gold_label, first) == first.gold_index
    assert parse_multiple_choice_answer(f"{first.gold_label}) method A", first) == first.gold_index


def test_multiple_choice_parser_accepts_exact_text_but_not_ambiguous_prose() -> None:
    prompt = make_multiple_choice_prompt(
        "Which method?", ["method A", "method B"], query_id="q2", seed=7
    )
    assert parse_multiple_choice_answer("method A", prompt) == prompt.source_indices.index(0)
    assert parse_multiple_choice_answer("I think method A is likely", prompt) is None


def test_mrr_respects_token_budget() -> None:
    query = Query(id="q", document_id="d", text="q", gold_element_ids=["e1"])
    rows = [
        RetrievalResult(query_id="q", unit_id="too-large", score=1.0, rank=1, token_count=8, element_ids=["e1"]),
        RetrievalResult(query_id="q", unit_id="other", score=0.5, rank=2, token_count=1, element_ids=["e2"]),
    ]
    assert evaluate_query(query, rows, 5)["mrr"] == 0.0


def test_candidate_metrics_are_separate_from_context_metrics() -> None:
    query = Query(id="q", document_id="d", text="q", gold_element_ids=["e1"])
    rows = [
        RetrievalResult(query_id="q", unit_id="too-large", score=1.0, rank=1, token_count=8, element_ids=["e1"]),
    ]

    small_context = evaluate_query(query, rows, 5)
    full_context = evaluate_query(query, rows, 8)

    assert small_context["candidate_evidence_recall"] == 1.0
    assert small_context["candidate_mrr"] == 1.0
    assert small_context["candidate_ndcg"] == 1.0
    assert small_context["packed_evidence_recall"] == 0.0
    assert small_context["packed_mrr"] == 0.0
    assert small_context["packed_ndcg"] == 0.0
    assert small_context["candidate_to_context_retention"] == 0.0
    assert full_context["candidate_ndcg"] == small_context["candidate_ndcg"]


def test_packed_mrr_uses_context_position_after_budget_filtering() -> None:
    query = Query(id="q", document_id="d", text="q", gold_element_ids=["e1"])
    rows = [
        RetrievalResult(query_id="q", unit_id="large", score=1.0, rank=1, token_count=8, element_ids=["noise"]),
        RetrievalResult(query_id="q", unit_id="evidence", score=0.5, rank=2, token_count=2, element_ids=["e1"]),
    ]

    metrics = evaluate_query(query, rows, 5)

    assert metrics["candidate_mrr"] == 0.5
    assert metrics["packed_mrr"] == 1.0
    assert metrics["candidate_ndcg"] < metrics["packed_ndcg"]
