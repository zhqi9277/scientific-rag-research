import pytest

from scripts.reproduce_common_population import METRICS, analyze, index_scores


def fixture_rows():
    rows = []
    for budget in (512, 2048):
        for metric in METRICS:
            for query in ("p1:q1", "p1:q2", "p2:q1"):
                if budget == 2048 and metric == "answer_f1" and query == "p1:q2":
                    continue
                if metric == "citation_f1" and query == "p2:q1":
                    continue
                rows.append({"comparison": "QASPER test QA: SciUnit − Fixed", "budget": str(budget),
                             "metric": metric, "query_id": query, "document_id": query.split(":")[0],
                             "fixed": "0.2", "structured": "0.3"})
    return rows


def test_joint_eligibility_preserves_missingness_and_inputs():
    rows = fixture_rows()
    original = [dict(row) for row in rows]
    results, populations = analyze(rows, samples=100)
    assert rows == original
    assert populations["common_within_budget/512/answer_f1"] == ["p1:q1", "p1:q2"]
    assert populations["common_within_budget/2048/answer_f1"] == ["p1:q1"]
    assert populations["common_all_budgets/512/evidence_recall"] == ["p1:q1"]
    for row in results:
        assert row["mean"] == pytest.approx(0.1)
    assert next(r for r in results if r["budget"] == 2048 and r["metric"] == "answer_f1"
                and r["population"] == "original_metric")["query_count"] == 2


def test_reject_duplicate_and_changing_cluster():
    rows = fixture_rows()
    with pytest.raises(ValueError, match="Duplicate"):
        index_scores(rows + [rows[0]])
    broken = [dict(row) for row in rows]
    broken[-1]["document_id"] = "wrong-paper"
    with pytest.raises(ValueError, match="Document identity"):
        index_scores(broken)
