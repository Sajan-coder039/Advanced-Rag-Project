import pytest
from langchain_core.documents import Document

from evaluation.evaluator import RetrievalEvaluator
from evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_metrics_calculations():
    retrieved = ["10", "20", "30", "40", "50"]
    relevant = ["20", "40", "99"]

    assert precision_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 5)
    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=5) <= 1.0


def test_retrieval_evaluator_skips_unlabeled_and_evaluates_labeled():
    dataset = [
        {"query_id": "q1", "question": "labeled", "relevant_chunk_ids": ["1"]},
        {"query_id": "q2", "question": "unlabeled", "relevant_chunk_ids": []},
    ]
    methods = {
        "Mock": lambda q: [
            Document(page_content="a", metadata={"chunk_id": 1}),
            Document(page_content="b", metadata={"chunk_id": 2}),
        ]
    }
    evaluator = RetrievalEvaluator(dataset=dataset, k=2)
    results = evaluator.evaluate(methods)

    assert "Mock" in results
    assert results["Mock"]["queries_evaluated"] == 1
    assert results["Mock"]["recall@k"] == pytest.approx(1.0)
    assert results["Mock"]["mrr"] == pytest.approx(1.0)
