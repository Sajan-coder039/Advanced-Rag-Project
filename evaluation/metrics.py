
# evaluation/metrics.py

import math


def precision_at_k(retrieved_ids, relevant_ids, k=5):
    if k <= 0:
        raise ValueError("k must be positive.")

    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    relevant = set(relevant_ids)

    hits = sum(
        1 for doc_id in retrieved
        if doc_id in relevant
    )

    return hits / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = retrieved_ids[:k]

    hits = sum(
        1 for doc_id in retrieved
        if doc_id in relevant
    )

    return hits / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k=5):
    if k <= 0:
        raise ValueError("k must be positive.")

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    dcg = 0.0

    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        relevance = 1 if doc_id in relevant else 0
        dcg += relevance / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg else 0.0
