
# evaluation/evaluator.py

from time import perf_counter

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)


def get_chunk_id(document):
    chunk_id = document.metadata.get("chunk_id")

    if chunk_id is None:
        raise ValueError(
            "Document is missing chunk_id metadata. "
            "Ensure your chunker assigns unique IDs."
        )

    return str(chunk_id)


class RetrievalEvaluator:

    def __init__(self, dataset, k=5):
        self.dataset = dataset
        self.k = k

    def evaluate(self, retrieval_methods):

        results = {}

        for method_name, retrieve_function in retrieval_methods.items():

            scores = {
                "precision@k": [],
                "recall@k": [],
                "mrr": [],
                "ndcg@k": [],
                "latency_seconds": [],
            }

            evaluated_queries = 0

            for sample in self.dataset:

                relevant_ids = sample["relevant_chunk_ids"]

                # Skip questions without ground truth.
                if not relevant_ids:
                    continue

                start = perf_counter()

                documents = retrieve_function(
                    sample["question"]
                )

                elapsed = perf_counter() - start

                retrieved_ids = [
                    get_chunk_id(doc)
                    for doc in documents
                ]

                scores["precision@k"].append(
                    precision_at_k(
                        retrieved_ids, relevant_ids, self.k
                    )
                )

                scores["recall@k"].append(
                    recall_at_k(
                        retrieved_ids, relevant_ids, self.k
                    )
                )

                scores["mrr"].append(
                    reciprocal_rank(
                        retrieved_ids, relevant_ids
                    )
                )

                scores["ndcg@k"].append(
                    ndcg_at_k(
                        retrieved_ids, relevant_ids, self.k
                    )
                )

                scores["latency_seconds"].append(elapsed)

                evaluated_queries += 1

            if evaluated_queries == 0:
                print(
                    f"Skipping {method_name}: "
                    "no questions have relevance labels."
                )
                continue

            results[method_name] = {
                metric: sum(values) / len(values)
                for metric, values in scores.items()
            }

            results[method_name]["queries_evaluated"] = (
                evaluated_queries
            )

        return results
