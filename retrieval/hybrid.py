
from typing import List
from collections import defaultdict

from langchain_core.documents import Document


class HybridRetriever:
    def __init__(self, bm25_retriever, dense_retriever, rrf_k: int = 60):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    @staticmethod
    def _document_key(doc: Document):
        # Identify the same chunk across retrieval methods.
        return (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("start_index"),
            doc.page_content,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
    ) -> List[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be positive.")

        bm25_results = self.bm25_retriever.retrieve(
            query, top_k=candidate_k
        )

        dense_results = self.dense_retriever.retrieve(
            query, top_k=candidate_k
        )

        scores = defaultdict(float)
        documents = {}

        # Reciprocal Rank Fusion
        for results in [bm25_results, dense_results]:
            for rank, doc in enumerate(results, start=1):
                key = self._document_key(doc)

                scores[key] += 1.0 / (self.rrf_k + rank)
                documents[key] = doc

        ranked_keys = sorted(
            scores,
            key=lambda key: scores[key],
            reverse=True,
        )

        final_results = []

        for key in ranked_keys[:top_k]:
            original = documents[key]

            metadata = dict(original.metadata)
            metadata["retrieval_method"] = "hybrid"
            metadata["retrieval_score"] = scores[key]

            final_results.append(
                Document(
                    page_content=original.page_content,
                    metadata=metadata,
                )
            )

        return final_results
