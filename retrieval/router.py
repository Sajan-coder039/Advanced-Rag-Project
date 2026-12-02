
from typing import List, Optional
from langchain_core.documents import Document


class AdaptiveRouter:
    VALID_STRATEGIES = {"auto", "direct", "bm25", "tfidf", "dense", "hybrid"}

    def __init__(
        self,
        documents: List[Document],
        direct_retriever,
        bm25_retriever,
        dense_retriever,
        hybrid_retriever,
        tfidf_retriever=None,
    ):
        self.documents = documents
        self.direct_retriever = direct_retriever
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.hybrid_retriever = hybrid_retriever
        self.tfidf_retriever = tfidf_retriever
        self.last_strategy: Optional[str] = None

    def _direct_fits(self) -> bool:
        """Check whether the entire corpus fits the direct context budget."""

        try:
            total_text = "\n\n".join(
                doc.page_content for doc in self.documents
            )

            estimated_tokens = (
                self.direct_retriever.estimate_tokens(total_text)
            )

            return (
                estimated_tokens
                <= self.direct_retriever.max_context_tokens
            )

        except Exception:
            return False

    def select_strategy(self, strategy: str = "auto") -> str:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy: {strategy}. "
                f"Choose from {self.VALID_STRATEGIES}"
            )

        if strategy != "auto":
            return strategy

        if self._direct_fits():
            return "direct"

        return "hybrid"

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        strategy: str = "auto",
        candidate_k: Optional[int] = None,
    ) -> List[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        selected = self.select_strategy(strategy)
        self.last_strategy = selected

        if selected == "direct":
            results = self.direct_retriever.retrieve(
                self.documents
            )

        elif selected == "bm25":
            results = self.bm25_retriever.retrieve(
                query, top_k=top_k
            )

        elif selected == "tfidf":
            if self.tfidf_retriever is None:
                raise ValueError("TF-IDF retriever is not configured.")
            results = self.tfidf_retriever.retrieve(
                query, top_k=top_k
            )

        elif selected == "dense":
            results = self.dense_retriever.retrieve(
                query, top_k=top_k
            )

        else:
            results = self.hybrid_retriever.retrieve(
                query,
                top_k=top_k,
                candidate_k=candidate_k or max(top_k * 2, 10),
            )

        return results
