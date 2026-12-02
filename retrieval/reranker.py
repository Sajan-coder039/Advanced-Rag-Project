
from typing import List

import torch
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document


class DocumentReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "auto",
    ):
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                device = "mps"
            else:
                device = "cpu"

        print(f"Loading reranker on {device}...")

        self.model = CrossEncoder(
            model_name,
            device=device,
        )

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
    ) -> List[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not documents:
            return []

        # Create query-document pairs
        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        # Cross-encoder relevance scores
        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        # Sort documents by relevance
        ranked_indices = sorted(
            range(len(documents)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )

        results = []

        for index in ranked_indices[:top_k]:
            original = documents[index]

            metadata = dict(original.metadata)
            metadata["rerank_score"] = float(scores[index])

            results.append(
                Document(
                    page_content=original.page_content,
                    metadata=metadata,
                )
            )

        return results
