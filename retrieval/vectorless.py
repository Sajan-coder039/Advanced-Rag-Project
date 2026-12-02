
from typing import List

from langchain_core.documents import Document


class DirectContextRetriever:

    def __init__(
        self,
        max_context_tokens: int = 8000,
        chars_per_token: float = 4.0
    ):

        if max_context_tokens <= 0:
            raise ValueError("Context budget must be positive")

        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")

        self.max_context_tokens = max_context_tokens
        self.chars_per_token = chars_per_token

    def estimate_tokens(self, text: str) -> int:
        """Approximate token count, not an exact tokenizer count."""
        return int(len(text) / self.chars_per_token) + 1

    def retrieve(
        self,
        documents: List[Document]
    ) -> List[Document]:

        if not documents:
            return []

        total_text = "\n\n".join(
            doc.page_content for doc in documents
        )

        estimated_tokens = self.estimate_tokens(total_text)

        if estimated_tokens > self.max_context_tokens:
            raise ValueError(
                f"Documents exceed context budget. "
                f"Estimated: {estimated_tokens}, "
                f"Allowed: {self.max_context_tokens}. "
                f"Use BM25 or TF-IDF retrieval instead."
            )

        results = []

        for index, original in enumerate(documents):

            results.append(
                Document(
                    page_content=original.page_content,
                    metadata={
                        **original.metadata,
                        "retrieval_method": "direct_context",
                        "retrieval_score": None,
                        "context_position": index
                    }
                )
            )

        return results
