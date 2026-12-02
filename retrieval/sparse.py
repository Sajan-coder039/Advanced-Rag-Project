
import re
from typing import List

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document


def tokenize(text: str) -> List[str]:
    """Basic Unicode-aware tokenizer."""
    return re.findall(r"\b[\w'-]+\b", text.lower())


class BM25Retriever:

    def __init__(
        self,
        documents: List[Document],
        k1: float = 1.5,
        b: float = 0.75
    ):

        if not documents:
            raise ValueError("Cannot index empty documents")

        self.documents = documents

        self.tokenized_corpus = [
            tokenize(doc.page_content)
            for doc in documents
        ]

        self.index = BM25Okapi(
            self.tokenized_corpus,
            k1=k1,
            b=b
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            score = float(scores[index])

            if score <= 0:
                if len(self.documents) == 1:
                    doc_tokens = set(self.tokenized_corpus[index])
                    overlap = sum(1 for tok in query_tokens if tok in doc_tokens)
                    if overlap <= 0:
                        continue
                    score = float(overlap)
                else:
                    continue

            original = self.documents[index]

            result = Document(
                page_content=original.page_content,
                metadata={
                    **original.metadata,
                    "retrieval_method": "bm25",
                    "retrieval_score": score
                }
            )

            results.append(result)

        return results
