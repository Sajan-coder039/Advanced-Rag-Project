
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.documents import Document


class TFIDFRetriever:

    def __init__(
        self,
        documents: List[Document]
    ):

        if not documents:
            raise ValueError("Cannot index empty documents")

        self.documents = documents

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.document_matrix = self.vectorizer.fit_transform(
            [doc.page_content for doc in documents]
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

        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.document_matrix
        ).flatten()

        ranked_indices = scores.argsort()[::-1]

        results = []

        for index in ranked_indices[:top_k]:

            score = float(scores[index])

            if score <= 0:
                continue

            original = self.documents[index]

            results.append(
                Document(
                    page_content=original.page_content,
                    metadata={
                        **original.metadata,
                        "retrieval_method": "tfidf",
                        "retrieval_score": score
                    }
                )
            )

        return results
