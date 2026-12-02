
from typing import List
from langchain_core.documents import Document

from vectorstore.qdrant_store import QdrantVectorStore


class DenseRetriever:

    def __init__(self, vector_store: QdrantVectorStore):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Document]:

        return self.vector_store.similarity_search(
            query=query,
            top_k=top_k,
        )
