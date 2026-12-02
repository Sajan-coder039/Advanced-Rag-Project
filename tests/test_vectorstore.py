import numpy as np
from langchain_core.documents import Document

from vectorstore.qdrant_store import QdrantVectorStore


class _FakeEmbeddingModel:
    dimension = 4

    def _encode_one(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.array(
            [
                float("neural" in low or "network" in low),
                float("bayes" in low or "probability" in low),
                float("image" in low or "cnn" in low),
                1.0,
            ],
            dtype=np.float32,
        )
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_texts(self, texts):
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def test_qdrant_store_crud_and_summary(tmp_path):
    store = QdrantVectorStore(
        embedding_model=_FakeEmbeddingModel(),
        collection_name="test_collection",
        storage_path=str(tmp_path / "qdrant"),
    )
    try:
        store.create_collection(recreate=True)
        docs = [
            Document(
                page_content="Neural networks learn layered representations.",
                metadata={"source": "/tmp/dl.pdf", "file_name": "dl.pdf", "file_type": "pdf", "page": 1, "chunk_id": 0},
            ),
            Document(
                page_content="Bayesian probability updates prior beliefs.",
                metadata={"source": "/tmp/prml.pdf", "file_name": "prml.pdf", "file_type": "pdf", "page": 3, "chunk_id": 1},
            ),
        ]
        added = store.add_documents(docs)
        assert added == 2
        assert store.count() == 2

        hits = store.similarity_search("neural network", top_k=1)
        assert len(hits) == 1
        assert hits[0].metadata["file_name"] == "dl.pdf"
        assert hits[0].metadata["retrieval_method"] == "dense"

        all_docs = store.get_all_documents()
        assert [d.metadata["chunk_id"] for d in all_docs] == [0, 1]

        summary = store.get_source_summary()
        assert len(summary) == 2

        removed = store.delete_by_source("dl.pdf")
        assert removed == 1
        assert store.count() == 1
    finally:
        store.close()
