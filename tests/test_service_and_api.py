from types import SimpleNamespace

import numpy as np
from starlette.testclient import TestClient

from api import server
from api.rag_service import AdvancedRAGService
from config.settings import Settings


class _StubEmbeddingModel:
    model_name = "stub-minilm"
    dimension = 4
    batch_size = 8

    def _encode(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.array(
            [
                float("gradient" in low or "backprop" in low),
                float("bayes" in low or "prior" in low),
                float("mint" in low or "blue" in low),
                1.0,
            ],
            dtype=np.float32,
        )
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_texts(self, texts, show_progress_bar=False):
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)

    def get_dimension(self) -> int:
        return self.dimension


class _StubLLM:
    def invoke(self, messages):
        return SimpleNamespace(content="Gradients flow backward via chain rule [S1].")

    def stream(self, messages):
        yield SimpleNamespace(content="Gradients flow ")
        yield SimpleNamespace(content="backward [S1].")


def _build_temp_service(tmp_path, monkeypatch) -> AdvancedRAGService:
    monkeypatch.setattr("api.rag_service.EmbeddingModel", lambda **kwargs: _StubEmbeddingModel())
    settings = Settings(
        base_dir=tmp_path,
        data_raw_dir=tmp_path / "data" / "raw",
        data_processed_dir=tmp_path / "data" / "processed",
        qdrant_path=tmp_path / "data" / "qdrant",
        chunks_cache_path=tmp_path / "data" / "processed" / "chunks.json",
        collection_name="test_service_col",
        groq_api_key="test-key",
    )
    service = AdvancedRAGService(settings=settings, load_reranker=False)
    monkeypatch.setattr(service, "get_llm", lambda **kwargs: _StubLLM())
    return service


def test_service_ingest_retrieve_ask_and_delete(tmp_path, monkeypatch):
    service = _build_temp_service(tmp_path, monkeypatch)
    try:
        ingest_res = service.ingest_uploaded_file(
            "notes.txt",
            b"Backpropagation computes gradients efficiently using the chain rule.\n\nBayes theorem updates priors.",
        )
        assert ingest_res["chunks_added"] >= 1
        assert service.get_corpus_stats()["total_documents"] == 1

        ret = service.retrieve("How do gradients compute?", strategy="auto", use_reranker=False)
        assert ret["selected_strategy"] == "direct"
        assert len(ret["documents"]) >= 1

        ans = service.ask("How do gradients compute?", strategy="hybrid", use_reranker=False)
        assert "[S1]" in ans["answer"]
        assert ans["sources"][0]["file_name"] == "notes.txt"

        stream, sources, meta = service.stream_ask("What about Bayes?", strategy="bm25", use_reranker=False)
        assert "".join(stream) == "Gradients flow backward [S1]."
        assert meta["selected_strategy"] == "bm25"
        assert len(sources) >= 1

        deleted = service.delete_source("notes.txt", remove_raw_file=True)
        assert deleted["chunks_removed"] >= 1
        assert service.get_corpus_stats()["total_chunks"] == 0
    finally:
        service.close()


def test_starlette_api_endpoints(tmp_path, monkeypatch):
    service = _build_temp_service(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "_service", service)
    try:
        client = TestClient(server.app)

        r_ingest = client.post(
            "/ingest",
            files={"file": ("doc.txt", b"Mint green and ocean blue interface for neural search.", "text/plain")},
        )
        assert r_ingest.status_code == 200
        assert r_ingest.json()["chunks_added"] == 1

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["total_chunks"] == 1

        r_query = client.post("/query", json={"question": "What interface colors?", "use_reranker": False})
        assert r_query.status_code == 200
        assert "chain rule" in r_query.json()["answer"] or "[S1]" in r_query.json()["answer"]
    finally:
        server._service = None
        service.close()
