from langchain_core.documents import Document

from retrieval.hybrid import HybridRetriever
from retrieval.router import AdaptiveRouter
from retrieval.sparse import BM25Retriever
from retrieval.tfidf import TFIDFRetriever
from retrieval.vectorless import DirectContextRetriever


def _sample_docs():
    return [
        Document(
            page_content="Backpropagation computes gradients through the chain rule.",
            metadata={"source": "dl.pdf", "page": 1, "start_index": 0, "chunk_id": 0},
        ),
        Document(
            page_content="Convolutional neural networks use shared kernel filters on images.",
            metadata={"source": "dl.pdf", "page": 2, "start_index": 0, "chunk_id": 1},
        ),
        Document(
            page_content="ImageNet is a large visual benchmark for object classification.",
            metadata={"source": "dl.pdf", "page": 3, "start_index": 0, "chunk_id": 2},
        ),
    ]


class _FakeDenseRetriever:
    def __init__(self, docs):
        self.docs = docs

    def retrieve(self, query: str, top_k: int = 5):
        q_words = set(query.lower().split())
        scored = []
        for doc in self.docs:
            overlap = len(q_words & set(doc.page_content.lower().split()))
            scored.append((overlap, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        out = []
        for score, doc in scored[:top_k]:
            out.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "retrieval_method": "dense", "retrieval_score": float(score)},
                )
            )
        return out


def test_bm25_and_tfidf_retrieve_relevant_chunk():
    docs = _sample_docs()
    bm25 = BM25Retriever(docs)
    tfidf = TFIDFRetriever(docs)

    bm25_hits = bm25.retrieve("chain rule backpropagation gradients", top_k=2)
    tfidf_hits = tfidf.retrieve("ImageNet object classification benchmark", top_k=2)

    assert bm25_hits[0].metadata["chunk_id"] == 0
    assert bm25_hits[0].metadata["retrieval_method"] == "bm25"
    assert tfidf_hits[0].metadata["chunk_id"] == 2
    assert tfidf_hits[0].metadata["retrieval_method"] == "tfidf"


def test_hybrid_rrf_merges_sparse_and_dense():
    docs = _sample_docs()
    bm25 = BM25Retriever(docs)
    dense = _FakeDenseRetriever(docs)
    hybrid = HybridRetriever(bm25, dense, rrf_k=60)

    results = hybrid.retrieve("convolutional filters images", top_k=2, candidate_k=3)
    assert len(results) == 2
    assert results[0].metadata["chunk_id"] == 1
    assert results[0].metadata["retrieval_method"] == "hybrid"


def test_adaptive_router_auto_selects_direct_when_small_and_hybrid_when_large():
    docs = _sample_docs()
    bm25 = BM25Retriever(docs)
    tfidf = TFIDFRetriever(docs)
    dense = _FakeDenseRetriever(docs)
    hybrid = HybridRetriever(bm25, dense)

    small_direct = DirectContextRetriever(max_context_tokens=2000)
    router_small = AdaptiveRouter(docs, small_direct, bm25, dense, hybrid, tfidf_retriever=tfidf)
    res_small = router_small.retrieve("backpropagation", top_k=2, strategy="auto")
    assert router_small.last_strategy == "direct"
    assert len(res_small) == len(docs)

    tiny_direct = DirectContextRetriever(max_context_tokens=5)
    router_large = AdaptiveRouter(docs, tiny_direct, bm25, dense, hybrid, tfidf_retriever=tfidf)
    res_large = router_large.retrieve("backpropagation", top_k=2, strategy="auto")
    assert router_large.last_strategy == "hybrid"
    assert len(res_large) <= 2

    res_tfidf = router_large.retrieve("ImageNet", top_k=1, strategy="tfidf")
    assert router_large.last_strategy == "tfidf"
    assert res_tfidf[0].metadata["chunk_id"] == 2
