import json
from types import SimpleNamespace

import httpx
from langchain_core.documents import Document
import numpy as np
import pytest
from starlette.testclient import TestClient

from api import server
from api.rag_service import AdvancedRAGService
from config.settings import Settings
from tools.web_research import (
    ArxivResearchTool,
    TavilyWebSearchTool,
    WebPageScraperTool,
    WebResearchToolkit,
    WikipediaResearchTool,
)


def test_tavily_search_tool_parses_results():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["query"] == "GraphRAG"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "GraphRAG Overview",
                        "url": "https://example.com/graphrag",
                        "content": "GraphRAG combines knowledge graphs with retrieval.",
                        "score": 0.94,
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tool = TavilyWebSearchTool(api_key="tvly-test-key")
    docs = tool.search("GraphRAG", client=client)

    assert len(docs) == 1
    assert docs[0].metadata["url"] == "https://example.com/graphrag"
    assert docs[0].metadata["retrieval_method"] == "web_tavily"
    assert docs[0].metadata["retrieval_score"] == pytest.approx(0.94)


def test_webpage_scraper_extracts_html_and_blocks_private_urls():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text=(
                "<html><head><title>Research Notes</title>"
                "<script>evil()</script></head>"
                "<body><nav>Menu</nav><main><h1>Transformers</h1><p>Self-attention scales well.</p></main></body></html>"
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    scraper = WebPageScraperTool()
    doc = scraper.fetch("https://example.org/notes", client=client)

    assert doc.metadata["title"] == "Research Notes"
    assert "Self-attention scales well." in doc.page_content
    assert "evil()" not in doc.page_content
    assert "Menu" not in doc.page_content

    for bad_url in ["http://127.0.0.1:8000/secret", "http://localhost/admin", "file:///etc/passwd"]:
        with pytest.raises(ValueError):
            scraper.fetch(bad_url)


def test_arxiv_and_wikipedia_tools_parse_responses():
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/1706.03762v7</id>
        <published>2017-06-12T17:57:34Z</published>
        <title>Attention Is All You Need</title>
        <summary>We propose a new simple network architecture, the Transformer.</summary>
        <author><name>Ashish Vaswani</name></author>
        <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" rel="related" type="application/pdf"/>
      </entry>
    </feed>"""

    arxiv_client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=arxiv_xml))
    )
    arxiv_docs = ArxivResearchTool().search("Attention Is All You Need", client=arxiv_client)
    assert len(arxiv_docs) == 1
    assert arxiv_docs[0].metadata["title"] == "Attention Is All You Need"
    assert "Ashish Vaswani" in arxiv_docs[0].page_content
    assert arxiv_docs[0].metadata["retrieval_method"] == "web_arxiv"

    wiki_json = {
        "query": {
            "pages": {
                "1": {
                    "index": 1,
                    "title": "Backpropagation",
                    "fullurl": "https://en.wikipedia.org/wiki/Backpropagation",
                    "extract": "Backpropagation is a gradient computation algorithm.",
                }
            }
        }
    }
    wiki_client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=wiki_json))
    )
    wiki_docs = WikipediaResearchTool().search("Backpropagation", client=wiki_client)
    assert len(wiki_docs) == 1
    assert wiki_docs[0].metadata["url"] == "https://en.wikipedia.org/wiki/Backpropagation"
    assert wiki_docs[0].metadata["retrieval_method"] == "web_wikipedia"


def test_toolkit_concurrent_search_and_langchain_tools(monkeypatch):
    toolkit = WebResearchToolkit(tavily_api_key="tvly-test")

    monkeypatch.setattr(
        toolkit.tavily,
        "search",
        lambda *args, **kwargs: [
            Document(page_content="Web hit", metadata={"url": "https://a.example", "title": "A", "retrieval_method": "web_tavily"})
        ],
    )
    monkeypatch.setattr(
        toolkit.arxiv,
        "search",
        lambda *args, **kwargs: [
            Document(page_content="Paper hit", metadata={"url": "https://arxiv.org/abs/1", "title": "P1", "retrieval_method": "web_arxiv"})
        ],
    )
    monkeypatch.setattr(
        toolkit.wikipedia,
        "search",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Wiki temporary error")),
    )

    res = toolkit.search("RAG", sources=["tavily", "arxiv", "wikipedia"])
    assert len(res["documents"]) == 2
    assert "wikipedia" in res["errors"]

    lc_tools = toolkit.as_langchain_tools()
    assert {t.name for t in lc_tools} == {"web_search", "arxiv_search", "wikipedia_search", "fetch_webpage"}


class _StubEmbedding:
    model_name = "stub"
    dimension = 4
    batch_size = 8

    def embed_texts(self, texts, show_progress_bar=False):
        if not texts:
            return np.empty((0, 4), dtype=np.float32)
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    def embed_query(self, query):
        return np.ones(4, dtype=np.float32) * 0.5

    def get_dimension(self):
        return 4


class _StubLLM:
    def invoke(self, messages):
        return SimpleNamespace(content="Web grounded synthesis [S1].")

    def stream(self, messages):
        yield SimpleNamespace(content="Web grounded synthesis [S1].")


def test_service_and_api_web_research_modes(tmp_path, monkeypatch):
    monkeypatch.setattr("api.rag_service.EmbeddingModel", lambda **kwargs: _StubEmbedding())
    settings = Settings(
        base_dir=tmp_path,
        data_raw_dir=tmp_path / "data" / "raw",
        data_processed_dir=tmp_path / "data" / "processed",
        qdrant_path=tmp_path / "data" / "qdrant",
        chunks_cache_path=tmp_path / "data" / "processed" / "chunks.json",
        collection_name="test_web_col",
        groq_api_key="test-key",
        tavily_api_key="tvly-test",
    )
    service = AdvancedRAGService(settings=settings, load_reranker=False)
    monkeypatch.setattr(service, "get_llm", lambda **kwargs: _StubLLM())

    web_doc = Document(
        page_content="RAG reduces hallucinations with external evidence.",
        metadata={
            "source": "https://example.com/rag",
            "url": "https://example.com/rag",
            "title": "RAG Guide",
            "file_name": "RAG Guide",
            "file_type": "web",
            "page": "Web",
            "retrieval_method": "web_tavily",
            "retrieval_score": 0.9,
        },
    )
    monkeypatch.setattr(
        service.web_toolkit,
        "search",
        lambda **kwargs: {"query": kwargs["query"], "documents": [web_doc], "by_source": {"tavily": [web_doc]}, "errors": {}},
    )
    monkeypatch.setattr(service.web_toolkit, "fetch_url", lambda url: web_doc)

    try:
        ans = service.ask("What is RAG?", research_mode="web_only", use_reranker=False)
        assert "[S1]" in ans["answer"]
        assert ans["sources"][0]["url"] == "https://example.com/rag"

        ingested = service.ingest_url("https://example.com/rag")
        assert ingested["chunks_added"] == 1
        assert service.get_corpus_stats()["total_chunks"] == 1

        hybrid_ans = service.ask("What is RAG?", research_mode="local_web", use_reranker=False)
        assert hybrid_ans["research_mode"] == "local_web"
        assert len(hybrid_ans["sources"]) >= 1

        monkeypatch.setattr(server, "_service", service)
        client = TestClient(server.app)
        r_web = client.post("/web-research", json={"query": "RAG", "use_reranker": False})
        assert r_web.status_code == 200
        assert len(r_web.json()["documents"]) == 1

        r_q = client.post("/query", json={"question": "What is RAG?", "research_mode": "web_only", "use_reranker": False})
        assert r_q.status_code == 200
        assert r_q.json()["research_mode"] == "web_only"

        r_url = client.post("/ingest-url", json={"url": "https://example.com/rag"})
        assert r_url.status_code == 200
        assert r_url.json()["chunks_added"] == 1
    finally:
        server._service = None
        service.close()
