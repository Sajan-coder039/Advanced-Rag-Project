from types import SimpleNamespace

from langchain_core.documents import Document

from generation.generator import AnswerGenerator, _extract_text
from generation.pipeline import RAGPipeline
from generation.prompt import PromptBuilder


class _MockLLM:
    def __init__(self, response_content):
        self.response_content = response_content
        self.last_prompt = None

    def invoke(self, messages):
        self.last_prompt = messages[0].content
        return SimpleNamespace(content=self.response_content)

    def stream(self, messages):
        self.last_prompt = messages[0].content
        if isinstance(self.response_content, str):
            for word in self.response_content.split(" "):
                yield SimpleNamespace(content=word + " ")
        else:
            yield SimpleNamespace(content=self.response_content)


class _MockRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.last_strategy = "hybrid"

    def retrieve(self, query: str, top_k: int = 5, strategy: str = "auto", candidate_k: int = 20):
        self.last_strategy = "hybrid" if strategy == "auto" else strategy
        return self.docs[:top_k]


class _MockReranker:
    def rerank(self, query: str, documents, top_k: int = 5):
        reranked = []
        for idx, doc in enumerate(reversed(documents)):
            reranked.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "rerank_score": float(len(documents) - idx)},
                )
            )
        return reranked[:top_k]


def test_extract_text_handles_string_and_block_lists():
    assert _extract_text("hello") == "hello"
    blocks = [
        {"type": "text", "text": "Part 1 "},
        {"type": "thinking", "text": "ignored"},
        {"type": "text", "text": "Part 2"},
    ]
    assert _extract_text(blocks) == "Part 1 Part 2"


def test_prompt_builder_enriches_sources():
    docs = [
        Document(
            page_content="Activation functions introduce nonlinearity.",
            metadata={
                "source": "/tmp/book.pdf",
                "file_name": "book.pdf",
                "page": 42,
                "chunk_id": 7,
                "retrieval_method": "hybrid",
                "retrieval_score": 0.032,
            },
        )
    ]
    builder = PromptBuilder()
    prompt, sources = builder.build_prompt("Why activation functions?", docs, history="User: Hi")

    assert "[S1]" in prompt
    assert "User: Hi" in prompt
    assert sources[0]["id"] == "S1"
    assert sources[0]["file_name"] == "book.pdf"
    assert sources[0]["page"] == 42
    assert sources[0]["content"] == "Activation functions introduce nonlinearity."


def test_rag_pipeline_query_and_stream_with_block_output():
    docs = [
        Document(page_content="First passage", metadata={"file_name": "a.pdf", "page": 1, "chunk_id": 1}),
        Document(page_content="Second passage", metadata={"file_name": "b.pdf", "page": 2, "chunk_id": 2}),
    ]
    llm = _MockLLM([{"type": "text", "text": "Cited answer [S1]."}])
    pipeline = RAGPipeline(retriever=_MockRetriever(docs), reranker=_MockReranker(), llm=llm)

    result = pipeline.query("Test question?", top_k=1, candidate_k=2, strategy="auto", use_reranker=True)
    assert result["answer"] == "Cited answer [S1]."
    assert result["selected_strategy"] == "hybrid"
    assert result["reranked"] is True
    assert result["sources"][0]["chunk_id"] == 2

    stream, sources = pipeline.stream_query("Test question?", top_k=2, use_reranker=False)
    streamed_text = "".join(stream)
    assert streamed_text == "Cited answer [S1]."
    assert len(sources) == 2


def test_answer_generator_stream_string():
    gen = AnswerGenerator(_MockLLM("Mint blue RAG"))
    assert "".join(gen.stream("hi")).strip() == "Mint blue RAG"
