# Advanced RAG Studio

Modular Retrieval-Augmented Generation (RAG) system with hybrid retrieval, cross-encoder reranking, evaluation benchmarking, REST API endpoints, and a **Mint Green + Blue** Streamlit frontend.

## Architecture

- **`config/settings.py`**: Pydantic settings loaded from `.env` (paths, models, chunking, retrieval defaults, API keys).
- **`ingestion/`**: Multi-format document loader (`.pdf`, `.docx`, `.txt`, `.html`), Unicode/whitespace text cleaner, and overlapping recursive character chunker.
- **`embeddings/`**: Sentence-Transformers wrapper (`all-MiniLM-L6-v2` with MPS/CPU auto-detection and BGE query-prefix awareness).
- **`vectorstore/`**: Embedded Qdrant vector store (`data/qdrant`) with deterministic UUID5 upserts, batched indexing, scroll hydration, and per-source deletion.
- **`retrieval/`**:
  - `DirectContextRetriever`: Full-context retrieval when corpus fits inside `max_context_tokens`.
  - `BM25Retriever` & `TFIDFRetriever`: Lexical sparse retrieval.
  - `DenseRetriever`: Semantic cosine similarity search via Qdrant.
  - `HybridRetriever`: Reciprocal Rank Fusion (RRF) combining BM25 and dense search.
  - `AdaptiveRouter`: Routes `"auto"`, `"direct"`, `"bm25"`, `"tfidf"`, `"dense"`, and `"hybrid"`.
  - `DocumentReranker`: Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **`generation/`**: Grounded prompt builder with `[S1]`..`[Sk]` citations (local + web URLs), unified Groq / Google Gemini LLM factory & text extraction, and `RAGPipeline` supporting synchronous + streaming generation.
- **`tools/`**: Live web research toolkit connecting to **Tavily Web Search**, **arXiv Papers**, **Wikipedia**, and a public **Web Page Scraper** (with LangChain `@tool` bindings).
- **`api/`**: `AdvancedRAGService` orchestration layer (local, local+web hybrid, and live web modes) and Starlette ASGI HTTP server (`api/server.py`).
- **`frontend/`**: Streamlit Research Studio themed in **Mint Green + Blue** (`.streamlit/config.toml`, `frontend/theme.py`, `frontend/app.py`), including a dedicated **Web Research** desk.
- **`evaluation/`**: Ground-truth dataset and retrieval metrics (`Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, latency).

## Quick Start

1. Activate environment / install dependencies (already set up in `.venv`):
   ```bash
   source .venv/bin/activate
   ```
2. Configure `.env` with `GROQ_API_KEY` and/or `GOOGLE_API_KEY`.
3. Launch the **Streamlit Mint Green + Blue UI**:
   ```bash
   .venv/bin/python main.py --ui
   ```
   Or directly:
   ```bash
   .venv/bin/streamlit run frontend/app.py
   ```
4. Launch the **HTTP API server** (optional):
   ```bash
   .venv/bin/python main.py --api --port 8000
   ```
5. CLI usage:
   ```bash
   .venv/bin/python main.py --status
   .venv/bin/python main.py --query "What is the objective of ImageNet?"
   .venv/bin/python test_retieval.py
   ```
6. Run the test suite:
   ```bash
   .venv/bin/pytest
   ```
