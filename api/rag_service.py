import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from config.settings import Settings, get_settings
from embeddings.embedding import EmbeddingModel
from evaluation.dataset import EVALUATION_DATASET
from evaluation.evaluator import RetrievalEvaluator
from generation.generator import AnswerGenerator, create_llm
from generation.prompt import PromptBuilder
from ingestion.chunker import DocumentChunker
from ingestion.cleaner import TextCleaner
from ingestion.loader import DocumentLoader
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import DocumentReranker
from retrieval.router import AdaptiveRouter
from retrieval.sparse import BM25Retriever
from retrieval.tfidf import TFIDFRetriever
from retrieval.vectorless import DirectContextRetriever
from tools.web_research import WebResearchToolkit
from vectorstore.qdrant_store import QdrantVectorStore


class AdvancedRAGService:
    """Unified backend service for ingestion, local/web retrieval, reranking, generation, and evaluation."""

    VALID_RESEARCH_MODES = {"local", "local_web", "web_only"}

    def __init__(
        self,
        settings: Optional[Settings] = None,
        load_reranker: bool = True,
        auto_ingest_if_empty: bool = False,
    ):
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.loader = DocumentLoader()
        self.cleaner = TextCleaner()
        self.chunker = DocumentChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.prompt_builder = PromptBuilder()

        self.embedding_model = EmbeddingModel(
            model_name=self.settings.embedding_model_name,
            device=self.settings.embedding_device,
            batch_size=self.settings.embedding_batch_size,
        )
        self.vector_store = QdrantVectorStore(
            embedding_model=self.embedding_model,
            collection_name=self.settings.collection_name,
            storage_path=str(self.settings.qdrant_path),
        )
        self.vector_store.create_collection(recreate=False)

        self.reranker = (
            DocumentReranker(
                model_name=self.settings.reranker_model_name,
                device=self.settings.reranker_device,
            )
            if load_reranker
            else None
        )

        self.direct_retriever = DirectContextRetriever(
            max_context_tokens=self.settings.max_context_tokens
        )
        self.dense_retriever = DenseRetriever(self.vector_store)
        self.web_toolkit = WebResearchToolkit(tavily_api_key=self.settings.tavily_api_key)

        self.documents: List[Document] = []
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.tfidf_retriever: Optional[TFIDFRetriever] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self.router: Optional[AdaptiveRouter] = None
        self._llm_cache: Dict[Tuple[str, str, float], Any] = {}

        self._hydrate_corpus(auto_ingest_if_empty=auto_ingest_if_empty)

    def _hydrate_corpus(self, auto_ingest_if_empty: bool = False) -> None:
        """Load indexed chunks from Qdrant or optionally ingest raw documents."""
        if self.vector_store.count() > 0:
            self.documents = self.vector_store.get_all_documents()
            self._save_chunks_cache()
            self._rebuild_sparse_indices()
            return

        if auto_ingest_if_empty and self._has_raw_files():
            self.reindex_raw_directory(recreate=False)
            return

        self.documents = []
        self._rebuild_sparse_indices()

    def _has_raw_files(self) -> bool:
        return any(
            p.is_file() and p.suffix.lower() in self.loader.SUPPORTED_EXTENSIONS
            for p in self.settings.data_raw_dir.rglob("*")
        )

    def _rebuild_sparse_indices(self) -> None:
        """Rebuild in-memory sparse, hybrid, and adaptive router indices."""
        if not self.documents:
            self.bm25_retriever = None
            self.tfidf_retriever = None
            self.hybrid_retriever = None
            self.router = None
            return

        self.bm25_retriever = BM25Retriever(self.documents)
        self.tfidf_retriever = TFIDFRetriever(self.documents)
        self.hybrid_retriever = HybridRetriever(
            bm25_retriever=self.bm25_retriever,
            dense_retriever=self.dense_retriever,
            rrf_k=self.settings.rrf_k,
        )
        self.router = AdaptiveRouter(
            documents=self.documents,
            direct_retriever=self.direct_retriever,
            bm25_retriever=self.bm25_retriever,
            dense_retriever=self.dense_retriever,
            hybrid_retriever=self.hybrid_retriever,
            tfidf_retriever=self.tfidf_retriever,
        )

    def _save_chunks_cache(self) -> None:
        """Persist processed chunk texts and metadata to data/processed/chunks.json."""
        try:
            payload = [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in self.documents
            ]
            self.settings.chunks_cache_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _next_chunk_id(self) -> int:
        max_id = -1
        for doc in self.documents:
            raw_id = doc.metadata.get("chunk_id")
            if raw_id is not None and str(raw_id).isdigit():
                max_id = max(max_id, int(raw_id))
        return max_id + 1

    def get_llm(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
    ):
        """Get or create a cached LangChain LLM client."""
        chosen_provider = (provider or self._default_provider()).strip().lower()
        default_model = (
            self.settings.default_groq_model
            if chosen_provider == "groq"
            else self.settings.default_google_model
        )
        chosen_model = model_name or default_model
        cache_key = (chosen_provider, chosen_model, round(float(temperature), 3))

        if cache_key not in self._llm_cache:
            api_key = (
                self.settings.groq_api_key
                if chosen_provider == "groq"
                else self.settings.google_api_key
            )
            self._llm_cache[cache_key] = create_llm(
                provider=chosen_provider,
                model_name=chosen_model,
                temperature=temperature,
                api_key=api_key,
            )
        return self._llm_cache[cache_key]

    def _default_provider(self) -> str:
        available = self.settings.available_providers
        if self.settings.default_llm_provider in available:
            return self.settings.default_llm_provider
        return available[0] if available else self.settings.default_llm_provider

    def ensure_reranker(self) -> DocumentReranker:
        if self.reranker is None:
            self.reranker = DocumentReranker(
                model_name=self.settings.reranker_model_name,
                device=self.settings.reranker_device,
            )
        return self.reranker

    def get_corpus_stats(self) -> Dict[str, Any]:
        """Return vector store, web research, and document statistics."""
        sources = self.vector_store.get_source_summary() if self.documents else []
        total_chars = sum(len(doc.page_content) for doc in self.documents)
        estimated_tokens = int(total_chars / self.direct_retriever.chars_per_token) + (
            1 if total_chars else 0
        )
        return {
            "total_documents": len(sources),
            "total_chunks": len(self.documents),
            "vector_count": self.vector_store.count(),
            "estimated_tokens": estimated_tokens,
            "direct_context_fits": (
                0 < estimated_tokens <= self.direct_retriever.max_context_tokens
            ),
            "max_context_tokens": self.direct_retriever.max_context_tokens,
            "embedding_model": self.settings.embedding_model_name,
            "embedding_dim": self.embedding_model.get_dimension(),
            "reranker_model": self.settings.reranker_model_name,
            "available_providers": self.settings.available_providers,
            "web_sources_available": self.web_toolkit.available_sources(),
            "sources": sources,
        }

    def ingest_documents(self, raw_docs: List[Document], label: str = "documents") -> Dict[str, Any]:
        """Clean, chunk, embed, and upsert arbitrary Document objects into Qdrant."""
        t0 = perf_counter()
        cleaned_docs = self.cleaner.clean_documents(raw_docs)
        chunks = self.chunker.split_documents(cleaned_docs)

        start_id = self._next_chunk_id()
        for offset, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = start_id + offset

        added = self.vector_store.add_documents(chunks)
        self.documents = self.vector_store.get_all_documents()
        self._save_chunks_cache()
        self._rebuild_sparse_indices()

        return {
            "file_name": label,
            "sections_loaded": len(cleaned_docs),
            "chunks_added": added,
            "total_chunks": len(self.documents),
            "elapsed_seconds": round(perf_counter() - t0, 2),
        }

    def ingest_file(self, file_path: Path) -> Dict[str, Any]:
        """Load, clean, chunk, and index a single file on disk."""
        raw_docs = self.loader.load(str(file_path))
        return self.ingest_documents(raw_docs, label=file_path.name)

    def ingest_uploaded_file(self, file_name: str, file_bytes: bytes) -> Dict[str, Any]:
        """Save an uploaded file into data/raw and index it incrementally."""
        safe_name = Path(file_name).name
        if not safe_name:
            raise ValueError("Uploaded file name cannot be empty.")

        extension = Path(safe_name).suffix.lower()
        if extension not in self.loader.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported format '{extension}'. Allowed: {sorted(self.loader.SUPPORTED_EXTENSIONS)}"
            )

        target_path = self.settings.data_raw_dir / safe_name
        target_path.write_bytes(file_bytes)
        return self.ingest_file(target_path)

    def fetch_url(self, url: str) -> Document:
        """Fetch and extract readable content from a public HTTP(S) URL."""
        return self.web_toolkit.fetch_url(url)

    def ingest_url(self, url: str) -> Dict[str, Any]:
        """Fetch a public URL, chunk its extracted text, and index it into Qdrant."""
        doc = self.fetch_url(url)
        label = doc.metadata.get("file_name") or doc.metadata.get("url") or url
        return self.ingest_documents([doc], label=label)

    def ingest_web_documents(self, documents: List[Document], label: str = "Web Research") -> Dict[str, Any]:
        """Persist live web research documents into Qdrant and rebuild sparse indices."""
        if not documents:
            return {
                "file_name": label,
                "sections_loaded": 0,
                "chunks_added": 0,
                "total_chunks": len(self.documents),
                "elapsed_seconds": 0.0,
            }
        return self.ingest_documents(documents, label=label)

    def reindex_raw_directory(self, recreate: bool = True) -> Dict[str, Any]:
        """Rebuild the vector index from all supported files in data/raw."""
        t0 = perf_counter()
        raw_docs = self.loader.load_directory(str(self.settings.data_raw_dir))
        cleaned_docs = self.cleaner.clean_documents(raw_docs)
        chunks = self.chunker.split_documents(cleaned_docs)

        self.vector_store.create_collection(recreate=recreate)
        added = self.vector_store.add_documents(chunks) if chunks else 0
        self.documents = self.vector_store.get_all_documents()
        self._save_chunks_cache()
        self._rebuild_sparse_indices()

        return {
            "sections_loaded": len(cleaned_docs),
            "chunks_indexed": added,
            "total_chunks": len(self.documents),
            "elapsed_seconds": round(perf_counter() - t0, 2),
        }

    def delete_source(self, file_name: str, remove_raw_file: bool = False) -> Dict[str, Any]:
        """Delete all indexed chunks for a given file name and rebuild sparse indices."""
        removed = self.vector_store.delete_by_source(file_name)
        if remove_raw_file:
            raw_path = self.settings.data_raw_dir / Path(file_name).name
            if raw_path.exists() and raw_path.is_file():
                raw_path.unlink()

        self.documents = self.vector_store.get_all_documents()
        self._save_chunks_cache()
        self._rebuild_sparse_indices()
        return {"file_name": file_name, "chunks_removed": removed, "total_chunks": len(self.documents)}

    def web_research(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        max_results_per_source: int = 4,
        search_depth: str = "basic",
        use_reranker: bool = True,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run multi-source web research and optionally rerank the gathered passages."""
        t0 = perf_counter()
        raw = self.web_toolkit.search(
            query=query,
            sources=sources,
            max_results_per_source=max_results_per_source,
            search_depth=search_depth,
        )
        web_ms = (perf_counter() - t0) * 1000.0

        docs = raw["documents"]
        t1 = perf_counter()
        if use_reranker and docs:
            reranker = self.ensure_reranker()
            limit = top_k or len(docs)
            docs = reranker.rerank(query=query, documents=docs, top_k=limit)
            rerank_ms = (perf_counter() - t1) * 1000.0
        else:
            docs = docs[:top_k] if top_k else docs
            rerank_ms = 0.0

        return {
            "query": query,
            "documents": docs,
            "by_source": raw["by_source"],
            "errors": raw["errors"],
            "web_ms": round(web_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
        }

    def synthesize_web_brief(
        self,
        query: str,
        documents: List[Document],
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Synthesize a cited research brief from gathered web research documents."""
        if not documents:
            return {"answer": "No web research passages were available to synthesize.", "sources": []}

        llm = self.get_llm(provider=provider, model_name=model_name, temperature=temperature)
        prompt, sources = self.prompt_builder.build_prompt(query=query, documents=documents)
        answer = AnswerGenerator(llm).generate(prompt)
        return {"answer": answer, "sources": sources}

    def retrieve(
        self,
        query: str,
        strategy: str = "auto",
        top_k: int = 5,
        candidate_k: int = 20,
        use_reranker: bool = True,
    ) -> Dict[str, Any]:
        """Run local retrieval (and optional reranking) without LLM generation."""
        if not self.router:
            return {
                "selected_strategy": strategy,
                "documents": [],
                "candidate_count": 0,
                "retrieval_ms": 0.0,
                "rerank_ms": 0.0,
            }

        t0 = perf_counter()
        candidates = self.router.retrieve(
            query=query,
            top_k=max(candidate_k, top_k) if use_reranker else top_k,
            strategy=strategy,
            candidate_k=max(candidate_k, top_k),
        )
        retrieval_ms = (perf_counter() - t0) * 1000.0
        selected = self.router.last_strategy or strategy

        t1 = perf_counter()
        if use_reranker and candidates:
            reranker = self.ensure_reranker()
            documents = reranker.rerank(query=query, documents=candidates, top_k=top_k)
            rerank_ms = (perf_counter() - t1) * 1000.0
        else:
            documents = candidates[:top_k]
            rerank_ms = 0.0

        return {
            "selected_strategy": selected,
            "documents": documents,
            "candidate_count": len(candidates),
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
        }

    def _prepare_rag_run(
        self,
        question: str,
        strategy: str = "auto",
        top_k: int = 5,
        candidate_k: int = 20,
        use_reranker: bool = True,
        history: str = "",
        research_mode: str = "local",
        web_sources: Optional[List[str]] = None,
        web_max_results: int = 4,
        web_search_depth: str = "basic",
    ) -> Dict[str, Any]:
        """Gather local/web candidates, rerank them together, and build grounded prompt + telemetry."""
        mode = research_mode.strip().lower()
        if mode not in self.VALID_RESEARCH_MODES:
            raise ValueError(
                f"Invalid research_mode '{research_mode}'. Choose from {sorted(self.VALID_RESEARCH_MODES)}."
            )

        local_docs: List[Document] = []
        web_docs: List[Document] = []
        web_errors: Dict[str, str] = {}
        retrieval_ms = 0.0
        web_ms = 0.0
        selected_strategy = strategy

        if mode in {"local", "local_web"} and self.router is not None:
            t_loc = perf_counter()
            local_docs = self.router.retrieve(
                query=question,
                top_k=max(candidate_k, top_k),
                strategy=strategy,
                candidate_k=max(candidate_k, top_k),
            )
            retrieval_ms = (perf_counter() - t_loc) * 1000.0
            selected_strategy = self.router.last_strategy or strategy

        if mode in {"local_web", "web_only"}:
            t_web = perf_counter()
            web_res = self.web_toolkit.search(
                query=question,
                sources=web_sources,
                max_results_per_source=web_max_results,
                search_depth=web_search_depth,
            )
            web_ms = (perf_counter() - t_web) * 1000.0
            web_docs = web_res["documents"]
            web_errors = web_res["errors"]
            if mode == "web_only":
                selected_strategy = "web"

        if mode == "local_web":
            # Interleave local and web results before reranking so both pools are represented if reranker is off.
            candidates: List[Document] = []
            max_len = max(len(local_docs), len(web_docs))
            for idx in range(max_len):
                if idx < len(local_docs):
                    candidates.append(local_docs[idx])
                if idx < len(web_docs):
                    candidates.append(web_docs[idx])
            selected_strategy = f"{selected_strategy}+web"
        elif mode == "web_only":
            candidates = web_docs
        else:
            candidates = local_docs

        t_rerank = perf_counter()
        if use_reranker and candidates:
            reranker = self.ensure_reranker()
            final_docs = reranker.rerank(query=question, documents=candidates, top_k=top_k)
            rerank_ms = (perf_counter() - t_rerank) * 1000.0
            reranked = True
        else:
            final_docs = candidates[:top_k]
            rerank_ms = 0.0
            reranked = False

        prompt, sources = self.prompt_builder.build_prompt(
            query=question,
            documents=final_docs,
            history=history,
        )

        metadata = {
            "selected_strategy": selected_strategy,
            "research_mode": mode,
            "reranked": reranked,
            "retrieval_ms": round(retrieval_ms, 2),
            "web_ms": round(web_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "local_count": len(local_docs),
            "web_count": len(web_docs),
            "web_errors": web_errors,
            "retrieved_documents": final_docs,
        }
        return {"prompt": prompt, "sources": sources, "documents": final_docs, "metadata": metadata}

    def ask(
        self,
        question: str,
        strategy: str = "auto",
        top_k: int = 5,
        candidate_k: int = 20,
        use_reranker: bool = True,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        history: str = "",
        research_mode: str = "local",
        web_sources: Optional[List[str]] = None,
        web_max_results: int = 4,
        web_search_depth: str = "basic",
    ) -> Dict[str, Any]:
        """Run full RAG pipeline synchronously across local, web, or hybrid modes."""
        if research_mode == "local" and not self.router:
            return {
                "question": question,
                "answer": "No local documents are indexed yet. Upload files or switch to Live Web Research.",
                "sources": [],
                "retrieved_documents": [],
                "selected_strategy": strategy,
                "research_mode": research_mode,
                "reranked": False,
                "timings": {"retrieval_ms": 0.0, "web_ms": 0.0, "rerank_ms": 0.0, "generation_ms": 0.0},
            }

        prepared = self._prepare_rag_run(
            question=question,
            strategy=strategy,
            top_k=top_k,
            candidate_k=candidate_k,
            use_reranker=use_reranker,
            history=history,
            research_mode=research_mode,
            web_sources=web_sources,
            web_max_results=web_max_results,
            web_search_depth=web_search_depth,
        )
        meta = prepared["metadata"]

        if not prepared["documents"]:
            return {
                "question": question,
                "answer": "I could not find any matching local or web passages for this query.",
                "sources": [],
                "retrieved_documents": [],
                "selected_strategy": meta["selected_strategy"],
                "research_mode": meta["research_mode"],
                "reranked": False,
                "web_errors": meta["web_errors"],
                "timings": {
                    "retrieval_ms": meta["retrieval_ms"],
                    "web_ms": meta["web_ms"],
                    "rerank_ms": meta["rerank_ms"],
                    "generation_ms": 0.0,
                },
            }

        llm = self.get_llm(provider=provider, model_name=model_name, temperature=temperature)
        t_gen = perf_counter()
        answer = AnswerGenerator(llm).generate(prepared["prompt"])
        generation_ms = round((perf_counter() - t_gen) * 1000.0, 2)

        return {
            "question": question,
            "answer": answer,
            "sources": prepared["sources"],
            "retrieved_documents": prepared["documents"],
            "selected_strategy": meta["selected_strategy"],
            "research_mode": meta["research_mode"],
            "reranked": meta["reranked"],
            "web_errors": meta["web_errors"],
            "timings": {
                "retrieval_ms": meta["retrieval_ms"],
                "web_ms": meta["web_ms"],
                "rerank_ms": meta["rerank_ms"],
                "generation_ms": generation_ms,
            },
        }

    def stream_ask(
        self,
        question: str,
        strategy: str = "auto",
        top_k: int = 5,
        candidate_k: int = 20,
        use_reranker: bool = True,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        history: str = "",
        research_mode: str = "local",
        web_sources: Optional[List[str]] = None,
        web_max_results: int = 4,
        web_search_depth: str = "basic",
    ):
        """Stream an answer token-by-token along with citations and run metadata."""
        if research_mode == "local" and not self.router:
            def _empty_stream():
                yield "No local documents are indexed yet. Upload files or enable Web Research mode."

            return _empty_stream(), [], {
                "selected_strategy": strategy,
                "research_mode": research_mode,
                "reranked": False,
                "retrieval_ms": 0.0,
                "web_ms": 0.0,
                "rerank_ms": 0.0,
                "web_errors": {},
            }

        prepared = self._prepare_rag_run(
            question=question,
            strategy=strategy,
            top_k=top_k,
            candidate_k=candidate_k,
            use_reranker=use_reranker,
            history=history,
            research_mode=research_mode,
            web_sources=web_sources,
            web_max_results=web_max_results,
            web_search_depth=web_search_depth,
        )
        meta = prepared["metadata"]

        if not prepared["documents"]:
            def _no_hits_stream():
                yield "No relevant local or web passages were found for this query."

            return _no_hits_stream(), [], meta

        llm = self.get_llm(provider=provider, model_name=model_name, temperature=temperature)
        stream = AnswerGenerator(llm).stream(prepared["prompt"])
        return stream, prepared["sources"], meta

    def compare_retrievers(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> Dict[str, Dict[str, Any]]:
        """Compare BM25, TF-IDF, Dense, Hybrid, and Hybrid + Reranker on one query."""
        if not self.documents or not self.bm25_retriever or not self.hybrid_retriever:
            return {}

        reranker = self.ensure_reranker()
        methods = {
            "BM25": lambda q: self.bm25_retriever.retrieve(q, top_k=top_k),
            "TF-IDF": lambda q: self.tfidf_retriever.retrieve(q, top_k=top_k),
            "Dense": lambda q: self.dense_retriever.retrieve(q, top_k=top_k),
            "Hybrid (RRF)": lambda q: self.hybrid_retriever.retrieve(
                q, top_k=top_k, candidate_k=candidate_k
            ),
            "Hybrid + Reranker": lambda q: reranker.rerank(
                q,
                self.hybrid_retriever.retrieve(q, top_k=candidate_k, candidate_k=candidate_k),
                top_k=top_k,
            ),
        }

        comparison: Dict[str, Dict[str, Any]] = {}
        for name, fn in methods.items():
            t0 = perf_counter()
            docs = fn(query)
            latency_ms = round((perf_counter() - t0) * 1000.0, 2)
            comparison[name] = {
                "latency_ms": latency_ms,
                "documents": docs,
            }
        return comparison

    def run_benchmark(
        self,
        k: int = 5,
        candidate_k: int = 20,
        dataset: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate retrieval pipelines on a ground-truth evaluation dataset."""
        if not self.documents or not self.bm25_retriever or not self.hybrid_retriever:
            return {}

        reranker = self.ensure_reranker()
        retrieval_methods = {
            "BM25": lambda q: self.bm25_retriever.retrieve(q, top_k=k),
            "TF-IDF": lambda q: self.tfidf_retriever.retrieve(q, top_k=k),
            "Dense": lambda q: self.dense_retriever.retrieve(q, top_k=k),
            "Hybrid (RRF)": lambda q: self.hybrid_retriever.retrieve(
                q, top_k=k, candidate_k=candidate_k
            ),
            "Hybrid + Reranker": lambda q: reranker.rerank(
                q,
                self.hybrid_retriever.retrieve(q, top_k=candidate_k, candidate_k=candidate_k),
                top_k=k,
            ),
        }
        evaluator = RetrievalEvaluator(dataset=dataset or EVALUATION_DATASET, k=k)
        return evaluator.evaluate(retrieval_methods)

    def close(self) -> None:
        self.vector_store.close()
