
import inspect
from time import perf_counter
from typing import Any, Dict

from generation.prompt import PromptBuilder
from generation.generator import AnswerGenerator


class RAGPipeline:

    def __init__(
        self,
        retriever,
        reranker=None,
        llm=None,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.prompt_builder = PromptBuilder()
        self.generator = AnswerGenerator(llm) if llm is not None else None
        self.last_run_metadata: Dict[str, Any] = {}

    def _retrieve_candidates(
        self,
        question: str,
        candidate_k: int,
        strategy: str,
    ):
        """Invoke the configured retriever with or without strategy support."""
        params = inspect.signature(self.retriever.retrieve).parameters
        kwargs: Dict[str, Any] = {"query": question, "top_k": candidate_k}
        if "strategy" in params:
            kwargs["strategy"] = strategy
        if "candidate_k" in params:
            kwargs["candidate_k"] = candidate_k
        return self.retriever.retrieve(**kwargs)

    def _prepare_context(
        self,
        question: str,
        top_k: int = 5,
        candidate_k: int = 20,
        history: str = "",
        strategy: str = "hybrid",
        use_reranker: bool = True,
    ):
        """Run retrieval, optional cross-encoder reranking, and prompt construction."""
        t_ret_start = perf_counter()
        candidates = self._retrieve_candidates(
            question=question,
            candidate_k=max(candidate_k, top_k),
            strategy=strategy,
        )
        retrieval_ms = (perf_counter() - t_ret_start) * 1000.0

        t_rerank_start = perf_counter()
        if use_reranker and self.reranker is not None and candidates:
            documents = self.reranker.rerank(
                query=question,
                documents=candidates,
                top_k=top_k,
            )
            rerank_ms = (perf_counter() - t_rerank_start) * 1000.0
        else:
            documents = candidates[:top_k]
            rerank_ms = 0.0

        selected_strategy = getattr(self.retriever, "last_strategy", None) or strategy
        prompt, sources = self.prompt_builder.build_prompt(
            query=question,
            documents=documents,
            history=history,
        )

        self.last_run_metadata = {
            "selected_strategy": selected_strategy,
            "reranked": bool(use_reranker and self.reranker is not None and candidates),
            "candidate_count": len(candidates),
            "context_count": len(documents),
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "retrieved_documents": documents,
        }

        return prompt, sources, documents

    def query(
        self,
        question: str,
        top_k: int = 5,
        candidate_k: int = 20,
        history: str = "",
        strategy: str = "hybrid",
        use_reranker: bool = True,
    ):
        if self.generator is None:
            raise ValueError("LLM generator is not configured.")

        prompt, sources, documents = self._prepare_context(
            question=question,
            top_k=top_k,
            candidate_k=candidate_k,
            history=history,
            strategy=strategy,
            use_reranker=use_reranker,
        )

        t_gen_start = perf_counter()
        answer = self.generator.generate(prompt)
        generation_ms = (perf_counter() - t_gen_start) * 1000.0

        timings = {
            "retrieval_ms": self.last_run_metadata["retrieval_ms"],
            "rerank_ms": self.last_run_metadata["rerank_ms"],
            "generation_ms": round(generation_ms, 2),
        }
        self.last_run_metadata["generation_ms"] = timings["generation_ms"]

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_documents": documents,
            "selected_strategy": self.last_run_metadata["selected_strategy"],
            "reranked": self.last_run_metadata["reranked"],
            "timings": timings,
        }

    def stream_query(
        self,
        question: str,
        top_k: int = 5,
        candidate_k: int = 20,
        history: str = "",
        strategy: str = "hybrid",
        use_reranker: bool = True,
    ):
        if self.generator is None:
            raise ValueError("LLM generator is not configured.")

        prompt, sources, _documents = self._prepare_context(
            question=question,
            top_k=top_k,
            candidate_k=candidate_k,
            history=history,
            strategy=strategy,
            use_reranker=use_reranker,
        )

        return self.generator.stream(prompt), sources
