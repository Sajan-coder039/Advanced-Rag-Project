from contextlib import asynccontextmanager
from typing import Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from api.rag_service import AdvancedRAGService


_service: Optional[AdvancedRAGService] = None


def get_service() -> AdvancedRAGService:
    global _service
    if _service is None:
        _service = AdvancedRAGService()
    return _service


@asynccontextmanager
async def lifespan(app: Starlette):
    get_service()
    try:
        yield
    finally:
        global _service
        if _service is not None:
            _service.close()
            _service = None


async def health(request: Request) -> JSONResponse:
    service = get_service()
    return JSONResponse(
        {
            "status": "ok",
            "total_chunks": len(service.documents),
            "vector_count": service.vector_store.count(),
            "web_sources_available": service.web_toolkit.available_sources(),
        }
    )


async def stats(request: Request) -> JSONResponse:
    service = get_service()
    return JSONResponse(service.get_corpus_stats())


async def retrieve_endpoint(request: Request) -> JSONResponse:
    service = get_service()
    body = await request.json()
    query = str(body.get("query", "")).strip()
    if not query:
        return JSONResponse({"error": "query is required"}, status_code=400)

    try:
        result = service.retrieve(
            query=query,
            strategy=body.get("strategy", "auto"),
            top_k=int(body.get("top_k", 5)),
            candidate_k=int(body.get("candidate_k", 20)),
            use_reranker=bool(body.get("use_reranker", True)),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "selected_strategy": result["selected_strategy"],
            "retrieval_ms": result["retrieval_ms"],
            "rerank_ms": result["rerank_ms"],
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in result["documents"]
            ],
        }
    )


async def query_endpoint(request: Request) -> JSONResponse:
    service = get_service()
    body = await request.json()
    question = str(body.get("question", "")).strip()
    if not question:
        return JSONResponse({"error": "question is required"}, status_code=400)

    try:
        result = service.ask(
            question=question,
            strategy=body.get("strategy", "auto"),
            top_k=int(body.get("top_k", 5)),
            candidate_k=int(body.get("candidate_k", 20)),
            use_reranker=bool(body.get("use_reranker", True)),
            provider=body.get("provider"),
            model_name=body.get("model_name"),
            temperature=float(body.get("temperature", 0.2)),
            history=body.get("history", ""),
            research_mode=body.get("research_mode", "local"),
            web_sources=body.get("web_sources"),
            web_max_results=int(body.get("web_max_results", 4)),
            web_search_depth=body.get("web_search_depth", "basic"),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "question": result["question"],
            "answer": result["answer"],
            "selected_strategy": result["selected_strategy"],
            "research_mode": result.get("research_mode", "local"),
            "reranked": result["reranked"],
            "timings": result["timings"],
            "web_errors": result.get("web_errors", {}),
            "sources": result["sources"],
        }
    )


async def web_research_endpoint(request: Request) -> JSONResponse:
    service = get_service()
    body = await request.json()
    query = str(body.get("query", "")).strip()
    if not query:
        return JSONResponse({"error": "query is required"}, status_code=400)

    try:
        result = service.web_research(
            query=query,
            sources=body.get("sources"),
            max_results_per_source=int(body.get("max_results_per_source", 4)),
            search_depth=body.get("search_depth", "basic"),
            use_reranker=bool(body.get("use_reranker", True)),
            top_k=body.get("top_k"),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(
        {
            "query": result["query"],
            "web_ms": result["web_ms"],
            "rerank_ms": result["rerank_ms"],
            "errors": result["errors"],
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in result["documents"]
            ],
        }
    )


async def ingest_endpoint(request: Request) -> JSONResponse:
    service = get_service()
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "file form field is required"}, status_code=400)

    content = await upload.read()
    try:
        result = service.ingest_uploaded_file(upload.filename, content)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(result)


async def ingest_url_endpoint(request: Request) -> JSONResponse:
    service = get_service()
    body = await request.json()
    url = str(body.get("url", "")).strip()
    if not url:
        return JSONResponse({"error": "url is required"}, status_code=400)

    try:
        result = service.ingest_url(url)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(result)


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/stats", stats, methods=["GET"]),
        Route("/retrieve", retrieve_endpoint, methods=["POST"]),
        Route("/query", query_endpoint, methods=["POST"]),
        Route("/web-research", web_research_endpoint, methods=["POST"]),
        Route("/ingest", ingest_endpoint, methods=["POST"]),
        Route("/ingest-url", ingest_url_endpoint, methods=["POST"]),
    ],
    lifespan=lifespan,
)
