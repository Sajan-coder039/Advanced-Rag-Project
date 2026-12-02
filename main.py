import argparse
import json
import subprocess
import sys
from pathlib import Path

from api.rag_service import AdvancedRAGService
from config.settings import get_settings


def run_cli() -> None:
    """CLI entrypoint for indexing, querying, web research, and launching the UI or API."""
    parser = argparse.ArgumentParser(description="Advanced RAG CLI")
    parser.add_argument("--ui", action="store_true", help="Launch the Streamlit frontend")
    parser.add_argument("--api", action="store_true", help="Launch the Starlette API server")
    parser.add_argument("--host", default="127.0.0.1", help="API host (with --api)")
    parser.add_argument("--port", type=int, default=8501, help="Port for UI or API")
    parser.add_argument("--ingest", action="store_true", help="Re-index all documents in data/raw")
    parser.add_argument("--ingest-url", type=str, help="Fetch and index a public web URL into Qdrant")
    parser.add_argument("--query", type=str, help="Ask a question using the RAG pipeline")
    parser.add_argument("--strategy", default="auto", help="Retrieval strategy (auto, hybrid, dense, bm25, tfidf, direct)")
    parser.add_argument(
        "--mode",
        default="local",
        choices=["local", "local_web", "web_only"],
        help="Research mode (local, local_web, web_only)",
    )
    parser.add_argument(
        "--web-sources",
        default="tavily,arxiv,wikipedia",
        help="Comma-separated web research sources (tavily, arxiv, wikipedia)",
    )
    parser.add_argument("--provider", default=None, help="LLM provider (groq or google)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of final context chunks")
    parser.add_argument("--status", action="store_true", help="Print corpus and vector store statistics")

    args = parser.parse_args()
    settings = get_settings()

    if args.ui:
        app_path = Path(__file__).resolve().parent / "frontend" / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(args.port),
        ]
        raise SystemExit(subprocess.call(cmd))

    if args.api:
        import uvicorn

        api_port = 8000 if args.port == 8501 else args.port
        uvicorn.run("api.server:app", host=args.host, port=api_port, reload=False)
        return

    service = AdvancedRAGService(settings=settings, load_reranker=bool(args.query))
    try:
        if args.ingest:
            summary = service.reindex_raw_directory(recreate=True)
            print(json.dumps(summary, indent=2))

        if args.ingest_url:
            url_summary = service.ingest_url(args.ingest_url)
            print(json.dumps(url_summary, indent=2))

        if args.query:
            web_sources = [s.strip() for s in args.web_sources.split(",") if s.strip()]
            result = service.ask(
                question=args.query,
                strategy=args.strategy,
                top_k=args.top_k,
                provider=args.provider,
                research_mode=args.mode,
                web_sources=web_sources,
            )
            print(f"\nMode: {result.get('research_mode')} | Strategy: {result['selected_strategy']}")
            print(f"Timings (ms): {result['timings']}\n")
            print(result["answer"])
            print("\nSources:")
            for src in result["sources"]:
                extra = src.get("url") or f"p.{src['page']}, chunk={src.get('chunk_id')}"
                print(
                    f"  [{src['id']}] {src['file_name']} ({extra}, rerank={src.get('rerank_score')})"
                )

        if args.status or (not args.ingest and not args.ingest_url and not args.query):
            stats = service.get_corpus_stats()
            print(json.dumps(stats, indent=2))
    finally:
        service.close()


if __name__ == "__main__":
    run_cli()
