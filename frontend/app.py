import html
import sys
from pathlib import Path
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.rag_service import AdvancedRAGService  # noqa: E402
from config.settings import get_settings  # noqa: E402
from evaluation.dataset import EVALUATION_DATASET  # noqa: E402
from frontend.theme import apply_mint_blue_theme  # noqa: E402


st.set_page_config(
    page_title="Advanced RAG Studio",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_mint_blue_theme()


@st.cache_resource(show_spinner="Initializing Advanced RAG Engine (Qdrant + Embeddings + Reranker)...")
def load_rag_service() -> AdvancedRAGService:
    return AdvancedRAGService(settings=get_settings(), load_reranker=True)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "benchmark_results" not in st.session_state:
        st.session_state.benchmark_results = None
    if "lab_results" not in st.session_state:
        st.session_state.lab_results = None
    if "web_research_results" not in st.session_state:
        st.session_state.web_research_results = None
    if "web_research_brief" not in st.session_state:
        st.session_state.web_research_brief = None
    if "fetched_url_doc" not in st.session_state:
        st.session_state.fetched_url_doc = None


def format_history(messages: List[Dict[str, Any]], max_turns: int = 4) -> str:
    if not messages:
        return ""
    recent = messages[-(max_turns * 2):]
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def _format_web_source_label(src: str) -> str:
    labels = {
        "tavily": "Tavily Web",
        "arxiv": "arXiv Papers",
        "wikipedia": "Wikipedia",
    }
    return labels.get(src, src.title())


def render_hero(stats: Dict[str, Any]) -> None:
    docs_count = stats["total_documents"]
    chunks_count = stats["total_chunks"]
    dim = stats["embedding_dim"]
    providers = ", ".join(p.upper() for p in stats["available_providers"]) or "None configured"
    web_tools = ", ".join(_format_web_source_label(s) for s in stats.get("web_sources_available", []))

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Advanced RAG Research Studio</div>
            <div class="hero-subtitle">
                Hybrid BM25 + Dense Qdrant Retrieval, Cross-Encoder Reranking &amp; Live Web Research (Tavily, arXiv, Wikipedia, URL Fetch)
            </div>
            <div class="badge-row">
                <span class="hero-pill">📚 {docs_count} Indexed Files</span>
                <span class="hero-pill">🧩 {chunks_count:,} Chunks</span>
                <span class="hero-pill">🧭 {html.escape(stats["embedding_model"])} ({dim}d)</span>
                <span class="hero-pill">🌐 {html.escape(web_tools or "Offline")}</span>
                <span class="hero-pill">⚡ LLM: {html.escape(providers)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_telemetry_chips(meta: Dict[str, Any]) -> None:
    mode_labels = {
        "local": "LOCAL CORPUS",
        "local_web": "LOCAL + WEB",
        "web_only": "LIVE WEB",
    }
    mode = mode_labels.get(str(meta.get("research_mode", "local")), "LOCAL CORPUS")
    strategy = html.escape(str(meta.get("selected_strategy", "auto")).upper())
    reranked = "Reranked" if meta.get("reranked") else "Raw Rank"
    ret_ms = float(meta.get("retrieval_ms", 0.0) or 0.0)
    web_ms = float(meta.get("web_ms", 0.0) or 0.0)
    rerank_ms = float(meta.get("rerank_ms", 0.0) or 0.0)
    gen_ms = meta.get("generation_ms")

    chips = [
        f'<span class="chip-blue">Mode: {mode}</span>',
        f'<span class="chip-mint">Strategy: {strategy}</span>',
        f'<span class="chip-blue">{reranked}</span>',
    ]
    if ret_ms > 0:
        chips.append(f'<span class="chip-mint">Local: {ret_ms:.0f} ms</span>')
    if web_ms > 0:
        chips.append(f'<span class="chip-blue">Web: {web_ms:.0f} ms</span>')
    chips.append(f'<span class="chip-mint">Rerank: {rerank_ms:.1f} ms</span>')
    if gen_ms is not None:
        chips.append(f'<span class="chip-blue">Gen: {gen_ms:.0f} ms</span>')

    st.markdown(f'<div class="telemetry-strip">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_sources_expander(sources: List[Dict[str, Any]]) -> None:
    if not sources:
        return

    with st.expander(f"Evidence & Citations ({len(sources)} passages)", expanded=False):
        for idx, src in enumerate(sources):
            sid = html.escape(str(src.get("id", f"S{idx + 1}")))
            fname = html.escape(str(src.get("title") or src.get("file_name") or src.get("source", "Unknown")))
            page = html.escape(str(src.get("page", "Unknown")))
            chunk_id = src.get("chunk_id")
            url = src.get("url")
            method = html.escape(str(src.get("retrieval_method") or "hybrid"))
            ret_score = src.get("retrieval_score")
            rerank_score = src.get("rerank_score")
            content = html.escape(str(src.get("content", "")))

            score_parts = [f"method: {method}"]
            if chunk_id is not None:
                score_parts.append(f"chunk #{chunk_id}")
            if isinstance(ret_score, (int, float)):
                score_parts.append(f"score: {ret_score:.4f}")
            if isinstance(rerank_score, (int, float)):
                score_parts.append(f"rerank: {rerank_score:.3f}")

            url_html = ""
            if url:
                safe_url = html.escape(str(url), quote=True)
                url_html = f'<div style="margin-bottom:0.35rem;"><a class="source-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">🔗 {safe_url}</a></div>'

            card_cls = "source-card" if idx % 2 == 0 else "source-card blue"
            location_label = f"Page {page}" if not url else f"Web ({page})"
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="source-header">
                        <span>[{sid}] {fname} &bull; {location_label}</span>
                        <span>{" | ".join(score_parts)}</span>
                    </div>
                    {url_html}
                    <div class="source-body">{content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sidebar(service: AdvancedRAGService, stats: Dict[str, Any]) -> Dict[str, Any]:
    settings = service.settings
    providers = settings.available_providers or ["groq", "google"]

    with st.sidebar:
        st.markdown("## 🎛️ Pipeline Controls")

        provider = st.selectbox(
            "LLM Provider",
            options=providers,
            index=0,
            format_func=lambda p: "Groq Cloud" if p == "groq" else "Google Gemini",
        )

        models = settings.model_catalog.get(provider, [])
        model_name = st.selectbox("Model", options=models, index=0)

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=settings.default_temperature,
            step=0.05,
        )
        stream_enabled = st.toggle("Stream Responses", value=True)

        st.divider()
        st.markdown("## 🧭 Retrieval Settings")

        strategy_options = ["auto", "hybrid", "dense", "bm25", "tfidf"]
        if stats["direct_context_fits"]:
            strategy_options.append("direct")

        strategy = st.selectbox(
            "Routing Strategy",
            options=strategy_options,
            index=0,
            help=(
                "'auto' chooses Direct Context for small corpora and Hybrid RRF for large corpora. "
                "Direct Context is enabled when corpus fits inside max_context_tokens."
            ),
        )

        top_k = st.slider("Final Context Chunks (Top-K)", min_value=1, max_value=12, value=settings.default_top_k)
        candidate_k = st.slider(
            "Candidate Pool (Candidate-K)",
            min_value=max(top_k, 5),
            max_value=40,
            value=max(settings.default_candidate_k, top_k),
        )
        use_reranker = st.toggle("Cross-Encoder Reranker", value=True)

        st.divider()
        st.markdown("## 🌐 Web Research")

        research_mode = st.selectbox(
            "Chat Research Mode",
            options=["local", "local_web", "web_only"],
            index=0,
            format_func=lambda m: {
                "local": "Local Corpus Only",
                "local_web": "Local + Web Hybrid",
                "web_only": "Live Web Only",
            }[m],
        )

        available_web = stats.get("web_sources_available", ["arxiv", "wikipedia"])
        web_sources = st.multiselect(
            "Web Sources",
            options=available_web,
            default=available_web,
            format_func=_format_web_source_label,
        )
        web_search_depth = st.selectbox(
            "Tavily Search Depth",
            options=["basic", "advanced"],
            index=0,
        )
        web_max_results = st.slider("Web Results / Source", min_value=1, max_value=8, value=3)

        st.divider()
        st.markdown("## 📦 Corpus Snapshot")
        col1, col2 = st.columns(2)
        col1.metric("Files", stats["total_documents"])
        col2.metric("Chunks", f"{stats['total_chunks']:,}")
        st.caption(
            f"Estimated Tokens: ~{stats['estimated_tokens']:,} "
            f"(Direct limit: {stats['max_context_tokens']:,})"
        )

        if st.button("Clear Chat History", width="stretch", type="secondary"):
            st.session_state.messages = []
            st.rerun()

    return {
        "provider": provider,
        "model_name": model_name,
        "temperature": temperature,
        "stream_enabled": stream_enabled,
        "strategy": strategy,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "use_reranker": use_reranker,
        "research_mode": research_mode,
        "web_sources": web_sources or available_web,
        "web_search_depth": web_search_depth,
        "web_max_results": web_max_results,
    }


def render_chat_tab(service: AdvancedRAGService, cfg: Dict[str, Any]) -> None:
    st.markdown("### Ask the Knowledge Base & Web")
    st.caption(
        "Answers are grounded in local documents, live web research, or both with `[S1]`..`[Sk]` citations."
    )

    starter_questions = [
        "What is the objective of ImageNet?",
        "What is the role of activation functions in neural networks?",
        "Explain the difference between supervised and unsupervised learning.",
        "How does backpropagation compute gradients?",
    ]

    cols = st.columns(len(starter_questions))
    for col, q_text in zip(cols, starter_questions, strict=True):
        if col.button(q_text, width="stretch", type="secondary"):
            st.session_state.pending_prompt = q_text

    for msg in st.session_state.messages:
        avatar = "🔷" if msg["role"] == "user" else "🌿"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("telemetry"):
                    render_telemetry_chips(msg["telemetry"])
                if msg.get("sources"):
                    render_sources_expander(msg["sources"])

    user_input = st.chat_input("Ask a question across your documents or the live web...")
    prompt = user_input or st.session_state.pending_prompt
    if not prompt:
        return

    st.session_state.pending_prompt = None
    history_text = format_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🔷"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🌿"):
        try:
            if cfg["stream_enabled"]:
                with st.spinner("Retrieving local/web context and reranking..."):
                    stream, sources, meta = service.stream_ask(
                        question=prompt,
                        strategy=cfg["strategy"],
                        top_k=cfg["top_k"],
                        candidate_k=cfg["candidate_k"],
                        use_reranker=cfg["use_reranker"],
                        provider=cfg["provider"],
                        model_name=cfg["model_name"],
                        temperature=cfg["temperature"],
                        history=history_text,
                        research_mode=cfg["research_mode"],
                        web_sources=cfg["web_sources"],
                        web_max_results=cfg["web_max_results"],
                        web_search_depth=cfg["web_search_depth"],
                    )
                answer_text = st.write_stream(stream)
                if not isinstance(answer_text, str):
                    answer_text = "".join(str(x) for x in answer_text)
                telemetry = {
                    "selected_strategy": meta.get("selected_strategy", cfg["strategy"]),
                    "research_mode": meta.get("research_mode", cfg["research_mode"]),
                    "reranked": meta.get("reranked", cfg["use_reranker"]),
                    "retrieval_ms": meta.get("retrieval_ms", 0.0),
                    "web_ms": meta.get("web_ms", 0.0),
                    "rerank_ms": meta.get("rerank_ms", 0.0),
                }
                web_errors = meta.get("web_errors", {})
            else:
                with st.spinner("Running RAG + Web Research pipeline..."):
                    result = service.ask(
                        question=prompt,
                        strategy=cfg["strategy"],
                        top_k=cfg["top_k"],
                        candidate_k=cfg["candidate_k"],
                        use_reranker=cfg["use_reranker"],
                        provider=cfg["provider"],
                        model_name=cfg["model_name"],
                        temperature=cfg["temperature"],
                        history=history_text,
                        research_mode=cfg["research_mode"],
                        web_sources=cfg["web_sources"],
                        web_max_results=cfg["web_max_results"],
                        web_search_depth=cfg["web_search_depth"],
                    )
                answer_text = result["answer"]
                sources = result["sources"]
                timings = result["timings"]
                telemetry = {
                    "selected_strategy": result["selected_strategy"],
                    "research_mode": result.get("research_mode", cfg["research_mode"]),
                    "reranked": result["reranked"],
                    "retrieval_ms": timings["retrieval_ms"],
                    "web_ms": timings.get("web_ms", 0.0),
                    "rerank_ms": timings["rerank_ms"],
                    "generation_ms": timings["generation_ms"],
                }
                web_errors = result.get("web_errors", {})
                st.markdown(answer_text)

            if web_errors:
                st.warning("Some web tools reported warnings: " + "; ".join(f"{k}: {v}" for k, v in web_errors.items()))

            render_telemetry_chips(telemetry)
            render_sources_expander(sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                    "telemetry": telemetry,
                }
            )
        except Exception as exc:
            st.error(f"Pipeline error ({cfg['provider']} / {cfg['model_name']}): {exc}")


def render_web_research_tab(service: AdvancedRAGService, cfg: Dict[str, Any]) -> None:
    st.markdown("### Live Web & Academic Research Desk")
    st.caption(
        "Connect directly to Tavily Web Search, arXiv Papers, Wikipedia, or any public URL. "
        "Synthesize cited research briefs and save discoveries straight into Qdrant."
    )

    col_query, col_search, col_synth = st.columns([4, 1.3, 1.5])
    research_query = col_query.text_input(
        "Research Topic",
        value="Recent advances in Retrieval Augmented Generation and GraphRAG",
        label_visibility="collapsed",
    )
    do_search = col_search.button("Search Web", type="primary", width="stretch")
    do_synth = col_synth.button("Search + Brief", type="secondary", width="stretch")

    if do_search or do_synth:
        if not research_query.strip():
            st.warning("Enter a research query.")
        else:
            with st.spinner("Searching Tavily, arXiv, and Wikipedia in parallel..."):
                res = service.web_research(
                    query=research_query.strip(),
                    sources=cfg["web_sources"],
                    max_results_per_source=cfg["web_max_results"],
                    search_depth=cfg["web_search_depth"],
                    use_reranker=cfg["use_reranker"],
                )
                st.session_state.web_research_results = res
                st.session_state.web_research_brief = None

            if do_synth and res["documents"]:
                with st.spinner("Synthesizing cited research brief..."):
                    st.session_state.web_research_brief = service.synthesize_web_brief(
                        query=research_query.strip(),
                        documents=res["documents"][: cfg["top_k"]],
                        provider=cfg["provider"],
                        model_name=cfg["model_name"],
                        temperature=cfg["temperature"],
                    )

    web_res = st.session_state.web_research_results
    if web_res:
        if web_res.get("errors"):
            st.warning("Source warnings: " + "; ".join(f"{k}: {v}" for k, v in web_res["errors"].items()))

        docs = web_res["documents"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Web Passages", len(docs))
        m2.metric("Fetch Latency", f"{web_res['web_ms']:.0f} ms")
        m3.metric("Rerank Latency", f"{web_res['rerank_ms']:.0f} ms")
        if m4.button("Save All to Knowledge Base", type="primary", width="stretch", disabled=not docs):
            with st.spinner("Chunking, embedding, and indexing web passages into Qdrant..."):
                saved = service.ingest_web_documents(docs, label=f"Web: {web_res['query'][:40]}")
            st.success(
                f"Saved {saved['chunks_added']} new chunks into Qdrant (total corpus: {saved['total_chunks']:,})."
            )
            st.rerun()

        if st.session_state.web_research_brief:
            brief = st.session_state.web_research_brief
            st.markdown("#### Synthesized Research Brief")
            st.markdown(
                '<div class="mint-blue-card blue-accent"><div class="card-label">AI Research Synthesis</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(brief["answer"])
            render_sources_expander(brief["sources"])

        st.markdown("#### Live Web & Paper Results")
        for idx, doc in enumerate(docs, start=1):
            meta = doc.metadata or {}
            title = html.escape(str(meta.get("title") or meta.get("file_name") or f"Result {idx}"))
            url = html.escape(str(meta.get("url") or meta.get("source") or ""), quote=True)
            method = html.escape(str(meta.get("retrieval_method") or "web"))
            published = meta.get("published_date")
            rerank_score = meta.get("rerank_score")
            snippet = html.escape(doc.page_content[:750] + ("..." if len(doc.page_content) > 750 else ""))

            badges = [method]
            if published:
                badges.append(str(published))
            if isinstance(rerank_score, (int, float)):
                badges.append(f"rerank: {rerank_score:.3f}")

            cls = "source-card" if idx % 2 == 1 else "source-card blue"
            st.markdown(
                f"""
                <div class="{cls}">
                    <div class="source-header">
                        <span>#{idx} &bull; {title}</span>
                        <span>{" | ".join(badges)}</span>
                    </div>
                    <div style="margin-bottom:0.35rem;">
                        <a class="source-link" href="{url}" target="_blank" rel="noopener noreferrer">🔗 {url}</a>
                    </div>
                    <div class="source-body">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### Fetch & Index Any Public Web Page (URL Tool)")
    u1, u2, u3 = st.columns([4.5, 1.2, 1.3])
    target_url = u1.text_input(
        "Public URL",
        placeholder="https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        label_visibility="collapsed",
    )
    preview_btn = u2.button("Fetch & Preview", type="secondary", width="stretch")
    index_url_btn = u3.button("Fetch & Index", type="primary", width="stretch")

    if preview_btn:
        if not target_url.strip():
            st.warning("Enter a valid http(s) URL.")
        else:
            try:
                with st.spinner("Fetching webpage content..."):
                    st.session_state.fetched_url_doc = service.fetch_url(target_url.strip())
            except Exception as exc:
                st.error(f"Could not fetch URL: {exc}")

    if index_url_btn:
        if not target_url.strip():
            st.warning("Enter a valid http(s) URL.")
        else:
            try:
                with st.spinner("Fetching, chunking, and indexing webpage into Qdrant..."):
                    res = service.ingest_url(target_url.strip())
                st.success(
                    f"Indexed **{res['file_name']}** ({res['chunks_added']} chunks added; "
                    f"total corpus: {res['total_chunks']:,})."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to index URL: {exc}")

    if st.session_state.fetched_url_doc is not None:
        fdoc = st.session_state.fetched_url_doc
        ftitle = fdoc.metadata.get("title", "Fetched Page")
        with st.expander(f"Preview: {ftitle} ({len(fdoc.page_content):,} chars)", expanded=True):
            st.caption(fdoc.metadata.get("url", ""))
            st.text(fdoc.page_content[:3000] + ("..." if len(fdoc.page_content) > 3000 else ""))


def render_retrieval_lab_tab(service: AdvancedRAGService, cfg: Dict[str, Any]) -> None:
    st.markdown("### Retrieval Strategy Comparison Lab")
    st.caption("Compare sparse (BM25, TF-IDF), dense (Qdrant), Hybrid (RRF), and Cross-Encoder Reranking side-by-side.")

    col_q, col_btn = st.columns([5, 1])
    query = col_q.text_input(
        "Probe Query",
        value="How do convolutional neural networks process images?",
        label_visibility="collapsed",
    )
    run_clicked = col_btn.button("Compare", type="primary", width="stretch")

    if run_clicked:
        if not query.strip():
            st.warning("Enter a non-empty query to compare retrievers.")
        elif not service.documents:
            st.warning("No documents are indexed yet.")
        else:
            with st.spinner("Running all 5 retrieval pipelines..."):
                st.session_state.lab_results = service.compare_retrievers(
                    query=query.strip(),
                    top_k=cfg["top_k"],
                    candidate_k=cfg["candidate_k"],
                )

    results = st.session_state.lab_results
    if not results:
        return

    latency_rows = [
        {"Method": method, "Latency (ms)": payload["latency_ms"], "Hits": len(payload["documents"])}
        for method, payload in results.items()
    ]
    df_lat = pd.DataFrame(latency_rows)

    chart = (
        alt.Chart(df_lat)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Method:N", sort=None, title="Retrieval Pipeline"),
            y=alt.Y("Latency (ms):Q", title="Latency (ms)"),
            color=alt.Color(
                "Method:N",
                scale=alt.Scale(
                    range=["#1FA884", "#38B2AC", "#3898EC", "#1D6FD8", "#0F4C81"]
                ),
                legend=None,
            ),
            tooltip=["Method", "Latency (ms)", "Hits"],
        )
        .properties(height=250, title="Retrieval Latency Comparison (ms)")
    )
    st.altair_chart(chart, width="stretch")

    method_tabs = st.tabs(list(results.keys()))
    for tab, (_method_name, payload) in zip(method_tabs, results.items(), strict=True):
        with tab:
            st.caption(f"Latency: **{payload['latency_ms']:.2f} ms** | Returned: **{len(payload['documents'])}** chunks")
            for rank, doc in enumerate(payload["documents"], start=1):
                meta = doc.metadata or {}
                fname = html.escape(str(meta.get("file_name") or meta.get("source", "Unknown")))
                page = html.escape(str(meta.get("page", "Unknown")))
                cid = meta.get("chunk_id", "-")
                score = meta.get("rerank_score") if "rerank_score" in meta else meta.get("retrieval_score")
                score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
                snippet = html.escape(doc.page_content[:650] + ("..." if len(doc.page_content) > 650 else ""))
                cls = "source-card" if rank % 2 == 1 else "source-card blue"

                st.markdown(
                    f"""
                    <div class="{cls}">
                        <div class="source-header">
                            <span>Rank #{rank} &bull; {fname} (p.{page}, chunk #{cid})</span>
                            <span>Score: {score_str}</span>
                        </div>
                        <div class="source-body">{snippet}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_knowledge_base_tab(service: AdvancedRAGService, stats: Dict[str, Any]) -> None:
    st.markdown("### Knowledge Base & Document Ingestion")
    st.caption("Upload PDF, DOCX, TXT, or HTML files to chunk, embed, and upsert into Qdrant + BM25/TF-IDF.")

    left, right = st.columns([3, 2], gap="large")

    with left:
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=["pdf", "docx", "txt", "html", "htm"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index Uploaded Files", type="primary"):
            progress = st.progress(0.0)
            for idx, uploaded in enumerate(uploaded_files, start=1):
                with st.spinner(f"Processing {uploaded.name}..."):
                    res = service.ingest_uploaded_file(uploaded.name, uploaded.getvalue())
                st.success(
                    f"Indexed **{res['file_name']}**: {res['chunks_added']} chunks added "
                    f"in {res['elapsed_seconds']}s (total corpus: {res['total_chunks']:,} chunks)."
                )
                progress.progress(idx / len(uploaded_files))
            st.rerun()

    with right:
        st.markdown(
            f"""
            <div class="mint-blue-card">
                <div class="card-label">Vector Store</div>
                <div class="card-value">{stats["vector_count"]:,} Vectors</div>
                <div class="card-note">Collection: {html.escape(service.settings.collection_name)}</div>
            </div>
            <div class="mint-blue-card blue-accent">
                <div class="card-label">Chunking Strategy</div>
                <div class="card-value">{service.settings.chunk_size} chars / {service.settings.chunk_overlap} overlap</div>
                <div class="card-note">Reranker: {html.escape(stats["reranker_model"])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Re-index All Files in data/raw", type="secondary", width="stretch"):
            with st.spinner("Re-indexing data/raw from scratch..."):
                summary = service.reindex_raw_directory(recreate=True)
            st.success(
                f"Re-indexed {summary['chunks_indexed']:,} chunks across "
                f"{summary['sections_loaded']:,} sections in {summary['elapsed_seconds']}s."
            )
            st.rerun()

    st.divider()
    st.markdown("#### Indexed Documents")

    sources = stats["sources"]
    if not sources:
        st.info("No documents indexed yet. Upload files above, use Web Research, or place files in `data/raw`.")
        return

    df_sources = pd.DataFrame(sources)
    df_sources.columns = ["File Name", "Type", "Chunks", "Pages", "Characters"]
    st.dataframe(df_sources, width="stretch", hide_index=True)

    del_col1, del_col2, del_col3 = st.columns([3, 1, 1])
    file_to_delete = del_col1.selectbox(
        "Manage Indexed File",
        options=[row["file_name"] for row in sources],
        label_visibility="collapsed",
    )
    remove_raw = del_col2.checkbox("Delete raw file", value=False)
    if del_col3.button("Remove from Index", type="secondary", width="stretch"):
        out = service.delete_source(file_to_delete, remove_raw_file=remove_raw)
        st.warning(f"Removed {out['chunks_removed']} chunks for {out['file_name']}.")
        st.rerun()

    st.divider()
    st.markdown("#### Chunk Inspector")
    filter_col1, filter_col2 = st.columns([2, 3])
    selected_file = filter_col1.selectbox(
        "Filter by File",
        options=["All Files"] + [row["file_name"] for row in sources],
    )
    keyword = filter_col2.text_input("Filter Chunks by Keyword", placeholder="e.g. backpropagation, softmax, Bayes...")

    filtered = service.documents
    if selected_file != "All Files":
        filtered = [d for d in filtered if (d.metadata.get("file_name") or d.metadata.get("source")) == selected_file]
    if keyword.strip():
        kw_low = keyword.strip().lower()
        filtered = [d for d in filtered if kw_low in d.page_content.lower()]

    st.caption(f"Showing {min(len(filtered), 10)} of {len(filtered):,} matching chunks.")
    for doc in filtered[:10]:
        meta = doc.metadata or {}
        cid = meta.get("chunk_id", "?")
        fname = meta.get("file_name", "Unknown")
        page = meta.get("page", "?")
        with st.expander(f"Chunk #{cid} — {fname} (Page {page}, {len(doc.page_content)} chars)"):
            st.text(doc.page_content)


def render_evaluation_tab(service: AdvancedRAGService) -> None:
    st.markdown("### Retrieval Evaluation Benchmark")
    st.caption(
        "Benchmark BM25, TF-IDF, Dense Qdrant, Hybrid RRF, and Hybrid + Cross-Encoder Reranker "
        "against ground-truth corpus chunk IDs."
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    eval_k = c1.slider("Evaluation K", min_value=1, max_value=10, value=5)
    eval_cand_k = c2.slider("Hybrid Candidate-K", min_value=5, max_value=40, value=20)
    run_eval = c3.button("Run Benchmark Suite", type="primary", width="stretch")

    with st.expander("View Evaluation Ground-Truth Dataset", expanded=False):
        st.dataframe(pd.DataFrame(EVALUATION_DATASET), width="stretch", hide_index=True)

    if run_eval:
        if not service.documents:
            st.warning("Cannot run benchmark on an empty corpus.")
        else:
            with st.spinner("Evaluating 5 retrieval methods on benchmark queries..."):
                st.session_state.benchmark_results = service.run_benchmark(
                    k=eval_k,
                    candidate_k=eval_cand_k,
                )

    results = st.session_state.benchmark_results
    if not results:
        st.info("Click **Run Benchmark Suite** to compute Precision@K, Recall@K, MRR, nDCG@K, and latency.")
        return

    rows = []
    for method, metrics in results.items():
        rows.append(
            {
                "Method": method,
                "Precision@K": round(metrics["precision@k"], 4),
                "Recall@K": round(metrics["recall@k"], 4),
                "MRR": round(metrics["mrr"], 4),
                "nDCG@K": round(metrics["ndcg@k"], 4),
                "Latency (ms)": round(metrics["latency_seconds"] * 1000.0, 2),
                "Queries": metrics["queries_evaluated"],
            }
        )
    df_eval = pd.DataFrame(rows)

    best_ndcg = df_eval.loc[df_eval["nDCG@K"].idxmax()]
    best_mrr = df_eval.loc[df_eval["MRR"].idxmax()]
    best_recall = df_eval.loc[df_eval["Recall@K"].idxmax()]
    fastest = df_eval.loc[df_eval["Latency (ms)"].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top nDCG@K", f"{best_ndcg['nDCG@K']:.3f}", best_ndcg["Method"])
    k2.metric("Top MRR", f"{best_mrr['MRR']:.3f}", best_mrr["Method"])
    k3.metric("Top Recall@K", f"{best_recall['Recall@K']:.3f}", best_recall["Method"])
    k4.metric("Fastest Pipeline", f"{fastest['Latency (ms)']:.1f} ms", fastest["Method"])

    st.dataframe(df_eval, width="stretch", hide_index=True)

    melted = df_eval.melt(
        id_vars=["Method"],
        value_vars=["Precision@K", "Recall@K", "MRR", "nDCG@K"],
        var_name="Metric",
        value_name="Score",
    )
    metric_chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Method:N", sort=None, title="Retrieval Pipeline"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score (0 - 1)"),
            xOffset="Metric:N",
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(range=["#1FA884", "#2EC49A", "#3898EC", "#1D6FD8"]),
            ),
            tooltip=["Method", "Metric", "Score"],
        )
        .properties(height=320, title="Retrieval Quality Metrics Comparison")
    )
    st.altair_chart(metric_chart, width="stretch")


def main() -> None:
    init_session_state()
    service = load_rag_service()
    stats = service.get_corpus_stats()

    render_hero(stats)
    cfg = render_sidebar(service, stats)

    tab_chat, tab_web, tab_lab, tab_kb, tab_eval = st.tabs(
        [
            "💬 Ask & Cite",
            "🌐 Web Research",
            "🔍 Retrieval Lab",
            "📚 Knowledge Base",
            "📊 Evaluation",
        ]
    )

    with tab_chat:
        render_chat_tab(service, cfg)
    with tab_web:
        render_web_research_tab(service, cfg)
    with tab_lab:
        render_retrieval_lab_tab(service, cfg)
    with tab_kb:
        render_knowledge_base_tab(service, stats)
    with tab_eval:
        render_evaluation_tab(service)


if __name__ == "__main__":
    main()
