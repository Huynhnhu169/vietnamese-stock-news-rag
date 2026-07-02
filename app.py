"""Streamlit demo app for Vietnamese Stock News RAG Assistant."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path
from textwrap import shorten
from typing import Any

import streamlit as st

from src.rag_pipeline import RAGPipeline, generation_config
from src.utils import load_config, load_dotenv, resolve_path

PROJECT_ROOT = Path(__file__).resolve().parent
PLACEHOLDER_KEYS = {
    "",
    "your_google_gemini_api_key_here",
    "your_gemini_api_key_here",
    "your_api_key_here",
}
EXAMPLE_QUESTIONS = [
    "VN-Index hôm nay biến động như thế nào?",
    "Cổ phiếu nào có thanh khoản nổi bật?",
    "Nhà đầu tư nước ngoài giao dịch ra sao?",
    "Nhóm cổ phiếu chứng khoán có diễn biến gì?",
]

st.set_page_config(
    page_title="Vietnamese Stock News RAG Assistant",
    page_icon="VN",
    layout="wide",
)

st.markdown(
    """
<style>
.main-title {font-size: 2rem; font-weight: 750; margin-bottom: 0.1rem;}
.subtitle {font-size: 1.05rem; color: #475569; margin-bottom: 1rem;}
.answer-card, .source-card, .status-card {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem;
    background: #ffffff;
    color: #0f172a;
}
.answer-card {
    border-left: 4px solid #2563eb;
    color: #0f172a;
    line-height: 1.65;
    font-size: 1rem;
}
.answer-card * {color: #0f172a;}
.small-muted {color: #64748b; font-size: 0.9rem;}
.ok-text {color: #15803d; font-weight: 600;}
.warn-text {color: #b45309; font-weight: 600;}
.err-text {color: #b91c1c; font-weight: 600;}
</style>
""",
    unsafe_allow_html=True,
)


def is_real_key(value: str | None) -> bool:
    return value is not None and value.strip() not in PLACEHOLDER_KEYS


def load_config_safe(config_path: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return load_config(config_path), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def path_exists(config: dict[str, Any], path_value: str | None) -> bool:
    if not path_value:
        return False
    root = config.get("_project_root", PROJECT_ROOT)
    return resolve_path(path_value, root).exists()


def collect_status(config_path: str, config: dict[str, Any] | None) -> dict[str, Any]:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    generation = generation_config(config or {}) if config else {}
    api_envs = [generation.get("api_key_env", "GOOGLE_API_KEY"), *generation.get("fallback_api_key_envs", ["GEMINI_API_KEY"])]
    api_envs = [name for name in dict.fromkeys(api_envs) if name]
    configured_keys = [name for name in api_envs if is_real_key(os.getenv(name))]

    paths = (config or {}).get("paths", {})
    processed_available = bool(config and path_exists(config, paths.get("processed_file", "data/processed/documents.jsonl")))
    embedding_docs_available = bool(config and path_exists(config, paths.get("embedding_docs_file", "outputs/embeddings/documents.jsonl")))
    embeddings_available = bool(config and path_exists(config, paths.get("embeddings_file", "outputs/embeddings/embeddings.npy")))

    return {
        "config_path": config_path,
        "env_found": env_path.exists(),
        "api_envs": api_envs,
        "api_key_configured": bool(configured_keys),
        "configured_key_names": configured_keys,
        "processed_available": processed_available,
        "embedding_docs_available": embedding_docs_available,
        "embeddings_available": embeddings_available,
    }


@st.cache_resource(show_spinner="Initializing RAG pipeline...")
def get_pipeline(config_path: str) -> RAGPipeline:
    config = load_config(config_path)
    return RAGPipeline(config)


def status_line(label: str, ok: bool, detail: str = "") -> None:
    cls = "ok-text" if ok else "warn-text"
    value = "Available" if ok else "Missing"
    st.sidebar.markdown(f"<span class='{cls}'>{label}: {value}</span> <span class='small-muted'>{detail}</span>", unsafe_allow_html=True)


def render_sources(sources: list[dict[str, Any]], show_context: bool) -> None:
    if not sources:
        st.info("No retrieved sources were returned. Crawl/preprocess data or check the retriever configuration.")
        return

    for source in sources:
        rank = source.get("rank", "?")
        title = source.get("title") or "Untitled source"
        url = source.get("source_url") or ""
        score = source.get("score")
        retriever = source.get("retriever") or "retriever"
        text = source.get("text") or ""
        snippet = text if show_context else shorten(text, width=500, placeholder="...")

        with st.expander(f"Rank {rank}: {title}", expanded=False):
            cols = st.columns([1, 1, 1])
            cols[0].metric("Retriever", retriever)
            cols[1].metric("Score", f"{score:.4f}" if isinstance(score, (int, float)) else "N/A")
            cols[2].metric("Rank", str(rank))
            dense_score = source.get("dense_score") or source.get("faiss_score")
            bm25_score = source.get("bm25_score")
            if dense_score is not None or bm25_score is not None:
                score_cols = st.columns(2)
                score_cols[0].metric("Dense score", f"{dense_score:.4f}" if isinstance(dense_score, (int, float)) else "N/A")
                score_cols[1].metric("BM25 score", f"{bm25_score:.4f}" if isinstance(bm25_score, (int, float)) else "N/A")
            if url:
                st.markdown(f"[Open source article]({url})")
            st.markdown("**Snippet**")
            st.write(snippet or "No snippet available.")


def render_latency(result: dict[str, Any], pipeline: RAGPipeline, show_details: bool) -> None:
    timing = result.get("timing", {})
    init_timing = pipeline.init_timing()
    generation = result.get("generation", {})

    st.subheader("Latency breakdown")
    init_cols = st.columns(3)
    init_cols[0].metric("Pipeline init", f"{init_timing.get('pipeline_init_seconds', 0):.3f}s")
    init_cols[1].metric("Retriever build", f"{init_timing.get('retriever_build_seconds', 0):.3f}s")
    init_cols[2].metric("Generator init", f"{init_timing.get('generator_init_seconds', 0):.3f}s")

    query_cols = st.columns(4)
    query_cols[0].metric("Retrieval", f"{timing.get('retrieval_search_seconds', 0):.3f}s")
    query_cols[1].metric("Generation", f"{timing.get('generation_seconds', 0):.3f}s")
    query_cols[2].metric("Total query", f"{timing.get('total_query_seconds', 0):.3f}s")
    query_cols[3].metric("Mode", result.get("mode", "unknown"))

    model = generation.get("model")
    if model:
        st.caption(f"Model used: `{model}`")
    if show_details:
        st.json({"pipeline_init": init_timing, "query_timing": timing, "generation": generation})


def add_history(question: str, result: dict[str, Any]) -> None:
    st.session_state.setdefault("history", [])
    st.session_state.history.insert(
        0,
        {
            "question": question,
            "answer": result.get("answer", ""),
            "mode": result.get("mode", ""),
            "timing": result.get("timing", {}),
            "sources": result.get("sources", []),
        },
    )
    st.session_state.history = st.session_state.history[:10]


def render_history() -> None:
    history = st.session_state.get("history", [])
    if not history:
        return
    st.subheader("Chat history")
    for idx, item in enumerate(history[1:], start=1):
        with st.expander(f"Previous question {idx}: {item['question']}", expanded=False):
            st.write(item.get("answer", ""))
            timing = item.get("timing", {})
            st.caption(
                f"Mode: {item.get('mode', 'unknown')} | "
                f"retrieval={timing.get('retrieval_search_seconds', 0):.3f}s | "
                f"generation={timing.get('generation_seconds', 0):.3f}s | "
                f"total={timing.get('total_query_seconds', 0):.3f}s"
            )


def main() -> None:
    st.markdown("<div class='main-title'>Vietnamese Stock News RAG Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Hybrid Retrieval with FAISS + BM25 and Gemini</div>", unsafe_allow_html=True)
    st.write(
        "A portfolio-ready Vietnamese stock news RAG demo. The app retrieves relevant VnExpress market-news chunks "
        "with hybrid FAISS + BM25 retrieval, then optionally generates a grounded Vietnamese answer with Gemini."
    )

    st.sidebar.title("Controls")
    config_path = st.sidebar.text_input("Config path", value="configs/default.yaml")
    config, config_error = load_config_safe(config_path)
    default_top_k = int((config or {}).get("retriever", {}).get("top_k", 3))
    top_k = st.sidebar.slider("Top K", min_value=1, max_value=10, value=min(max(default_top_k, 1), 10))
    mode = st.sidebar.radio("Mode", ["Retrieval only", "Full RAG with Gemini"], index=0)
    show_context = st.sidebar.checkbox("Show retrieved context", value=False)
    show_latency_details = st.sidebar.checkbox("Show latency details", value=True)

    reload_clicked = st.sidebar.button("Reload pipeline")
    if reload_clicked:
        get_pipeline.clear()
        st.sidebar.success("Pipeline cache cleared. The next query will rebuild it.")

    if st.sidebar.button("Clear chat history"):
        st.session_state.history = []
        st.sidebar.success("Chat history cleared.")

    st.sidebar.subheader("System status")
    if config_error:
        st.sidebar.error(f"Config error: {config_error}")
    status = collect_status(config_path, config)
    status_line(".env", status["env_found"])
    status_line("Gemini key", status["api_key_configured"], ", ".join(status["configured_key_names"]) if status["configured_key_names"] else "")
    status_line("Processed docs", status["processed_available"])
    status_line("Embedding docs", status["embedding_docs_available"])
    status_line("Embeddings", status["embeddings_available"])

    st.subheader("Example questions")
    example_cols = st.columns(2)
    for idx, example in enumerate(EXAMPLE_QUESTIONS):
        if example_cols[idx % 2].button(example, key=f"example_{idx}"):
            st.session_state.question_text = example

    st.subheader("Question input")
    question = st.text_area(
        "Ask a Vietnamese stock-news question",
        key="question_text",
        height=100,
        placeholder="Ví dụ: VN-Index hôm nay biến động như thế nào?",
    )
    submitted = st.button("Submit question", type="primary")

    if submitted:
        question = (question or "").strip()
        if not question:
            st.warning("Please enter a question before submitting.")
            return
        if config_error or config is None:
            st.error("Cannot initialize pipeline because the config file could not be loaded.")
            return

        full_rag = mode == "Full RAG with Gemini"
        if full_rag and not status["api_key_configured"]:
            st.warning("Gemini API key is missing. The app will return retrieval-only output.")

        try:
            with st.spinner("Running RAG pipeline..."):
                pipeline = get_pipeline(config_path)
                result = pipeline.answer(question, top_k=top_k, full_rag=full_rag)
        except Exception as exc:
            st.error(f"Pipeline error: {type(exc).__name__}: {exc}")
            return

        add_history(question, result)
        st.subheader("Answer")
        if result.get("mode") == "retrieval_only":
            st.info("Retrieval-only mode is active. Gemini generation is disabled or unavailable.")
        if result.get("mode") == "generation_error":
            st.error("Gemini generation failed. Retrieved sources are still shown below.")
        answer_html = escape(result.get('answer', '')).replace('\n', '<br>')
        st.markdown(f"<div class='answer-card'>{answer_html}</div>", unsafe_allow_html=True)

        render_latency(result, pipeline, show_latency_details)

        st.subheader("Retrieved sources")
        render_sources(result.get("sources", []), show_context=show_context)

    render_history()


if __name__ == "__main__":
    main()