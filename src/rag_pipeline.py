"""End-to-end RAG pipeline for Vietnamese stock news QA."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .generator import GeminiGenerator
from .retriever import BM25Retriever, DenseRetriever, HybridRetriever, RetrievalResult
from .utils import load_config, read_jsonl, resolve_path


def build_retriever(config: dict):
    root = config["_project_root"]
    paths = config.get("paths", {})
    retriever_cfg = config.get("retriever", {})
    embedding_cfg = config.get("embedding", {})

    docs_path = resolve_path(paths.get("embedding_docs_file", "outputs/embeddings/documents.jsonl"), root)
    if not docs_path.exists():
        docs_path = resolve_path(paths.get("processed_file", "data/processed/documents.jsonl"), root)
    documents = read_jsonl(docs_path)
    retriever_type = retriever_cfg.get("type", "hybrid")

    sparse = BM25Retriever(documents) if retriever_type in {"bm25", "hybrid"} else None
    dense = None
    if retriever_type in {"dense", "hybrid"}:
        embeddings_path = resolve_path(paths.get("embeddings_file", "outputs/embeddings/embeddings.npy"), root)
        if embeddings_path.exists() and documents:
            dense = DenseRetriever(documents, np.load(embeddings_path), model_name=embedding_cfg.get("model_name", "sentence-transformers/LaBSE"))
        elif retriever_type == "dense":
            raise FileNotFoundError(f"Dense retrieval needs embeddings at {embeddings_path}")

    if retriever_type == "bm25" or dense is None:
        return sparse
    if retriever_type == "dense":
        return dense
    return HybridRetriever(
        dense=dense,
        sparse=sparse,
        dense_weight=float(retriever_cfg.get("dense_weight", 0.65)),
        sparse_weight=float(retriever_cfg.get("sparse_weight", 0.35)),
    )


def generation_config(config: dict) -> dict:
    """Return new generation config with backward compatibility for older generator blocks."""
    return config.get("generation") or config.get("generator", {})


def build_generator(config: dict) -> GeminiGenerator:
    cfg = generation_config(config)
    return GeminiGenerator(
        model_name=cfg.get("model_name", "gemini-3.5-flash"),
        api_key_env=cfg.get("api_key_env", "GOOGLE_API_KEY"),
        fallback_api_key_envs=cfg.get("fallback_api_key_envs"),
        fallback_model_names=cfg.get("fallback_model_names"),
        temperature=float(cfg.get("temperature", 0.2)),
        max_output_tokens=int(cfg.get("max_output_tokens", 512)),
        thinking_level=cfg.get("thinking_level", "low"),
        timeout_seconds=float(cfg.get("timeout_seconds", 60)),
        retries=int(cfg.get("retries", 1)),
    )


class RAGPipeline:
    """Reusable RAG runtime that loads retriever and generator only once."""

    def __init__(self, config: dict):
        self.config = config
        init_start = time.perf_counter()

        retriever_start = time.perf_counter()
        self.retriever = build_retriever(config)
        self.retriever_build_seconds = time.perf_counter() - retriever_start

        generator_start = time.perf_counter()
        self.generator = build_generator(config)
        self.generator_init_seconds = time.perf_counter() - generator_start

        self.pipeline_init_seconds = time.perf_counter() - init_start

    def default_top_k(self) -> int:
        return int(self.config.get("retriever", {}).get("top_k", 3))

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievalResult]:
        if self.retriever is None:
            return []
        return self.retriever.search(question, top_k=top_k or self.default_top_k())

    def retrieve_with_timing(self, question: str, top_k: int | None = None) -> tuple[list[RetrievalResult], float]:
        start = time.perf_counter()
        contexts = self.retrieve(question, top_k=top_k)
        return contexts, time.perf_counter() - start

    def answer(self, question: str, top_k: int | None = None, full_rag: bool = True) -> dict:
        total_start = time.perf_counter()
        contexts, retrieval_seconds = self.retrieve_with_timing(question, top_k=top_k)
        sources = [item.as_dict() for item in contexts]
        generation_seconds = 0.0
        generation_result = None

        if self.retriever is None:
            mode = "retrieval_only"
            answer = "No retriever is available. Crawl, preprocess, and build embeddings first."
        elif full_rag:
            generation_result = self.generator.generate_with_timing(question, contexts)
            answer = generation_result.get("answer", "")
            mode = generation_result.get("mode", "generation_error")
            generation_seconds = float(generation_result.get("generation_seconds", 0.0))
        else:
            mode = "retrieval_only"
            answer = "Retrieval-only mode. See sources for retrieved context."

        total_seconds = time.perf_counter() - total_start
        result = {
            "answer": answer,
            "mode": mode,
            "sources": sources,
            "timing": {
                "retrieval_search_seconds": retrieval_seconds,
                "generation_seconds": generation_seconds,
                "total_query_seconds": total_seconds,
            },
        }
        if generation_result:
            result["generation"] = {
                key: value
                for key, value in generation_result.items()
                if key not in {"answer"}
            }
        return result

    def init_timing(self) -> dict:
        return {
            "pipeline_init_seconds": self.pipeline_init_seconds,
            "retriever_build_seconds": self.retriever_build_seconds,
            "generator_init_seconds": self.generator_init_seconds,
        }


def answer_question(question: str, config: dict) -> dict:
    """Backward-compatible one-off wrapper for scripts and simple callers."""
    pipeline = RAGPipeline(config)
    return pipeline.answer(question, full_rag=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a Vietnamese stock-news RAG question.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--question", required=True)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = RAGPipeline(config)
    result = pipeline.answer(args.question, full_rag=not args.retrieval_only)
    result["pipeline_timing"] = pipeline.init_timing()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()