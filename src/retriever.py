"""Dense, sparse, and hybrid retrieval for Vietnamese stock news RAG."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from .preprocess import tokenize_vietnamese


@dataclass
class RetrievalResult:
    text: str
    source_url: str = ""
    title: str = ""
    score: float = 0.0
    rank: int = 0
    retriever: str = ""

    def as_dict(self) -> dict:
        return {
            "rank": self.rank,
            "score": self.score,
            "retriever": self.retriever,
            "title": self.title,
            "source_url": self.source_url,
            "text": self.text,
        }


def tokenize(text: str) -> list[str]:
    return tokenize_vietnamese(text.lower())


class BM25Retriever:
    def __init__(self, documents: list[dict]):
        self.documents = documents
        self.tokenized_corpus = [tokenize(doc.get("text", "")) for doc in documents]
        try:
            from rank_bm25 import BM25Okapi

            self.backend = BM25Okapi(self.tokenized_corpus)
            self.backend_name = "rank_bm25"
        except Exception:
            self.backend = None
            self.backend_name = "token_overlap_fallback"

    def _fallback_scores(self, query_tokens: list[str]) -> list[float]:
        query_set = set(query_tokens)
        scores = []
        for doc_tokens in self.tokenized_corpus:
            if not doc_tokens:
                scores.append(0.0)
                continue
            overlap = len(query_set.intersection(doc_tokens))
            scores.append(overlap / math.sqrt(len(doc_tokens)))
        return scores

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if not self.documents:
            return []
        query_tokens = tokenize(query)
        scores = self.backend.get_scores(query_tokens) if self.backend is not None else self._fallback_scores(query_tokens)
        order = np.argsort(scores)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(order, start=1):
            doc = self.documents[int(idx)]
            results.append(
                RetrievalResult(
                    text=doc.get("text", ""),
                    source_url=doc.get("source_url", ""),
                    title=doc.get("title", ""),
                    score=float(scores[int(idx)]),
                    rank=rank,
                    retriever="bm25",
                )
            )
        return results


class DenseRetriever:
    def __init__(self, documents: list[dict], embeddings: np.ndarray, model_name: str):
        self.documents = documents
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.model_name = model_name
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Dense retrieval requires faiss-cpu and sentence-transformers.") from exc

        self.embedding_model = SentenceTransformer(model_name)
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if not self.documents:
            return []
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True).astype("float32")
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for rank, (idx, distance) in enumerate(zip(indices[0], distances[0]), start=1):
            doc = self.documents[int(idx)]
            results.append(
                RetrievalResult(
                    text=doc.get("text", ""),
                    source_url=doc.get("source_url", ""),
                    title=doc.get("title", ""),
                    score=float(-distance),
                    rank=rank,
                    retriever="faiss",
                )
            )
        return results


class HybridRetriever:
    def __init__(self, dense: DenseRetriever | None, sparse: BM25Retriever | None, dense_weight: float = 0.65, sparse_weight: float = 0.35):
        self.dense = dense
        self.sparse = sparse
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    @staticmethod
    def _normalize(results: Iterable[RetrievalResult]) -> dict[str, float]:
        results = list(results)
        if not results:
            return {}
        scores = [result.score for result in results]
        min_score, max_score = min(scores), max(scores)
        denom = max(max_score - min_score, 1e-9)
        return {result.text: (result.score - min_score) / denom for result in results}

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        dense_results = self.dense.search(query, top_k=top_k * 2) if self.dense else []
        sparse_results = self.sparse.search(query, top_k=top_k * 2) if self.sparse else []
        dense_scores = self._normalize(dense_results)
        sparse_scores = self._normalize(sparse_results)
        by_text = {result.text: result for result in [*dense_results, *sparse_results]}
        combined = []
        for text, result in by_text.items():
            score = self.dense_weight * dense_scores.get(text, 0.0) + self.sparse_weight * sparse_scores.get(text, 0.0)
            combined.append(
                RetrievalResult(
                    text=text,
                    source_url=result.source_url,
                    title=result.title,
                    score=score,
                    retriever="hybrid",
                )
            )
        combined.sort(key=lambda item: item.score, reverse=True)
        for rank, result in enumerate(combined[:top_k], start=1):
            result.rank = rank
        return combined[:top_k]
