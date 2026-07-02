"""Embedding generation with sentence-transformers."""

from __future__ import annotations

import argparse

import numpy as np

from .utils import ensure_dir, load_config, read_jsonl, resolve_path, write_jsonl


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_chunks(documents: list[dict], chunk_size: int = 900, overlap: int = 120) -> list[dict]:
    chunks = []
    for doc_id, doc in enumerate(documents):
        for chunk_id, chunk in enumerate(chunk_text(doc.get("text", ""), chunk_size=chunk_size, overlap=overlap)):
            chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "source_url": doc.get("source_url", ""),
                    "title": doc.get("title", ""),
                    "text": chunk,
                }
            )
    return chunks


def encode_texts(texts: list[str], model_name: str, batch_size: int = 16) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers to generate embeddings.") from exc

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True)
    return np.asarray(embeddings, dtype="float32")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build text chunks and embeddings for local retrieval.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    root = config["_project_root"]
    paths = config.get("paths", {})
    embedding_cfg = config.get("embedding", {})

    processed_file = resolve_path(paths.get("processed_file", "data/processed/documents.jsonl"), root)
    embeddings_dir = ensure_dir(resolve_path(paths.get("embeddings_dir", "outputs/embeddings"), root))
    docs_output = embeddings_dir / "documents.jsonl"
    embeddings_output = embeddings_dir / "embeddings.npy"

    documents = read_jsonl(processed_file)
    chunks = build_chunks(
        documents,
        chunk_size=int(embedding_cfg.get("chunk_size", 900)),
        overlap=int(embedding_cfg.get("chunk_overlap", 120)),
    )
    if not chunks:
        raise RuntimeError(f"No documents found in {processed_file}. Run crawler and preprocess first.")

    embeddings = encode_texts(
        [chunk["text"] for chunk in chunks],
        model_name=embedding_cfg.get("model_name", "sentence-transformers/LaBSE"),
        batch_size=int(embedding_cfg.get("batch_size", 16)),
    )
    write_jsonl(docs_output, chunks)
    np.save(embeddings_output, embeddings)
    print(f"Saved {len(chunks)} chunks to {docs_output}")
    print(f"Saved embeddings to {embeddings_output}")


if __name__ == "__main__":
    main()
