"""Vietnamese text preprocessing."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable

from .utils import ensure_dir, load_config, read_jsonl, resolve_path, write_jsonl

DEFAULT_STOPWORDS = {
    "của", "và", "là", "có", "cho", "về", "này", "đó", "được", "từ", "một", "các", "đã", "sẽ", "nên",
}

try:
    from underthesea import word_tokenize as _underthesea_word_tokenize
except Exception:  # optional dependency fallback
    _underthesea_word_tokenize = None


def tokenize_vietnamese(text: str) -> list[str]:
    if _underthesea_word_tokenize is not None:
        return _underthesea_word_tokenize(text, format="text").split()
    return text.split()


def clean_text(text: str, stopwords: Iterable[str] | None = None) -> str:
    stopword_set = set(stopwords or DEFAULT_STOPWORDS)
    text = text.strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s.,!?%/-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).lower().strip()
    tokens = tokenize_vietnamese(text)
    tokens = [token for token in tokens if token not in stopword_set]
    return " ".join(tokens)


def article_to_document(article: dict, stopwords: Iterable[str] | None = None, min_chars: int = 80) -> dict | None:
    raw_text = "\n".join(part for part in [article.get("title", ""), article.get("description", ""), article.get("content", "")] if part)
    if len(raw_text) < min_chars:
        return None
    return {
        "source_url": article.get("url", ""),
        "title": article.get("title", ""),
        "text": clean_text(raw_text, stopwords=stopwords),
        "raw_char_count": len(raw_text),
    }


def preprocess_articles(articles: list[dict], stopwords: Iterable[str] | None = None, min_chars: int = 80) -> list[dict]:
    docs = []
    for article in articles:
        doc = article_to_document(article, stopwords=stopwords, min_chars=min_chars)
        if doc and doc["text"]:
            docs.append(doc)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess crawled Vietnamese article JSONL into document JSONL.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    root = config["_project_root"]
    paths = config.get("paths", {})
    preprocess_cfg = config.get("preprocess", {})
    raw_file = resolve_path(paths.get("raw_file", "data/raw/articles.jsonl"), root)
    processed_dir = ensure_dir(resolve_path(paths.get("processed_dir", "data/processed"), root))
    processed_file = processed_dir / "documents.jsonl"

    stopwords = preprocess_cfg.get("stopwords", list(DEFAULT_STOPWORDS))
    articles = read_jsonl(raw_file)
    docs = preprocess_articles(articles, stopwords=stopwords, min_chars=int(preprocess_cfg.get("min_chars", 80)))
    write_jsonl(processed_file, docs)
    print(f"Saved {len(docs)} processed documents to {processed_file}")


if __name__ == "__main__":
    main()
