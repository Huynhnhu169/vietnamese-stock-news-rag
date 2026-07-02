"""Retrieval evaluation using expected source URLs.

Expected CSV columns:
question,reference_answer,expected_source_url
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline import build_retriever
from src.utils import load_config


def evaluate_retrieval(config_path: str, eval_path: str) -> dict:
    config = load_config(config_path)
    top_k = int(config.get("retriever", {}).get("top_k", 3))
    retriever = build_retriever(config)
    if retriever is None:
        return {"samples": 0, "message": "No retriever available."}

    rows = []
    with open(eval_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("question") and row.get("expected_source_url"):
                rows.append(row)
    if not rows:
        return {"samples": 0, "message": "No evaluation rows found."}

    hits = 0
    precision_sum = 0.0
    reciprocal_rank_sum = 0.0
    for row in rows:
        expected = row["expected_source_url"].strip()
        results = retriever.search(row["question"], top_k=top_k)
        urls = [item.source_url for item in results]
        if expected in urls:
            hits += 1
            rank = urls.index(expected) + 1
            reciprocal_rank_sum += 1.0 / rank
            precision_sum += 1.0 / top_k

    return {
        "samples": len(rows),
        "top_k": top_k,
        "recall_at_k": hits / len(rows),
        "precision_at_k": precision_sum / len(rows),
        "mrr": reciprocal_rank_sum / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval with expected source URLs.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default="reports/eval_samples.csv")
    args = parser.parse_args()
    print(json.dumps(evaluate_retrieval(args.config, args.input), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()