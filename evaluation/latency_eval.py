"""Latency measurement for retrieval and full RAG calls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline import RAGPipeline
from src.utils import load_config


def load_questions(path: str) -> list[str]:
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            return [row["question"] for row in reader if row.get("question")]
    except FileNotFoundError:
        return ["VN-Index hom nay bien dong nhu the nao?"]


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def add_latency_stats(output: dict, prefix: str, values: list[float]) -> None:
    if not values:
        output[f"{prefix}_avg_seconds"] = None
        output[f"{prefix}_p50_seconds"] = None
        output[f"{prefix}_p95_seconds"] = None
        return
    output[f"{prefix}_avg_seconds"] = mean(values)
    output[f"{prefix}_p50_seconds"] = median(values)
    output[f"{prefix}_p95_seconds"] = percentile(values, 0.95)


def evaluate_latency(config_path: str, eval_path: str, full_rag: bool = False) -> dict:
    config = load_config(config_path)
    questions = load_questions(eval_path)
    pipeline = RAGPipeline(config)

    retrieval_times = []
    generation_times = []
    total_times = []
    per_question = []

    for idx, question in enumerate(questions, start=1):
        result = pipeline.answer(question, full_rag=full_rag)
        timing = result.get("timing", {})
        retrieval_seconds = float(timing.get("retrieval_search_seconds", 0.0))
        generation_seconds = float(timing.get("generation_seconds", 0.0))
        total_seconds = float(timing.get("total_query_seconds", 0.0))

        retrieval_times.append(retrieval_seconds)
        if full_rag:
            generation_times.append(generation_seconds)
        total_times.append(total_seconds)
        per_question.append(
            {
                "index": idx,
                "mode": result.get("mode"),
                "retrieval_search_seconds": retrieval_seconds,
                "generation_seconds": generation_seconds if full_rag else None,
                "total_query_seconds": total_seconds,
                "generation_model": result.get("generation", {}).get("model"),
                "generation_success": result.get("generation", {}).get("success") if full_rag else None,
                "generation_error": result.get("generation", {}).get("error") if full_rag else None,
            }
        )

    output = {
        "mode": "full_rag" if full_rag else "retrieval_only",
        "questions": len(questions),
        **pipeline.init_timing(),
    }
    add_latency_stats(output, "retrieval_search", retrieval_times)
    if full_rag:
        add_latency_stats(output, "generation", generation_times)
    else:
        output["generation_avg_seconds"] = None
        output["generation_p50_seconds"] = None
        output["generation_p95_seconds"] = None
    add_latency_stats(output, "total_query", total_times)
    output["per_question"] = per_question
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval or full RAG latency.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default="reports/eval_samples.csv")
    parser.add_argument("--full-rag", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate_latency(args.config, args.input, full_rag=args.full_rag), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()