"""Auxiliary ROUGE evaluation for generated answers.

Expected CSV columns:
question,reference_answer,candidate_answer
"""

from __future__ import annotations

import argparse
import csv
import json
from statistics import mean


def evaluate_rouge(csv_path: str) -> dict:
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise RuntimeError("Install rouge-score to run ROUGE evaluation.") from exc

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("reference_answer") and row.get("candidate_answer"):
                rows.append(row)
    if not rows:
        return {"samples": 0, "message": "No rows with reference_answer and candidate_answer found."}

    scores = []
    for row in rows:
        scores.append(scorer.score(row["reference_answer"], row["candidate_answer"]))
    summary = {"samples": len(scores)}
    for metric in ["rouge1", "rouge2", "rougeL"]:
        summary[metric] = {
            "precision": mean(item[metric].precision for item in scores),
            "recall": mean(item[metric].recall for item in scores),
            "fmeasure": mean(item[metric].fmeasure for item in scores),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run auxiliary ROUGE evaluation from a CSV file.")
    parser.add_argument("--input", default="reports/eval_samples.csv")
    args = parser.parse_args()
    print(json.dumps(evaluate_rouge(args.input), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
