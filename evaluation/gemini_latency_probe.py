"""Standalone Gemini latency probe without retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline import build_generator, generation_config
from src.utils import load_config


def approximate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def run_probe(config_path: str, prompt: str) -> dict:
    config = load_config(config_path)
    generator = build_generator(config)
    result = generator.generate_prompt_with_timing(prompt)
    cfg = generation_config(config)
    return {
        "model_name": result.get("model") or cfg.get("model_name"),
        "configured_model_name": cfg.get("model_name"),
        "prompt_character_count": len(prompt),
        "prompt_approximate_token_count": approximate_tokens(prompt),
        "generation_seconds": result.get("generation_seconds"),
        "output_length": len(result.get("answer", "")),
        "success": result.get("success"),
        "mode": result.get("mode"),
        "error": result.get("error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe Gemini generation latency without retrieval.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    print(json.dumps(run_probe(args.config, args.prompt), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()