"""Gemini answer generation with environment-variable based API keys."""

from __future__ import annotations

import os
import time
from typing import Iterable

from .retriever import RetrievalResult
from .utils import load_dotenv

DEFAULT_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_API_KEY_ENVS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
PLACEHOLDER_VALUES = {
    "",
    "your_google_gemini_api_key_here",
    "your_gemini_api_key_here",
    "your_api_key_here",
}


def build_prompt(question: str, contexts: list[RetrievalResult]) -> str:
    context_text = "\n\n".join(
        f"Nguồn {idx}: {item.title}\nURL: {item.source_url}\nNội dung: {item.text}"
        for idx, item in enumerate(contexts, start=1)
    )
    return f"""
Bạn là trợ lý hỏi đáp tin tức chứng khoán tiếng Việt. Chỉ trả lời dựa trên ngữ cảnh được cung cấp.
Nếu không đủ thông tin, hãy nói rằng chưa có đủ dữ liệu trong nguồn đã crawl.

Câu hỏi: {question}

Ngữ cảnh:
{context_text}

Trả lời ngắn gọn bằng tiếng Việt và liệt kê URL nguồn nếu có.
""".strip()


def _dedupe(values: Iterable[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _valid_env_value(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip() not in PLACEHOLDER_VALUES


class GeminiGenerator:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        api_key_env: str = "GOOGLE_API_KEY",
        fallback_api_key_envs: list[str] | None = None,
        fallback_model_names: list[str] | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 512,
        thinking_level: str | None = "low",
        timeout_seconds: float = 60.0,
        retries: int = 1,
        env_file: str = ".env",
    ):
        load_dotenv(env_file)
        self.model_name = model_name
        self.model_names = _dedupe([model_name, *(fallback_model_names or [])])
        self.api_key_envs = _dedupe([api_key_env, *(fallback_api_key_envs or DEFAULT_API_KEY_ENVS)])
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.timeout_seconds = timeout_seconds
        self.retries = max(0, int(retries))
        self.api_key_source = None
        self.api_key = None
        for env_name in self.api_key_envs:
            value = os.getenv(env_name)
            if _valid_env_value(value):
                self.api_key = value.strip()
                self.api_key_source = env_name
                break

        self.client = None
        self.types = None
        self.sdk_error = None
        if self.api_key:
            try:
                from google import genai
                from google.genai import types

                self.types = types
                http_options = self._build_http_options(types)
                self.client = genai.Client(api_key=self.api_key, http_options=http_options)
            except Exception as exc:
                self.sdk_error = exc

    def generate(self, question: str, contexts: list[RetrievalResult]) -> str:
        """Return answer text only for simple callers."""
        return self.generate_with_timing(question, contexts).get("answer", "")

    def generate_with_timing(self, question: str, contexts: list[RetrievalResult]) -> dict:
        prompt = build_prompt(question, contexts)
        return self.generate_prompt_with_timing(prompt)

    def generate_prompt(self, prompt: str) -> str:
        """Generate from a raw prompt without retrieval context."""
        return self.generate_prompt_with_timing(prompt).get("answer", "")

    def generate_prompt_with_timing(self, prompt: str) -> dict:
        start = time.perf_counter()
        if not self.api_key:
            return {
                "answer": f"Gemini API key is not configured. Set one of: {', '.join(self.api_key_envs)}.",
                "generation_seconds": 0.0,
                "model": None,
                "mode": "retrieval_only",
                "success": False,
                "error": "missing_api_key",
            }
        if self.sdk_error is not None:
            return {
                "answer": "Gemini SDK initialization failed. Install google-genai and check the local environment.",
                "generation_seconds": time.perf_counter() - start,
                "model": None,
                "mode": "generation_error",
                "success": False,
                "error": f"{type(self.sdk_error).__name__}: {self.sdk_error}",
            }

        errors: list[str] = []
        for model_name in self.model_names:
            for attempt in range(self.retries + 1):
                try:
                    answer = self._generate_once(prompt, model_name)
                    return {
                        "answer": answer,
                        "generation_seconds": time.perf_counter() - start,
                        "model": model_name,
                        "mode": "gemini",
                        "success": True,
                        "error": None,
                        "attempts": attempt + 1,
                    }
                except Exception as exc:
                    errors.append(f"{model_name} attempt {attempt + 1}: {type(exc).__name__}: {exc}")

        return {
            "answer": "Gemini generation failed. Check the configured model name, API key access, timeout, and network connection.",
            "generation_seconds": time.perf_counter() - start,
            "model": self.model_names[0] if self.model_names else None,
            "mode": "generation_error",
            "success": False,
            "error": " | ".join(errors),
        }

    def _build_http_options(self, types_module):
        if self.timeout_seconds is None:
            return None
        timeout_ms = int(float(self.timeout_seconds) * 1000)
        return types_module.HttpOptions(timeout=timeout_ms)

    def _build_generation_config(self, include_thinking: bool = True):
        if self.types is None:
            return None
        kwargs = {
            "temperature": float(self.temperature),
            "maxOutputTokens": int(self.max_output_tokens),
        }
        if include_thinking and self.thinking_level:
            try:
                level = self.types.ThinkingLevel[self.thinking_level.upper()]
                kwargs["thinkingConfig"] = self.types.ThinkingConfig(thinkingLevel=level)
            except Exception:
                pass
        return self.types.GenerateContentConfig(**kwargs)

    def _generate_once(self, prompt: str, model_name: str) -> str:
        if self.client is not None:
            config = self._build_generation_config(include_thinking=True)
            try:
                response = self.client.models.generate_content(model=model_name, contents=prompt, config=config)
            except Exception as exc:
                if self.thinking_level and "thinking" in str(exc).lower():
                    config = self._build_generation_config(include_thinking=False)
                    response = self.client.models.generate_content(model=model_name, contents=prompt, config=config)
                else:
                    raise
            return getattr(response, "text", "") or ""
        return self._generate_with_legacy_sdk(prompt, model_name)

    def _generate_with_legacy_sdk(self, prompt: str, model_name: str) -> str:
        try:
            import google.generativeai as legacy_genai
        except ImportError as exc:
            raise RuntimeError("Install google-genai to use Gemini generation: pip install -U google-genai") from exc

        legacy_genai.configure(api_key=self.api_key)
        model = legacy_genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        return getattr(response, "text", "") or ""