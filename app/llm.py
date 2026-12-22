"""Client for any OpenAI-compatible chat API (Groq, OpenRouter, Gemini, Ollama...).

Optional disk cache: the evaluation sends hundreds of identical requests across
re-runs; caching them makes re-runs instant and free, and protects free-tier quotas.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Protocol

import openai

log = logging.getLogger(__name__)
RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


class ChatModel(Protocol):
    def chat(self, messages: list[dict], max_tokens: int | None = None) -> str: ...


class LLMNotConfigured(RuntimeError):
    pass


class DiskCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")

    def get(self, key: str) -> str | None:
        with sqlite3.connect(self.path) as c:
            row = c.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, value: str) -> None:
        with sqlite3.connect(self.path) as c:
            c.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, value))


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0, max_tokens: int = 2048,
                 timeout: float = 60.0, max_retries: int = 6, cache_path: Path | None = None,
                 reasoning_effort: str = ""):
        if not api_key:
            raise LLMNotConfigured("LLM_API_KEY is empty. Copy .env.example to .env and add your Groq/OpenRouter key.")
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model.removeprefix("models/")   # Gemini's model list shows "models/..." ids
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.cache = DiskCache(cache_path) if cache_path else None

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> str:
        # Never go below the configured limit: "thinking" models (Gemini 3, o-series) spend tokens
        # before answering, and a tiny limit would return an empty reply. Short answers still stop early.
        max_tokens = max(max_tokens or 0, self.max_tokens)
        key = None
        if self.cache:
            key = hashlib.sha256(json.dumps([self.model, self.temperature, max_tokens, messages]).encode()).hexdigest()
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        delay = 3.0
        for attempt in range(self.max_retries + 1):
            try:
                extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature, max_tokens=max_tokens, **extra)
                text = (resp.choices[0].message.content or "").strip()
                if not text and resp.choices[0].finish_reason == "length":
                    raise RuntimeError("The model returned an empty reply because it ran out of tokens "
                                       "(thinking models use some first). Increase LLM_MAX_TOKENS in .env.")
                if self.cache:
                    self.cache.put(key, text)
                return text
            except RETRYABLE as e:
                if attempt == self.max_retries:
                    raise
                log.warning("LLM call failed (%s); retrying in %.0fs", type(e).__name__, delay)
                time.sleep(delay)
                delay = min(delay * 2, 90)
            except openai.NotFoundError as e:
                raise RuntimeError(f"Model {self.model!r} not found. Check LLM_MODEL "
                                   "(python scripts/check_llm.py --list shows valid ids).") from e
        raise RuntimeError("unreachable")
