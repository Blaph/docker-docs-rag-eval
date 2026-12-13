"""Minimal LLM layer: one function, `complete(prompt) -> str`, two providers, no SDKs.

Design goals:
- Plain HTTPS calls with `httpx` (transparent, easy to mock in tests, no vendor SDK).
- A hard cap on the number of HTTP calls (`CallBudget`) so a bug can never burn money.
- An on-disk response cache so re-running the same prompt is free and reproducible.
- The provider is inferred from the model name: `claude-*` -> Anthropic, anything else -> OpenAI.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
RETRY_STATUS = {429, 500, 502, 503, 504, 529}


class LLMError(RuntimeError):
    """Non-retryable provider error (bad key, bad request, exhausted retries...)."""


class BudgetExceeded(LLMError):
    """The configured maximum number of LLM calls has been reached."""


class LLM(Protocol):
    """Anything that turns a prompt into text. Tests plug in scripted fakes here."""

    model: str

    def complete(self, prompt: str) -> str: ...


@dataclass
class CallBudget:
    """Counts every HTTP attempt (retries included) and refuses to go past `max_calls`."""

    max_calls: int
    used: int = 0

    def spend(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget exhausted ({self.used}/{self.max_calls})")
        self.used += 1

    @contextmanager
    def reserve(self, n: int) -> Iterator[None]:
        """Temporarily hide `n` calls from the current phase (kept for a later phase)."""
        original = self.max_calls
        self.max_calls = max(self.used, original - n)
        try:
            yield
        finally:
            self.max_calls = original


class ResponseCache:
    """Append-only JSONL cache keyed by sha256(model, temperature, prompt)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._data: dict[str, dict] = {}
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec

    @staticmethod
    def make_key(model: str, temperature: float, prompt: str) -> str:
        raw = json.dumps([model, temperature, prompt], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        rec = self._data.get(key)
        return None if rec is None else rec["response"]

    def put(self, key: str, model: str, prompt: str, response: str) -> None:
        rec = {
            "key": key,
            "model": model,
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "prompt": prompt,
            "response": response,
        }
        self._data[key] = rec
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def provider_for(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openai"


class HttpLLM:
    """Chat-completion client for OpenAI and Anthropic over plain HTTPS."""

    def __init__(
        self,
        model: str,
        api_key: str,
        budget: CallBudget,
        *,
        temperature: float = 0.0,
        max_tokens: int = 400,
        cache: ResponseCache | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 4,
    ) -> None:
        self.model = model
        self.provider = provider_for(model)
        self._api_key = api_key
        self._budget = budget
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._cache = cache or ResponseCache(None)
        self._client = client or httpx.Client(timeout=60.0)
        self._sleep = sleep
        self._max_attempts = max_attempts

    def complete(self, prompt: str) -> str:
        key = ResponseCache.make_key(self.model, self._temperature, prompt)
        cached = self._cache.get(key)
        if cached is not None:
            return cached  # cache hits cost nothing and do not count against the budget
        text = self._request_with_retries(prompt)
        self._cache.put(key, self.model, prompt, text)
        return text

    def _build_request(self, prompt: str) -> tuple[str, dict[str, str], dict]:
        if self.provider == "anthropic":
            headers = {"x-api-key": self._api_key, "anthropic-version": ANTHROPIC_VERSION}
            body = {
                "model": self.model,
                "max_tokens": self._max_tokens,
                "temperature": self._temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            return ANTHROPIC_URL, headers, body
        headers = {"Authorization": f"Bearer {self._api_key}"}
        body = {
            "model": self.model,
            "max_completion_tokens": self._max_tokens,
            "temperature": self._temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        return OPENAI_URL, headers, body

    def _parse_response(self, data: dict) -> str:
        try:
            if self.provider == "anthropic":
                return "".join(b["text"] for b in data["content"] if b.get("type") == "text")
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected {self.provider} response shape: {str(data)[:200]}") from exc

    def _request_with_retries(self, prompt: str) -> str:
        url, headers, body = self._build_request(prompt)
        last_error = "unknown error"
        for attempt in range(self._max_attempts):
            self._budget.spend()  # every attempt counts: retries must not bypass the cap
            try:
                resp = self._client.post(url, headers=headers, json=body)
            except httpx.TransportError as exc:
                last_error = f"network error: {exc!r}"
            else:
                if resp.status_code == 200:
                    return self._parse_response(resp.json())
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code not in RETRY_STATUS:
                    raise LLMError(f"{self.provider} call failed ({last_error})")
            if attempt < self._max_attempts - 1:
                self._sleep(2.0**attempt)
        raise LLMError(f"{self.provider} call failed after {self._max_attempts} attempts ({last_error})")


def load_env(path: Path) -> dict[str, str]:
    """Tiny .env parser (KEY=VALUE, '#' comments, optional quotes). No extra dependency."""
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip().strip("'\"")
    return env


def make_llm(
    model: str,
    env: dict[str, str],
    budget: CallBudget,
    *,
    temperature: float,
    cache: ResponseCache | None,
) -> HttpLLM:
    """Build a client for `model`, picking the right API key from `env`."""
    key_name = "ANTHROPIC_API_KEY" if provider_for(model) == "anthropic" else "OPENAI_API_KEY"
    api_key = env.get(key_name, "").strip()
    if not api_key:
        raise LLMError(f"{key_name} is missing: add it to .env (needed by model '{model}')")
    return HttpLLM(model, api_key, budget, temperature=temperature, cache=cache)
