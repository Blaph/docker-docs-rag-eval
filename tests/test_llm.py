"""LLM layer tests with httpx.MockTransport: no network, no API key."""

import json
from pathlib import Path

import httpx
import pytest

from docrag.llm import (
    BudgetExceeded,
    CallBudget,
    HttpLLM,
    LLMError,
    ResponseCache,
    load_env,
    make_llm,
    provider_for,
)


def make(model: str, handler, budget: CallBudget, cache: ResponseCache | None = None) -> HttpLLM:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return HttpLLM(model, "sk-test", budget, cache=cache, client=client, sleep=lambda _s: None)


def test_provider_is_inferred_from_model_name() -> None:
    assert provider_for("claude-haiku-4-5") == "anthropic"
    assert provider_for("gpt-4o-mini") == "openai"


def test_openai_request_and_response_shape() -> None:
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    llm = make("gpt-4o-mini", handler, CallBudget(5))
    assert llm.complete("ping") == "hi"
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["messages"] == [{"role": "user", "content": "ping"}]


def test_anthropic_request_and_response_shape() -> None:
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["key"], seen["ver"], seen["body"] = req.headers["x-api-key"], req.headers["anthropic-version"], json.loads(req.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "yo"}]})

    llm = make("claude-haiku-4-5", handler, CallBudget(5))
    assert llm.complete("ping") == "yo"
    assert seen["key"] == "sk-test" and seen["ver"] and seen["body"]["max_tokens"] > 0


def test_retries_on_429_then_succeeds_and_counts_every_attempt() -> None:
    calls = {"n": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    budget = CallBudget(10)
    assert make("gpt-4o-mini", handler, budget).complete("p") == "ok"
    assert budget.used == 3


def test_non_retryable_error_raises_without_leaking_the_key() -> None:
    llm = make("gpt-4o-mini", lambda _r: httpx.Response(401, text="bad key"), CallBudget(10))
    with pytest.raises(LLMError) as exc:
        llm.complete("p")
    assert "401" in str(exc.value) and "sk-test" not in str(exc.value)


def test_budget_is_a_hard_cap() -> None:
    llm = make("gpt-4o-mini", lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]}), CallBudget(2))
    llm.complete("a")
    llm.complete("b")
    with pytest.raises(BudgetExceeded):
        llm.complete("c")


def test_cache_hit_is_free_and_persists_on_disk(tmp_path: Path) -> None:
    path = tmp_path / "c" / "calls.jsonl"
    handler = lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})
    budget = CallBudget(5)
    llm = make("gpt-4o-mini", handler, budget, ResponseCache(path))
    assert llm.complete("same") == "A" and llm.complete("same") == "A"
    assert budget.used == 1
    # a fresh process re-reading the file gets the cached answer without any call
    budget2 = CallBudget(0)
    llm2 = make("gpt-4o-mini", handler, budget2, ResponseCache(path))
    assert llm2.complete("same") == "A" and budget2.used == 0


def test_reserve_hides_calls_temporarily() -> None:
    b = CallBudget(10)
    with b.reserve(4):
        assert b.max_calls == 6
    assert b.max_calls == 10


def test_load_env_and_missing_key(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("# c\nOPENAI_API_KEY='abc'\nEMPTY=\nX=1\n", encoding="utf-8")
    env = load_env(f)
    assert env["OPENAI_API_KEY"] == "abc" and env["X"] == "1"
    assert load_env(tmp_path / "nope") == {}
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        make_llm("claude-haiku-4-5", env, CallBudget(1), temperature=0, cache=None)
