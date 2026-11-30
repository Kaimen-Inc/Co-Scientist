"""A reservation taken for a model call is always given back.

`admit` reserves the call's worst-case cost. Once the call returns, `settle`
swaps the reservation for the real usage. When anything fails in between, the
reservation used to stay counted against the session for good, so a few
malformed responses could exhaust a budget that was barely spent.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import openai
import pytest

from co_scientist.config import Config
from co_scientist.llm import anthropic_client as anthropic_mod
from co_scientist.llm.anthropic_client import AnthropicClient
from co_scientist.llm.budgets import TokenBudget
from co_scientist.llm.cli_backend.claude_code import ClaudeCliProvider
from co_scientist.llm.openai_client import OpenAIClient, _adapt_response
from co_scientist.llm.routing import ModelRoute, estimate_cost_usd
from co_scientist.llm.types import AgentCallSpec, CachedBlock, CallContext
from co_scientist.models import ResearchPlan, Session
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.tests.fakes.sdk_http import sdk_http

http = sdk_http(openai)  # the HTTP library the installed openai SDK is built on

TOOLS = [{"name": "web_search", "description": "", "input_schema": {"type": "object"}}]


def _spec() -> AgentCallSpec:
    return AgentCallSpec(
        route=ModelRoute(agent="generation", mode="literature",
                         model="anthropic/claude-opus-4-7"),
        user_blocks=[CachedBlock("hello")], tools=TOOLS, max_output_tokens=8192,
    )


def _ctx() -> CallContext:
    return CallContext(session_id="s", task_id=None, agent="generation", action="a")


def _budget(cfg: Config) -> TokenBudget:
    return TokenBudget(cfg=cfg, budget_tokens=1_000_000, budget_usd=10.0)


def _reserved(budget: TokenBudget) -> tuple[float, int]:
    snap = budget.snapshot()["_global"]
    return float(snap["reserved_usd"]), int(snap["reserved_tokens"])


def _openai_client(cfg: Config, budget: TokenBudget, handler, db=None) -> OpenAIClient:
    cfg.secrets.OPENROUTER_API_KEY = "fake"
    cfg.secrets.OPENAI_API_KEY = ""
    client = OpenAIClient(
        cfg, db=db, budget=budget, compat_mode=True, provider_name="openrouter",
        preset_base_url="https://openrouter.ai/api/v1",
        preset_api_key_env="OPENROUTER_API_KEY",
    )
    client._client = openai.AsyncOpenAI(
        api_key="x", base_url="http://test/v1", max_retries=0,
        http_client=http.AsyncClient(transport=http.MockTransport(handler)),
    )
    return client


def _completion(tool_arguments, usage: dict | None = None) -> dict:
    return {
        "id": "x", "object": "chat.completion", "model": "m", "created": 0,
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "web_search", "arguments": tool_arguments}}]}}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


async def test_a_200_that_is_not_a_chat_completion_fails_clearly_and_releases(tmp_cfg) -> None:
    """A login page or a wrong base_url answers 200 with HTML."""
    budget = _budget(tmp_cfg)
    client = _openai_client(tmp_cfg, budget, lambda request: http.Response(
        200, headers={"content-type": "text/html"}, text="<html>login required</html>"))

    with pytest.raises(ValueError, match="not a chat completion"):
        await client.call(_spec(), _ctx())

    assert _reserved(budget) == (0.0, 0)


async def test_a_failure_reading_the_response_releases_the_reservation(
    tmp_cfg, monkeypatch
) -> None:
    budget = _budget(tmp_cfg)
    client = _openai_client(tmp_cfg, budget, lambda request: http.Response(
        200, json=_completion("{}")))

    def broken(raw, model):
        raise RuntimeError("unreadable response")

    monkeypatch.setattr("co_scientist.llm.openai_client._adapt_response", broken)

    with pytest.raises(RuntimeError, match="unreadable"):
        await client.call(_spec(), _ctx())

    assert _reserved(budget) == (0.0, 0)


@pytest.mark.parametrize("arguments", [None, ""])
def test_a_tool_call_without_arguments_is_a_call_with_no_arguments(arguments) -> None:
    """Servers send null or "" for a tool that takes none. `dict(None)` raised."""
    raw = SimpleNamespace(
        id="x", usage=None,
        choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(
            content=None, tool_calls=[SimpleNamespace(
                id="c1", function=SimpleNamespace(name="web_search", arguments=arguments))]))],
    )

    block = _adapt_response(raw, "m").content[0]

    assert (block.name, block.input) == ("web_search", {})


async def test_a_successful_call_still_settles_to_the_real_usage(tmp_cfg, conn) -> None:
    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id="s", created_at=now, updated_at=now, status="running", research_goal="g",
        research_plan=ResearchPlan(objective="x"), config_snapshot={},
        budget_tokens=1000, budget_usd=1.0,
    ))
    budget = _budget(tmp_cfg)
    client = _openai_client(tmp_cfg, budget, lambda request: http.Response(
        200, json=_completion(json.dumps({"q": "x"}))), db=conn)

    response = await client.call(_spec(), _ctx())

    assert response.input_tokens == 10
    assert _reserved(budget) == (0.0, 0)
    assert budget.snapshot()["_global"]["used_tokens"] == 15


async def test_anthropic_client_releases_when_the_usage_cannot_be_priced(
    tmp_cfg, monkeypatch
) -> None:
    budget = _budget(tmp_cfg)
    tmp_cfg.secrets.ANTHROPIC_API_KEY = "fake"
    client = AnthropicClient(tmp_cfg, db=MagicMock(), budget=budget)
    prices = iter([0.5])

    def price_once_then_fail(**kwargs):
        try:
            return next(prices)       # the estimate taken before the call
        except StopIteration:
            raise RuntimeError("cannot price this usage") from None

    async def create(**kwargs):
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                               content=[], stop_reason="end_turn")

    monkeypatch.setattr(anthropic_mod, "estimate_cost_usd", price_once_then_fail)
    client._client = cast(Any, SimpleNamespace(messages=SimpleNamespace(create=create)))

    with pytest.raises(RuntimeError, match="cannot price"):
        await client.call(_spec(), _ctx())

    assert _reserved(budget) == (0.0, 0)


@pytest.mark.parametrize(
    ("model", "thinking_tokens", "sent_max_tokens"),
    [
        # Adaptive thinking (4.6 and later) is paid out of max_tokens, which
        # build_request raises above what the agent asked for.
        ("claude-opus-4-7", 16_000, 21_000),
        # A manual budget (before 4.6) sits inside max_tokens: nothing is added.
        ("claude-opus-4-5", 4_000, 8_192),
    ],
)
async def test_anthropic_admission_reserves_the_max_tokens_the_request_sends(
    tmp_cfg, monkeypatch, model, thinking_tokens, sent_max_tokens
) -> None:
    """Admission checked `spec.max_output_tokens`, so a call whose request carried
    more could overshoot the budget it was admitted under."""
    tmp_cfg.secrets.ANTHROPIC_API_KEY = "fake"
    budget = _budget(tmp_cfg)
    admitted: list[tuple[int, float]] = []
    real_admit = budget.admit

    async def spy(agent, *, est_tokens, est_usd):
        admitted.append((est_tokens, est_usd))
        await real_admit(agent, est_tokens=est_tokens, est_usd=est_usd)

    monkeypatch.setattr(budget, "admit", spy)
    sent: dict[str, Any] = {}

    async def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                               content=[], stop_reason="end_turn")

    client = AnthropicClient(tmp_cfg, db=None, budget=budget)
    client._client = cast(Any, SimpleNamespace(messages=SimpleNamespace(create=create)))
    spec = AgentCallSpec(
        route=ModelRoute(agent="metareview", mode="metareview.final", model=model,
                         thinking_tokens=thinking_tokens),
        user_blocks=[CachedBlock("hello")], max_output_tokens=8_192,
    )

    await client.call(spec, _ctx(), est_input_tokens=100)

    assert sent["max_tokens"] == sent_max_tokens
    assert admitted == [(
        100 + sent_max_tokens,
        estimate_cost_usd(model=model, input_tokens=100, output_tokens=sent_max_tokens),
    )]


async def test_the_anthropic_token_budget_leaves_the_cache_out(tmp_cfg) -> None:
    """`[run] budget_tokens` counts uncached input plus output. The API reports cache
    reads and writes beside `input_tokens`, and `budget_usd` prices them instead."""
    tmp_cfg.secrets.ANTHROPIC_API_KEY = "fake"
    budget = _budget(tmp_cfg)

    async def create(**kwargs):
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=10, output_tokens=5,
                cache_read_input_tokens=1_000, cache_creation_input_tokens=2_000,
            ),
            content=[], stop_reason="end_turn",
        )

    client = AnthropicClient(tmp_cfg, db=None, budget=budget)
    client._client = cast(Any, SimpleNamespace(messages=SimpleNamespace(create=create)))

    await client.call(_spec(), _ctx())

    snapshot = budget.snapshot()["_global"]
    assert snapshot["used_tokens"] == 15
    assert snapshot["used_usd"] == pytest.approx(estimate_cost_usd(
        model="anthropic/claude-opus-4-7", input_tokens=10, output_tokens=5,
        cache_read=1_000, cache_write=2_000,
    ))


async def test_an_openai_compatible_token_budget_counts_the_whole_prompt(tmp_cfg) -> None:
    """Those APIs report cached tokens inside `prompt_tokens`, so unlike the three
    backends above, the cached part counts against `budget_tokens` here."""
    budget = _budget(tmp_cfg)
    usage = {
        "prompt_tokens": 1_000, "completion_tokens": 5, "total_tokens": 1_005,
        "prompt_tokens_details": {"cached_tokens": 900},
    }
    client = _openai_client(tmp_cfg, budget, lambda request: http.Response(
        200, json=_completion(json.dumps({"q": "x"}), usage)))

    await client.call(_spec(), _ctx())

    assert budget.snapshot()["_global"]["used_tokens"] == 1_005


async def test_cli_provider_releases_when_the_outcome_cannot_be_priced(
    tmp_cfg, monkeypatch
) -> None:
    tmp_cfg.llm.claude_cli.binary = sys.executable      # any resolvable path will do
    budget = _budget(tmp_cfg)
    provider = ClaudeCliProvider(tmp_cfg, db=None, budget=budget)

    async def malformed_outcome(self, spec, ctx, capture_root):
        return object(), None, None        # no usage attributes at all

    monkeypatch.setattr(ClaudeCliProvider, "_run_with_retry", malformed_outcome)

    with pytest.raises(AttributeError):
        await provider.call(_spec(), _ctx())

    assert _reserved(budget) == (0.0, 0)


async def test_release_returns_exactly_what_admit_took() -> None:
    budget = _budget(Config())
    await budget.admit("generation", est_tokens=1000, est_usd=0.5)
    assert _reserved(budget) == (0.5, 1000)

    await budget.release("generation", est_tokens=1000, est_usd=0.5)

    assert _reserved(budget) == (0.0, 0)
    assert budget.snapshot()["_global"]["used_usd"] == 0.0
