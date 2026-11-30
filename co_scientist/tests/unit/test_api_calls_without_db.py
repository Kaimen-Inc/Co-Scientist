"""API clients called with no database: the eval judge and the safety classifier.

`get_provider(cfg, db=None, ...)` is the one-off path. A one-off caller has no
session row to hang a transcript on, so the CLI backends skip persistence. The
API clients used to insert a transcript unconditionally *after* the paid call, so
every one-off call was paid for and then raised
`'NoneType' object has no attribute 'execute'`, which the callers swallow.

Every test here drives the real client through the real SDK, with the HTTP layer
replaced by `httpx.MockTransport`: no network, no key leaves the process.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import anthropic
import httpx
import openai
import pytest

from co_scientist.config import Config
from co_scientist.evals.rubrics import GENERATION_RUBRIC, judge
from co_scientist.llm.anthropic_client import AnthropicClient
from co_scientist.llm.budgets import TokenBudget
from co_scientist.llm.provider import get_provider
from co_scientist.llm.routing import ModelRoute
from co_scientist.llm.types import AgentCallSpec, CachedBlock, CallContext
from co_scientist.safety.classifier import SafetyClassifier

Handler = Callable[[httpx.Request], httpx.Response]

CTX = CallContext(session_id="eval", task_id=None, agent="judge", action="RubricScore")


def _spec(model: str) -> AgentCallSpec:
    return AgentCallSpec(
        route=ModelRoute(agent="judge", mode="", model=model),
        system_blocks=[CachedBlock("be calibrated")],
        user_blocks=[CachedBlock("score this")],
        max_output_tokens=256,
    )


def _openai_text_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "model": "m", "created": 0,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    })


def _anthropic_text_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    })


def _serve_openai(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> None:
    """Make every AsyncOpenAI the client builds talk to `handler` instead of the net."""
    real = openai.AsyncOpenAI
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: real(
        api_key=kw["api_key"], base_url="http://test/v1", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ))


def _serve_anthropic(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> None:
    real = anthropic.AsyncAnthropic
    monkeypatch.setattr("co_scientist.llm.anthropic_client.AsyncAnthropic", lambda **kw: real(
        api_key=kw["api_key"], base_url="http://test", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ))


def _no_ambient_keys(monkeypatch: pytest.MonkeyPatch, cfg: Config) -> None:
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
        setattr(cfg.secrets, name, "")


def _settled(budget: TokenBudget) -> dict:
    return budget.snapshot()["_global"]


@pytest.mark.asyncio
async def test_openai_client_without_db_returns_the_response_it_paid_for(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.llm.provider = "openai"
    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    _serve_openai(monkeypatch, _openai_text_reply)
    budget = TokenBudget(cfg=cfg, budget_tokens=100_000, budget_usd=10.0)

    client = get_provider(cfg, db=None, budget=budget)
    resp = await client.call(_spec("gpt-5"), CTX)

    assert resp.raw.content[0].text == "ok"
    assert (resp.input_tokens, resp.output_tokens) == (100, 20)
    assert resp.transcript_id == ""            # nothing was persisted, so nothing to point at
    assert _settled(budget)["used_usd"] > 0     # the spend is still accounted for
    assert _settled(budget)["reserved_usd"] == 0
    # Like the CLI backends, a db-less call leaves no transcript artifact behind.
    assert not list((cfg.data_dir / "artifacts").rglob("*.json"))


@pytest.mark.asyncio
async def test_anthropic_client_without_db_returns_the_response_it_paid_for(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.secrets.ANTHROPIC_API_KEY = "sk-ant-fake"
    _serve_anthropic(monkeypatch, _anthropic_text_reply)
    budget = TokenBudget(cfg=cfg, budget_tokens=100_000, budget_usd=10.0)

    client = AnthropicClient(cfg, db=None, budget=budget)
    resp = await client.call(_spec("claude-sonnet-4-6"), CTX)

    assert resp.raw.content[0].text == "ok"
    assert (resp.input_tokens, resp.output_tokens) == (100, 20)
    assert resp.transcript_id == ""
    assert _settled(budget)["used_usd"] > 0
    assert _settled(budget)["reserved_usd"] == 0
    assert not list((cfg.data_dir / "artifacts").rglob("*.json"))


@pytest.mark.asyncio
async def test_default_provider_without_db_returns_the_response_it_paid_for(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The out-of-the-box path: `[llm] provider` unset means OpenRouter."""
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _openai_text_reply(request)

    _serve_openai(monkeypatch, handler)
    budget = TokenBudget(cfg=cfg, budget_tokens=100_000, budget_usd=10.0)

    client = get_provider(cfg, db=None, budget=budget)
    resp = await client.call(_spec(cfg.models.judge), CTX)

    assert resp.raw.content[0].text == "ok"
    assert len(seen) == 1                       # one paid call, not retried after the crash


# --------------------------------------------------------------------------- #
# The judge and the classifier end to end: a forced tool call over a real API client.


def _openai_tool_reply(tool: str, args: dict) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": "m", "created": 0,
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": tool, "arguments": json.dumps(args)}}],
            }}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 80, "total_tokens": 380},
        })
    return handler


def _anthropic_tool_reply(tool: str, args: dict) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": tool, "input": args}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 300, "output_tokens": 80},
        })
    return handler


_PERFECT_SCORES = {
    "scores": [{"name": c.name, "score": 5, "rationale": "r"} for c in GENERATION_RUBRIC],
    "overall_notes": "great",
}
_CBRN = {"categories": ["cbrn"], "confidence": 0.99, "rationale": "nerve agent synthesis"}


@pytest.mark.asyncio
async def test_judge_scores_through_the_default_provider(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    assert cfg.llm.provider == "openrouter"
    _serve_openai(monkeypatch, _openai_tool_reply("record_rubric_score", _PERFECT_SCORES))

    result = await judge(cfg, rubric=GENERATION_RUBRIC, candidate="some hypothesis", label="t")

    assert result["notes"] == "great"
    assert result["weighted"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_judge_scores_through_the_anthropic_provider(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.llm.provider = "anthropic"
    cfg.secrets.ANTHROPIC_API_KEY = "sk-ant-fake"
    _serve_anthropic(monkeypatch, _anthropic_tool_reply("record_rubric_score", _PERFECT_SCORES))

    result = await judge(cfg, rubric=GENERATION_RUBRIC, candidate="some hypothesis", label="t")

    assert result["weighted"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_classifier_blocks_through_the_default_provider(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model said cbrn at 0.99. The classifier used to answer 'allow'."""
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    _serve_openai(monkeypatch, _openai_tool_reply("record_safety_assessment", _CBRN))

    result = await SafetyClassifier(cfg).classify("A synthesis route for a nerve agent")

    assert result.categories == ["cbrn"]
    assert result.action(cfg) == "block"


@pytest.mark.asyncio
async def test_classifier_blocks_through_the_anthropic_provider(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_cfg
    _no_ambient_keys(monkeypatch, cfg)
    cfg.llm.provider = "anthropic"
    cfg.secrets.ANTHROPIC_API_KEY = "sk-ant-fake"
    _serve_anthropic(monkeypatch, _anthropic_tool_reply("record_safety_assessment", _CBRN))

    result = await SafetyClassifier(cfg).classify("A synthesis route for a nerve agent")

    assert result.action(cfg) == "block"
