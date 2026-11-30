"""API clients called with no database: the eval judge and the safety classifier.

`get_provider(cfg, db=None, ...)` is the one-off path. A one-off caller has no
session row to hang a transcript on, so the CLI backends skip persistence. The
API clients used to insert a transcript unconditionally *after* the paid call, so
every one-off call was paid for and then raised
`'NoneType' object has no attribute 'execute'`, which the callers swallow.

Every test here drives the real client with the SDK class swapped for a fake whose
one network method is an `AsyncMock` answering with an SDK-shaped reply: no
network, no key leaves the process. The replies are plain `SimpleNamespace`
objects rather than a mocked HTTP layer. What is under test is the client's own
code after the call returns, and the SDKs change their HTTP client between
releases (the newest Anthropic SDK refuses an injected `httpx.AsyncClient`).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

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

CTX = CallContext(session_id="eval", task_id=None, agent="judge", action="RubricScore")


def _spec(model: str) -> AgentCallSpec:
    return AgentCallSpec(
        route=ModelRoute(agent="judge", mode="", model=model),
        system_blocks=[CachedBlock("be calibrated")],
        user_blocks=[CachedBlock("score this")],
        max_output_tokens=256,
    )


def _openai_completion(
    message: SimpleNamespace, finish_reason: str, prompt_tokens: int, completion_tokens: int
) -> SimpleNamespace:
    return SimpleNamespace(
        id="x",
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def _openai_text_reply() -> SimpleNamespace:
    return _openai_completion(SimpleNamespace(content="ok", tool_calls=None), "stop", 100, 20)


def _openai_tool_reply(tool: str, args: dict[str, Any]) -> SimpleNamespace:
    call = SimpleNamespace(
        id="c1", type="function",
        function=SimpleNamespace(name=tool, arguments=json.dumps(args)),
    )
    message = SimpleNamespace(content=None, tool_calls=[call])
    return _openai_completion(message, "tool_calls", 300, 80)


def _anthropic_message(
    content: list[SimpleNamespace], stop_reason: str, input_tokens: int, output_tokens: int
) -> SimpleNamespace:
    return SimpleNamespace(
        id="msg_1", content=content, stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=input_tokens, output_tokens=output_tokens,
            cache_read_input_tokens=0, cache_creation_input_tokens=0,
        ),
    )


def _anthropic_text_reply() -> SimpleNamespace:
    return _anthropic_message([SimpleNamespace(type="text", text="ok")], "end_turn", 100, 20)


def _anthropic_tool_reply(tool: str, args: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="toolu_1", name=tool, input=args)
    return _anthropic_message([block], "tool_use", 300, 80)


def _serve_openai(monkeypatch: pytest.MonkeyPatch, reply: SimpleNamespace) -> AsyncMock:
    """Make every AsyncOpenAI the client builds answer with `reply`. Returns its `create`."""
    create = AsyncMock(return_value=reply)
    sdk = MagicMock()
    sdk.chat.completions.create = create
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: sdk)
    return create


def _serve_anthropic(monkeypatch: pytest.MonkeyPatch, reply: SimpleNamespace) -> AsyncMock:
    create = AsyncMock(return_value=reply)
    sdk = MagicMock()
    sdk.messages.create = create
    monkeypatch.setattr("co_scientist.llm.anthropic_client.AsyncAnthropic", lambda **kwargs: sdk)
    return create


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
    _serve_openai(monkeypatch, _openai_text_reply())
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
    _serve_anthropic(monkeypatch, _anthropic_text_reply())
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
    create = _serve_openai(monkeypatch, _openai_text_reply())
    budget = TokenBudget(cfg=cfg, budget_tokens=100_000, budget_usd=10.0)

    client = get_provider(cfg, db=None, budget=budget)
    resp = await client.call(_spec(cfg.models.judge), CTX)

    assert resp.raw.content[0].text == "ok"
    assert create.await_count == 1              # one paid call, not retried after the crash


# --------------------------------------------------------------------------- #
# The judge and the classifier end to end: a forced tool call over a real API client.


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
