"""What the Anthropic client sends, per model generation.

The Messages API changes what it accepts with nearly every model release:
`budget_tokens` is rejected from Opus 4.7 on, forced tool choice from Opus and
Sonnet 5.5 on. These tests pin the request shape for each generation so a new
release shows up as a failing case here rather than as a 400 mid-session.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import pytest
from anthropic import AsyncAnthropic

from co_scientist.llm.anthropic_client import (
    AgentCallSpec,
    CachedBlock,
    build_request,
    claude_version,
)
from co_scientist.llm.routing import ModelRoute, effort_for_thinking_tokens
from co_scientist.tests.fakes.sdk_http import sdk_http

RECORD = {"name": "record_hypothesis", "description": "d", "input_schema": {"type": "object"}}


def _spec(
    model: str,
    *,
    thinking: int = 0,
    tool_choice: dict[str, Any] | None = None,
    max_out: int = 4096,
) -> AgentCallSpec:
    return AgentCallSpec(
        route=ModelRoute(agent="generation", mode="literature", model=model, thinking_tokens=thinking),
        system_blocks=[CachedBlock("system text", cache=True)],
        user_blocks=[CachedBlock("user text")],
        tools=[RECORD],
        tool_choice=tool_choice,
        max_output_tokens=max_out,
    )


# Models that take `thinking: {"type": "adaptive"}` and reject a manual budget.
ADAPTIVE_MODELS = [
    "claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-8",
    "claude-opus-5", "claude-sonnet-5", "claude-opus-5-5", "claude-sonnet-5-5",
    "claude-haiku-5-5", "claude-fable-5", "claude-fable-5-2", "claude-mythos-5-2",
    "anthropic/claude-opus-4-7",
]
# Models before 4.6, which only know the manual budget.
MANUAL_MODELS = [
    "claude-haiku-4-5-20251001", "claude-haiku-4-5", "claude-sonnet-4-5-20250929",
    "claude-opus-4-5", "claude-opus-4-1-20250805", "claude-opus-4-20250514",
    "claude-3-7-sonnet-20250219",
]
# Models whose API returns a 400 for tool_choice of type "tool" or "any".
NO_FORCED_TOOL_CHOICE = [
    "claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2",
    "claude-mythos-5-2", "anthropic/claude-opus-5-5",
]
FORCED_TOOL_CHOICE_OK = [
    "claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5",
    "claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5", "claude-fable-5",
]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-4-7", ("opus", 4, 7)),
        ("claude-sonnet-4-6", ("sonnet", 4, 6)),
        ("claude-opus-5", ("opus", 5, 0)),
        ("claude-fable-5-2", ("fable", 5, 2)),
        ("claude-opus-4-20250514", ("opus", 4, 0)),          # a date is not a minor version
        ("claude-opus-4-1-20250805", ("opus", 4, 1)),
        ("claude-haiku-4-5-20251001", ("haiku", 4, 5)),
        ("claude-3-7-sonnet-20250219", ("sonnet", 3, 7)),     # the pre-4 spelling
        ("claude-3-opus-20240229", ("opus", 3, 0)),
        ("anthropic/claude-haiku-4.5", ("haiku", 4, 5)),      # OpenRouter style
        ("CLAUDE-OPUS-4-7", ("opus", 4, 7)),
    ],
)
def test_claude_version_parses_every_naming_style(model: str, expected: tuple[str, int, int]) -> None:
    assert claude_version(model) == expected


@pytest.mark.parametrize("model", ["gpt-5", "gemini-3-pro", "opus", "claude-mythos-preview", ""])
def test_claude_version_is_none_for_ids_it_cannot_place(model: str) -> None:
    assert claude_version(model) is None


# --------------------------------------------------------------------------- #
# thinking


@pytest.mark.parametrize("model", ADAPTIVE_MODELS)
def test_current_models_get_adaptive_thinking_and_never_a_budget(model: str) -> None:
    req = build_request(_spec(model, thinking=4000, tool_choice={"type": "auto"}))

    assert req["thinking"] == {"type": "adaptive"}
    assert req["extra_body"] == {"output_config": {"effort": "medium"}}
    assert "budget_tokens" not in json.dumps(req)


def test_an_unrecognised_model_id_is_treated_as_a_new_model() -> None:
    req = build_request(_spec("some-future-model", thinking=4000))

    assert req["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize(
    ("model", "thinking", "effort"),
    [
        ("claude-opus-4-7", 4000, "medium"),
        ("claude-opus-4-7", 8000, "high"),
        ("claude-opus-4-7", 12000, "xhigh"),
        ("claude-opus-4-7", 20000, "max"),
        ("claude-opus-4-6", 12000, "high"),    # 4.6 has no xhigh
        ("claude-sonnet-4-6", 12000, "high"),
        ("claude-opus-4-6", 20000, "max"),
    ],
)
def test_budget_maps_onto_an_effort_level_the_model_accepts(model: str, thinking: int, effort: str) -> None:
    req = build_request(_spec(model, thinking=thinking))

    assert req["extra_body"]["output_config"]["effort"] == effort


def test_the_effort_scale_is_shared_with_the_cli_backends() -> None:
    assert effort_for_thinking_tokens(4000) == "medium"
    assert effort_for_thinking_tokens(16_000) == "xhigh"
    assert effort_for_thinking_tokens(16_001) == "max"
    # Codex's scale stops at xhigh.
    assert effort_for_thinking_tokens(16_001, top="xhigh") == "xhigh"


def test_adaptive_thinking_gets_room_beyond_the_answer_size() -> None:
    req = build_request(_spec("claude-opus-4-7", thinking=6000, max_out=4096))

    assert req["max_tokens"] == 4096 + 6000


def test_headroom_stops_short_of_the_sdk_non_streaming_limit() -> None:
    req = build_request(_spec("claude-opus-4-7", thinking=16000, max_out=8192))

    assert req["max_tokens"] == 21_000


def test_headroom_never_shrinks_what_the_agent_asked_for() -> None:
    req = build_request(_spec("claude-opus-4-7", thinking=4000, max_out=30_000))

    assert req["max_tokens"] == 30_000


@pytest.mark.parametrize("model", MANUAL_MODELS)
def test_models_before_4_6_keep_the_manual_budget(model: str) -> None:
    req = build_request(_spec(model, thinking=4000, max_out=8192))

    assert req["thinking"] == {"type": "enabled", "budget_tokens": 4000}
    assert req["max_tokens"] == 8192
    assert "extra_body" not in req


@pytest.mark.parametrize(
    ("max_out", "thinking", "budget"),
    [
        (4096, 12000, 3072),   # the Reflection call: budget must leave 1024 for the answer
        (8192, 16000, 7168),   # the final meta-review
        (8192, 8000, 7168),
        (8192, 4000, 4000),    # already fits: untouched
    ],
)
def test_a_manual_budget_is_clamped_to_fit_inside_max_tokens(max_out: int, thinking: int, budget: int) -> None:
    req = build_request(_spec("claude-haiku-4-5", thinking=thinking, max_out=max_out))

    assert req["thinking"]["budget_tokens"] == budget
    assert req["thinking"]["budget_tokens"] < req["max_tokens"]


def test_no_thinking_when_a_manual_budget_cannot_fit() -> None:
    req = build_request(_spec("claude-haiku-4-5", thinking=4000, max_out=1500))

    assert "thinking" not in req


@pytest.mark.parametrize("model", [*ADAPTIVE_MODELS, *MANUAL_MODELS])
def test_zero_thinking_budget_sends_no_thinking_fields(model: str) -> None:
    req = build_request(_spec(model, thinking=0))

    assert "thinking" not in req
    assert "extra_body" not in req
    assert req["max_tokens"] == 4096


# --------------------------------------------------------------------------- #
# tool choice


@pytest.mark.parametrize("model", FORCED_TOOL_CHOICE_OK)
def test_forced_tool_choice_is_kept_where_the_model_accepts_it(model: str) -> None:
    forced = {"type": "tool", "name": "record_hypothesis"}
    req = build_request(_spec(model, thinking=4000, tool_choice=forced))

    assert req["tool_choice"] == forced
    # Thinking cannot be combined with a forced tool.
    assert "thinking" not in req
    assert len(req["system"]) == 1


@pytest.mark.parametrize("model", NO_FORCED_TOOL_CHOICE)
def test_forced_tool_choice_becomes_auto_plus_an_instruction(model: str) -> None:
    req = build_request(
        _spec(model, thinking=4000, tool_choice={"type": "tool", "name": "record_hypothesis"})
    )

    assert req["tool_choice"] == {"type": "auto"}
    # The cached system block is untouched and the instruction follows it.
    assert req["system"][0] == {"type": "text", "text": "system text", "cache_control": {"type": "ephemeral"}}
    assert "`record_hypothesis`" in req["system"][-1]["text"]
    assert "cache_control" not in req["system"][-1]
    # `auto` lets thinking stay on.
    assert req["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize("forced", [{"type": "tool", "name": "record_hypothesis"}, {"type": "any"}])
def test_the_other_keys_of_a_forced_tool_choice_survive_the_rewrite(forced: dict[str, str]) -> None:
    """`disable_parallel_tool_use` is what keeps a one-shot judge to one tool call."""
    req = build_request(
        _spec("claude-opus-5-5", tool_choice={**forced, "disable_parallel_tool_use": True})
    )

    assert req["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}


def test_an_any_tool_choice_gets_a_generic_instruction() -> None:
    req = build_request(_spec("claude-opus-5-5", tool_choice={"type": "any"}))

    assert req["tool_choice"] == {"type": "auto"}
    assert "one of the provided tools" in req["system"][-1]["text"]


@pytest.mark.parametrize("model", [*FORCED_TOOL_CHOICE_OK, *NO_FORCED_TOOL_CHOICE])
@pytest.mark.parametrize("choice", [{"type": "auto"}, {"type": "none"}])
def test_auto_and_none_pass_through_unchanged(model: str, choice: dict[str, str]) -> None:
    req = build_request(_spec(model, tool_choice=choice))

    assert req["tool_choice"] == choice
    assert len(req["system"]) == 1


# --------------------------------------------------------------------------- #
# shape


def test_optional_fields_are_left_out_when_unset() -> None:
    spec = AgentCallSpec(
        route=ModelRoute(agent="a", mode="m", model="claude-opus-4-7"),
        user_blocks=[CachedBlock("hi")],
    )

    assert build_request(spec) == {
        "model": "claude-opus-4-7",
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }


def test_extra_messages_follow_the_user_turn() -> None:
    spec = _spec("claude-opus-4-7")
    spec.extra_messages = [{"role": "assistant", "content": [{"type": "text", "text": "prior"}]}]

    roles = [m["role"] for m in build_request(spec)["messages"]]

    assert roles == ["user", "assistant"]


# --------------------------------------------------------------------------- #
# the wire format, through the real SDK


async def test_the_sdk_puts_adaptive_thinking_and_effort_on_the_wire() -> None:
    """The kwargs must survive `messages.create`: an older or stricter SDK would
    raise on an unknown argument, and the API wants `output_config` top-level."""
    seen: dict[str, Any] = {}
    http = sdk_http(anthropic)

    def handler(request: Any) -> Any:
        seen["body"] = json.loads(request.content)
        return http.Response(
            200,
            json={
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-4-7",
                "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncAnthropic(
        api_key="test-key",
        http_client=http.AsyncClient(transport=http.MockTransport(handler)),
    )
    spec = _spec("claude-opus-4-7", thinking=8000, tool_choice={"type": "auto"}, max_out=4096)

    await client.messages.create(**build_request(spec))

    body = seen["body"]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    assert body["max_tokens"] == 4096 + 8000
    assert "budget_tokens" not in json.dumps(body)
    assert "extra_body" not in body
