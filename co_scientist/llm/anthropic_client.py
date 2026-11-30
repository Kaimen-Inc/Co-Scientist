"""Thin wrapper around the Anthropic Messages API.

Adds:
- Retry policy (see retry.py).
- Token + USD accounting; settles with TokenBudget after each call.
- Persists a Transcript row + a raw artifact (full messages array) on disk.
- Helpers to build cache_control blocks at the canonical breakpoints.
- Convenience for the standard agent tool-use loop (in tool_loop.py).

The normalized request/response types this client speaks live in `types.py`,
shared with every other backend (OpenAI-compatible and CLI-driven alike). They
are re-exported below because a great deal of code — and most of the test
suite — has imported them from here since before there was anywhere else.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import aiosqlite
from anthropic import AsyncAnthropic

from ..config import Config
from ..ids import transcript_id
from ..models import Transcript
from ..storage.artifacts import write_json
from ..storage.repos import sessions as sessions_repo
from ..storage.repos import transcripts as transcripts_repo
from .budgets import TokenBudget
from .retry import RetryPolicy, with_retry
from .routing import effort_for_thinking_tokens, estimate_cost_usd
from .types import (
    AgentCallSpec,
    AnthropicResponse,
    CachedBlock,
    CallContext,
    rough_token_count,
)

__all__ = [
    "AgentCallSpec",
    "AnthropicClient",
    "AnthropicResponse",
    "CachedBlock",
    "CallContext",
]


class AnthropicClient:
    """Async wrapper. One instance per session is fine."""

    def __init__(
        self,
        cfg: Config,
        *,
        db: aiosqlite.Connection | None,
        budget: TokenBudget,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._budget = budget
        self._retry = retry_policy or RetryPolicy(
            max_attempts_429=cfg.retry.max_attempts_429,
            max_attempts_529=cfg.retry.max_attempts_529,
            max_attempts_5xx=cfg.retry.max_attempts_5xx,
            max_attempts_timeout=cfg.retry.max_attempts_timeout,
            base_ms=cfg.retry.base_ms,
            cap_ms=cfg.retry.cap_ms,
        )
        api_key = cfg.secrets.ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY") or ""
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        # `max_retries=0`: `with_retry` owns retrying. The SDK's own two retries
        # would stack beneath it and make `[retry]` a lie.
        self._client = AsyncAnthropic(api_key=api_key, max_retries=0)

    # ----------------------------- main call ----------------------------- #

    async def call(
        self,
        spec: AgentCallSpec,
        ctx: CallContext,
        *,
        est_input_tokens: int | None = None,
    ) -> AnthropicResponse:
        """Issue one messages.create with cache breakpoints, retries, accounting."""
        request = build_request(spec)

        # Estimate cost upfront and admit. The worst case is what the request may
        # spend: adaptive thinking is paid out of max_tokens, which build_request
        # raises above the answer length the agent asked for.
        est_in = est_input_tokens or _rough_token_count(spec)
        est_out = request["max_tokens"]
        est_cost = estimate_cost_usd(
            model=spec.route.model, input_tokens=est_in, output_tokens=est_out
        )
        await self._budget.admit(
            ctx.agent, est_tokens=est_in + est_out, est_usd=est_cost
        )

        started = datetime.now(UTC)
        t0 = time.monotonic()

        async def _do() -> Any:
            return await self._client.messages.create(**request)

        # Anything that goes wrong before the usage is known must give the
        # reservation back, or it counts against the session for good.
        try:
            resp = await with_retry(_do, policy=self._retry)
            finished = datetime.now(UTC)

            usage = resp.usage
            in_tok = getattr(usage, "input_tokens", 0) or 0
            out_tok = getattr(usage, "output_tokens", 0) or 0
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
            cost_usd = estimate_cost_usd(
                model=spec.route.model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read=cache_read,
                cache_write=cache_write,
            )
        except BaseException:
            await self._budget.release(ctx.agent, est_tokens=est_in + est_out, est_usd=est_cost)
            raise

        await self._budget.settle(
            ctx.agent,
            est_tokens=est_in + est_out,
            est_usd=est_cost,
            actual_input_tokens=in_tok,
            actual_output_tokens=out_tok,
            actual_usd=cost_usd,
        )

        # One-off callers (the eval judge, the safety classifier) pass db=None:
        # there is no session to attach a transcript to. Skip persistence, as the
        # CLI backends do, rather than failing after the call is already paid for.
        if self._db is None:
            return AnthropicResponse(
                raw=resp,
                transcript_id="",
                cost_usd=cost_usd,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read=cache_read,
                cache_write=cache_write,
            )

        # Persist artifact + transcript row
        trn_id = transcript_id()
        artifact = {
            "request": _redact(request),
            "response": _response_to_dict(resp),
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }
        artifact_path = await write_json(
            self._cfg, ctx.session_id, f"transcripts/{ctx.agent}", trn_id, artifact
        )

        t = Transcript(
            id=trn_id,
            session_id=ctx.session_id,
            task_id=ctx.task_id,
            agent=ctx.agent,
            action=ctx.action,
            model=spec.route.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read=cache_read,
            cache_write=cache_write,
            cost_usd=cost_usd,
            started_at=started,
            finished_at=finished,
            artifact_path=artifact_path,
        )
        await transcripts_repo.insert(self._db, t)
        await sessions_repo.add_usage(self._db, ctx.session_id, in_tok + out_tok, cost_usd)

        return AnthropicResponse(
            raw=resp,
            transcript_id=trn_id,
            cost_usd=cost_usd,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read=cache_read,
            cache_write=cache_write,
        )


# --------------------------------------------------------------------------- #
# request building
#
# What a model accepts changes with nearly every release, so the rules below key
# on the model's version instead of a list of ids. The set of models that still
# take a manual thinking budget is closed (everything before 4.6); the set that
# does not keeps growing, and an id we cannot parse is treated as a new one.

_CLAUDE_ID = re.compile(
    r"claude-(?:"
    r"(?P<family>opus|sonnet|haiku|fable|mythos)-(?P<major>\d+)(?:[-.](?P<minor>\d{1,2})(?!\d))?"
    r"|(?P<old_major>\d+)(?:[-.](?P<old_minor>\d{1,2})(?!\d))?-(?P<old_family>opus|sonnet|haiku)"
    r")"
)

# A manual thinking budget must be at least this, and the answer needs room too.
_MIN_THINKING_BUDGET = 1024

# The SDK refuses non-streaming requests whose max_tokens implies more than ten
# minutes of generation (21,333 tokens). Headroom for thinking stops short of it.
_MAX_NONSTREAMING_TOKENS = 21_000


def claude_version(model: str) -> tuple[str, int, int] | None:
    """`(family, major, minor)` of a Claude model id, or None if it is not one.

    A vendor prefix ("anthropic/") is ignored and a dated suffix
    ("-20250514") is not mistaken for a minor version. Both the current
    spelling ("claude-opus-4-7") and the old one ("claude-3-7-sonnet-...")
    are understood.
    """
    m = _CLAUDE_ID.search(model.lower())
    if m is None:
        return None
    if m["family"]:
        return m["family"], int(m["major"]), int(m["minor"] or 0)
    return m["old_family"], int(m["old_major"]), int(m["old_minor"] or 0)


def _uses_manual_thinking(model: str) -> bool:
    """Only models before 4.6 take `budget_tokens`; 4.7 and later reject it."""
    version = claude_version(model)
    return version is not None and version[1:] < (4, 6)


def _supports_xhigh(model: str) -> bool:
    """`xhigh` effort arrived with 4.7; 4.6 accepts low, medium, high and max."""
    version = claude_version(model)
    return version is None or version[1:] >= (4, 7)


def _rejects_forced_tool_choice(model: str) -> bool:
    """Whether `tool_choice` of type "tool" or "any" returns a 400.

    Fable and Mythos stopped accepting it at 5.1, Opus and Sonnet at 5.5.
    """
    version = claude_version(model)
    if version is None:
        return False
    family, major, minor = version
    if family in ("fable", "mythos"):
        return (major, minor) >= (5, 1)
    if family in ("opus", "sonnet"):
        return (major, minor) >= (5, 5)
    return False


def _allows_thinking(tool_choice: dict[str, Any] | None) -> bool:
    """Thinking only combines with an unset, `auto` or `none` tool choice."""
    return tool_choice is None or tool_choice.get("type") in ("auto", "none")


def _forced_tool_instruction(tool_choice: dict[str, Any]) -> str:
    name = tool_choice.get("name")
    target = f"the `{name}` tool" if name else "one of the provided tools"
    return (
        f"You must finish by calling {target}. "
        "Prose alone does not count as an answer."
    )


def build_request(spec: AgentCallSpec) -> dict[str, Any]:
    """The `messages.create` payload for `spec`, shaped to what its model accepts."""
    model = spec.route.model
    system = _build_blocks(spec.system_blocks)
    messages: list[dict[str, Any]] = []
    first_user = _build_blocks(spec.user_blocks)
    if first_user:
        messages.append({"role": "user", "content": first_user})
    messages.extend(spec.extra_messages)

    tool_choice = spec.tool_choice
    if (
        tool_choice is not None
        and tool_choice.get("type") in ("tool", "any")
        and _rejects_forced_tool_choice(model)
    ):
        # The newest models only accept `auto`. Steer from the prompt instead,
        # which also lets thinking stay on. Only the type changes, and the tool's
        # name goes: `disable_parallel_tool_use` and any other option stay.
        system.append({"type": "text", "text": _forced_tool_instruction(tool_choice)})
        tool_choice = {k: v for k, v in tool_choice.items() if k != "name"}
        tool_choice["type"] = "auto"

    request: dict[str, Any] = {
        "model": model,
        "max_tokens": spec.max_output_tokens,
        "messages": messages,
    }
    if system:
        request["system"] = system
    if spec.tools:
        request["tools"] = spec.tools
    if tool_choice is not None:
        request["tool_choice"] = tool_choice
    if spec.stop_sequences:
        request["stop_sequences"] = spec.stop_sequences
    # Extended thinking cannot be combined with a forced tool choice, so a
    # forced call runs without it; tool-use loops on `auto` keep thinking.
    if spec.route.thinking_tokens > 0 and _allows_thinking(tool_choice):
        _enable_thinking(request, spec.route.thinking_tokens)
    return request


def _enable_thinking(request: dict[str, Any], thinking_tokens: int) -> None:
    """Add the thinking fields the request's model understands."""
    model = request["model"]
    answer_tokens = request["max_tokens"]

    if _uses_manual_thinking(model):
        # The budget has to sit inside max_tokens, which the agents size for
        # the visible answer alone. Shrink the budget rather than the answer.
        budget = min(thinking_tokens, answer_tokens - _MIN_THINKING_BUDGET)
        if budget >= _MIN_THINKING_BUDGET:
            request["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return

    effort = effort_for_thinking_tokens(thinking_tokens)
    if effort == "xhigh" and not _supports_xhigh(model):
        effort = "high"
    request["thinking"] = {"type": "adaptive"}
    # `extra_body` so an older SDK that predates `output_config` still sends it.
    request["extra_body"] = {"output_config": {"effort": effort}}
    # Adaptive thinking is paid out of max_tokens too; make room for it.
    request["max_tokens"] = max(
        answer_tokens, min(answer_tokens + thinking_tokens, _MAX_NONSTREAMING_TOKENS)
    )


# --------------------------------------------------------------------------- #
# helpers


def _build_blocks(blocks: Iterable[CachedBlock]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b in blocks:
        block: dict[str, Any] = {"type": "text", "text": b.text}
        if b.cache:
            block["cache_control"] = {"type": "ephemeral"}
        out.append(block)
    return out


# Shared with every other backend; the private alias is what this module and
# openai_client.py have always called.
_rough_token_count = rough_token_count


def _redact(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip nothing for now; placeholder for future PII / secret redaction."""
    return payload


def _response_to_dict(resp: Any) -> dict[str, Any]:
    """Convert anthropic.types.Message → JSON-serializable dict."""
    try:
        return resp.model_dump()
    except Exception:
        return {"_unparseable": str(resp)}
