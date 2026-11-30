"""A stub `LLMProvider` that answers a forced tool call the way each backend family does.

An API backend (Anthropic, OpenAI, every OpenAI-compatible preset) reports the
call as a `tool_use` block in the response and sets no `capture`. A CLI backend
runs its own loop: its MCP server records the call, `capture.records` carries
it, and `build_message` mirrors it into a `tool_use` block as well. A caller
that reads only one of those two places works for one family and silently
fails for the other.
"""

from __future__ import annotations

from typing import Any

from co_scientist.llm.types import (
    CaptureBundle,
    LLMResponse,
    SynthMessage,
    TextBlock,
    ToolUseBlock,
)

STYLES = ("api", "cli", "cli_capture_only")
"""`cli` is what a CLI backend really returns; `cli_capture_only` pins that the
captured records alone are enough, so the CLI path cannot regress to needing
the mirrored block."""


class StubProvider:
    def __init__(self, style: str, tool: str, payload: dict[str, Any]) -> None:
        self._style = style
        self._tool = tool
        self._payload = payload

    async def call(self, spec: Any, ctx: Any, **kwargs: Any) -> LLMResponse:
        block = ToolUseBlock(name=self._tool, input=self._payload, id="call_1")
        capture: CaptureBundle | None = None
        if self._style == "api":
            raw = SynthMessage(content=[block], stop_reason="tool_use")
        else:
            capture = CaptureBundle(records=[(self._tool, self._payload)])
            mirrored = [block] if self._style == "cli" else []
            raw = SynthMessage(content=[TextBlock(text="recorded"), *mirrored])
        return LLMResponse(
            raw=raw, transcript_id="", cost_usd=0.0, input_tokens=1, output_tokens=1,
            cache_read=0, cache_write=0, capture=capture,
        )


class FailsOnFirstCall(StubProvider):
    """Raises on the first call, as a backend does on a 503, then answers like `StubProvider`."""

    def __init__(self, style: str, tool: str, payload: dict[str, Any]) -> None:
        super().__init__(style, tool, payload)
        self.calls = 0

    async def call(self, spec: Any, ctx: Any, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("503 overloaded")
        return await super().call(spec, ctx, **kwargs)
