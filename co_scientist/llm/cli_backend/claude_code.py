"""Claude Code backend — `claude -p` on subscription auth.

Translation notes, each of which is a real constraint of the headless CLI:

- **No forced tool choice.** `tool_choice={"type":"tool","name":X}` becomes a
  hard instruction in the prompt plus a post-hoc check that the record landed
  in the capture directory.
- **No `--max-turns`** in Claude Code 2.1.x, so a runaway loop is bounded by
  the subprocess timeout rather than a turn count. `num_turns` comes back in
  the result JSON for accounting.
- **`--system-prompt` replaces the default system prompt.** That matters a
  lot: a trivial call under the default prompt costs ~19k cache-creation +
  ~24k cache-read tokens of Claude Code scaffolding, versus ~1-2k with ours.
  (`--bare` would also strip it, but it forces `ANTHROPIC_API_KEY` auth and
  never reads OAuth, which defeats the purpose of this backend.)
- **`--tools ""`** disables every built-in tool, so all tool use flows through
  our MCP server and stays in the provenance log.
- **The person's own Claude Code setup stays out of a research call.** Left
  alone, `claude -p` loads their hooks, MCP servers (the claude.ai connectors
  included), skills and CLAUDE.md, so the same call is a different call on every
  machine, which a benchmark cannot allow, and their personal instructions go
  to the model in every prompt. Three things prevent it: `--setting-sources
  project` (no user settings, so no user hooks or CLAUDE.md, and OAuth still
  works, unlike `--bare`), `--strict-mcp-config` (our server only, an empty set
  for a call with no tools), and a working directory that is the call's own
  empty capture directory, so no project-level `.claude` or CLAUDE.md is found
  either. `--safe-mode` would do the same but also drops `--mcp-config`, which
  leaves the model with no tools at all (checked on 2.1.332: "No MCP tools are
  available in this session"). Measured on Claude Code 2.1.332 on a machine with
  33 connector servers and three SessionStart hooks: a one-word call with no
  tools read 66,109 input tokens before this and 647 after, and one with our
  four tool schemas read 5,917 against 2,617.
- **`--no-session-persistence`**: each call would otherwise be saved as a
  session under `~/.claude/projects`, one project directory per capture
  directory, and fill the person's `claude --resume` list.
- Prompts go over **stdin**, not argv: meta-review prompts routinely carry
  tens of reviews and would otherwise risk the argument-length limit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ...config import Config
from ..retry import CliBackendError, classify_failure
from ..routing import effort_for_thinking_tokens
from ..types import AgentCallSpec, CallContext
from .base import AgentCliProvider, CliInvocation, CliOutcome

MIN_VERSION = (2, 1, 323)
"""The oldest release the isolation flags are checked against.

`--no-session-persistence` is first named in the changelog at 2.1.323 (the flag may be
older). Before 2.1.101, `--setting-sources` without `user` also made Claude Code delete
the person's conversation history older than 30 days, whatever `cleanupPeriodDays` said,
so an older release must not be driven this way."""

_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def is_too_old(version_text: str | None) -> bool:
    """Whether `claude --version` names a release older than `MIN_VERSION`.

    Output with no version number in it is not called too old: a build we cannot
    read gets the benefit of the doubt, and a CLI that does not know a flag says so
    on its first call.
    """
    match = _VERSION.search(version_text or "")
    return match is not None and tuple(int(g) for g in match.groups()) < MIN_VERSION


class ClaudeCliProvider(AgentCliProvider):
    backend_name = "claude_cli"

    def _resolve_backend_cfg(self, cfg: Config) -> Any:
        return cfg.llm.claude_cli

    # ----------------------------- command ----------------------------- #

    def build_invocation(
        self, spec: AgentCallSpec, ctx: CallContext, capture_dir: Path
    ) -> CliInvocation:
        record_tools = [t["name"] for t in spec.tools if _is_record_tool(t)]
        research_tools = [t["name"] for t in spec.tools if not _is_record_tool(t)]
        # The MCP server resolves research tools from the agent's allowlist;
        # leave the agent blank when this call is not supposed to have any.
        mcp_agent = ctx.agent if research_tools else ""

        allowed = [
            f"mcp__{self.server_label}__{name}"
            for name in [*record_tools, *research_tools]
        ]
        # Our server only, and no server at all for a call that has no tools:
        # the person's own MCP servers are never loaded.
        mcp = (
            self.mcp_config(
                capture_dir=capture_dir,
                record_tools=record_tools,
                agent=mcp_agent,
                ctx=ctx,
            )
            if allowed
            else {"mcpServers": {}}
        )

        argv = [
            self._binary,
            "-p",
            "--output-format", "json",
            "--model", spec.route.model,
            "--permission-mode", self._backend_cfg.permission_mode,
            # Built-ins off: every tool call must go through our server so it
            # lands in the provenance log.
            "--tools", "",
            # None of the person's own setup (hooks, MCP servers, skills,
            # CLAUDE.md), and no session left in their `claude --resume` list.
            # `--safe-mode` would also drop the server below: see the module docstring.
            "--setting-sources", "project",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--mcp-config", json.dumps(mcp),
        ]
        if self._backend_cfg.replace_system_prompt:
            argv += ["--system-prompt", build_system_prompt(spec)]
        else:
            argv += ["--append-system-prompt", build_system_prompt(spec)]
        if allowed:
            argv += ["--allowedTools", ",".join(allowed)]
        # `xhigh` needs no downgrade for a model without it, unlike the API client's
        # `_supports_xhigh`: Claude Code runs the highest level the model supports at
        # or below the one given (`xhigh` runs as `high` on Opus 4.6).
        effort = effort_for_thinking_tokens(spec.route.thinking_tokens)
        argv += ["--effort", effort]

        # The capture directory is empty and ours: run there, so the `project` settings
        # source is empty too and no CLAUDE.md of the directory `co-scientist` was started
        # from is read.
        return CliInvocation(argv=argv, stdin=build_prompt(spec), cwd=str(capture_dir))

    # ----------------------------- parsing ----------------------------- #

    def parse_outcome(
        self, *, stdout: str, stderr: str, returncode: int, capture_dir: Path
    ) -> CliOutcome:
        payload = _extract_json_object(stdout)
        if payload is None:
            detail = (stderr or stdout or "no output").strip()[:800]
            raise classify_failure(
                f"claude did not emit parseable JSON (exit {returncode}): {detail}"
            )

        if payload.get("is_error") or returncode != 0:
            message = str(payload.get("result") or stderr or "unknown error")
            # A call the CLI refused itself (not logged in, say) still ends normally, so its subtype
            # reads "success": naming it would contradict the message.
            subtype = str(payload.get("subtype") or "")
            label = f" [{subtype}]" if subtype not in ("", "success") else ""
            raise classify_failure(f"claude error{label}: {message[:800]}")

        usage = payload.get("usage") or {}
        return CliOutcome(
            text=str(payload.get("result") or ""),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cache_read=int(usage.get("cache_read_input_tokens") or 0),
            cache_write=int(usage.get("cache_creation_input_tokens") or 0),
            num_turns=int(payload.get("num_turns") or 1),
            reported_cost_usd=_as_float(payload.get("total_cost_usd")),
            stop_reason=str(payload.get("stop_reason") or "end_turn"),
            raw=payload,
        )


# --------------------------------------------------------------------------- #
# prompt assembly


def build_system_prompt(spec: AgentCallSpec) -> str:
    return "\n\n".join(b.text for b in spec.system_blocks if b.text).strip()


def build_prompt(spec: AgentCallSpec) -> str:
    """Flatten user blocks, any tool_use/tool_result thread, and tool rules."""
    parts = [b.text for b in spec.user_blocks if b.text]

    thread = _render_thread(spec.extra_messages)
    if thread:
        parts.append(thread)

    instructions = _tool_instructions(spec)
    if instructions:
        parts.append(instructions)

    return "\n\n".join(p for p in parts if p).strip()


def _tool_instructions(spec: AgentCallSpec) -> str:
    """Stand in for the API's `tool_choice`, which headless mode lacks."""
    record_tools = [t["name"] for t in spec.tools if _is_record_tool(t)]
    if not record_tools:
        return ""

    forced = None
    if spec.tool_choice and spec.tool_choice.get("type") == "tool":
        forced = spec.tool_choice.get("name")

    target = forced or record_tools[0]
    lines = [
        "## Required output",
        f"You MUST finish this task by calling the `{target}` tool exactly once.",
        "That tool call IS your answer — prose alone does not count and will be "
        "discarded. Call it even if your findings are partial or negative.",
    ]
    if len(record_tools) > 1 and forced is None:
        lines.append(f"Available recording tools: {', '.join(record_tools)}.")
    return "\n".join(lines)


def _render_thread(messages: list[dict[str, Any]]) -> str:
    """Flatten an Anthropic-style message thread into readable transcript text.

    Only Ranking's debate path uses `extra_messages`; the CLI has no notion of
    a partial assistant turn, so we present it as prior context.
    """
    out: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).capitalize()
        content = msg.get("content")
        if isinstance(content, str):
            out.append(f"### {role}\n{content}")
            continue
        chunks: list[str] = []
        for block in content or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                chunks.append(str(block.get("text", "")))
            elif btype == "tool_use":
                chunks.append(
                    f"[called {block.get('name')} with "
                    f"{json.dumps(block.get('input', {}), default=str)[:2000]}]"
                )
            elif btype == "tool_result":
                body = block.get("content")
                text = body if isinstance(body, str) else json.dumps(body, default=str)
                chunks.append(f"[tool result]\n{text[:8000]}")
        if chunks:
            out.append(f"### {role}\n" + "\n\n".join(chunks))
    return "\n\n".join(out)


def _is_record_tool(tool: dict[str, Any]) -> bool:
    return str(tool.get("name", "")).startswith("record_")


# --------------------------------------------------------------------------- #
# output parsing helpers


def _extract_json_object(stdout: str) -> dict[str, Any] | None:
    """Pull the result object out of stdout.

    The CLI prints a single JSON object under `--output-format json`, but a
    stray warning line ahead of it should not lose us the result.
    """
    text = stdout.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    while start != -1:
        try:
            parsed = json.loads(text[start:])
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "ClaudeCliProvider",
    "CliBackendError",
    "build_prompt",
    "build_system_prompt",
    "effort_for_thinking_tokens",
]
