"""BaseAgent — shared run-loop plumbing for all six specialized agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import aiosqlite

from ..config import Config
from ..llm.provider import LLMProvider
from ..models import Task, TaskResult
from ..safety.quoting import SAFETY_PREAMBLE
from ..storage.artifacts import replace_lone_surrogates
from ..tools.registry import ToolRegistry


@dataclass
class AgentDeps:
    """Bundle of resources every agent needs."""

    cfg: Config
    db: aiosqlite.Connection
    llm: LLMProvider
    tools: ToolRegistry


class BaseAgent:
    name: str = "base"

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    # Subclasses override
    async def execute(self, task: Task) -> TaskResult:  # pragma: no cover
        raise NotImplementedError

    # ----------------------------- helpers ----------------------------- #

    def _system_prompt_header(self) -> str:
        """Common safety preamble prepended to every agent's system prompt."""
        return (
            f"You are the {self.name} agent in a multi-agent scientific research system. "
            f"Operate carefully and cite your sources. {SAFETY_PREAMBLE}"
        )

    @staticmethod
    def _final_tool_use(response, tool_name: str) -> dict[str, Any] | None:
        """Find the most recent tool_use block with the given name in a response.

        Returns a copy of the .input dict, or None if not present. A lone surrogate in it
        (a model's JSON escape for half of a UTF-16 pair) is replaced here, because the
        hypothesis id, the database and the embedder all fail on one after the call was
        paid for, and only the MCP server's refusal, for the tools it serves, catches it
        earlier. The same goes for `_final_text`.
        """
        for block in reversed(response.raw.content or []):
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", "") == tool_name:
                inp = getattr(block, "input", None)
                return replace_lone_surrogates(inp) if isinstance(inp, dict) else None
        return None

    @staticmethod
    def _final_text(response) -> str:
        parts = []
        for block in response.raw.content or []:
            if getattr(block, "type", None) == "text":
                parts.append(getattr(block, "text", ""))
        return replace_lone_surrogates("\n".join(parts).strip())
