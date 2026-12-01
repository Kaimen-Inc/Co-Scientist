"""The co-scientist MCP server: structured-output capture + research tools.

Launched by a CLI backend for the duration of one LLM call:

    python -P -m co_scientist.mcp.server

(`-P`: the directory the CLI starts it in is the person's project, and a `json.py` there
must not replace the standard library's.)

Everything is configured through the environment so the command line stays
identical across calls (and so nothing sensitive lands in a process listing):

    COSCI_CAPTURE_DIR   required — where records and provenance are written
    COSCI_RECORD_TOOLS  comma-separated record_* tools to expose
    COSCI_AGENT         agent name; selects research tools via AGENT_TOOLS
    COSCI_SESSION_ID    session id, threaded into ToolCtx
    COSCI_TASK_ID       task id, threaded into ToolCtx
    COSCI_TOOL_TIMEOUT  per-tool timeout in seconds (default 30)
    COSCI_LAUNCH_DIR    optional — where co-scientist was started; the server runs there

Two families of tools are served:

**record_\\*** — the schemas in `agents/schemas.py`, verbatim. This is how a
CLI agent returns structured output: it calls the tool, we validate the
payload against the same JSON Schema the Anthropic API used to enforce, and
write it to `<capture>/record-NNNN-<name>.json` for the backend to read back.

**research tools** — the existing `ToolRegistry` (PubMed, arXiv, Europe PMC,
web_fetch, web_search). Every call is appended to `<capture>/tools.jsonl`
along with the URLs it surfaced, which is what keeps the citation verifier's
"you may only cite what you actually saw" rule enforceable.

This process never touches SQLite. The parent backend ingests `tools.jsonl`
and performs all database writes, preserving the single-writer discipline.

A call whose arguments hold a lone surrogate (half of a UTF-16 pair, which a
model's JSON escape can decode to) is refused with a tool-level error before
anything is written: the backend stores calls and records as UTF-8 JSON and in
SQLite, neither of which can hold one, and the failure would otherwise come
after the model's turn, when it can no longer resend. See `lone_surrogate_problems`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

from ..agents.schemas import (
    RECORD_HYPOTHESIS_TOOL,
    RECORD_RESEARCH_PLAN_TOOL,
    RECORD_REVIEW_TOOL,
    RECORD_RUBRIC_SCORE_TOOL,
    RECORD_SAFETY_ASSESSMENT_TOOL,
    RECORD_SYSTEM_FEEDBACK_TOOL,
)
from ..config import load_config
from ..ids import tool_run_id
from ..logging import setup_logging
from ..tools.base import ToolCtx
from ..tools.registry import ToolRegistry
from ..tools.urls import extract_urls
from .protocol import McpStdioServer, log, text_result

SERVER_NAME = "cosci"
SERVER_VERSION = "0.1.0"

RECORD_TOOLS: dict[str, dict[str, Any]] = {
    "record_hypothesis": RECORD_HYPOTHESIS_TOOL,
    "record_review": RECORD_REVIEW_TOOL,
    "record_system_feedback": RECORD_SYSTEM_FEEDBACK_TOOL,
    "record_research_plan": RECORD_RESEARCH_PLAN_TOOL,
    "record_rubric_score": RECORD_RUBRIC_SCORE_TOOL,
    "record_safety_assessment": RECORD_SAFETY_ASSESSMENT_TOOL,
}

# Returned after a successful record. The CLI agents keep going until they
# believe the task is done, so we tell them explicitly that it is.
_RECORD_ACK = (
    "Recorded successfully. This is the final step — do not call this tool "
    "again and do not run further searches. End your turn now."
)


class CoScientistMcpServer:
    def __init__(self) -> None:
        self.capture_dir = Path(_require_env("COSCI_CAPTURE_DIR"))
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.agent = os.environ.get("COSCI_AGENT", "")
        self.session_id = os.environ.get("COSCI_SESSION_ID", "")
        self.task_id = os.environ.get("COSCI_TASK_ID") or None
        self.tool_timeout = float(os.environ.get("COSCI_TOOL_TIMEOUT", "30"))

        wanted = [
            n.strip()
            for n in os.environ.get("COSCI_RECORD_TOOLS", "").split(",")
            if n.strip()
        ]
        self.record_tools = {n: RECORD_TOOLS[n] for n in wanted if n in RECORD_TOOLS}

        self.cfg = load_config()
        self.registry = ToolRegistry(self.cfg).discover()
        self.research_tools = (
            {t.name: t for t in self.registry.tools_for(self.agent)} if self.agent else {}
        )

        self._seq = 0
        self._lock = asyncio.Lock()

    # ----------------------------- tool list ----------------------------- #

    def tool_list(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, schema in self.record_tools.items():
            out.append({
                "name": name,
                "description": schema["description"],
                "inputSchema": schema["input_schema"],
            })
        for name, tool in self.research_tools.items():
            out.append({
                "name": name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
            })
        return out

    # ----------------------------- dispatch ----------------------------- #

    async def handle(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name in self.record_tools:
            return await self._handle_record(name, args)
        if name in self.research_tools:
            return await self._handle_research(name, args)
        return text_result(
            {"error": f"unknown tool: {name}", "available": sorted(
                [*self.record_tools, *self.research_tools]
            )},
            is_error=True,
        )

    async def _handle_record(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        schema = self.record_tools[name]["input_schema"]
        errors = validate_against_schema(args, schema)
        surrogates = lone_surrogate_problems(args)
        if errors or surrogates:
            # Hand the model the specific problems so its retry is informed. Both kinds
            # go in one answer: told about one at a time, it would resend twice.
            reply: dict[str, Any] = {
                "error": (
                    "schema validation failed" if errors
                    else "not recorded: the record holds a lone surrogate (half of a UTF-16 pair)"
                ),
                "problems": [*errors, *surrogates],
            }
            if surrogates:
                reply["next_step"] = _RESEND
            return text_result(reply, is_error=True)
        async with self._lock:
            self._seq += 1
            seq = self._seq
        path = self.capture_dir / f"record-{seq:04d}-{name}.json"
        _write_json(path, {"tool": name, "seq": seq, "input": args})
        return text_result(_RECORD_ACK)

    async def _handle_research(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        # The arguments are logged below and the backend stores them, so a call that
        # holds a lone surrogate is refused before the tool runs and before any log line.
        if surrogates := lone_surrogate_problems(args):
            return text_result(
                {
                    "error": "not run: the arguments hold a lone surrogate (half of a UTF-16 pair)",
                    "problems": surrogates,
                    "next_step": _RESEND,
                },
                is_error=True,
            )
        tool = self.research_tools[name]
        ctx = ToolCtx(
            cfg=self.cfg,
            db=None,                 # this process never writes SQLite
            session_id=self.session_id or None,
            task_id=self.task_id,
            run_id=tool_run_id(),
        )
        t0 = time.monotonic()
        try:
            result = await asyncio.wait_for(
                tool.call(args, ctx), timeout=self.tool_timeout
            )
        except TimeoutError:
            body: Any = {"error": f"tool {name!r} timed out after {self.tool_timeout}s"}
            await self._log_tool_call(name, args, body, is_error=True, t0=t0)
            return text_result(body, is_error=True)
        except Exception as e:
            body = {"error": f"tool {name!r} failed: {e!r}"}
            await self._log_tool_call(name, args, body, is_error=True, t0=t0)
            return text_result(body, is_error=True)

        if result.is_error:
            body = {"error": result.error_message or "unknown error"}
            await self._log_tool_call(name, args, body, is_error=True, t0=t0)
            return text_result(body, is_error=True)

        body = result.content if result.content is not None else {"ok": True}
        await self._log_tool_call(name, args, body, is_error=False, t0=t0)
        return text_result(body)

    async def _log_tool_call(
        self, name: str, args: dict[str, Any], body: Any, *, is_error: bool, t0: float
    ) -> None:
        """Append one provenance record. The backend replays this into the DB."""
        entry = {
            "name": name,
            "args": args,
            "is_error": is_error,
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "urls": extract_urls(body),
        }
        # ASCII only, like the record files (see `_write_json`). The arguments cannot hold
        # a lone surrogate (such a call is refused), but the urls a tool's result surfaced
        # can, and failing here threw away the answer of a tool call that had already run.
        line = json.dumps(entry, ensure_ascii=True, default=str) + "\n"
        async with self._lock:
            with (self.capture_dir / "tools.jsonl").open("a", encoding="utf-8") as f:
                f.write(line)


# --------------------------------------------------------------------------- #
# schema validation


def validate_against_schema(payload: Any, schema: dict[str, Any]) -> list[str]:
    """Return a list of human-readable problems; empty means valid.

    Uses `jsonschema` when available. The fallback checks the constraints our
    record schemas actually rely on (required keys, object/array/scalar types,
    and enums) so validation still bites in a minimal install.
    """
    try:
        import jsonschema
    except ImportError:
        return _fallback_validate(payload, schema, path="$")

    validator = jsonschema.Draft202012Validator(schema)
    return [
        f"{'/'.join(str(p) for p in e.absolute_path) or '$'}: {e.message}"
        for e in sorted(validator.iter_errors(payload), key=lambda e: list(e.absolute_path))
    ][:20]


_TYPE_CHECKS: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
}


def _fallback_validate(node: Any, schema: dict[str, Any], *, path: str) -> list[str]:
    problems: list[str] = []
    expected = schema.get("type")
    if isinstance(expected, str):
        py = _TYPE_CHECKS.get(expected)
        # bool is a subclass of int in Python; don't let True pass as integer.
        if py is not None and (
            not isinstance(node, py) or (expected in ("number", "integer") and isinstance(node, bool))
        ):
            return [f"{path}: expected {expected}, got {type(node).__name__}"]

    enum = schema.get("enum")
    if isinstance(enum, list) and node not in enum:
        problems.append(f"{path}: {node!r} not one of {enum}")

    if expected == "object" and isinstance(node, dict):
        for key in schema.get("required", []):
            if key not in node:
                problems.append(f"{path}: missing required property {key!r}")
        for key, sub in (schema.get("properties") or {}).items():
            if key in node:
                problems.extend(_fallback_validate(node[key], sub, path=f"{path}/{key}"))
    elif expected == "array" and isinstance(node, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(node):
                problems.extend(_fallback_validate(item, item_schema, path=f"{path}[{i}]"))
    return problems[:20]


# --------------------------------------------------------------------------- #
# lone surrogates

# A UTF-16 surrogate, half of a pair. The JSON escape for one half (U+D835, say) decodes
# to it when the other half does not follow. `json.loads` joins a complete pair into
# one character, so in a decoded call every surrogate is a lone one. Nothing downstream
# can hold it: UTF-8, SQLite and pydantic's JSON dump all refuse it. Built from the
# code points so that this file stays plain ASCII.
_LONE_SURROGATE_RE = re.compile(f"[{chr(0xD800)}-{chr(0xDFFF)}]")

_MAX_PROBLEMS = 20      # as in `validate_against_schema`: a list the model can act on
_NEAR = 12              # characters shown on each side of the offending one

_RESEND = (
    "Resend the call with each field named in `problems` rewritten. A lone surrogate is "
    "half of a \\uXXXX escape pair whose other half is missing: write the character "
    "itself in full, or leave it out."
)


class _Step(NamedTuple):
    """One step down a payload. They chain up to the root, so going deeper costs O(1)."""

    parent: _Step | None
    segment: str | int


def lone_surrogate_problems(payload: Any) -> list[str]:
    """One problem per string or field name in `payload` that holds a lone surrogate.

    Each says where it is, in the notation of `validate_against_schema`
    (`citations/1/title`), which character it is, and a little of the text around it,
    and is pure ASCII, so that the reply cannot trip over the character it reports.
    The list is in document order and at most `_MAX_PROBLEMS` long, and the walk stops
    when it is full. It uses no recursion, so no payload is deep enough to exhaust the
    stack, and the path of a step is built only for the problems that are reported.

    Nearly every payload holds none, and the walk costs a tuple and a step per element
    (5 MiB of numbers: 1.5 s and 295 MiB). So the payload is dumped once, which keeps a
    surrogate as it is, and the text is searched; the walk runs only when that finds one.
    A payload that cannot be dumped (too deep, or not JSON at all) goes to the walk.
    """
    try:
        if _LONE_SURROGATE_RE.search(json.dumps(payload, ensure_ascii=False)) is None:
            return []
    except (RecursionError, TypeError, ValueError):
        pass
    problems: list[str] = []
    stack: list[tuple[Any, _Step | None]] = [(payload, None)]
    while stack and len(problems) < _MAX_PROBLEMS:
        node, step = stack.pop()
        if isinstance(node, str):
            if found := _LONE_SURROGATE_RE.search(node):
                problems.append(f"{_path_of(step)}: lone surrogate {_describe(node, found)}")
        elif isinstance(node, dict):
            for key in node:
                if len(problems) >= _MAX_PROBLEMS:
                    break
                if isinstance(key, str) and (found := _LONE_SURROGATE_RE.search(key)):
                    problems.append(
                        f"{_path_of(step)}: a field name contains a lone surrogate "
                        f"{_describe(key, found)}"
                    )
            # pushed in reverse so that they are popped, and reported, in order
            stack.extend((value, _Step(step, key)) for key, value in reversed(node.items()))
        elif isinstance(node, list):
            stack.extend(
                (item, _Step(step, i)) for i, item in reversed(list(enumerate(node)))
            )
    return problems


def _describe(text: str, found: re.Match[str]) -> str:
    at = found.start()
    more = ", and more after it" if _LONE_SURROGATE_RE.search(text, at + 1) else ""
    near = ascii(text[max(0, at - _NEAR): at + _NEAR + 1])
    return f"U+{ord(found.group()):04X} at character {at}, near {near}{more}"


def _path_of(step: _Step | None) -> str:
    segments: list[str] = []
    while step is not None:
        segment = step.segment
        # a field name can hold anything, a surrogate and a slash included
        segments.append(ascii(segment)[1:-1] if isinstance(segment, str) else str(segment))
        step = step.parent
    return "/".join(reversed(segments)) or "$"


# --------------------------------------------------------------------------- #
# entry point


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        log(f"[mcp] {name} is required")
        raise SystemExit(2)
    return value


def _write_json(path: Path, payload: Any) -> None:
    """Write `payload` to `path` so that a reader sees all of it or none of it.

    The file is pure ASCII (`ensure_ascii`): a model's JSON escape such as
    "\\ud835" decodes to a lone surrogate, which cannot be encoded as UTF-8, and
    writing it as text used to fail after the temp file had been created.
    Nothing is created before the payload is serialised, and a write or rename
    that fails removes the temp file instead of leaving it in the capture dir.
    """
    data = json.dumps(payload, ensure_ascii=True, default=str)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)           # atomic: the backend may be polling this dir
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _enter_launch_dir() -> None:
    """Run where the person's `co-scientist` was started.

    The CLI that launched this process may start it anywhere: Claude Code ignores the `cwd` of
    an MCP server, and the call itself runs in an empty directory. The tools read a `.env` and
    a `co-scientist.toml` by relative path, as the rest of the run does, and `web_search` is
    registered only when a key is found.
    """
    launch_dir = os.environ.get("COSCI_LAUNCH_DIR")
    if not launch_dir:
        return
    try:
        os.chdir(launch_dir)
    except OSError as e:
        # Carry on where the CLI started us: the tools still run, without the `.env` that was
        # meant to be read. Stderr is all the server has to say so with (stdout is the protocol),
        # and a CLI shows it only in its debug output.
        log(f"[mcp] could not enter COSCI_LAUNCH_DIR {launch_dir!r}: {e}")


async def _amain() -> None:
    _enter_launch_dir()
    server = CoScientistMcpServer()
    log(
        f"[mcp] serving records={sorted(server.record_tools)} "
        f"tools={sorted(server.research_tools)} agent={server.agent!r}"
    )
    transport = McpStdioServer(
        name=SERVER_NAME,
        version=SERVER_VERSION,
        tools=server.tool_list(),
        handler=server.handle,
    )
    await transport.serve()


def main() -> None:
    # Stdout is the JSON-RPC channel to the CLI that launched this process. Until logging
    # is set up the tools' loggers print there, and a warning from `web_fetch` lands in
    # the middle of the stream. Logs go to stderr.
    setup_logging()
    try:
        asyncio.run(_amain())
    except KeyboardInterrupt:                        # pragma: no cover
        pass
    except BrokenPipeError:                          # pragma: no cover
        # Client went away mid-write; nothing useful left to do.
        sys.exit(0)


if __name__ == "__main__":
    main()
