"""Tests for the MCP capture + tools server.

The server is the load-bearing piece of the CLI backends: it is how a
subscription-driven agent returns structured output and how URL provenance
survives. These tests exercise it in-process — no `claude` subprocess, no
subscription quota.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import co_scientist
from co_scientist.config import Config
from co_scientist.llm.budgets import TokenBudget
from co_scientist.llm.cli_backend.claude_code import ClaudeCliProvider
from co_scientist.llm.types import CallContext
from co_scientist.mcp.protocol import (
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    McpStdioServer,
    text_result,
)
from co_scientist.mcp.server import (
    CoScientistMcpServer,
    _write_json,
    validate_against_schema,
)
from co_scientist.tests.fakes.net import fake_dns, mock_http
from co_scientist.tools.base import ToolResult
from co_scientist.tools.urls import extract_urls


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CoScientistMcpServer:
    monkeypatch.setenv("COSCI_CAPTURE_DIR", str(tmp_path / "cap"))
    monkeypatch.setenv("COSCI_RECORD_TOOLS", "record_hypothesis,record_research_plan")
    monkeypatch.setenv("COSCI_AGENT", "generation")
    monkeypatch.setenv("COSCI_SESSION_ID", "ses_test")
    return CoScientistMcpServer()


def _text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


def _the_servers_config(tmp_path: Path) -> dict[str, Any]:
    """The server entry the provider hands to a CLI, built from the directory the test runs in."""
    cfg = Config()
    cfg.llm.provider = "claude_cli"
    cfg.llm.claude_cli.binary = sys.executable      # it only has to exist: `mcp_config` never runs it
    provider = ClaudeCliProvider(
        cfg, db=None, budget=TokenBudget(cfg=cfg, budget_tokens=10**9, budget_usd=1e9)
    )
    capture = tmp_path / "capture"
    capture.mkdir(exist_ok=True)
    ctx = CallContext(session_id="ses_t", task_id=None, agent="generation", action="Create")
    config = provider.mcp_config(
        capture_dir=capture, record_tools=["record_hypothesis"], agent="generation", ctx=ctx
    )
    return config["mcpServers"][provider.server_label]


def _start_like_a_cli(
    server: dict[str, Any], cwd: Path, tmp_path: Path
) -> tuple[list[str], str]:
    """Start the real server as a CLI does; return the tool names it lists and its stderr.

    A CLI runs the config's `command` and `args` in a directory of its own choosing (Claude Code
    ignores the config's `cwd`, codex honors it), with the config's `env` on top of its own.
    """
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    env = {
        "HOME": str(tmp_path / "home"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(Path(co_scientist.__file__).resolve().parent.parent),
        **server["env"],
    }
    done = subprocess.run(
        [server["command"], *server["args"]],
        input="".join(json.dumps(f) + "\n" for f in frames),
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120,
    )
    names: list[str] = []
    for line in done.stdout.splitlines():
        try:
            listed = (json.loads(line).get("result") or {}).get("tools")
        except json.JSONDecodeError:
            continue
        if isinstance(listed, list):
            names = [t["name"] for t in listed]
    return names, done.stderr


def test_the_server_runs_where_co_scientist_was_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code ignores the `cwd` of an MCP server and a call runs in an empty directory, so
    a server left where it started never read the person's `.env`. `web_search` is offered only
    when a key is found, so it was missing from every research call."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("TAVILY_API_KEY=dummy-not-a-secret\n", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(project)                      # `co-scientist` is started in the project
    server = _the_servers_config(tmp_path)

    told, stderr = _start_like_a_cli(server, empty, tmp_path)
    assert "web_search" in told, stderr

    env = {k: v for k, v in server["env"].items() if k != "COSCI_LAUNCH_DIR"}
    untold, stderr = _start_like_a_cli({**server, "env": env}, empty, tmp_path)
    assert untold, stderr                           # it started, so the next line means something
    assert "web_search" not in untold, "the key is only in the project's .env"


def test_a_project_file_named_like_a_standard_module_does_not_stop_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex starts the server in its own directory, which is the person's project. `python -m`
    puts that directory first on the import path, so a `json.py` there replaced the standard
    library's and the server died, with no research tools and no error the person would see."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "json.py").write_text("raise SystemExit('the project json.py was imported')\n")
    monkeypatch.chdir(project)
    server = _the_servers_config(tmp_path)

    tools, stderr = _start_like_a_cli(server, project, tmp_path)

    assert "record_hypothesis" in tools, stderr


def test_a_launch_directory_that_cannot_be_entered_is_reported(tmp_path: Path) -> None:
    """The tools still run without it, but `web_search` is gone again: the person is told why."""
    server = _the_servers_config(tmp_path)
    env = {**server["env"], "COSCI_LAUNCH_DIR": str(tmp_path / "gone")}

    tools, stderr = _start_like_a_cli({**server, "env": env}, tmp_path, tmp_path)

    assert "record_hypothesis" in tools, stderr
    assert "could not enter COSCI_LAUNCH_DIR" in stderr and "gone" in stderr


# --------------------------------------------------------------------------- #
# tool listing


def test_lists_requested_record_tools_and_agent_research_tools(
    server: CoScientistMcpServer,
) -> None:
    names = {t["name"] for t in server.tool_list()}
    assert {"record_hypothesis", "record_research_plan"} <= names
    # generation's allowlist in tools/registry.AGENT_TOOLS
    assert {"pubmed_search", "arxiv_search", "europe_pmc_search", "web_fetch"} <= names
    # record_review was not requested for this agent
    assert "record_review" not in names


def test_tool_list_uses_mcp_camelcase_schema_key(server: CoScientistMcpServer) -> None:
    for tool in server.tool_list():
        assert "inputSchema" in tool, tool["name"]
        assert "input_schema" not in tool


# --------------------------------------------------------------------------- #
# record capture


async def test_valid_record_is_written_to_capture_dir(
    server: CoScientistMcpServer,
) -> None:
    payload = {
        "title": "SCFA depletion drives barrier loss",
        "statement": "Loss of butyrate producers weakens the gut barrier.",
        "mechanism": "Reduced butyrate starves colonocytes, loosening tight junctions.",
        "entities": ["butyrate", "colonocyte"],
        "anticipated_outcomes": "Elevated serum LPS in depleted cohorts.",
        "novelty_argument": "Prior work reports correlation, not causation.",
        "citations": [{"url": "https://example.org/a", "title": "A"}],
    }
    result = await server.handle("record_hypothesis", payload)

    assert result["isError"] is False
    files = list(server.capture_dir.glob("record-*-record_hypothesis.json"))
    assert len(files) == 1
    written = json.loads(files[0].read_text())
    assert written["tool"] == "record_hypothesis"
    assert written["input"] == payload


async def test_invalid_record_is_rejected_with_specific_problems(
    server: CoScientistMcpServer,
) -> None:
    result = await server.handle("record_hypothesis", {"title": "only a title"})

    assert result["isError"] is True
    body = json.loads(_text(result))
    assert body["error"] == "schema validation failed"
    # The model needs to know *what* was wrong to fix it on retry.
    assert any("statement" in p for p in body["problems"])
    assert not list(server.capture_dir.glob("record-*.json"))


async def test_records_are_numbered_in_call_order(server: CoScientistMcpServer) -> None:
    plan = {"objective": "o", "preferences": [], "idea_attributes": []}
    await server.handle("record_research_plan", plan)
    await server.handle("record_research_plan", plan)

    names = sorted(p.name for p in server.capture_dir.glob("record-*.json"))
    assert names == [
        "record-0001-record_research_plan.json",
        "record-0002-record_research_plan.json",
    ]


async def test_unknown_tool_reports_what_is_available(
    server: CoScientistMcpServer,
) -> None:
    result = await server.handle("record_nonsense", {})

    assert result["isError"] is True
    body = json.loads(_text(result))
    assert "record_hypothesis" in body["available"]


# --------------------------------------------------------------------------- #
# research tools + URL provenance


async def test_research_tool_call_logs_urls_for_citation_verification(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_call(args: dict[str, Any], ctx: Any) -> ToolResult:
        return ToolResult(
            content={"results": [
                {"title": "Paper A", "url": "https://pubmed.example/1"},
                {"title": "Paper B", "url": "https://pubmed.example/2"},
            ]},
            duration_ms=7,
        )

    monkeypatch.setattr(server.research_tools["pubmed_search"], "call", fake_call)
    result = await server.handle("pubmed_search", {"query": "microbiome"})

    assert result["isError"] is False
    entries = [
        json.loads(line)
        for line in (server.capture_dir / "tools.jsonl").read_text().splitlines()
    ]
    assert len(entries) == 1
    assert entries[0]["name"] == "pubmed_search"
    assert set(entries[0]["urls"]) == {
        "https://pubmed.example/1", "https://pubmed.example/2",
    }


async def test_failing_research_tool_is_logged_and_reported_not_raised(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(args: dict[str, Any], ctx: Any) -> ToolResult:
        raise RuntimeError("upstream 503")

    monkeypatch.setattr(server.research_tools["arxiv_search"], "call", boom)
    result = await server.handle("arxiv_search", {"query": "x"})

    assert result["isError"] is True
    assert "upstream 503" in _text(result)
    entries = (server.capture_dir / "tools.jsonl").read_text().splitlines()
    assert json.loads(entries[0])["is_error"] is True


async def test_research_tool_timeout_is_bounded(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    async def hang(args: dict[str, Any], ctx: Any) -> ToolResult:
        await asyncio.sleep(10)
        return ToolResult()

    server.tool_timeout = 0.05
    monkeypatch.setattr(server.research_tools["web_fetch"], "call", hang)
    result = await server.handle("web_fetch", {"url": "https://example.org"})

    assert result["isError"] is True
    assert "timed out" in _text(result)


# --------------------------------------------------------------------------- #
# the files this process writes must hold whatever text the model sent

TEXTS = [
    pytest.param("plain", id="ascii"),
    pytest.param("café 中文 \U0001f9ec", id="non-ascii"),
]

# Half of a UTF-16 pair, with nothing to complete it: what a model's JSON escape for one half
# decodes to. UTF-8, SQLite and pydantic's JSON dump all refuse it.
HIGH_HALF, LOW_HALF = chr(0xD835), chr(0xDC00)


@pytest.mark.parametrize("text", TEXTS)
async def test_a_record_is_written_whatever_the_text(
    server: CoScientistMcpServer, text: str
) -> None:
    plan = {"objective": text, "preferences": [], "idea_attributes": []}

    result = await server.handle("record_research_plan", plan)

    assert result["isError"] is False
    (path,) = server.capture_dir.glob("record-*.json")
    path.read_bytes().decode("ascii")                    # pure ASCII: no encoding rejects it
    assert json.loads(path.read_text(encoding="utf-8"))["input"] == plan
    assert [p.name for p in server.capture_dir.iterdir()] == [path.name]      # no temp file


@pytest.mark.parametrize("text", TEXTS)
async def test_the_provenance_log_holds_whatever_the_text(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    async def fake_call(args: dict[str, Any], ctx: Any) -> ToolResult:
        return ToolResult(content={"results": [{"title": "t", "url": "https://pubmed.example/1"}]})

    monkeypatch.setattr(server.research_tools["pubmed_search"], "call", fake_call)

    result = await server.handle("pubmed_search", {"query": text})

    assert result["isError"] is False
    lines = (server.capture_dir / "tools.jsonl").read_bytes().decode("ascii").splitlines()
    (entry,) = (json.loads(line) for line in lines)
    assert entry["args"] == {"query": text}
    assert entry["urls"] == ["https://pubmed.example/1"]


async def test_a_url_with_a_lone_surrogate_in_a_tool_result_is_still_logged(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The arguments of a call are refused when they hold one, but a tool's own result can
    carry one, and the provenance line must still be written: it used to fail to encode, and
    the agent got an internal error in place of the answer of a call that had already run."""
    url = "https://pubmed.example/1" + HIGH_HALF

    async def fake_call(args: dict[str, Any], ctx: Any) -> ToolResult:
        return ToolResult(content={"results": [{"title": "t", "url": url}]})

    monkeypatch.setattr(server.research_tools["pubmed_search"], "call", fake_call)

    result = await server.handle("pubmed_search", {"query": "microbiome"})

    assert result["isError"] is False
    lines = (server.capture_dir / "tools.jsonl").read_bytes().decode("ascii").splitlines()
    (entry,) = (json.loads(line) for line in lines)
    assert entry["urls"] == [url]


# --------------------------------------------------------------------------- #
# a lone surrogate in a call is refused at the door, while the model can still resend
#
# Nothing downstream can store one: the backend writes every call and record into the
# transcript as UTF-8 JSON, and SQLite and pydantic refuse it too. Accepted here, the call
# failed there, one whole model call after the model could have fixed it.


@pytest.mark.parametrize(
    ("half", "code"),
    [pytest.param(HIGH_HALF, "U+D835", id="high half"), pytest.param(LOW_HALF, "U+DC00", id="low half")],
)
async def test_a_record_with_a_lone_surrogate_is_refused_before_anything_is_written(
    server: CoScientistMcpServer, half: str, code: str
) -> None:
    plan = {"objective": f"cut off {half} here", "preferences": [], "idea_attributes": []}

    result = await server.handle("record_research_plan", plan)

    assert result["isError"] is True
    body = json.loads(_text(result))
    assert body["error"].startswith("not recorded")
    assert body["problems"] == [
        f"objective: lone surrogate {code} at character 8, near 'cut off \\u{code[2:].lower()} here'"
    ]
    assert "resend" in body["next_step"].lower()
    assert list(server.capture_dir.iterdir()) == []                  # no record, no temp file
    # the sequence number it would have taken is still free for the resend
    again = {"objective": "cut off here", "preferences": [], "idea_attributes": []}
    assert (await server.handle("record_research_plan", again))["isError"] is False
    assert [p.name for p in server.capture_dir.iterdir()] == ["record-0001-record_research_plan.json"]


async def test_the_refusal_names_every_field_that_holds_one(server: CoScientistMcpServer) -> None:
    payload = {
        "title": "t" + HIGH_HALF,
        "statement": "s",
        "mechanism": "m",
        "entities": ["a", "b" + LOW_HALF],
        "anticipated_outcomes": "o",
        "novelty_argument": "n",
        "citations": [
            {"url": "https://example.org/a", "title": "A"},
            {"url": "https://example.org/b", "title": "B" + HIGH_HALF},
        ],
    }

    result = await server.handle("record_hypothesis", payload)

    problems = json.loads(_text(result))["problems"]
    assert [p.split(":")[0] for p in problems] == ["title", "entities/1", "citations/1/title"]
    assert list(server.capture_dir.iterdir()) == []


async def test_a_schema_problem_and_a_lone_surrogate_are_reported_together(
    server: CoScientistMcpServer,
) -> None:
    result = await server.handle("record_hypothesis", {"title": "only a title" + HIGH_HALF})

    body = json.loads(_text(result))
    assert body["error"] == "schema validation failed"
    assert any(p.startswith("title: lone surrogate") for p in body["problems"])
    assert any("statement" in p for p in body["problems"])           # the schema problem too
    assert list(server.capture_dir.iterdir()) == []


async def test_a_research_call_with_a_lone_surrogate_is_refused_and_the_tool_is_not_run(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its arguments would be logged, and then written into the transcript by the backend."""
    async def must_not_run(args: dict[str, Any], ctx: Any) -> ToolResult:
        raise AssertionError("the tool must not run")

    monkeypatch.setattr(server.research_tools["pubmed_search"], "call", must_not_run)

    result = await server.handle("pubmed_search", {"query": "microbiome " + HIGH_HALF})

    assert result["isError"] is True
    body = json.loads(_text(result))
    assert body["error"].startswith("not run")
    assert [p.split(":")[0] for p in body["problems"]] == ["query"]
    assert not (server.capture_dir / "tools.jsonl").exists()         # nothing logged


async def test_a_web_fetch_of_a_lone_surrogate_url_is_refused_without_touching_the_network(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_request(request: Any) -> Any:
        raise AssertionError(f"unexpected request to {request.url}")

    fake_dns(monkeypatch, {})
    mock_http(monkeypatch, no_request)

    result = await server.handle("web_fetch", {"url": "https://example.org/" + HIGH_HALF})

    assert result["isError"] is True
    body = json.loads(_text(result))
    assert body["problems"][0].startswith("url: lone surrogate U+D835")
    assert not (server.capture_dir / "tools.jsonl").exists()


def _tool_call_line(msg_id: int, name: str, arguments: dict[str, Any]) -> str:
    line = json.dumps({
        "jsonrpc": "2.0", "id": msg_id, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert line.isascii()            # the half travels as a JSON escape, as it does from a model
    return line


async def test_over_stdio_a_lone_surrogate_is_refused_and_the_resend_is_recorded(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _strict_stdout(monkeypatch, "utf-8")
    transport = McpStdioServer(
        name="cosci", version="0.1.0", tools=server.tool_list(), handler=server.handle
    )
    bad = {"objective": "o " + HIGH_HALF, "preferences": [], "idea_attributes": []}
    good = {"objective": "o", "preferences": [], "idea_attributes": []}

    await transport._handle_line(_tool_call_line(1, "record_research_plan", bad))
    assert list(server.capture_dir.iterdir()) == []                  # nothing written for it
    await transport._handle_line(_tool_call_line(2, "record_research_plan", good))

    first, second = _frames(raw)
    assert first["id"] == 1 and "error" not in first                # a tool-level error, not a protocol one
    assert first["result"]["isError"] is True
    reply = json.loads(first["result"]["content"][0]["text"])
    assert reply["problems"][0].startswith("objective: lone surrogate U+D835 at character 2")
    assert second["id"] == 2 and second["result"]["isError"] is False
    (record,) = server.capture_dir.glob("record-*.json")
    assert record.name == "record-0001-record_research_plan.json"
    assert json.loads(record.read_text(encoding="utf-8"))["input"] == good


async def test_over_stdio_a_research_call_with_a_lone_surrogate_is_refused_and_not_logged(
    server: CoScientistMcpServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _strict_stdout(monkeypatch, "ascii")
    transport = McpStdioServer(
        name="cosci", version="0.1.0", tools=server.tool_list(), handler=server.handle
    )

    await transport._handle_line(_tool_call_line(1, "web_fetch", {"url": "https://example.org/" + LOW_HALF}))

    (frame,) = _frames(raw)
    assert frame["result"]["isError"] is True
    reply = json.loads(frame["result"]["content"][0]["text"])
    assert reply["problems"][0].startswith("url: lone surrogate U+DC00")
    assert "Resend" in reply["next_step"]
    assert list(server.capture_dir.iterdir()) == []


def test_lone_surrogates_are_found_in_document_order_and_only_when_they_are_lone() -> None:
    from co_scientist.mcp.server import lone_surrogate_problems

    fine = {
        "text": "café 中文 \U0001f9ec",
        "n": [1, 2.5, None, True, {"deep": ["x"]}],
        "pair": json.loads(json.dumps({"p": "\U0001f9ec"}))["p"],     # a JSON-escaped pair is one character
    }
    assert lone_surrogate_problems(fine) == []

    payload = {
        "a": "x" + HIGH_HALF,
        "b": [{"c": "ok"}, {"c": "y" + LOW_HALF + "z" + HIGH_HALF}],
        "d": {"e" + HIGH_HALF: 1},
        "f": "café 中文 " + HIGH_HALF,
        "g": [HIGH_HALF, "ok", LOW_HALF],
        "h": {"k" + HIGH_HALF: "v" + HIGH_HALF},          # a field name is part of the path
    }
    problems = lone_surrogate_problems(json.loads(json.dumps(payload)))
    assert [p.split(":")[0] for p in problems] == [
        "a", "b/1/c", "d", "f", "g/0", "g/2", "h", "h/k" + ascii(HIGH_HALF)[1:-1],
    ]
    assert problems[0].startswith("a: lone surrogate U+D835 at character 1, near ")
    assert problems[1].startswith("b/1/c: lone surrogate U+DC00 at character 1")
    assert problems[1].endswith(", and more after it")
    assert problems[2].startswith("d: a field name contains a lone surrogate")
    assert problems[3].startswith("f: lone surrogate U+D835 at character 8, near ")
    assert problems[3].endswith(ascii("café 中文 " + HIGH_HALF))      # the text around it, escaped
    for problem in problems:
        assert problem.isascii()


def test_a_surrogate_is_a_code_point_from_d800_to_dfff_and_nothing_next_to_that_range() -> None:
    from co_scientist.mcp.server import lone_surrogate_problems

    assert lone_surrogate_problems({"next to it": chr(0xD7FF) + chr(0xE000)}) == []
    ends = lone_surrogate_problems({"first": chr(0xD800), "last": chr(0xDFFF)})
    assert [p.split(":")[0] for p in ends] == ["first", "last"]


def test_the_list_of_problems_is_bounded_and_a_very_deep_payload_is_walked() -> None:
    from co_scientist.mcp.server import lone_surrogate_problems

    assert len(lone_surrogate_problems({f"k{i}": HIGH_HALF for i in range(500)})) == 20
    assert len(lone_surrogate_problems({f"k{HIGH_HALF}{i}": 1 for i in range(500)})) == 20

    deep: Any = HIGH_HALF
    for _ in range(5_000):                       # far deeper than any JSON text a model can send
        deep = [deep]
    (problem,) = lone_surrogate_problems({"x": deep})
    assert problem.startswith("x/0/0/0/")


def test_a_payload_without_a_lone_surrogate_costs_a_few_times_its_size_not_a_walk() -> None:
    """The reply to a call is checked before anything is written, so every call pays this.
    Walking 5 MiB of numbers took 1.5 s and 295 MiB (a tuple and a step per element);
    dumping it once and searching the text takes a fraction of both."""
    import tracemalloc

    from co_scientist.mcp.server import lone_surrogate_problems

    payload = {"values": [i % 100 for i in range(300_000)]}        # 1.1 MiB as JSON
    text_size = len(json.dumps(payload))
    tracemalloc.start()
    try:
        assert lone_surrogate_problems(payload) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 8 * text_size, f"allocated {peak / 2**20:.0f} MiB for {text_size / 2**20:.1f} MiB"


def test_a_surrogate_after_a_large_payload_is_still_reported_with_its_path() -> None:
    from co_scientist.mcp.server import lone_surrogate_problems

    payload = {"values": [1] * 50_000, "note": "x" + HIGH_HALF}

    (problem,) = lone_surrogate_problems(payload)

    assert problem.startswith("note: lone surrogate U+D835 at character 1, near ")


def test_a_payload_the_quick_check_cannot_dump_is_still_walked() -> None:
    """Too deep to dump, or not JSON at all: the check gives way to the walk, and the call
    is never failed by it."""
    from co_scientist.mcp.server import lone_surrogate_problems

    deep: Any = "fine"
    holding: Any = HIGH_HALF
    for _ in range(100_000):                 # more than `json.dumps` takes on any supported Python
        deep, holding = [deep], [holding]
    assert lone_surrogate_problems({"x": deep}) == []
    (problem,) = lone_surrogate_problems({"x": holding})
    assert problem.startswith("x/0/0/0/")

    (problem,) = lone_surrogate_problems({"blob": b"\xff", "s": {1, 2}, "t": "a" + LOW_HALF})
    assert problem.startswith("t: lone surrogate U+DC00 at character 1")
    assert lone_surrogate_problems({"n": 10**5000}) == []          # past the integer-to-text limit


def test_a_write_that_fails_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def disk_full(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        self.touch()                                 # the file exists, the data did not fit
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", disk_full)
        with pytest.raises(OSError, match="No space"):
            _write_json(tmp_path / "record-0001-x.json", {"a": 1})

    assert list(tmp_path.iterdir()) == []


def test_a_rename_that_fails_leaves_no_temp_file_and_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, target: Any) -> Path:
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as m:
        m.setattr(Path, "replace", refuse)
        with pytest.raises(PermissionError):
            _write_json(tmp_path / "record-0001-x.json", {"a": 1})

    assert list(tmp_path.iterdir()) == []


def test_the_writer_still_holds_a_lone_surrogate_that_reaches_it(tmp_path: Path) -> None:
    """The handlers refuse such a call, so this is the last line of defence: the file is
    pure ASCII and no temp file is left, whatever the payload."""
    path = tmp_path / "record-0001-x.json"

    _write_json(path, {"input": {"objective": "o " + HIGH_HALF}})

    path.read_bytes().decode("ascii")
    assert json.loads(path.read_text(encoding="utf-8")) == {"input": {"objective": "o " + HIGH_HALF}}
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_payload_that_cannot_be_serialised_creates_no_file(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        _write_json(tmp_path / "record-0001-x.json", {("tuple", "key"): 1})

    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# JSON-RPC transport


async def test_dispatch_handles_initialize_list_and_call() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    async def handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, args))
        return text_result({"ok": True})

    transport = McpStdioServer(
        name="cosci", version="0.1.0",
        tools=[{"name": "t", "description": "d", "inputSchema": {"type": "object"}}],
        handler=handler,
    )

    init = await transport._dispatch("initialize", {"protocolVersion": "2025-06-18"})
    assert init["protocolVersion"] == "2025-06-18"
    assert init["serverInfo"]["name"] == "cosci"

    listed = await transport._dispatch("tools/list", {})
    assert [t["name"] for t in listed["tools"]] == ["t"]

    await transport._dispatch("tools/call", {"name": "t", "arguments": {"a": 1}})
    assert calls == [("t", {"a": 1})]


async def test_dispatch_falls_back_on_unknown_protocol_version() -> None:
    transport = McpStdioServer(
        name="cosci", version="0.1.0", tools=[], handler=_never_called,
    )
    init = await transport._dispatch("initialize", {"protocolVersion": "1999-01-01"})
    assert init["protocolVersion"] == "2025-06-18"


async def test_dispatch_rejects_unknown_method() -> None:
    from co_scientist.mcp.protocol import _RpcError

    transport = McpStdioServer(
        name="cosci", version="0.1.0", tools=[], handler=_never_called,
    )
    with pytest.raises(_RpcError) as e:
        await transport._dispatch("resources/list", {})
    assert e.value.code == METHOD_NOT_FOUND


async def _never_called(name: str, args: dict[str, Any]) -> dict[str, Any]:
    raise AssertionError("handler should not be called")


# --------------------------------------------------------------------------- #
# stdout framing: a reply must always reach the client, whatever the text in it


def _strict_stdout(monkeypatch: pytest.MonkeyPatch, encoding: str) -> io.BytesIO:
    """A stdout like a real pipe: it raises on text it cannot encode."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding, errors="strict"))
    return raw


def _frames(raw: io.BytesIO) -> list[dict[str, Any]]:
    sys.stdout.flush()
    return [json.loads(line) for line in raw.getvalue().decode("ascii").splitlines()]


def _call(msg_id: int) -> str:
    return json.dumps({
        "jsonrpc": "2.0", "id": msg_id, "method": "tools/call",
        "params": {"name": "t", "arguments": {}},
    })


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
@pytest.mark.parametrize(
    "text",
    [
        "plain",
        "café 中文 \U0001f9ec",
        "text from a PDF font map: \ud835 end",       # a lone surrogate cannot be encoded as UTF-8
    ],
    ids=["ascii", "non-ascii", "lone-surrogate"],
)
async def test_reply_is_written_whatever_the_text_and_the_stdout_encoding(
    monkeypatch: pytest.MonkeyPatch, encoding: str, text: str
) -> None:
    raw = _strict_stdout(monkeypatch, encoding)

    async def handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return text_result({"text": text})

    server = McpStdioServer(name="cosci", version="0.1.0", tools=[], handler=handler)
    await server._handle_line(_call(7))

    (frame,) = _frames(raw)                  # decode("ascii") above: the frame is pure ASCII
    assert frame["id"] == 7
    assert json.loads(frame["result"]["content"][0]["text"]) == {"text": text}


async def test_result_that_cannot_be_serialised_is_answered_with_an_internal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silence here hangs the agent CLI until its own timeout."""
    raw = _strict_stdout(monkeypatch, "utf-8")

    async def handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("bad"):
            return {"content": [], "isError": False, "meta": {("tuple", "key"): 1}}
        return text_result("fine")

    server = McpStdioServer(name="cosci", version="0.1.0", tools=[], handler=handler)
    bad = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                      "params": {"name": "t", "arguments": {"bad": True}}})
    await server._handle_line(bad)
    await server._handle_line(_call(2))

    first, second = _frames(raw)
    assert first["id"] == 1
    assert first["error"]["code"] == INTERNAL_ERROR
    assert "result" not in first
    assert second["id"] == 2 and second["result"]["isError"] is False     # the server carries on


# --------------------------------------------------------------------------- #
# validation helper


def test_fallback_validator_matches_jsonschema_on_our_record_schemas() -> None:
    """The no-jsonschema path must still catch missing required fields."""
    from co_scientist.mcp.server import _fallback_validate

    schema = {
        "type": "object",
        "properties": {
            "objective": {"type": "string"},
            "preferences": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["objective", "preferences"],
    }
    assert _fallback_validate({"objective": "x", "preferences": []}, schema, path="$") == []
    assert _fallback_validate({"objective": "x"}, schema, path="$")
    assert _fallback_validate({"objective": 1, "preferences": []}, schema, path="$")
    assert _fallback_validate({"objective": "x", "preferences": [1]}, schema, path="$")


def test_enum_violation_is_caught() -> None:
    schema = {"type": "object", "properties": {"v": {"type": "string", "enum": ["a", "b"]}}}
    assert validate_against_schema({"v": "a"}, schema) == []
    assert validate_against_schema({"v": "z"}, schema)


def test_extract_urls_walks_nested_tool_results() -> None:
    body = {
        "results": [
            {"url": "https://a.example", "meta": {"pdf_url": "https://b.example"}},
            {"title": "no url here"},
        ],
        "next": {"abs_url": "https://c.example"},
        "ignored": "https://not-a-url-key.example",
    }
    assert set(extract_urls(body)) == {
        "https://a.example", "https://b.example", "https://c.example",
    }
