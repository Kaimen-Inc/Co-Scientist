"""Tests for the Codex CLI backend's token and cost accounting.

Codex reports `input_tokens` INCLUDING `cached_input_tokens`. The cost model,
like the Claude backend, takes the uncached input beside `cache_read`, so the
backend has to translate. Budgets are enforced on the resulting cost, which is
why a wrong translation shows up as a Codex session stopping early.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from co_scientist.config import Config
from co_scientist.llm.budgets import TokenBudget
from co_scientist.llm.cli_backend.codex import CodexCliProvider, _toml_string, _toml_value
from co_scientist.llm.retry import CliBackendError
from co_scientist.llm.routing import PRICE_TABLE, ModelRoute
from co_scientist.llm.types import AgentCallSpec, CachedBlock, CallContext

MODEL = "gpt-5.6-sol"

# The usage from the example event in the `codex exec --json` documentation:
# 24448 of the 24763 input tokens came from the prompt cache.
DOCUMENTED_USAGE = {"input_tokens": 24763, "cached_input_tokens": 24448, "output_tokens": 122}


def _jsonl(usage: dict[str, int]) -> str:
    events: list[dict[str, Any]] = [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"id": "i", "type": "agent_message", "text": "ok"}},
        {"type": "turn.completed", "usage": usage},
    ]
    return "\n".join(json.dumps(e) for e in events) + "\n"


@pytest.fixture
def codex_cfg(tmp_path: Path) -> Config:
    """A Config whose `codex` binary replays the documented usage event."""
    events = tmp_path / "events.jsonl"
    events.write_text(_jsonl(DOCUMENTED_USAGE), encoding="utf-8")
    binary = tmp_path / "codex"
    binary.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{events}'\n", encoding="utf-8")
    binary.chmod(0o755)

    cfg = Config()
    cfg.llm.provider = "codex_cli"
    cfg.llm.codex_cli.binary = str(binary)
    return cfg


def _provider(cfg: Config, budget: TokenBudget | None = None) -> CodexCliProvider:
    budget = budget or TokenBudget(cfg=cfg, budget_tokens=10**9, budget_usd=1e9)
    return CodexCliProvider(cfg, db=None, budget=budget)


@pytest.mark.parametrize(
    "text",
    [
        "/Users/me/project",
        "/Users/me/\U0001F9EA lab",          # outside the BMP: JSON writes it as a surrogate pair
        "/Users/me/\u7814\u7a76",
        'a "quoted" \\ name',
        "line\nbreak\ttab",
        "del\x7fchar",
    ],
)
def test_a_toml_value_reads_back_as_what_was_written(text: str) -> None:
    """Codex reads a `-c` value that is not TOML as a plain string and then refuses to start
    (`invalid type: string, expected a map`), so every character has to survive the encoding."""
    value = {text: [text, {"k": text}]}

    assert tomllib.loads(f"x = {_toml_value(value)}")["x"] == value
    assert tomllib.loads(f"x = {_toml_value(Path(text))}")["x"] == str(Path(text))   # any other type


def test_a_toml_string_is_ascii_and_reads_back_for_any_character() -> None:
    """Codex refuses an argument that is not UTF-8, and the locale decides the bytes of a
    non-ASCII one (a folder called `Données` in a Latin-1 locale is 0xE9), so the argument
    has to be ASCII whatever the characters are."""
    scalars = [
        *range(0x400),               # ASCII, the controls, DEL, Latin-1, Greek and Cyrillic
        0x7FF, 0x800, 0x2028, 0x2029, 0xD7FF, 0xE000, 0xFEFF, 0xFFFD, 0xFFFE, 0xFFFF,
        0x10000, 0x1F9EA, 0x10FFFF,  # and the edges of the BMP, then outside it
    ]
    text = "".join(map(chr, scalars))

    encoded = _toml_string(text)

    assert encoded.isascii()
    assert tomllib.loads(f"x = {encoded}")["x"] == text


def _mcp_settings(cfg: Config, capture: Path) -> dict[str, Any]:
    """The `-c mcp_servers.*` flags of one codex call, read back the way codex reads them."""
    record = {"name": "record_hypothesis", "description": "r", "input_schema": {"type": "object"}}
    spec = AgentCallSpec(
        route=ModelRoute(agent="generation", mode="literature", model=MODEL),
        user_blocks=[CachedBlock("go")], tools=[record],
    )
    ctx = CallContext(session_id="ses_x", task_id=None, agent="generation", action="Create")

    inv = _provider(cfg).build_invocation(spec, ctx, capture)

    mcp: dict[str, Any] = {}
    for flag, value in zip(inv.argv, inv.argv[1:], strict=False):
        if flag == "-c" and value.startswith("mcp_servers."):
            # Codex refuses an argument that is not UTF-8, and a locale decides the bytes of a
            # non-ASCII one: what reaches argv has to be ASCII, not only to read back as written.
            assert value.isascii(), value
            key, _, literal = value.partition("=")
            mcp[key] = tomllib.loads(f"v = {literal}")["v"]
    return mcp


def test_the_codex_mcp_server_is_told_where_the_run_started(
    codex_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex honors a `cwd` and Claude Code does not, so both servers are told through the
    environment: the same `.env` and `co-scientist.toml` as the rest of the run. The directory
    is in a TOML table codex parses, and a folder with an emoji in its name made it invalid."""
    lab = tmp_path / 'lab \U0001F9EA "q"'
    try:
        lab.mkdir()
    except (UnicodeEncodeError, OSError):
        pytest.skip("this filesystem cannot hold an emoji and a double quote in a name")
    capture = tmp_path / "capture"
    capture.mkdir()
    monkeypatch.chdir(lab)

    mcp = _mcp_settings(codex_cfg, capture)

    assert mcp["mcp_servers.cosci.env"]["COSCI_LAUNCH_DIR"] == str(Path.cwd())
    assert "mcp_servers.cosci.cwd" not in mcp


def test_the_codex_mcp_server_is_started_as_a_module_run_that_ignores_the_project(
    codex_cfg: Config, tmp_path: Path
) -> None:
    """Codex starts the server in the person's project, and `python -m` puts that directory first
    on the import path: a `json.py` there replaced the standard library's and the server died
    with no tools. `-P` keeps the directory off the path, so it has to reach codex's command."""
    capture = tmp_path / "capture"
    capture.mkdir()

    mcp = _mcp_settings(codex_cfg, capture)

    assert mcp["mcp_servers.cosci.command"] == sys.executable
    assert mcp["mcp_servers.cosci.args"] == ["-P", "-m", "co_scientist.mcp.server"]


def test_a_python_path_with_non_ascii_characters_reaches_codex_as_ascii(
    codex_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command is a `-c` value like the rest: a virtualenv under a folder called `Données`
    is 0xE9 in a Latin-1 locale, which codex refuses, so it is written in escapes and read back
    as the same path (`_mcp_settings` checks that what reaches argv is ASCII)."""
    python = "/home/Donn" + chr(0xE9) + "es/" + chr(0x1F9EA) + "/bin/python"
    monkeypatch.setattr(sys, "executable", python)
    capture = tmp_path / "capture"
    capture.mkdir()

    mcp = _mcp_settings(codex_cfg, capture)

    assert mcp["mcp_servers.cosci.command"] == python


def test_a_python_path_that_is_not_utf8_stops_the_call_before_codex_is_started(
    codex_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lone surrogate (a Latin-1 folder name on Linux) has no TOML escape. Written anyway, codex
    exits 0 on `mcp get` and reads the command back as the escape's text: the server never starts
    and the call runs without its tools, with nothing to say why. The call raises instead."""
    monkeypatch.setattr(sys, "executable", "/x/Donn" + chr(0xDCE9) + "es/bin/python")
    capture = tmp_path / "capture"
    capture.mkdir()

    with pytest.raises(CliBackendError, match=r"command is .* not valid UTF-8") as refused:
        _mcp_settings(codex_cfg, capture)
    # It is printed and logged as it stands, so it must not carry the lone surrogate itself.
    assert str(refused.value).encode("utf-8")


async def test_cached_input_is_priced_once_not_twice(codex_cfg: Config) -> None:
    budget = TokenBudget(cfg=codex_cfg, budget_tokens=10**9, budget_usd=1e9)
    spec = AgentCallSpec(
        route=ModelRoute(agent="generation", mode="literature", model=MODEL),
        user_blocks=[CachedBlock("go")],
    )
    ctx = CallContext(session_id="ses_x", task_id=None, agent="generation", action="Create")

    response = await _provider(codex_cfg, budget).call(spec, ctx)

    fresh = 24763 - 24448
    price = PRICE_TABLE[MODEL]
    expected = (
        fresh * price["input"] + 24448 * price["cache_read"] + 122 * price["output"]
    ) / 1_000_000
    assert response.cost_usd == pytest.approx(expected)
    # The session budget is enforced on this figure.
    assert budget.snapshot()["_global"]["used_usd"] == pytest.approx(expected)
    # `budget_tokens` counts the uncached input plus the output, not the cache reads.
    assert budget.snapshot()["_global"]["used_tokens"] == fresh + 122
    assert response.input_tokens == fresh
    assert response.cache_read == 24448
    assert response.output_tokens == 122


@pytest.mark.parametrize(
    ("usage", "uncached", "cached"),
    [
        (DOCUMENTED_USAGE, 315, 24448),
        # No cache information: nothing to subtract.
        ({"input_tokens": 100, "output_tokens": 5}, 100, 0),
        # Inconsistent counts must not produce a negative input.
        ({"input_tokens": 10, "cached_input_tokens": 50, "output_tokens": 1}, 0, 50),
    ],
)
def test_input_tokens_exclude_the_cached_part(
    codex_cfg: Config,
    tmp_path: Path,
    usage: dict[str, int],
    uncached: int,
    cached: int,
) -> None:
    outcome = _provider(codex_cfg).parse_outcome(
        stdout=_jsonl(usage), stderr="", returncode=0, capture_dir=tmp_path,
    )

    assert (outcome.input_tokens, outcome.cache_read) == (uncached, cached)
    assert outcome.output_tokens == usage["output_tokens"]
