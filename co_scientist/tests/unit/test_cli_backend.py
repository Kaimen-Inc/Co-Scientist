"""Tests for the CLI-driven backends.

Everything here runs against a fake `claude` binary, so the suite is
deterministic and costs no subscription quota. The one test that matters most
is `test_api_keys_are_stripped_from_the_subprocess_environment`: if that
regresses, the project silently goes back to metered API billing, which is
precisely what this backend exists to avoid.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from co_scientist.config import Config
from co_scientist.llm.budgets import TokenBudget
from co_scientist.llm.cli_backend.base import (
    BILLING_ENV_VARS,
    build_message,
    read_capture,
    sanitized_env,
)
from co_scientist.llm.cli_backend.claude_code import (
    ClaudeCliProvider,
    build_prompt,
    effort_for_thinking_tokens,
)
from co_scientist.llm.retry import CliBackendError, CliRetryableError
from co_scientist.llm.routing import ModelRoute
from co_scientist.llm.types import (
    AgentCallSpec,
    CachedBlock,
    CallContext,
    CaptureBundle,
)

RECORD_TOOL = {
    "name": "record_hypothesis",
    "description": "record it",
    "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}},
}
SEARCH_TOOL = {"name": "pubmed_search", "description": "search", "input_schema": {}}


# --------------------------------------------------------------------------- #
# fixtures


@pytest.fixture
def fake_claude(tmp_path: Path) -> Path:
    """An executable that impersonates `claude -p`."""
    from co_scientist.tests.fakes import fake_claude as module

    launcher = tmp_path / "fake-claude"
    launcher.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{Path(module.__file__)}" "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return launcher


@pytest.fixture
def cli_cfg(tmp_cfg: Config, fake_claude: Path) -> Config:
    tmp_cfg.llm.provider = "claude_cli"
    tmp_cfg.llm.claude_cli.binary = str(fake_claude)
    tmp_cfg.llm.claude_cli.timeout_seconds = 30
    return tmp_cfg


@pytest.fixture
async def provider(cli_cfg: Config, conn) -> ClaudeCliProvider:
    from co_scientist.models import ResearchPlan, Session
    from co_scientist.storage.repos import sessions as sess_repo

    now = datetime.now(UTC)
    await sess_repo.insert(conn, Session(
        id="ses_test", created_at=now, updated_at=now, status="running",
        research_goal="g", research_plan=ResearchPlan(objective="g"),
        config_snapshot={}, budget_tokens=1_000_000, budget_usd=10.0,
        wall_deadline=now + timedelta(hours=1),
    ))
    budget = TokenBudget(cfg=cli_cfg, budget_tokens=1_000_000, budget_usd=10.0)
    return ClaudeCliProvider(cli_cfg, db=conn, budget=budget)


def _spec(**kw: Any) -> AgentCallSpec:
    return AgentCallSpec(
        route=kw.pop("route", ModelRoute(
            agent="generation", mode="literature", model="opus", thinking_tokens=4000,
        )),
        system_blocks=kw.pop("system_blocks", [CachedBlock("You are the generation agent.")]),
        user_blocks=kw.pop("user_blocks", [CachedBlock("Find a hypothesis.")]),
        tools=kw.pop("tools", [SEARCH_TOOL, RECORD_TOOL]),
        **kw,
    )


def _ctx(task_id: str | None = None) -> CallContext:
    # task_id stays None: transcripts carry a FK to tasks, and these tests
    # exercise the backend rather than the scheduler.
    return CallContext(
        session_id="ses_test", task_id=task_id, agent="generation", action="Create",
    )


def _behave(monkeypatch: pytest.MonkeyPatch, **behavior: Any) -> None:
    monkeypatch.setenv("FAKE_CLI_BEHAVIOR", json.dumps(behavior))


# --------------------------------------------------------------------------- #
# billing safety


def test_billing_env_vars_are_stripped() -> None:
    import os

    for var in BILLING_ENV_VARS:
        os.environ[var] = "leaked"
    try:
        env = sanitized_env()
        for var in BILLING_ENV_VARS:
            assert var not in env, f"{var} would make the CLI bill an API key"
    finally:
        for var in BILLING_ENV_VARS:
            os.environ.pop(var, None)


# Everything here makes an installed agent CLI use a metered credential or
# endpoint instead of its subscription login. The names come from the
# environment variables embedded in claude 2.1.332 and codex-cli 0.167.0.
AMBIENT_CREDENTIALS = (
    # Claude Code: API keys, endpoints, and the cloud-provider switches.
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_GATEWAY",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
    "AWS_BEARER_TOKEN_BEDROCK",
    # Codex.
    "CODEX_API_KEY",
    "CODEX_ACCESS_TOKEN",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    # Names no list has seen yet. The CLIs keep adding switches, so whole
    # families are scrubbed rather than a fixed list of names.
    "ANTHROPIC_SOME_FUTURE_SWITCH",
    "CLAUDE_CODE_USE_SOME_FUTURE_PROVIDER",
    "OPENAI_ORG_ID",
)


@pytest.mark.parametrize("var", AMBIENT_CREDENTIALS)
def test_ambient_credentials_are_stripped(
    var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(var, "sentinel-should-not-reach-the-cli")

    assert var not in sanitized_env()


def test_the_subscription_token_and_the_rest_of_the_environment_survive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scrubbing too much would sign the user out or break the CLI's setup."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sentinel-subscription-token")
    monkeypatch.setenv("CODEX_HOME", "/elsewhere/codex-home")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")

    env = sanitized_env()

    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "sentinel-subscription-token"
    assert env["CODEX_HOME"] == "/elsewhere/codex-home"
    assert env["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert env["PATH"]


async def test_api_keys_are_stripped_from_the_subprocess_environment(
    provider: ClaudeCliProvider, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The whole point of this backend: no call may be billed to an API key.

    Checked in the real child process, with every switch the installed CLIs
    honor set at once, and with the subscription token alongside.
    """
    dump = tmp_path / "dump.json"
    for var in AMBIENT_CREDENTIALS:
        monkeypatch.setenv(var, "sentinel-should-not-reach-the-cli")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sentinel-subscription-token")
    monkeypatch.setenv("FAKE_CLI_DUMP", str(dump))
    _behave(monkeypatch, records=[["record_hypothesis", {"title": "T"}]])

    await provider.call(_spec(), _ctx())

    child_env = json.loads(dump.read_text())["env"]
    assert [v for v in AMBIENT_CREDENTIALS if v in child_env] == []
    assert child_env["CLAUDE_CODE_OAUTH_TOKEN"] == "sentinel-subscription-token"
    assert child_env["PATH"]


# --------------------------------------------------------------------------- #
# command construction


def test_command_replaces_the_system_prompt_and_disables_builtin_tools(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    inv = provider.build_invocation(_spec(), _ctx(), tmp_path)

    assert "-p" in inv.argv
    assert inv.argv[inv.argv.index("--output-format") + 1] == "json"
    assert inv.argv[inv.argv.index("--model") + 1] == "opus"
    # Replacing rather than appending is what avoids ~19k tokens of harness
    # scaffolding on every call.
    assert "--system-prompt" in inv.argv
    assert "--append-system-prompt" not in inv.argv
    # Built-ins off so every tool call is recorded by our MCP server.
    assert inv.argv[inv.argv.index("--tools") + 1] == ""


def test_command_can_append_instead_of_replacing_the_system_prompt(
    provider: ClaudeCliProvider, cli_cfg: Config, tmp_path: Path
) -> None:
    cli_cfg.llm.claude_cli.replace_system_prompt = False

    inv = provider.build_invocation(_spec(), _ctx(), tmp_path)

    assert "--append-system-prompt" in inv.argv
    assert "--system-prompt" not in inv.argv


def test_mcp_config_wires_the_capture_dir_and_allowlists_only_our_tools(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    inv = provider.build_invocation(_spec(), _ctx(), tmp_path)

    assert "--strict-mcp-config" in inv.argv
    mcp = json.loads(inv.argv[inv.argv.index("--mcp-config") + 1])
    server = mcp["mcpServers"]["cosci"]
    assert server["env"]["COSCI_CAPTURE_DIR"] == str(tmp_path)
    assert server["env"]["COSCI_RECORD_TOOLS"] == "record_hypothesis"
    assert server["env"]["COSCI_AGENT"] == "generation"
    # Claude Code ignores a `cwd` here and starts the server in the call's empty directory,
    # so the server is told where `co-scientist` was started and goes there itself.
    assert server["env"]["COSCI_LAUNCH_DIR"] == str(Path.cwd())
    assert "cwd" not in server

    allowed = inv.argv[inv.argv.index("--allowedTools") + 1].split(",")
    assert set(allowed) == {"mcp__cosci__record_hypothesis", "mcp__cosci__pubmed_search"}


@pytest.mark.parametrize("how", ["deleted", "not valid UTF-8"])
def test_a_launch_directory_the_server_cannot_be_told_is_left_out(
    provider: ClaudeCliProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A deleted directory cannot be entered. On Linux a Latin-1 folder name comes back from
    `os.getcwd()` with a surrogate in it: TOML has no escape for it (codex would refuse to
    start, and every call would fail), and Claude Code turns the surrogate into U+FFFD."""
    if how == "deleted":
        gone = tmp_path / "gone"
        gone.mkdir()
        monkeypatch.chdir(gone)
        gone.rmdir()
    else:
        monkeypatch.setattr("os.getcwd", lambda: "/x/Donn\udce9es")

    server = provider.mcp_config(
        capture_dir=tmp_path, record_tools=["record_hypothesis"], agent="generation", ctx=_ctx()
    )["mcpServers"]["cosci"]

    assert "COSCI_LAUNCH_DIR" not in server["env"]


@pytest.mark.parametrize("what", ["command", "COSCI_CAPTURE_DIR"])
def test_a_path_the_server_config_cannot_carry_is_refused_not_garbled(
    provider: ClaudeCliProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """Unlike the launch directory, the interpreter and the capture directory cannot be left
    out. Written with a surrogate in it, the path is one that does not exist (codex reads the
    escape back as text, Claude Code makes it U+FFFD): the server never starts and the call runs
    without its tools. The call says what is wrong instead."""
    folder = "/x/Donn" + chr(0xDCE9) + "es"      # a Latin-1 name on Linux
    capture = tmp_path
    if what == "command":
        monkeypatch.setattr(sys, "executable", folder + "/bin/python")
    else:
        capture = Path(folder) / "cosci-capture"

    with pytest.raises(CliBackendError, match=rf"{what} is .* not valid UTF-8") as refused:
        provider.mcp_config(
            capture_dir=capture, record_tools=["record_hypothesis"], agent="generation", ctx=_ctx()
        )
    # The message is printed and logged as it stands: it names the path with its escapes, not with
    # the lone surrogate, which no UTF-8 stream can write.
    assert str(refused.value).encode("utf-8")


@pytest.mark.parametrize("executable", [None, ""])
def test_a_python_that_cannot_name_its_executable_stops_the_call(
    provider: ClaudeCliProvider,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    executable: str | None,
) -> None:
    """`sys.executable` is None or empty when Python cannot find its own binary (an embedded one).
    An empty `command` is one codex reads back without complaint and never starts, and None came
    out of the guard as an AttributeError instead of the error every other path it cannot carry
    gets."""
    monkeypatch.setattr(sys, "executable", executable)

    with pytest.raises(CliBackendError, match=r"sys\.executable is empty"):
        provider.mcp_config(
            capture_dir=tmp_path, record_tools=["record_hypothesis"], agent="generation", ctx=_ctx()
        )


def test_calls_without_research_tools_expose_none_to_the_server(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """Metareview and parse_goal must not be handed a search tool."""
    inv = provider.build_invocation(_spec(tools=[RECORD_TOOL]), _ctx(), tmp_path)

    mcp = json.loads(inv.argv[inv.argv.index("--mcp-config") + 1])
    assert mcp["mcpServers"]["cosci"]["env"]["COSCI_AGENT"] == ""


def test_a_call_leaves_the_runners_own_claude_code_setup_out(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """Measured on Claude Code 2.1.332 with 33 connector servers and three hooks: a call with
    our four tool schemas read 5,917 input tokens before, 2,617 after, and the model could
    quote the person's global CLAUDE.md before and not after. Without these every call would
    also be saved in their `claude --resume` list."""
    inv = provider.build_invocation(_spec(), _ctx(), tmp_path)

    assert inv.argv[inv.argv.index("--setting-sources") + 1] == "project"
    for flag in ("--no-session-persistence", "--strict-mcp-config"):
        assert flag in inv.argv


def test_a_call_runs_in_its_own_empty_directory(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """The `project` settings source is the working directory's, so a call started from a
    directory with a `.claude` folder or a CLAUDE.md of its own must not read it."""
    inv = provider.build_invocation(_spec(), _ctx(), tmp_path)

    assert inv.cwd == str(tmp_path)


def test_safe_mode_is_not_used_because_it_drops_our_own_mcp_server(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """On 2.1.332 `--safe-mode` also disables the servers named by `--mcp-config`: the model
    answered "No MCP tools are available in this session", so every generation call ended
    without a record and a live run produced no hypotheses."""
    inv = provider.build_invocation(_spec(), _ctx(), tmp_path)

    assert "--safe-mode" not in inv.argv
    assert "--bare" not in inv.argv         # it would also stop reading the OAuth login


def test_a_call_with_no_tools_still_loads_no_mcp_server_of_the_runners(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """Without `--strict-mcp-config` such a call loaded every server the person has
    configured, claude.ai connectors included, and read 66,109 input tokens for one word."""
    inv = provider.build_invocation(_spec(tools=[]), _ctx(), tmp_path)

    assert "--strict-mcp-config" in inv.argv
    assert json.loads(inv.argv[inv.argv.index("--mcp-config") + 1]) == {"mcpServers": {}}
    assert "--allowedTools" not in inv.argv


@pytest.mark.parametrize("text,too_old", [
    ("2.1.332 (Claude Code)", False),
    ("2.1.323 (Claude Code)", False),       # the oldest release the flags are checked against
    ("2.1.322 (Claude Code)", True),
    ("2.1.99 (Claude Code)", True),         # numbers compare as numbers, not as text
    ("2.0.77 (Claude Code)", True),
    ("1.0.128 (Claude Code)", True),
    ("2.2.0 (Claude Code)", False),
    ("10.0.0", False),
    ("a build that names no version", False),
    ("", False),
    (None, False),
])
def test_only_a_release_older_than_the_checked_one_is_too_old(
    text: str | None, too_old: bool
) -> None:
    from co_scientist.llm.cli_backend.claude_code import is_too_old

    assert is_too_old(text) is too_old


def test_prompt_goes_over_stdin_not_argv(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """Meta-review prompts carry dozens of reviews; argv has a length limit."""
    big = "x" * 200_000
    inv = provider.build_invocation(
        _spec(user_blocks=[CachedBlock(big)]), _ctx(), tmp_path,
    )

    assert big in inv.stdin
    assert not any(big in arg for arg in inv.argv)


@pytest.mark.parametrize("tokens,expected", [
    (0, "low"), (1, "low"), (4_000, "medium"), (6_000, "high"),
    (8_000, "high"), (12_000, "xhigh"), (16_000, "xhigh"), (32_000, "max"),
])
def test_thinking_budgets_map_onto_effort_tiers(tokens: int, expected: str) -> None:
    assert effort_for_thinking_tokens(tokens) == expected


def test_forced_tool_choice_becomes_a_prompt_instruction() -> None:
    """Headless mode has no tool_choice flag, so the demand must be in words."""
    spec = _spec(tool_choice={"type": "tool", "name": "record_hypothesis"})

    prompt = build_prompt(spec)

    assert "record_hypothesis" in prompt
    assert "MUST" in prompt


def test_prompt_renders_a_prior_tool_thread() -> None:
    spec = _spec(extra_messages=[
        {"role": "assistant", "content": [
            {"type": "tool_use", "name": "pubmed_search", "input": {"q": "gut"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "content": "found 3 papers"},
        ]},
    ])

    prompt = build_prompt(spec)

    assert "pubmed_search" in prompt
    assert "found 3 papers" in prompt


# --------------------------------------------------------------------------- #
# output parsing


def test_parse_reads_usage_cost_and_turns(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    stdout = json.dumps({
        "is_error": False, "result": "hello", "num_turns": 4,
        "total_cost_usd": 0.25, "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10, "output_tokens": 20,
            "cache_creation_input_tokens": 30, "cache_read_input_tokens": 40,
        },
    })

    outcome = provider.parse_outcome(
        stdout=stdout, stderr="", returncode=0, capture_dir=tmp_path,
    )

    assert outcome.text == "hello"
    assert (outcome.input_tokens, outcome.output_tokens) == (10, 20)
    assert (outcome.cache_write, outcome.cache_read) == (30, 40)
    assert outcome.num_turns == 4
    assert outcome.reported_cost_usd == 0.25


def test_parse_tolerates_a_warning_line_before_the_json(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    stdout = 'Warning: no stdin data received in 3s\n{"is_error": false, "result": "ok"}'

    outcome = provider.parse_outcome(
        stdout=stdout, stderr="", returncode=0, capture_dir=tmp_path,
    )

    assert outcome.text == "ok"


def test_rate_limit_is_classified_retryable(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    stdout = json.dumps({
        "is_error": True, "subtype": "error_during_execution",
        "result": "Claude usage limit reached. Try again later.",
    })

    with pytest.raises(CliRetryableError):
        provider.parse_outcome(
            stdout=stdout, stderr="", returncode=0, capture_dir=tmp_path,
        )


def test_bad_model_is_classified_terminal(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    stdout = json.dumps({
        "is_error": True, "subtype": "error_during_execution",
        "result": "unknown model 'nope'",
    })

    with pytest.raises(CliBackendError) as e:
        provider.parse_outcome(
            stdout=stdout, stderr="", returncode=0, capture_dir=tmp_path,
        )
    assert not isinstance(e.value, CliRetryableError)


def test_a_failure_the_cli_reports_with_a_success_subtype_is_not_labelled_a_success(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """Claude Code ends a call it refused (not logged in, say) normally, so its JSON says
    `subtype: "success"` with `is_error: true` and the reason as the result. "claude error
    [success]" read as a contradiction."""
    stdout = json.dumps({
        "is_error": True, "subtype": "success", "result": "Not logged in - Please run /login",
    })

    with pytest.raises(CliBackendError) as e:
        provider.parse_outcome(stdout=stdout, stderr="", returncode=0, capture_dir=tmp_path)

    assert str(e.value) == "claude error: Not logged in - Please run /login"


def test_a_failure_subtype_that_says_something_stays_in_the_message(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    stdout = json.dumps({
        "is_error": True, "subtype": "error_max_turns", "result": "too many turns",
    })

    with pytest.raises(CliBackendError) as e:
        provider.parse_outcome(stdout=stdout, stderr="", returncode=0, capture_dir=tmp_path)

    assert str(e.value) == "claude error [error_max_turns]: too many turns"


# --------------------------------------------------------------------------- #
# capture → response


def test_read_capture_collects_records_and_urls(tmp_path: Path) -> None:
    (tmp_path / "record-0001-record_hypothesis.json").write_text(
        json.dumps({"tool": "record_hypothesis", "input": {"title": "A"}})
    )
    (tmp_path / "tools.jsonl").write_text(
        json.dumps({"name": "pubmed_search", "args": {}, "is_error": False,
                    "duration_ms": 3, "urls": ["https://a.example"]}) + "\n"
    )

    bundle = read_capture(tmp_path)

    assert bundle.records == [("record_hypothesis", {"title": "A"})]
    assert bundle.seen_urls == {"https://a.example"}
    assert bundle.tool_calls[0]["name"] == "pubmed_search"


def test_read_capture_survives_a_truncated_line(tmp_path: Path) -> None:
    (tmp_path / "tools.jsonl").write_text('{"name": "a", "urls": []}\n{"name": tru')

    bundle = read_capture(tmp_path)

    assert [c["name"] for c in bundle.tool_calls] == ["a"]


def test_records_become_tool_use_blocks_agents_can_find() -> None:
    """`agents/base.py` locates structured output by scanning for tool_use."""
    from co_scientist.agents.base import BaseAgent
    from co_scientist.llm.cli_backend.base import CliOutcome
    from co_scientist.llm.types import LLMResponse

    outcome = CliOutcome(text="prose", input_tokens=1, output_tokens=2)
    capture = CaptureBundle(records=[("record_hypothesis", {"title": "T"})])

    message = build_message(_spec(), outcome, capture)
    response = LLMResponse(
        raw=message, transcript_id="t", cost_usd=0.0,
        input_tokens=1, output_tokens=2, cache_read=0, cache_write=0,
    )

    assert BaseAgent._final_tool_use(response, "record_hypothesis") == {"title": "T"}
    assert BaseAgent._final_text(response) == "prose"


# --------------------------------------------------------------------------- #
# end-to-end through the fake binary


async def test_call_roundtrip_records_a_transcript_and_returns_the_record(
    provider: ClaudeCliProvider, conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    _behave(
        monkeypatch,
        text="I found one.",
        records=[["record_hypothesis", {"title": "SCFA depletion"}]],
        tools=[{"name": "pubmed_search", "urls": ["https://pubmed.example/1"]}],
    )

    response = await provider.call(_spec(), _ctx())

    from co_scientist.agents.base import BaseAgent

    assert BaseAgent._final_tool_use(response, "record_hypothesis") == {
        "title": "SCFA depletion"
    }
    assert response.capture is not None
    assert response.capture.seen_urls == {"https://pubmed.example/1"}
    assert response.num_turns == 2
    assert response.cost_usd == pytest.approx(0.0178)

    async with conn.execute(
        "SELECT agent, model, input_tokens, cost_usd FROM transcripts"
    ) as cur:
        rows = await cur.fetchall()
    assert len(rows) == 1
    assert rows[0]["agent"] == "generation"
    assert rows[0]["model"] == "opus"


async def test_a_binary_named_by_a_relative_path_still_runs(
    provider: ClaudeCliProvider,
    cli_cfg: Config,
    fake_claude: Path,
    conn,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A call runs in its own empty directory, and a program named by a relative path is
    looked up from there. `shutil.which` returns `bin/claude` as it was given, so
    `doctor` found it from the person's directory and every call failed."""
    launcher = tmp_path / "project" / "bin" / "claude"
    launcher.parent.mkdir(parents=True)
    shutil.copy(fake_claude, launcher)
    monkeypatch.chdir(tmp_path / "project")
    cli_cfg.llm.claude_cli.binary = "bin/claude"
    relative = ClaudeCliProvider(
        cli_cfg, db=conn, budget=TokenBudget(cfg=cli_cfg, budget_tokens=10**6, budget_usd=10.0)
    )
    _behave(monkeypatch, records=[["record_hypothesis", {"title": "T"}]])

    response = await relative.call(_spec(), _ctx())

    from co_scientist.agents.base import BaseAgent

    assert BaseAgent._final_tool_use(response, "record_hypothesis") == {"title": "T"}


async def test_the_token_budget_counts_uncached_input_plus_output_only(
    provider: ClaudeCliProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`claude` reports cache reads and writes beside `input_tokens`; `budget_usd` prices
    them, but they do not use up `[run] budget_tokens`."""
    _behave(
        monkeypatch,
        text="ok",
        usage={
            "input_tokens": 12, "output_tokens": 7,
            "cache_creation_input_tokens": 19_000, "cache_read_input_tokens": 24_000,
        },
    )

    await provider.call(_spec(), _ctx())

    assert provider._budget.snapshot()["_global"]["used_tokens"] == 12 + 7


async def test_failed_call_releases_its_budget_reservation(
    provider: ClaudeCliProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leaked reservation would permanently shrink the agent's share."""
    _behave(monkeypatch, mode="error", text="unknown model 'nope'")

    for _ in range(5):
        with pytest.raises(CliBackendError):
            await provider.call(_spec(), _ctx())

    # If each failure had leaked its reservation, generation's share would be
    # exhausted by now and this call would be refused before it ever spawned.
    _behave(monkeypatch, records=[["record_hypothesis", {"title": "T"}]])
    response = await provider.call(_spec(), _ctx())

    assert response.capture is not None
    assert response.capture.records == [("record_hypothesis", {"title": "T"})]


async def test_a_call_that_cannot_make_its_capture_directory_releases_its_reservation(
    provider: ClaudeCliProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reservation was made before the directory, and only the `try` after it gave it back: a
    full disk or an unwritable TMPDIR kept the tokens and dollars reserved for good, and the
    agent's next call found its share smaller."""
    import errno
    import tempfile

    def refuse(*args: object, **kwargs: object) -> str:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(tempfile, "mkdtemp", refuse)

    with pytest.raises(OSError, match="No space left"):
        await provider.call(_spec(), _ctx())

    snap = provider._budget.snapshot()
    assert snap["_global"]["reserved_tokens"] == 0
    assert snap["_global"]["reserved_usd"] == 0
    assert snap["generation"]["reserved_tokens"] == 0


async def test_unparseable_output_is_reported_not_swallowed(
    provider: ClaudeCliProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    _behave(monkeypatch, mode="garbage")

    with pytest.raises(CliBackendError):
        await provider.call(_spec(), _ctx())


async def test_a_lingering_grandchild_does_not_wedge_the_call(
    provider: ClaudeCliProvider, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: the CLI spawns our MCP server, which inherits the stdout
    fd. If output were captured through a pipe, `communicate()` would wait for
    EOF — which cannot arrive while the grandchild holds that fd — and the
    call would hang until the timeout. Observed live as a ranking task sitting
    idle with no CLI process running.
    """
    import asyncio

    # A fake CLI that leaves a child holding stdout open after it exits.
    launcher = tmp_path / "fake-claude-with-orphan"
    launcher.write_text(
        "#!/bin/sh\n"
        "cat >/dev/null\n"                       # consume the prompt
        "sleep 30 &\n"                           # orphan inherits stdout
        'printf \'{"is_error":false,"result":"done","num_turns":1}\\n\'\n'
        "exit 0\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    provider._binary = str(launcher)
    provider._backend_cfg.timeout_seconds = 25

    # Must finish in about as long as the CLI itself takes, not the orphan's
    # lifetime and not the configured timeout.
    response = await asyncio.wait_for(provider.call(_spec(tools=[]), _ctx()), timeout=15)

    assert response.raw.content[0].text == "done"


async def test_a_hung_cli_is_killed_at_the_timeout(
    provider: ClaudeCliProvider, tmp_path: Path
) -> None:
    """A wedged CLI must not hold a worker forever — bound it and move on."""
    import asyncio

    launcher = tmp_path / "fake-claude-hang"
    launcher.write_text("#!/bin/sh\ncat >/dev/null\nsleep 60\n", encoding="utf-8")
    launcher.chmod(0o755)
    provider._binary = str(launcher)
    provider._backend_cfg.timeout_seconds = 1
    provider._retry.max_attempts = 1

    # Attempts are exhausted, so the retryable timeout surfaces wrapped.
    with pytest.raises(CliBackendError) as e:
        await asyncio.wait_for(provider.call(_spec(tools=[]), _ctx()), timeout=20)

    assert "timed out" in str(e.value)
