"""A CLI call must never leave its child process running.

These run real subprocesses (`python -c ...`) rather than the fake `claude`, since
what is under test is how `_spawn` treats a child that sleeps, ignores its
stdin, or exits early, not what a CLI says.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from co_scientist.config import Config
from co_scientist.llm.budgets import TokenBudget
from co_scientist.llm.cli_backend.base import CliInvocation
from co_scientist.llm.cli_backend.claude_code import ClaudeCliProvider
from co_scientist.llm.retry import CliRetryableError
from co_scientist.tools.base import ToolCtx
from co_scientist.tools.science_skills import ScienceSkillTool, SkillMeta

# Records its pid, then does whatever `mode` says.
CHILD = """
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
mode = sys.argv[2]
if mode == "sleep":
    time.sleep(60)
elif mode == "exit":
    sys.stdout.write("bye")
"""


def _provider(tmp_cfg: Config, timeout_seconds: int = 30) -> ClaudeCliProvider:
    tmp_cfg.llm.claude_cli.binary = sys.executable      # any resolvable path will do
    tmp_cfg.llm.claude_cli.timeout_seconds = timeout_seconds
    budget = TokenBudget(cfg=tmp_cfg, budget_tokens=1_000_000, budget_usd=10.0)
    return ClaudeCliProvider(tmp_cfg, db=None, budget=budget)


def _invocation(tmp_path: Path, mode: str, stdin: str = "") -> tuple[CliInvocation, Path]:
    pidfile = tmp_path / "child.pid"
    argv = [sys.executable, "-c", CHILD, str(pidfile), mode]
    return CliInvocation(argv=argv, stdin=stdin), pidfile


async def _pid_when_started(pidfile: Path) -> int:
    for _ in range(200):
        if pidfile.exists() and pidfile.read_text():
            return int(pidfile.read_text())
        await asyncio.sleep(0.05)
    raise AssertionError("the child never started")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_cancelling_a_call_terminates_the_child(tmp_cfg: Config, tmp_path: Path) -> None:
    provider = _provider(tmp_cfg)
    inv, pidfile = _invocation(tmp_path, "sleep")

    task = asyncio.create_task(provider._spawn(inv))
    pid = await _pid_when_started(pidfile)
    assert _alive(pid)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not _alive(pid), "a cancelled call left the CLI running"


async def test_a_timeout_terminates_the_child_and_is_retryable(tmp_cfg: Config, tmp_path: Path) -> None:
    provider = _provider(tmp_cfg, timeout_seconds=1)
    inv, pidfile = _invocation(tmp_path, "sleep")

    with pytest.raises(CliRetryableError, match="timed out"):
        await asyncio.wait_for(provider._spawn(inv), timeout=20)

    assert not _alive(await _pid_when_started(pidfile))


async def test_a_child_that_never_reads_a_large_prompt_still_times_out(
    tmp_cfg: Config, tmp_path: Path
) -> None:
    """Far more than a pipe buffer: `drain()` blocks until the child reads, which it never does."""
    provider = _provider(tmp_cfg, timeout_seconds=1)
    inv, pidfile = _invocation(tmp_path, "sleep", stdin="x" * 5_000_000)

    started = time.monotonic()
    with pytest.raises(CliRetryableError, match="timed out"):
        await asyncio.wait_for(provider._spawn(inv), timeout=20)

    assert time.monotonic() - started < 10
    assert not _alive(await _pid_when_started(pidfile))


def _science_skill(tmp_cfg: Config, tmp_path: Path, timeout_seconds: int) -> tuple[ScienceSkillTool, Path]:
    pidfile = tmp_path / "skill.pid"
    script = tmp_path / "run.py"
    script.write_text(
        f"import os, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n",
        encoding="utf-8",
    )
    meta = SkillMeta(
        name="slow", description="sleeps", entrypoint=script, timeout_seconds=timeout_seconds
    )
    return ScienceSkillTool(tmp_cfg, meta), pidfile


async def test_cancelling_a_science_skill_kills_its_script(tmp_cfg: Config, tmp_path: Path) -> None:
    tool, pidfile = _science_skill(tmp_cfg, tmp_path, timeout_seconds=60)

    task = asyncio.create_task(tool.call({}, ToolCtx(cfg=tmp_cfg)))
    pid = await _pid_when_started(pidfile)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not _alive(pid), "a cancelled tool call left the skill script running"


async def test_a_science_skill_timeout_kills_its_script(tmp_cfg: Config, tmp_path: Path) -> None:
    tool, pidfile = _science_skill(tmp_cfg, tmp_path, timeout_seconds=1)

    result = await asyncio.wait_for(tool.call({}, ToolCtx(cfg=tmp_cfg)), timeout=20)

    assert result.is_error
    assert "timeout" in (result.error_message or "")
    assert not _alive(await _pid_when_started(pidfile))


async def test_a_child_that_exits_before_reading_the_prompt_is_not_a_pipe_error(
    tmp_cfg: Config, tmp_path: Path
) -> None:
    """Its own output is what explains the failure, so that is what we return."""
    provider = _provider(tmp_cfg)
    inv, _ = _invocation(tmp_path, "exit", stdin="x" * 5_000_000)

    out, _err, rc = await asyncio.wait_for(provider._spawn(inv), timeout=20)

    assert out == "bye"
    assert rc == 0
