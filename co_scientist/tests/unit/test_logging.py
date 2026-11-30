"""Logging must never be what breaks a run.

structlog prints to the stream it was given and keeps it.
Logging set up under click's `CliRunner` was therefore bound to the runner's
stream, which a current click closes afterwards, so every later log call raised
`I/O operation on closed file` from inside the code that was logging.
A pipe whose reader has exited does the same to a real run, and so does a
process started with no stderr at all, where `sys.stderr` is None.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog

import co_scientist
from co_scientist.logging import get_logger, setup_logging


@pytest.fixture(autouse=True)
def _restore_structlog() -> Iterator[None]:
    structlog.reset_defaults()
    yield
    structlog.reset_defaults()


class _BrokenPipe(io.StringIO):
    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")


def _closed_stream() -> io.StringIO:
    stream = io.StringIO()
    stream.close()
    return stream


def _no_stderr() -> None:
    """What `sys.stderr` is for a process started with its stderr closed (`cmd 2>&-`)."""
    return None


def test_logging_set_up_under_a_temporary_stderr_does_not_outlive_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What every CLI invocation under `CliRunner` does to the rest of the process."""
    temporary = io.StringIO()
    monkeypatch.setattr(sys, "stderr", temporary)
    setup_logging("INFO")
    log = get_logger("test")
    temporary.close()

    now = io.StringIO()
    monkeypatch.setattr(sys, "stderr", now)
    log.info("after", n=2)

    record = json.loads(now.getvalue())
    assert (record["event"], record["n"], record["level"]) == ("after", 2, "info")


@pytest.mark.parametrize(
    "stream", [_closed_stream, _BrokenPipe, _no_stderr], ids=["closed", "broken-pipe", "no-stderr"]
)
def test_a_stderr_that_cannot_be_written_drops_the_line_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, stream: Any
) -> None:
    setup_logging("INFO")
    log = get_logger("test")
    monkeypatch.setattr(sys, "stderr", stream())

    log.info("lost")  # must not raise

    working = io.StringIO()
    monkeypatch.setattr(sys, "stderr", working)
    log.info("back")  # and logging keeps working once the stream does
    assert json.loads(working.getvalue())["event"] == "back"


def test_a_log_line_goes_to_stderr_and_leaves_stdout_to_what_a_command_prints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logs shared stdout with a command's output, so a person who redirected it to keep a
    result (`eval` and `status` print JSON) got the log lines in it too."""
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    setup_logging("INFO")

    get_logger("test").info("something_happened", n=1)

    assert out.getvalue() == ""
    assert json.loads(err.getvalue())["event"] == "something_happened"


def test_the_mcp_server_logs_to_stderr_because_its_stdout_is_the_protocol() -> None:
    """The CLI that launched the server reads JSON-RPC from its stdout. The tools' loggers
    print to stdout until logging is set up, so a warning from `web_fetch` (it cannot pin a
    name, it cannot write its cache) landed in the middle of the stream."""
    code = (
        "from co_scientist.mcp import server\n"
        "from co_scientist.tools import web_fetch\n"
        "async def amain():\n"
        "    web_fetch.log.warning('probe_event', n=1)\n"
        "server._amain = amain\n"
        "server.main()\n"
    )
    root = Path(co_scientist.__file__).resolve().parent.parent

    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=120,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout == ""
    events = [json.loads(line)["event"] for line in done.stderr.splitlines() if line.startswith("{")]
    assert "probe_event" in events
