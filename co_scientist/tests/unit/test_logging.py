"""Logging must never be what breaks a run.

structlog prints to the stream it was given and keeps it.
Logging set up under click's `CliRunner` was therefore bound to the runner's
stream, which a current click closes afterwards, so every later log call raised
`I/O operation on closed file` from inside the code that was logging.
A pipe whose reader has exited does the same to a real run, and so does a
process started with no stdout at all, where `sys.stdout` is None.
"""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Iterator
from typing import Any

import pytest
import structlog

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


def _no_stdout() -> None:
    """What `sys.stdout` is for a process started with its stdout closed (`cmd >&-`)."""
    return None


def test_logging_set_up_under_a_temporary_stdout_does_not_outlive_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What every CLI invocation under `CliRunner` does to the rest of the process."""
    temporary = io.StringIO()
    monkeypatch.setattr(sys, "stdout", temporary)
    setup_logging("INFO")
    log = get_logger("test")
    temporary.close()

    now = io.StringIO()
    monkeypatch.setattr(sys, "stdout", now)
    log.info("after", n=2)

    record = json.loads(now.getvalue())
    assert (record["event"], record["n"], record["level"]) == ("after", 2, "info")


@pytest.mark.parametrize(
    "stream", [_closed_stream, _BrokenPipe, _no_stdout], ids=["closed", "broken-pipe", "no-stdout"]
)
def test_a_stdout_that_cannot_be_written_drops_the_line_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, stream: Any
) -> None:
    setup_logging("INFO")
    log = get_logger("test")
    monkeypatch.setattr(sys, "stdout", stream())

    log.info("lost")  # must not raise

    working = io.StringIO()
    monkeypatch.setattr(sys, "stdout", working)
    log.info("back")  # and logging keeps working once the stream does
    assert json.loads(working.getvalue())["event"] == "back"
