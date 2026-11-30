"""Structlog setup.

Emits JSONL to stdout only. There is no per-session log file: structlog prints
through `PrintLoggerFactory`, not stdlib logging, so a `FileHandler` attached to
the stdlib logger would stay empty. The contextvars bound with `bind`
(session_id, task_id and agent under the Supervisor, bench_id under a bench run)
propagate to every log line for free.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import time
from typing import Any, TextIO, cast

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars, unbind_contextvars
from structlog.typing import EventDict, Processor, WrappedLogger

__all__ = [
    "bind",
    "clear",
    "get_logger",
    "setup_logging",
    "unbind",
]


def _add_ts(_logger: WrappedLogger, _name: str, event_dict: EventDict) -> EventDict:
    event_dict.setdefault("ts", int(time.time() * 1000))
    return event_dict


_processors_pre: list[Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.processors.add_log_level,
    _add_ts,
    structlog.processors.StackInfoRenderer(),
    structlog.processors.format_exc_info,
]


class _Stdout:
    """A file that writes to whatever `sys.stdout` is at the moment of each write.

    structlog prints to the stream it was given and keeps it (only the process's
    original stdout is looked up again on each write). Logging set up while
    `sys.stdout` was temporary, as under click's `CliRunner`, which closes its
    stream afterwards, kept writing to a dead file, and every later log call
    raised from inside whatever it was logging about. A real run gets the same
    when the reader of its stdout pipe exits, or when it was started with no
    stdout at all (`cmd >&-`), where `sys.stdout` is None.
    A line that cannot be written is dropped instead: nothing depends on it.
    """

    def write(self, text: str) -> int:
        try:
            return sys.stdout.write(text)
        except (AttributeError, OSError, ValueError):  # no stdout, broken pipe, closed file
            return 0

    def flush(self) -> None:
        with contextlib.suppress(AttributeError, OSError, ValueError):
            sys.stdout.flush()


def setup_logging(level: str = "INFO") -> None:
    structlog.configure(
        processors=[
            *_processors_pre,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper())),
        context_class=dict,
        # structlog only ever calls `write` and `flush` on the file.
        logger_factory=structlog.PrintLoggerFactory(file=cast(TextIO, _Stdout())),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name) if name else structlog.get_logger()


# Context helpers ----------------------------------------------------------- #


def bind(**kwargs: Any) -> None:
    bind_contextvars(**kwargs)


def unbind(*keys: str) -> None:
    unbind_contextvars(*keys)


def clear() -> None:
    clear_contextvars()
