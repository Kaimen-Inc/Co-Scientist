"""Retry semantics for both kinds of backend.

There are two failure domains in this project and they want opposite backoff:

**HTTP** (`anthropic_client.py`, `openai_client.py`) — failures arrive as SDK
exceptions carrying a status code and often a `Retry-After` header. A metered
API rate-limits per minute, so seconds of backoff suffice. `RetryPolicy` +
`with_retry` cover this half; 4xx other than 408, 409 and 429 never retries.

**Subprocess** (`cli_backend/`) — there is no HTTP client in the request path,
so failures are classified from exit codes and message text. A subscription
rate-limits over a multi-hour window, so retrying in seconds just burns
attempts: `CliRetryPolicy` + `backoff_seconds` start rate-limit backoff in the
tens of seconds and let it grow into minutes.

Neither SDK is a hard dependency of this module. `anthropic` and `openai` raise
the same exception hierarchy but share no base class, so `with_retry` looks up
each one's classes among the SDKs the process has already imported. An SDK that
was never imported cannot be what raised, so a CLI-only install, where nothing
puts an HTTP call in the path, passes through `with_retry` untouched.
"""

from __future__ import annotations

import asyncio
import math
import random
import re
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx

T = TypeVar("T")


# --------------------------------------------------------------------------- #
# HTTP backends: status-coded SDK exceptions
#
# - 429: respect Retry-After, exp backoff
# - 529 (overloaded): respect Retry-After, longer backoff
# - 5xx, and 409 (a lock timeout on the server): standard exp backoff with jitter
# - timeouts, and 408 (the server gave up waiting for the request): the same,
#   counted against `max_attempts_timeout`
# - other 4xx: never retry, propagate
#
# The SDKs retry 408, 409, 429 and 5xx by themselves, but both clients are built
# with `max_retries=0` so that `[retry]` is the only policy; it has to cover all of them.


@dataclass
class RetryPolicy:
    max_attempts_429: int = 6
    max_attempts_529: int = 8
    max_attempts_5xx: int = 5
    max_attempts_timeout: int = 3
    # Total cap across all error classes. Without this, a flapping connection
    # that cycles 429 → 529 → 5xx → timeout can retry up to
    # (6+8+5+3) = 22 times before any per-class counter trips.
    max_attempts_total: int = 12
    base_ms: int = 1000
    cap_ms: int = 60_000


class RetryExhausted(RuntimeError):
    def __init__(self, last_error: BaseException, attempts: int):
        super().__init__(f"retry exhausted after {attempts} attempts: {last_error!r}")
        self.last_error = last_error
        self.attempts = attempts


def _sdk_errors(name: str) -> tuple[type[Exception], ...]:
    """The exception class `name` from every LLM SDK this process has imported."""
    modules = (sys.modules.get(package) for package in ("anthropic", "openai"))
    return tuple(getattr(m, name) for m in modules if m is not None and hasattr(m, name))


def _transport_errors() -> tuple[type[Exception], ...]:
    """Failures with no HTTP status: the connection broke or timed out."""
    return (*_sdk_errors("APIConnectionError"), httpx.TimeoutException, httpx.NetworkError)


def _retry_after_seconds(err: Exception, cap_s: float) -> float | None:
    """The server's `Retry-After`, held to `[0, cap_s]`; None if absent or unusable.

    The cap matters: a daily-quota 429 can say "come back in 86400 seconds", and
    `inf` or `nan` parse as floats. The policy decides how long a run may wait.
    """
    headers = getattr(getattr(err, "response", None), "headers", None)
    value = headers.get("retry-after") if headers else None
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(value)  # RFC 7231 also allows an HTTP-date
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    if not math.isfinite(seconds):
        return None
    return min(max(0.0, seconds), cap_s)


def _backoff_ms(base_ms: int, cap_ms: int, attempt: int, *, full_jitter: bool = True) -> int:
    exp = min(cap_ms, base_ms * (2**attempt))
    return random.randint(0, exp) if full_jitter else exp


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
) -> T:
    """Run `fn` with the configured retry policy. Never retries 4xx (except 408, 409, 429)."""

    attempt_429 = 0
    attempt_529 = 0
    attempt_5xx = 0
    attempt_timeout = 0
    attempt_total = 0

    while True:
        try:
            return await fn()

        except _sdk_errors("APIStatusError") as e:
            status = getattr(e, "status_code", None)
            if status == 429:
                attempt_429 += 1
                attempt_total += 1
                if attempt_429 >= policy.max_attempts_429 or attempt_total >= policy.max_attempts_total:
                    raise RetryExhausted(e, attempt_total) from e
                ra = _retry_after_seconds(e, policy.cap_ms / 1000)
                delay_s = ra if ra is not None else _backoff_ms(policy.base_ms, policy.cap_ms, attempt_429) / 1000
                await asyncio.sleep(delay_s)
            elif status == 529:
                attempt_529 += 1
                attempt_total += 1
                if attempt_529 >= policy.max_attempts_529 or attempt_total >= policy.max_attempts_total:
                    raise RetryExhausted(e, attempt_total) from e
                ra = _retry_after_seconds(e, policy.cap_ms * 2 / 1000)
                delay_s = (
                    ra if ra is not None else _backoff_ms(policy.base_ms * 2, policy.cap_ms * 2, attempt_529) / 1000
                )
                await asyncio.sleep(delay_s)
            elif status == 408:
                attempt_timeout += 1
                attempt_total += 1
                if attempt_timeout >= policy.max_attempts_timeout or attempt_total >= policy.max_attempts_total:
                    raise RetryExhausted(e, attempt_total) from e
                await asyncio.sleep(
                    _backoff_ms(policy.base_ms, policy.cap_ms // 4, attempt_timeout) / 1000
                )
            elif status is not None and (500 <= status < 600 or status == 409):
                attempt_5xx += 1
                attempt_total += 1
                if attempt_5xx >= policy.max_attempts_5xx or attempt_total >= policy.max_attempts_total:
                    raise RetryExhausted(e, attempt_total) from e
                delay_s = _backoff_ms(policy.base_ms // 2 or 250, policy.cap_ms // 2, attempt_5xx) / 1000
                await asyncio.sleep(delay_s)
            else:
                # 4xx other than 408, 409 and 429: do not retry
                raise

        except _transport_errors() as e:
            attempt_timeout += 1
            attempt_total += 1
            if attempt_timeout >= policy.max_attempts_timeout or attempt_total >= policy.max_attempts_total:
                raise RetryExhausted(e, attempt_total) from e
            await asyncio.sleep(
                _backoff_ms(policy.base_ms, policy.cap_ms // 4, attempt_timeout) / 1000
            )


# --------------------------------------------------------------------------- #
# CLI backends: exit codes and message text


# Message fragments meaning "back off and try again", not "this was malformed".
RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "rate limit",
    "rate_limit",
    "usage limit",
    "quota exceeded",
    "too many requests",
    "overloaded",
)

TRANSIENT_MARKERS: tuple[str, ...] = (
    "connection error",
    "network error",
    "socket hang up",
    "econnreset",
    "etimedout",
    "fetch failed",
    "internal server error",
    "timed out",
)

# HTTP status codes only count as whole numbers. A bare substring test would read
# "502" in "prompt is too long: 215029 tokens" or "run_4290" as a rate limit, and
# then retry a call that can never succeed, with minutes of backoff each time.
_RATE_LIMIT_STATUS = re.compile(r"(?<![\w.,])(?:429|529)(?!\w)")
_TRANSIENT_STATUS = re.compile(r"(?<![\w.,])(?:502|503)(?!\w)")

# Floor/ceiling applied to rate-limit backoff, overriding the ordinary knobs.
RATE_LIMIT_BASE_MS = 30_000
RATE_LIMIT_CAP_MS = 600_000


class CliBackendError(RuntimeError):
    """The CLI ran but could not produce a usable answer."""


class CliRetryableError(CliBackendError):
    """Transient failure — worth retrying after a backoff."""


@dataclass
class CliRetryPolicy:
    """Retry knobs for subprocess backends, sourced from `[retry]` in config.

    Deliberately flatter than `RetryPolicy`: a subprocess failure has no status
    code to classify by, so there are no per-class attempt counters to keep.
    """

    max_attempts: int = 6
    base_ms: int = 1_000
    cap_ms: int = 60_000

    @classmethod
    def from_config(cls, cfg) -> CliRetryPolicy:
        return cls(
            max_attempts=max(1, cfg.retry.max_attempts_429),
            base_ms=cfg.retry.base_ms,
            cap_ms=cfg.retry.cap_ms,
        )


def is_rate_limit(message: str) -> bool:
    return _matches(message, RATE_LIMIT_MARKERS) or bool(_RATE_LIMIT_STATUS.search(message))


def is_transient(message: str) -> bool:
    return (
        is_rate_limit(message)
        or _matches(message, TRANSIENT_MARKERS)
        or bool(_TRANSIENT_STATUS.search(message))
    )


def classify_failure(message: str) -> CliBackendError:
    """Map an error string onto retryable vs terminal."""
    if is_transient(message):
        return CliRetryableError(message)
    return CliBackendError(message)


def backoff_seconds(
    attempt: int, message: str, policy: CliRetryPolicy, *, jitter: float | None = None
) -> float:
    """Exponential backoff with jitter, widened for subscription rate limits.

    `attempt` is 1-based. `jitter` is injectable so tests can be deterministic.
    """
    base_ms, cap_ms = policy.base_ms, policy.cap_ms
    if is_rate_limit(message):
        base_ms = max(base_ms, RATE_LIMIT_BASE_MS)
        cap_ms = max(cap_ms, RATE_LIMIT_CAP_MS)
    delay_ms = min(cap_ms, base_ms * (2 ** max(0, attempt - 1)))
    factor = jitter if jitter is not None else (0.5 + random.random())
    return (delay_ms / 1000.0) * factor


def _matches(text: str, markers: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(m in low for m in markers)
