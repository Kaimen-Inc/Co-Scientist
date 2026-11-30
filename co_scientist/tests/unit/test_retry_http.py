"""`with_retry` against the exceptions each LLM SDK raises.

`anthropic` and `openai` generate the same exception hierarchy but share no base
class. The default provider (OpenRouter) rides the OpenAI SDK, so retry has to
treat both packages alike or `[retry]` is inert for most users.
"""

from __future__ import annotations

import asyncio
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import anthropic
import httpx
import openai
import pytest

from co_scientist.llm.retry import RetryExhausted, RetryPolicy, with_retry

REQUEST = httpx.Request("POST", "https://llm.example/v1/chat")
SDKS = pytest.mark.parametrize("sdk", [anthropic, openai], ids=["anthropic", "openai"])


def _status_error(sdk: ModuleType, status: int, retry_after: str | None = None) -> Exception:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    response = httpx.Response(status, request=REQUEST, headers=headers)
    if status == 429:
        cls = sdk.RateLimitError
    elif status == 409:
        cls = sdk.ConflictError
    elif status >= 500:
        cls = sdk.InternalServerError
    elif status == 408:
        cls = sdk.APIStatusError  # the SDKs have no class of their own for 408
    else:
        cls = sdk.BadRequestError
    return cls("boom", response=response, body=None)


class Flaky:
    """Raises the given exceptions in order, then returns "ok"."""

    def __init__(self, *failures: Exception) -> None:
        self._failures = list(failures)
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self._failures:
            raise self._failures.pop(0)
        return "ok"


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record backoff delays instead of waiting them out."""
    recorded: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return recorded


# Tiny backoff so jittered delays stay well under every cap used below.
POLICY = RetryPolicy(base_ms=1, cap_ms=2)


@SDKS
@pytest.mark.parametrize("status", [408, 409, 429, 500, 503, 529])
async def test_retryable_statuses_are_retried(sdk, status, sleeps) -> None:
    """Both SDKs retried 408 and 409 on their own until `max_retries=0` took that away."""
    fn = Flaky(_status_error(sdk, status))

    assert await with_retry(fn, policy=POLICY) == "ok"
    assert fn.calls == 2
    assert len(sleeps) == 1


@SDKS
@pytest.mark.parametrize("error", ["APIConnectionError", "APITimeoutError"])
async def test_transport_failures_are_retried(sdk, error, sleeps) -> None:
    fn = Flaky(getattr(sdk, error)(request=REQUEST))

    assert await with_retry(fn, policy=POLICY) == "ok"
    assert fn.calls == 2


@SDKS
@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_client_errors_are_never_retried(sdk, status, sleeps) -> None:
    error = _status_error(sdk, status)
    fn = Flaky(error, error)

    with pytest.raises(type(error)):
        await with_retry(fn, policy=POLICY)

    assert fn.calls == 1
    assert sleeps == []


@SDKS
async def test_retry_gives_up_after_the_per_class_limit(sdk, sleeps) -> None:
    policy = RetryPolicy(max_attempts_429=3, base_ms=1, cap_ms=2)
    fn = Flaky(*[_status_error(sdk, 429) for _ in range(10)])

    with pytest.raises(RetryExhausted) as caught:
        await with_retry(fn, policy=policy)

    assert fn.calls == 3
    assert caught.value.attempts == 3


@SDKS
async def test_a_request_timeout_status_counts_against_the_timeout_budget(sdk, sleeps) -> None:
    policy = RetryPolicy(max_attempts_timeout=2, max_attempts_5xx=9, base_ms=1, cap_ms=2)
    fn = Flaky(*[_status_error(sdk, 408) for _ in range(10)])

    with pytest.raises(RetryExhausted):
        await with_retry(fn, policy=policy)

    assert fn.calls == 2


@SDKS
async def test_a_conflict_status_counts_against_the_server_error_budget(sdk, sleeps) -> None:
    policy = RetryPolicy(max_attempts_5xx=2, max_attempts_timeout=9, base_ms=1, cap_ms=2)
    fn = Flaky(*[_status_error(sdk, 409) for _ in range(10)])

    with pytest.raises(RetryExhausted):
        await with_retry(fn, policy=policy)

    assert fn.calls == 2


@SDKS
async def test_httpx_transport_errors_are_retried(sdk, sleeps) -> None:
    fn = Flaky(httpx.ConnectError("refused"))

    assert await with_retry(fn, policy=POLICY) == "ok"


@SDKS
async def test_the_servers_retry_after_is_honoured(sdk, sleeps) -> None:
    policy = RetryPolicy(base_ms=1, cap_ms=60_000)

    await with_retry(Flaky(_status_error(sdk, 429, retry_after="7")), policy=policy)

    assert sleeps == [7.0]


@SDKS
@pytest.mark.parametrize("retry_after", ["86400", "1e9", "inf", "nan"])
async def test_an_absurd_retry_after_cannot_stall_the_run(sdk, retry_after, sleeps) -> None:
    """A daily-quota 429 once slept a day; inf and nan slept forever."""
    policy = RetryPolicy(base_ms=1, cap_ms=60_000)

    await with_retry(
        Flaky(_status_error(sdk, 429, retry_after=retry_after)), policy=policy
    )

    assert len(sleeps) == 1
    assert 0.0 <= sleeps[0] <= 60.0


async def test_an_http_date_retry_after_is_honoured_and_capped(sleeps) -> None:
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    in_ten_seconds = format_datetime(datetime.now(UTC) + timedelta(seconds=10), usegmt=True)
    policy = RetryPolicy(base_ms=1, cap_ms=60_000)

    await with_retry(
        Flaky(_status_error(anthropic, 429, retry_after=in_ten_seconds)), policy=policy
    )

    assert 8.0 <= sleeps[0] <= 10.0


def _client_kwargs(provider: str, sdk_class: str) -> dict[str, Any]:
    """The kwargs `get_provider(provider)` hands the SDK constructor."""
    from co_scientist.config import Config
    from co_scientist.llm.provider import get_provider

    cfg = Config()
    cfg.llm.provider = provider
    cfg.secrets.ANTHROPIC_API_KEY = "sk-ant-fake"
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    with patch(sdk_class) as constructor:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    return dict(constructor.call_args.kwargs)


def test_the_openai_client_leaves_retrying_to_the_policy() -> None:
    """The SDK retries twice on its own, which would stack under `with_retry`."""
    kwargs = _client_kwargs("openrouter", "openai.AsyncOpenAI")

    assert kwargs["max_retries"] == 0


def test_the_anthropic_client_leaves_retrying_to_the_policy() -> None:
    kwargs = _client_kwargs("anthropic", "co_scientist.llm.anthropic_client.AsyncAnthropic")

    assert kwargs["max_retries"] == 0
