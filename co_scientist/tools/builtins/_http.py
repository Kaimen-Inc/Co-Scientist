"""The one GET the literature tools share: a server that is busy is waited for, not reported."""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Mapping

import httpx

# What a server answers while it is rate limiting or briefly down. Any other status is final.
RETRY_STATUS = frozenset({429, 502, 503, 504})
ATTEMPTS = 5
# The longest one pause lasts. A tool call has 30 seconds in all (`COSCI_TOOL_TIMEOUT`) and a
# PubMed search makes two requests, so a long outage can still run into that limit: the server
# then reports a timeout in place of the refusal.
MAX_WAIT_SECONDS = 5.0


async def get_with_retry(
    client: httpx.AsyncClient, url: str, params: Mapping[str, str | int] | None = None
) -> httpx.Response:
    """GET `url`. A 429 or a gateway error is tried again, four times at most, after a pause.

    NCBI refuses the fourth request of a second with 429 and `Retry-After: 2`, and the parallel
    calls of a run share one address. Against the live API a plain GET failed 4 of 4, 6 of 6 and
    8 of 8 simultaneous searches, and none of 6 spaced ones. Five tries get 8 simultaneous
    searches through in about 12 seconds. Raises `httpx.HTTPStatusError` when the last answer is
    an error.
    """
    for attempt in range(ATTEMPTS):
        response = await client.get(url, params=params)
        if response.status_code not in RETRY_STATUS or attempt == ATTEMPTS - 1:
            break
        await _pause(_wait(response, attempt))
    response.raise_for_status()
    return response


def _wait(response: httpx.Response, attempt: int) -> float:
    """The seconds the server asks for, else 1, 2, 4 and then 5: capped, plus a little jitter so
    that calls refused together do not come back together."""
    try:
        asked = float(response.headers.get("retry-after", ""))
    except ValueError:                      # absent, or an HTTP date
        asked = math.nan
    if math.isnan(asked) or asked < 0:      # `float` takes both; `asyncio.sleep(nan)` never returns
        asked = 2.0**attempt
    return min(asked, MAX_WAIT_SECONDS) + _jitter()


def _jitter() -> float:
    return random.uniform(0.0, 0.5)


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)
