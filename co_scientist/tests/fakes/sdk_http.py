"""The HTTP library an LLM SDK is built on, for tests that put a fake transport under one."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


def sdk_http(sdk: ModuleType) -> Any:
    """The module (`httpx`, or `httpx2` for newer SDK releases) that `sdk`'s client is built on.

    anthropic 2.x refuses an `httpx` client at runtime, and openai 3.x types its
    `http_client` as an `httpx2` one. A test that hands an SDK a `MockTransport`
    has to ask which library to take it from, and to build the responses with.
    """
    default_client = sdk.DefaultAsyncHttpxClient
    name = next(
        cls.__module__.partition(".")[0]
        for cls in default_client.__mro__
        if cls.__module__.startswith("httpx")
    )
    return importlib.import_module(name)
