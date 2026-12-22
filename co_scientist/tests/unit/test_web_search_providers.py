"""Which backend web_search calls for a given set of keys, and what it does with the reply."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from co_scientist.config import Config
from co_scientist.tools import web_search
from co_scientist.tools.base import ToolCtx
from co_scientist.tools.registry import ToolRegistry

_HOSTS = {
    "keenable": "api.keenable.ai",
    "tavily": "api.tavily.com",
    "brave": "api.search.brave.com",
}


@pytest.fixture
def requests_seen(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        hits = [
            {
                "title": f"T{i}",
                "url": f"https://e.org/{i}",
                "snippet": f"s{i}",
                "published_at": "2026-12-04T00:00:00Z",
            }
            for i in range(3)
        ]
        if request.url.host == _HOSTS["brave"]:
            return httpx.Response(200, json={"web": {"results": hits}})
        return httpx.Response(200, json={"results": hits})

    real_client = httpx.AsyncClient

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(web_search.httpx, "AsyncClient", client)
    return seen


def _keys(cfg: Config, *names: str) -> None:
    for name in ("KEENABLE", "TAVILY", "BRAVE"):
        value = f"{name.lower()}-key" if name.lower() in names else ""
        setattr(cfg.secrets, f"{name}_API_KEY", value)


@pytest.mark.parametrize(
    ("provider", "keys", "expected"),
    [
        (None, ("keenable", "tavily", "brave"), "keenable"),
        (None, ("tavily",), "tavily"),
        (None, ("tavily", "brave"), "tavily"),
        (None, ("brave",), "brave"),
        ("tavily", ("keenable", "tavily"), "tavily"),
        ("brave", ("keenable", "brave"), "brave"),
        ("tavily", ("keenable",), "keenable"),
    ],
)
async def test_provider_choice(
    tmp_cfg: Config,
    requests_seen: list[httpx.Request],
    provider: str | None,
    keys: tuple[str, ...],
    expected: str,
) -> None:
    _keys(tmp_cfg, *keys)
    if provider is not None:
        tmp_cfg.web_search.provider = provider  # type: ignore[assignment]

    result = await web_search.WebSearchTool(tmp_cfg).call({"query": "q"}, ToolCtx(cfg=tmp_cfg))

    assert not result.is_error
    assert [r.url.host for r in requests_seen] == [_HOSTS[expected]]


async def test_keenable_request_and_result_shape(
    tmp_cfg: Config, requests_seen: list[httpx.Request]
) -> None:
    _keys(tmp_cfg, "keenable")

    result = await web_search.WebSearchTool(tmp_cfg).call(
        {"query": "base editing", "max_results": 2}, ToolCtx(cfg=tmp_cfg)
    )

    (request,) = requests_seen
    assert request.headers["X-API-Key"] == "keenable-key"
    body = json.loads(request.content)
    assert (body["query"], body["max_results"], body["mode"]) == ("base editing", 2, "realtime")
    assert result.content["results"] == [
        {
            "title": f"T{i}",
            "url": f"https://e.org/{i}",
            "snippet": f"s{i}",
            "published_at": "2026-12-04T00:00:00Z",
        }
        for i in range(2)
    ]


async def test_a_keenable_http_error_is_reported_to_the_agent(
    tmp_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keys(tmp_cfg, "keenable")
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        web_search.httpx,
        "AsyncClient",
        lambda **kw: real_client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={})), **kw
        ),
    )

    result = await web_search.WebSearchTool(tmp_cfg).call({"query": "q"}, ToolCtx(cfg=tmp_cfg))

    assert result.is_error
    assert "web search failed" in (result.error_message or "")


def test_a_keenable_key_alone_registers_web_search(tmp_cfg: Config) -> None:
    _keys(tmp_cfg, "keenable")

    assert "web_search" in ToolRegistry(tmp_cfg).discover()
