"""web_fetch: caps that hold, redirects that are checked, results that are never silently empty.

DNS and HTTP are faked (tests/fakes/net.py), so nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import io
import json
import socket
import ssl
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpcore
import httpx
import pytest

from co_scientist.config import Config
from co_scientist.tests.fakes.net import fake_dns, mock_http
from co_scientist.tools.base import ToolCtx, ToolResult
from co_scientist.tools.urls import extract_urls
from co_scientist.tools.web_fetch import WebFetchTool, _CannotPin, _client, _pin, _Pinned

PUBLIC = {
    "pub.example": ["93.184.216.34"],
    "doi.example": ["93.184.216.35"],
    "other.example": ["93.184.216.36"],
}
PAGE = (
    "<html><head><title>Gut barrier</title></head><body><article><p>"
    + "Butyrate restores tight junction integrity in Caco-2 monolayers. " * 20
    + "</p></article></body></html>"
).encode()


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config()
    c.storage.data_dir = str(tmp_path)
    return c


@pytest.fixture(autouse=True)
def dns(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return fake_dns(monkeypatch, PUBLIC)


@pytest.fixture(autouse=True)
def proxies(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The proxy settings the process sees, empty unless a test fills them in: a proxy in
    the developer's environment changes how requests are made. httpx binds `getproxies`
    when it is imported, so it is replaced there as well as in urllib."""
    settings: dict[str, str] = {}
    monkeypatch.setattr(urllib.request, "getproxies", lambda: settings)
    monkeypatch.setattr("httpx._utils.getproxies", lambda: settings)
    return settings


def _ctx(cfg: Config, session: str | None = "ses_wf") -> ToolCtx:
    return ToolCtx(cfg=cfg, session_id=session)


async def _fetch(cfg: Config, url: str, **args: Any) -> ToolResult:
    return await WebFetchTool(cfg).call({"url": url, **args}, _ctx(cfg))


def _html(body: bytes = PAGE, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/html", **(headers or {})}, content=body
    )


def _named(req: httpx.Request) -> str:
    """The URL the tool meant to fetch. The request itself is made to an address, with
    the name in the Host header."""
    return f"{req.url.scheme}://{req.headers['host']}{req.url.raw_path.decode()}"


def _page_and_record(seen: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    """A handler that answers with a page and notes the URL it was asked for."""

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(_named(req))
        return _html()

    return handler


def _pdf(text_ops: bytes = b"BT /F1 14 Tf 20 100 Td (Butyrate restores tight junction integrity.) Tj ET",
         cmap: bytes | None = None) -> bytes:
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica" + (b" /ToUnicode 6 0 R" if cmap else b"") + b" >>"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(text_ops) + text_ops + b"\nendstream",
        font,
    ]
    if cmap:
        objs.append(b"<< /Length %d >>\nstream\n" % len(cmap) + cmap + b"\nendstream")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + o + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Root 1 0 R /Size %d >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


# a font map sending the glyph code 'A' to a lone UTF-16 surrogate, as real PDFs do
SURROGATE_CMAP = (
    b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
    b"/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
    b"1 begincodespacerange <00> <FF> endcodespacerange\n"
    b"2 beginbfchar\n<41> <D835>\n<42> <0042>\nendbfchar\n"
    b"endcmap CMapName currentdict /CMap defineresource pop end end"
)


# --------------------------------------------------------------------------- #
# SSRF: every hop is checked, and a hop's body is never read


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["100.100.100.200", "100.64.0.1", "[::ffff:100.100.100.200]"])
async def test_cgnat_and_cloud_metadata_targets_are_refused_before_any_request(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    seen: list[str] = []
    mock_http(monkeypatch, _page_and_record(seen))
    res = await _fetch(cfg, f"http://{target}/latest/meta-data/")

    assert res.is_error
    assert "private" in (res.error_message or "").lower()
    assert seen == []


@pytest.mark.asyncio
async def test_hostname_resolving_into_cgnat_is_refused(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, dns: list[str]
) -> None:
    fake_dns(monkeypatch, {"meta.example": ["100.100.100.200"]})
    seen: list[str] = []
    mock_http(monkeypatch, _page_and_record(seen))
    res = await _fetch(cfg, "https://meta.example/")
    assert res.is_error
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location",
    [
        "http://100.100.100.200/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/",
        "//127.0.0.1/admin",
        "http://[::ffff:100.100.100.200]/",
        "http://[::1",
    ],
)
async def test_redirect_into_a_private_address_is_blocked(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(_named(req))
        return httpx.Response(302, headers={"location": location})

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/start")

    assert res.is_error
    assert seen == ["https://pub.example/start"]


class _Counting(httpx.AsyncByteStream):
    """A body of `chunks` MiB that records how much of it was read."""

    def __init__(self, chunks: int = 96) -> None:
        self.chunks = chunks
        self.read = 0

    async def __aiter__(self):
        for _ in range(self.chunks):
            self.read += 1 << 20
            yield b"A" * (1 << 20)


@pytest.mark.asyncio
async def test_a_redirect_body_is_never_read(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    big = _Counting()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/start":
            return httpx.Response(302, headers={"location": "https://other.example/final"}, stream=big)
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/start")

    assert not res.is_error
    assert res.content["url"] == "https://other.example/final"
    assert big.read == 0


@pytest.mark.asyncio
async def test_redirect_chain_is_capped(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    hops: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hops.append(req.url.path)
        return httpx.Response(302, headers={"location": f"/{len(hops)}"})

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/start")

    assert res.is_error
    assert "redirect" in (res.error_message or "").lower()
    assert len(hops) <= 6


@pytest.mark.asyncio
async def test_each_hop_is_resolved_and_checked(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    lookups = fake_dns(monkeypatch, PUBLIC)
    connected: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        connected.append((req.url.host, req.headers["host"]))
        if req.headers["host"] == "doi.example":
            return httpx.Response(302, headers={"location": "https://pub.example/article"})
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://doi.example/10.1000/x")

    assert not res.is_error
    assert lookups == ["doi.example", "pub.example"]
    assert connected == [("93.184.216.35", "doi.example"), ("93.184.216.34", "pub.example")]


# --------------------------------------------------------------------------- #
# DNS rebinding: the request goes to the address that was checked

V6 = "2606:2800:220:1:248:1893:25c8:1946"
V4 = "93.184.216.34"


def _rebinding_dns(monkeypatch: pytest.MonkeyPatch, public: str) -> list[str]:
    """Every name resolves to `public` the first time and to loopback ever after, as
    a rebinding attacker's DNS server does. Returns the names looked up."""
    lookups: list[str] = []

    def getaddrinfo(host, port=None, *args, **kwargs):
        lookups.append(host)
        addr = public if len(lookups) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return lookups


@pytest.mark.asyncio
async def test_the_request_goes_to_the_address_that_was_checked(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check used to resolve the name and httpx resolved it again to connect, so
    an answer of "public" for one and "loopback" for the other reached the local
    network. The name is resolved once and the connection made to that answer."""
    lookups = _rebinding_dns(monkeypatch, V4)
    connected: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        connected.append((req.url.host, req.headers["host"]))
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "http://rebind.example/a")

    assert not res.is_error
    assert connected == [(V4, "rebind.example")]
    assert lookups == ["rebind.example"]
    assert res.content["url"] == "http://rebind.example/a"      # cited by name, not by address


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "table", "address", "host_header", "tls_name"),
    [
        pytest.param(
            "https://pub.example:8443/a?q=1", PUBLIC, "93.184.216.34",
            "pub.example:8443", "pub.example", id="port-and-query",
        ),
        pytest.param(
            "https://bücher.example/a", {"xn--bcher-kva.example": ["93.184.216.40"]},
            "93.184.216.40", "xn--bcher-kva.example", "xn--bcher-kva.example", id="idn-a-label",
        ),
        pytest.param(
            "http://v6.example/a", {"v6.example": [V6]}, V6, "v6.example", "v6.example", id="ipv6",
        ),
        pytest.param(
            "https://93.184.216.34/a", {}, "93.184.216.34",
            "93.184.216.34", "93.184.216.34", id="ipv4-literal",
        ),
        pytest.param(
            "http://[2606:4700:4700::1111]/a", {}, "2606:4700:4700::1111",
            "[2606:4700:4700::1111]", "2606:4700:4700::1111", id="ipv6-literal",
        ),
    ],
)
async def test_the_name_is_kept_for_the_host_header_and_tls(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, url: str, table: dict[str, list[str]],
    address: str, host_header: str, tls_name: str,
) -> None:
    """Connecting to an address must not change what is asked for or whose certificate
    is accepted."""
    lookups = fake_dns(monkeypatch, table)
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, url)

    assert not res.is_error
    (req,) = seen
    assert req.url.host == address
    assert req.headers["host"] == host_header
    assert req.extensions["sni_hostname"] == tls_name
    assert req.url.raw_path == httpx.URL(url).raw_path
    assert len(lookups) == 1


@pytest.mark.asyncio
async def test_the_next_address_is_tried_when_one_refuses_the_connection(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dual-stack name whose IPv6 does not work must still load, as it does for a
    browser, so one dead address is not the end of the fetch."""
    fake_dns(monkeypatch, {"dual.example": [V6, V4]})
    tried: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        tried.append(req.url.host)
        if req.url.host == V6:
            raise httpx.ConnectError("network is unreachable", request=req)
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://dual.example/a")

    assert not res.is_error
    assert tried == [V6, V4]


@pytest.mark.asyncio
async def test_every_address_refusing_is_a_failed_fetch(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_dns(monkeypatch, {"down.example": [V6, V4]})
    tried: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        tried.append(req.url.host)
        raise httpx.ConnectTimeout("timed out", request=req)

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://down.example/a")

    assert res.is_error
    assert "fetch failed" in (res.error_message or "")
    assert tried == [V6, V4]


@pytest.mark.asyncio
async def test_a_failed_tls_handshake_is_a_failed_fetch_whatever_httpcore_does_with_it(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The declared floor, httpcore 1.0.5, lets the ssl error out of the handshake as it
    is instead of wrapping it in an httpx one, so a certificate that does not match the name
    escaped the tool as an exception and the model was told only that the tool had failed."""

    def handler(req: httpx.Request) -> httpx.Response:
        raise ssl.SSLCertVerificationError(
            1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: Hostname mismatch"
        )

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/a")

    assert res.is_error
    assert "fetch failed" in (res.error_message or "")
    assert "Hostname mismatch" in (res.error_message or "")


@pytest.mark.asyncio
async def test_the_next_address_is_tried_when_the_tls_handshake_fails(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handshake that fails is a connection that did not open, as it is for a newer
    httpcore, which wraps the ssl error in a ConnectError."""
    fake_dns(monkeypatch, {"dual.example": [V6, V4]})
    tried: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        tried.append(req.url.host)
        if req.url.host == V6:
            raise ssl.SSLError(1, "[SSL: SSLV3_ALERT_HANDSHAKE_FAILURE] handshake failure")
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://dual.example/a")

    assert not res.is_error
    assert tried == [V6, V4]


@pytest.mark.asyncio
async def test_a_timeout_says_what_happened_though_it_carries_no_message(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout's str() is empty, so the model used to be told only that something failed."""

    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("", request=req)

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/a")

    assert res.error_message == "fetch failed: ConnectTimeout"


@pytest.mark.asyncio
async def test_a_request_that_was_sent_is_not_sent_to_a_second_address(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a connection that never opened is retried elsewhere."""
    fake_dns(monkeypatch, {"slow.example": [V6, V4]})
    tried: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        tried.append(req.url.host)
        raise httpx.ReadTimeout("no answer", request=req)

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://slow.example/a")

    assert res.is_error
    assert tried == [V6]


@pytest.mark.asyncio
@pytest.mark.parametrize("attributes", ["Domain=pub.example", "Domain=.pub.example", "Secure"])
async def test_a_cookie_set_for_the_site_comes_back_on_the_redirect(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, attributes: str
) -> None:
    """A site that sets a cookie and redirects to itself until it comes back (a consent
    or session check) must load. The request is made to an address, and a cookie for
    Domain=pub.example does not match an address, so the jar dropped it and the redirect
    looped until "too many redirects"."""
    sent: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req.headers.get("cookie"))
        if "ok=1" in (req.headers.get("cookie") or ""):
            return _html()
        return httpx.Response(
            302, headers={"location": "https://pub.example/a",
                          "set-cookie": f"ok=1; Path=/; {attributes}"},
        )

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/a")

    assert not res.is_error, res.error_message
    assert sent == [None, "ok=1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("configured", "first", "last"), [(30, 5.0, 30.0), (2, 2.0, 2.0)])
async def test_a_dead_address_does_not_use_up_the_whole_timeout(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, configured: int, first: float, last: float
) -> None:
    """An address that drops packets would otherwise hold the first attempt for the
    whole timeout, and the tool's own deadline fell before the next address was tried.
    Only an address with another behind it is capped: the last one gets the whole timeout."""
    cfg.web_fetch.timeout_seconds = configured
    fake_dns(monkeypatch, {"dual.example": [V6, V4]})
    attempts: list[tuple[str, float]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        attempts.append((req.url.host, req.extensions["timeout"]["connect"]))
        if req.url.host == V6:
            raise httpx.ConnectTimeout("", request=req)
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://dual.example/a")

    assert not res.is_error
    assert attempts == [(V6, first), (V4, last)]


@pytest.mark.asyncio
async def test_the_only_address_gets_the_whole_connect_timeout(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """httpcore's connect timeout covers the TCP connect and the TLS handshake. A cap on an
    address that nothing follows would cut off a slow host that the configured timeout allows."""
    cfg.web_fetch.timeout_seconds = 30
    attempts: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        attempts.append(req.extensions["timeout"]["connect"])
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://pub.example/a")

    assert not res.is_error
    assert attempts == [30.0]


@pytest.mark.asyncio
async def test_a_name_that_does_not_resolve_is_not_called_private(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mistyped domain used to be reported as an internal address, so the model did not
    retry the right spelling."""
    fake_dns(monkeypatch, {})

    res = await _fetch(cfg, "https://no-such-name.example/")

    assert res.is_error
    assert "resolve" in (res.error_message or "")
    assert "private" not in (res.error_message or "")


@pytest.mark.asyncio
async def test_a_host_that_was_not_checked_is_never_connected_to() -> None:
    """The transport fails closed: a request for a host `_resolve_public` did not vet (a
    bug in some later code path) must not fall back to resolving the name itself."""
    reached: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        reached.append(req)
        return httpx.Response(200)

    pinned = _Pinned(httpx.MockTransport(handler))
    with pytest.raises(httpx.ConnectError):
        await pinned.handle_async_request(httpx.Request("GET", "https://unchecked.example/"))
    assert reached == []


@pytest.mark.asyncio
async def test_a_name_with_any_private_address_is_refused_whole(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public answer next to a private one must not be a way in."""
    fake_dns(monkeypatch, {"mixed.example": [V4, "127.0.0.1"]})
    seen: list[str] = []
    mock_http(monkeypatch, _page_and_record(seen))

    res = await _fetch(cfg, "https://mixed.example/")

    assert res.is_error
    assert seen == []


def _record_pools(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Answer every request that reaches an httpcore connection pool with the page, and
    note which kind of pool took it and the host it was addressed to. No socket opens."""
    seen: list[tuple[str, str]] = []

    async def handle(
        self: httpcore.AsyncConnectionPool, request: httpcore.Request
    ) -> httpcore.Response:
        seen.append((type(self).__name__, request.url.host.decode("ascii")))
        return httpcore.Response(200, headers=[(b"content-type", b"text/html")], content=PAGE)

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "handle_async_request", handle)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "url", "pool", "addressed_to"),
    [
        pytest.param({}, "https://pub.example/a", "AsyncConnectionPool", "93.184.216.34", id="no-proxy"),
        pytest.param(
            {"http": "http://proxy.example:3128"}, "https://pub.example/a",
            "AsyncConnectionPool", "93.184.216.34", id="a-proxy-for-another-scheme",
        ),
        pytest.param(
            {"https": "http://proxy.example:3128", "no": "pub.example"}, "https://pub.example/a",
            "AsyncConnectionPool", "93.184.216.34", id="a-host-excluded-by-no-proxy",
        ),
        pytest.param(
            {"https": "http://proxy.example:3128"}, "https://pub.example/a",
            "AsyncHTTPProxy", "pub.example", id="proxied-for-its-scheme",
        ),
        pytest.param(
            {"all": "http://proxy.example:3128"}, "http://pub.example/a",
            "AsyncHTTPProxy", "pub.example", id="proxied-for-all-schemes",
        ),
    ],
)
async def test_only_a_direct_connection_is_pinned_to_the_checked_address(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, proxies: dict[str, str],
    settings: dict[str, str], url: str, pool: str, addressed_to: str,
) -> None:
    """A proxy resolves the name itself, may refuse an address in its place, and is the
    egress policy, so a request httpx sends through one is made as written. Every other
    request is a direct connection, whatever proxies are set for other schemes or hosts,
    and must go to the address that was checked."""
    proxies.update(settings)
    seen = _record_pools(monkeypatch)

    res = await _fetch(cfg, url)

    assert not res.is_error
    assert seen == [(pool, addressed_to)]


@pytest.mark.asyncio
async def test_a_connection_is_never_kept_for_another_request(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """httpcore pools connections by the address a request is made to. A TLS connection
    kept for one name would serve a second name pinned to the same address, and that name's
    certificate would never be checked (reproduced with real sockets and a certificate for
    one name only: the second name answered 200). Each request must start its own handshake,
    in its own name. Everything below the transport is httpcore's own mock backend."""
    handshakes: list[str | None] = []

    class Stream(httpcore.AsyncMockStream):
        async def start_tls(
            self, ssl_context: Any, server_hostname: str | None = None, timeout: float | None = None
        ) -> httpcore.AsyncNetworkStream:
            handshakes.append(server_hostname)
            return self

    class Backend(httpcore.AsyncMockBackend):
        async def connect_tcp(self, host: str, port: int, *args: Any, **kwargs: Any) -> Any:
            return Stream(list(self._buffer), http2=self._http2)

    reply = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
    backend = Backend([reply, reply])       # a second reply on one connection, were it kept
    real_init = httpcore.AsyncConnectionPool.__init__
    monkeypatch.setattr(
        httpcore.AsyncConnectionPool, "__init__",
        lambda self, *a, **k: real_init(self, *a, **{**k, "network_backend": backend}),
    )

    async with _client(cfg) as client:
        pinned = _pin(client)
        pinned.addresses.update({"a.example": [V4], "b.example": [V4]})     # one address, two names
        for name in ("a.example", "b.example"):
            assert (await client.get(f"https://{name}/")).status_code == 200

    assert handshakes == ["a.example", "b.example"]


@pytest.mark.asyncio
async def test_a_client_httpx_would_not_route_through_the_pin_is_not_used(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pin replaces an attribute that httpx keeps private. A release that stops sending
    direct connections through it must stop the tool, not leave it connecting by name."""
    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return _html()

    mock_http(monkeypatch, handler)
    routed = httpx.AsyncClient._transport_for_url

    def around_the_pin(self: httpx.AsyncClient, url: httpx.URL) -> httpx.AsyncBaseTransport:
        transport = routed(self, url)
        return transport._inner if isinstance(transport, _Pinned) else transport

    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", around_the_pin)

    res = await _fetch(cfg, "https://pub.example/a")

    assert res.is_error
    assert "cannot pin" in (res.error_message or "")
    assert sent == []


def test_a_client_without_the_attribute_the_pin_replaces_cannot_be_pinned() -> None:
    class AFutureClient:
        """Keeps its direct transport under another name."""

    with pytest.raises(_CannotPin):
        _pin(AFutureClient())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# the size cap must bind on what is read, not on what a decoder produces


@pytest.mark.asyncio
async def test_identity_encoding_is_requested(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers.get("accept-encoding", ""))
        return _html()

    mock_http(monkeypatch, handler)
    assert not (await _fetch(cfg, "https://pub.example/a")).is_error
    assert seen == ["identity"]


class _Unreadable(httpx.AsyncByteStream):
    async def __aiter__(self):
        raise AssertionError("a compressed body must be refused before it is read")
        yield b""


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["gzip", "br", "zstd", "deflate", "gzip, identity"])
async def test_compressed_response_is_refused_without_being_read(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": "text/html", "content-encoding": encoding}, stream=_Unreadable()
    ))
    res = await _fetch(cfg, "https://pub.example/bomb")

    assert res.is_error
    assert "content-encoding" in (res.error_message or "").lower()


@pytest.mark.asyncio
async def test_explicit_identity_encoding_is_accepted(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_http(monkeypatch, lambda req: _html(headers={"content-encoding": "identity"}))
    assert not (await _fetch(cfg, "https://pub.example/a")).is_error


@pytest.mark.asyncio
async def test_body_is_cut_off_while_streaming(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg.web_fetch.max_bytes = 3 << 20
    big = _Counting(chunks=100)
    mock_http(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": "text/html"}, stream=big))
    res = await _fetch(cfg, "https://pub.example/big")

    assert res.is_error
    assert "too large" in (res.error_message or "")
    assert big.read <= cfg.web_fetch.max_bytes + (1 << 20)


@pytest.mark.asyncio
async def test_advertised_size_is_refused_up_front(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg.web_fetch.max_bytes = 1000
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": "text/html", "content-length": "5000"}, stream=_Unreadable()
    ))
    res = await _fetch(cfg, "https://pub.example/big")
    assert res.is_error
    assert "too large" in (res.error_message or "")


# --------------------------------------------------------------------------- #
# nothing comes back silently empty or mangled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/plain; charset=utf-8", "Methods\n\nWe measured serum LPS in 40 patients.\n" * 20),
        ("application/json", '{"title": "Dataset", "description": "serum LPS in a cohort"}'),
        ("application/xml", "<?xml version='1.0'?><feed><entry><title>Paper</title></entry></feed>"),
        ("text/csv", "gene,fold\nTP53,2.1\nMYC,0.4\n"),
    ],
)
async def test_text_formats_are_returned_as_text(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, content_type: str, body: str
) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": content_type}, content=body.encode()
    ))
    res = await _fetch(cfg, "https://pub.example/data")

    assert not res.is_error
    assert res.content["text"] == body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "url"),
    [
        ("application/octet-stream", "https://pub.example/dl?id=1"),
        ("binary/octet-stream", "https://pub.example/download/1"),
        ("application/pdf", "https://pub.example/dl?id=1"),
        ("text/html", "https://pub.example/mislabelled"),
    ],
)
async def test_pdf_is_recognised_by_its_magic_bytes(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, content_type: str, url: str
) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": content_type}, content=_pdf()
    ))
    res = await _fetch(cfg, url)

    assert not res.is_error
    assert "Butyrate restores tight junction integrity." in res.content["text"]


@pytest.mark.asyncio
async def test_an_html_page_at_a_pdf_url_is_read_as_html(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paywall or error page served at a .pdf address is not a PDF."""
    mock_http(monkeypatch, lambda req: _html())
    res = await _fetch(cfg, "https://pub.example/paper.pdf")

    assert not res.is_error
    assert "Butyrate" in res.content["text"]


@pytest.mark.asyncio
async def test_an_html_page_that_quotes_the_pdf_header_is_still_html(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = PAGE.replace(b"<p>", b"<p>Every PDF begins with the line %PDF-1.7 and a binary comment. ", 1)
    assert b"%PDF-" in page[:1024]
    mock_http(monkeypatch, lambda req: _html(page))
    res = await _fetch(cfg, "https://pub.example/format-notes")

    assert not res.is_error
    assert "Every PDF begins" in res.content["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["application/octet-stream", ""])
async def test_html_served_without_a_usable_type_is_still_html(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, content_type: str
) -> None:
    headers = {"content-type": content_type} if content_type else {}
    mock_http(monkeypatch, lambda req: httpx.Response(200, headers=headers, content=PAGE))
    res = await _fetch(cfg, "https://pub.example/page")

    assert not res.is_error
    assert "Butyrate" in res.content["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("image/png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 64),
        ("application/zip", b"PK\x03\x04" + b"\x00" * 64),
        ("application/octet-stream", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 64),
    ],
)
async def test_binary_content_is_refused_not_returned_as_blank_text(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, content_type: str, body: bytes
) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(200, headers={"content-type": content_type}, content=body))
    res = await _fetch(cfg, "https://pub.example/blob")

    assert res.is_error
    assert "unsupported content type" in (res.error_message or "")


@pytest.mark.asyncio
async def test_an_empty_extraction_is_an_error_not_a_blank_success(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shell = b"<html><head><title>App</title></head><body><div id='root'></div><script>boot()</script></body></html>"
    mock_http(monkeypatch, lambda req: _html(shell))
    res = await _fetch(cfg, "https://pub.example/spa")

    assert res.is_error
    assert "no readable text" in (res.error_message or "")
    assert not list(tmp_path.rglob("*.json")), "an empty result must not be cached"


@pytest.mark.asyncio
async def test_declared_charset_is_honoured(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    body = ("<html><head><title>Café</title></head><body><article><p>"
            + "Muñoz ± 5 µg Café étude. " * 30 + "</p></article></body></html>").encode("latin-1")
    mock_http(
        monkeypatch,
        lambda req: _html(body, headers={"content-type": "text/html; charset=iso-8859-1"}),
    )
    res = await _fetch(cfg, "https://pub.example/latin")

    assert not res.is_error
    assert "Muñoz ± 5 µg Café étude." in res.content["text"]
    assert "�" not in res.content["text"]


@pytest.mark.asyncio
async def test_undeclared_charset_falls_back_to_utf8_with_replacement(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "Muñoz and a broken byte:".encode("latin-1") * 30
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": "text/plain"}, content=body
    ))
    res = await _fetch(cfg, "https://pub.example/raw")
    assert not res.is_error
    assert "�" in res.content["text"]


@pytest.mark.asyncio
async def test_unknown_charset_name_does_not_raise(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": "text/plain; charset=made-up-9"}, content=b"plain words " * 30
    ))
    res = await _fetch(cfg, "https://pub.example/raw")
    assert res.content["text"].startswith("plain words")


# --------------------------------------------------------------------------- #
# the cache is best effort and never aborts a fetch that succeeded


@pytest.mark.asyncio
async def test_pdf_text_with_a_lone_surrogate_survives_the_whole_path(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _pdf(b"BT /F1 12 Tf 20 100 Td (AB) Tj ET", cmap=SURROGATE_CMAP)
    mock_http(monkeypatch, lambda req: httpx.Response(
        200, headers={"content-type": "application/pdf"}, content=pdf
    ))
    res = await _fetch(cfg, "https://pub.example/p.pdf")

    assert not res.is_error
    # what the MCP server and the API SDKs do next: neither may raise
    json.dumps(res.content, ensure_ascii=False).encode("utf-8")
    assert res.content["text"].endswith("B")


@pytest.mark.asyncio
async def test_cache_write_accepts_lone_surrogates_and_non_ascii(cfg: Config) -> None:
    tool = WebFetchTool(cfg)
    ctx = _ctx(cfg)
    payload = {"url": "https://pub.example/a", "text": "café 中文 \ud835 end"}
    await tool._write_cache(ctx, "https://pub.example/a", payload)
    assert await tool._read_cache(ctx, "https://pub.example/a") == payload


@pytest.mark.asyncio
async def test_failed_cache_write_is_swallowed(cfg: Config) -> None:
    tool = WebFetchTool(cfg)
    ctx = _ctx(cfg)
    papers = cfg.session_artifact_dir("ses_wf") / "papers"
    papers.parent.mkdir(parents=True)
    papers.write_text("a file where the cache directory should be")

    await tool._write_cache(ctx, "https://pub.example/a", {"text": "x"})      # must not raise


@pytest.mark.asyncio
async def test_concurrent_writers_of_one_url_do_not_collide(cfg: Config) -> None:
    tool = WebFetchTool(cfg)
    ctx = _ctx(cfg)
    url = "https://pub.example/a"
    payload = {"url": url, "text": "x" * 2_000_000, "status": 200}
    for _ in range(8):
        out = await asyncio.gather(
            *(tool._write_cache(ctx, url, payload) for _ in range(4)), return_exceptions=True
        )
        assert out == [None] * 4
    assert await tool._read_cache(ctx, url) == payload
    papers = cfg.session_artifact_dir("ses_wf") / "papers"
    assert [p.name for p in papers.iterdir() if p.suffix == ".tmp"] == []


@pytest.mark.asyncio
async def test_a_corrupt_cache_entry_is_a_miss_not_a_crash(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_http(monkeypatch, lambda req: _html())
    tool = WebFetchTool(cfg)
    ctx = _ctx(cfg)
    url = "https://pub.example/a"
    await tool._write_cache(ctx, url, {"text": "ok"})
    path = tool._cache_path(ctx, url)
    assert path is not None
    path.write_text('{"text": "trunc')

    res = await tool.call({"url": url}, ctx)
    assert not res.is_error
    assert "Butyrate" in res.content["text"]


@pytest.mark.asyncio
async def test_a_blank_cache_entry_from_an_older_version_is_fetched_again(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_http(monkeypatch, lambda req: _html())
    tool = WebFetchTool(cfg)
    ctx = _ctx(cfg)
    url = "https://pub.example/a"
    await tool._write_cache(ctx, url, {"url": url, "title": None, "text": "", "status": 200})

    res = await tool.call({"url": url}, ctx)
    assert not res.is_error
    assert "Butyrate" in res.content["text"]


@pytest.mark.asyncio
async def test_second_fetch_is_served_from_the_cache(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(_named(req))
        return _html()

    mock_http(monkeypatch, handler)
    first = await _fetch(cfg, "https://pub.example/a")
    second = await _fetch(cfg, "https://pub.example/a")

    assert calls == ["https://pub.example/a"]
    assert second.content["text"] == first.content["text"]


# --------------------------------------------------------------------------- #
# provenance: the URL the model asked for is as citable as the one it landed on


@pytest.mark.asyncio
async def test_requested_url_is_reported_when_it_redirects(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.headers["host"] == "doi.example":
            return httpx.Response(302, headers={"location": "https://pub.example/article/123"})
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://doi.example/10.1000/xyz")

    assert res.content["url"] == "https://pub.example/article/123"
    assert res.content["requested_url"] == "https://doi.example/10.1000/xyz"
    assert set(extract_urls(res.content)) == {
        "https://pub.example/article/123", "https://doi.example/10.1000/xyz",
    }


@pytest.mark.asyncio
async def test_no_requested_url_field_without_a_redirect(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_http(monkeypatch, lambda req: _html())
    res = await _fetch(cfg, "https://pub.example/a")
    assert "requested_url" not in res.content
    assert extract_urls(res.content) == ["https://pub.example/a"]


@pytest.mark.asyncio
async def test_page_text_cannot_inject_seen_urls(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    page = PAGE.replace(b"Butyrate", b"See https://spoof.example/x url: https://spoof2.example Butyrate")
    mock_http(monkeypatch, lambda req: _html(page))
    res = await _fetch(cfg, "https://pub.example/a")
    assert extract_urls(res.content) == ["https://pub.example/a"]


# --------------------------------------------------------------------------- #
# malformed arguments are an error result, not an exception


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://[::1",
        "https://pub.example:80:80/",
        "https://pub.example:99999/",
        pytest.param("https://pub.example/" + chr(0xD835), id="lone-surrogate-from-json"),
    ],
)
async def test_malformed_urls_are_errors_not_exceptions(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    mock_http(monkeypatch, lambda req: _html())
    res = await _fetch(cfg, url)
    assert res.is_error
