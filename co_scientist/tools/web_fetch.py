"""Web fetch: pull a URL, extract clean text, cache on disk by URL hash.

- HTML → trafilatura.extract
- PDF (recognised by its %PDF- header, not by the declared type) → pypdf text extraction
- Other text formats (plain text, JSON, XML, CSV) are returned as decoded text
- Cap: 5 MB by default, counted on the bytes the server sent: compressed responses are
  refused rather than inflated; 5 redirects max, each checked before it is requested
- SSRF: each hop's name is resolved once, every address must be public, and a direct
  connection goes to one of those addresses, so the name cannot resolve differently at
  connect time (a proxy resolves the name itself and is the egress policy)
- Cache: data/artifacts/<session>/papers/<sha1(url)>.json (survives resume), best effort
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
import ssl
import tempfile
import time
import warnings
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx

from ..config import Config
from ..ids import url_hash
from ..logging import get_logger
from .base import ToolCtx, ToolResult

log = get_logger("tools.web_fetch")

# trafilatura pulls in urllib3's SOCKS support, which warns on stderr, on every
# install without the optional PySocks extra, that it is missing. We never use
# a SOCKS proxy, so the warning is only noise at the first HTML fetch of a run.
warnings.filterwarnings("ignore", message="SOCKS support in urllib3")

_MAX_REDIRECTS = 5
# The most an address that has another behind it gets to accept a connection, so a dead
# one does not use up the whole timeout. The last address gets all of it.
_CONNECT_ATTEMPT_SECONDS = 5.0
_NOT_PUBLIC = "URL resolves to a private/loopback address"

# IPv6 ranges that carry an IPv4 address in their last 32 bits. `is_global` calls all three
# global whatever they carry, but a gateway delivers a packet for one of them to that IPv4
# address, so 64:ff9b::a9fe:a9fe is the metadata service as seen from a NAT64 network.
# Only the well-known prefix can be named here: RFC 6052 lets a network choose a prefix of
# its own, which looks like any other global address, so the egress policy of such a
# network has to cover the metadata service itself.
_EMBEDS_IPV4 = (
    ipaddress.IPv6Network("64:ff9b::/96"),      # NAT64 (RFC 6052), as a DNS64 resolver answers
    ipaddress.IPv6Network("::/96"),             # IPv4-compatible (RFC 4291, deprecated)
    ipaddress.IPv6Network("::ffff:0:0:0/96"),   # IPv4-translated (RFC 2765)
)


def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether `ip` is publicly routable. An IPv6 address that carries an IPv4 one is
    judged by the IPv4 address it carries."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.is_site_local:    # fec0::/10, deprecated but still routed inside some networks
            return False
        if any(ip in net for net in _EMBEDS_IPV4):
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip.is_global and not ip.is_multicast


def _public_addresses(host: str, port: int) -> list[str] | str:
    """The addresses `host` resolves to, in the resolver's order, if every one of them
    is publicly routable; otherwise the reason it must not be requested.

    Blocks SSRF against the metadata service and intranet targets even when the
    user-supplied URL passes the scheme check. "Publicly routable" is
    `ip.is_global`, which also excludes the shared address space (100.64.0.0/10,
    where some clouds put their metadata service) that the older private /
    loopback / link-local list missed; multicast is global but never a web server.
    An IPv6 address that carries an IPv4 one (NAT64, say) is judged by that address.
    A name that does not resolve is refused: we cannot show it is safe.
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError, ValueError):
        return "could not resolve the host name"
    addresses: list[str] = []
    for info in infos:
        try:
            ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            return _NOT_PUBLIC
        if not _is_public(ip):
            return _NOT_PUBLIC
        if str(ip) not in addresses:
            addresses.append(str(ip))
    return addresses or "could not resolve the host name"


async def _resolve_public(url: httpx.URL) -> list[str] | str:
    """The addresses a direct connection to `url` may use, or the reason it must not be
    requested.

    This is the only place the name is resolved. `_Pinned` connects to one of the
    addresses returned, never to the name, so a DNS server cannot answer "public" here
    and "169.254.169.254" to the lookup behind the connection (DNS rebinding). The name
    is the A-label httpx puts in the Host header, so what is checked is what is asked for.
    """
    if url.scheme not in ("http", "https"):
        return "URL must start with http(s)"
    if not url.host:
        return "URL has no host"
    if url.port is not None and not 0 < url.port < 65536:
        return f"invalid port {url.port}"
    port = url.port or (443 if url.scheme == "https" else 80)
    return await asyncio.to_thread(_public_addresses, url.raw_host.decode("ascii"), port)


class _Pinned(httpx.AsyncBaseTransport):
    """What the client's direct connections go through.

    A request is sent to one of the addresses `_resolve_public` vetted for its host, not
    to whatever the name resolves to when the connection opens, so a DNS server that
    answers "public" to the check and "169.254.169.254" to the connect cannot steer it.
    Everything above this keeps the name: the URL, so cookies and redirects behave as for
    any client, the Host header, and TLS (SNI and the certificate check), so a
    certificate for another site is refused. That holds because no connection outlives its
    request (see `_client`): httpcore pools by the address a request is made to, so a TLS
    connection kept for one name would serve another name pinned to the same address,
    and that name's certificate would never be checked.

    An address that has another behind it gets `_CONNECT_ATTEMPT_SECONDS` to connect, and
    when a connection does not open (the TCP connect or the TLS handshake fails) the next
    address is tried. The last one gets the whole timeout.

    A proxy does not pass through here: httpx routes it to a transport of its own, and
    the proxy resolves the name itself.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.addresses: dict[str, list[str]] = {}       # A-label host name -> vetted addresses

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        name = request.url.raw_host.decode("ascii")
        addresses = self.addresses.get(name)
        if not addresses:
            raise httpx.ConnectError(f"{name} was not checked", request=request)
        for address in addresses[:-1]:
            try:
                return await self._send(request, name, address, _CONNECT_ATTEMPT_SECONDS)
            except (httpx.ConnectError, httpx.ConnectTimeout, ssl.SSLError):
                # as a browser does: a dual-stack name whose IPv6 is down still loads. An
                # httpcore older than 1.0.6 lets the ssl error out of a handshake unwrapped.
                continue
        return await self._send(request, name, addresses[-1])

    async def _send(
        self, request: httpx.Request, name: str, address: str, connect_cap: float | None = None
    ) -> httpx.Response:
        timeout = dict(request.extensions.get("timeout") or {})
        if connect_cap is not None:
            connect = timeout.get("connect")
            timeout["connect"] = connect_cap if connect is None else min(connect, connect_cap)
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=address),
            headers=request.headers,
            extensions={**request.extensions, "sni_hostname": name, "timeout": timeout},
        )
        return await self._inner.handle_async_request(pinned)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _client(cfg: Config) -> httpx.AsyncClient:
    """The client of one fetch, here so that the tests make requests with the same one."""
    return httpx.AsyncClient(
        timeout=cfg.web_fetch.timeout_seconds,
        follow_redirects=False,
        # Ask for the bytes as they are: the size cap binds on what is read, so a response
        # that expands on decoding must not get past it.
        headers={"User-Agent": cfg.web_fetch.user_agent, "Accept-Encoding": "identity"},
        # No connection is kept for the next request: see `_Pinned`.
        limits=httpx.Limits(max_keepalive_connections=0),
    )


class _CannotPin(Exception):
    """The installed httpx does not send direct connections the way `_pin` relies on."""


def _pin(client: httpx.AsyncClient) -> _Pinned:
    """Send the client's direct connections through a `_Pinned`, and check that they go there.

    httpx has no public way to wrap the transport it uses for direct connections and leave
    its proxy handling alone, so this replaces `client._transport`. A release that changes
    how httpx picks a transport must stop the tool, not leave it connecting by name, so the
    replacement is checked: a request for any URL must now be routed to the `_Pinned` (or
    to a proxy's transport), not to the transport that was wrapped.
    """
    try:
        inner = client._transport
        pinned = _Pinned(inner)
        client._transport = pinned
        routed = client._transport_for_url(httpx.URL("https://pin-check.invalid/"))
    except AttributeError as e:
        raise _CannotPin from e
    if routed is inner:
        raise _CannotPin
    return pinned


def _error(message: str, **content: Any) -> ToolResult:
    return ToolResult(is_error=True, error_message=message, content=content or None)


@dataclass
class _Page:
    url: str
    status: int
    content_type: str
    body: bytes


class WebFetchTool:
    name = "web_fetch"
    description = (
        "Fetch a URL and return its main text content (HTML → cleaned text; PDF → extracted text). "
        "Returns {url, requested_url?, title?, text, content_type, status, bytes}; "
        "requested_url is present when the page redirected. "
        "Use after web_search / arxiv_search / pubmed_search to read the actual content."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Absolute http(s) URL."},
            "max_chars": {
                "type": "integer",
                "minimum": 200,
                "maximum": 200_000,
                "description": "Truncate text to this many characters (default 30000).",
            },
        },
        "required": ["url"],
    }

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg

    async def call(self, args: dict[str, Any], ctx: ToolCtx) -> ToolResult:
        t0 = time.monotonic()
        url = str(args.get("url") or "").strip()
        max_chars = int(args.get("max_chars") or 30_000)

        # Parse once. `_download` resolves and checks the name for every hop, this one
        # included, and follows redirects by hand so no hop escapes the check.
        try:
            target = httpx.URL(url)
        except (httpx.InvalidURL, ValueError) as e:     # ValueError: a lone surrogate from JSON "\ud800"
            return _error(f"invalid URL: {e}")

        cached = await self._read_cache(ctx, url)
        if cached is not None and (cached.get("text") or "").strip():     # older versions cached blanks
            cached = self._truncate(cached, max_chars)
            return ToolResult(
                content=cached,
                duration_ms=int((time.monotonic() - t0) * 1000),
                result_bytes=len(json.dumps(cached)),
            )

        try:
            page = await self._download(target, url)
        except (httpx.HTTPError, ssl.SSLError) as e:
            return _error(f"fetch failed: {str(e) or type(e).__name__}")
        if isinstance(page, ToolResult):
            return page

        kind = _kind(page.content_type, page.body)
        if kind == "binary":
            return _error(f"unsupported content type: {page.content_type or 'unknown'}")
        try:
            if kind == "pdf":
                text = await asyncio.to_thread(_extract_pdf, page.body)
                title: str | None = None
            elif kind == "html":
                html = _decode(page.body, page.content_type, html=True)
                text, title = await asyncio.to_thread(_extract_html, html, url)
            else:
                text, title = _decode(page.body, page.content_type, html=False), None
        except Exception as e:
            return _error(f"extraction failed: {e}")
        text, title = _scrub(text), _scrub(title) or None
        if not text.strip():
            return _error(
                "no readable text could be extracted "
                "(a script-rendered page, a scanned PDF, or an empty document)"
            )

        payload: dict[str, Any] = {
            "url": page.url,
            "title": title,
            "text": text,
            "content_type": page.content_type,
            "status": page.status,
            "bytes": len(page.body),
        }
        if page.url != url:
            payload["requested_url"] = url      # the URL the model asked for is as citable as where it landed
        await self._write_cache(ctx, url, payload)
        payload = self._truncate(payload, max_chars)
        return ToolResult(
            content=payload,
            duration_ms=int((time.monotonic() - t0) * 1000),
            result_bytes=len(json.dumps(payload)),
        )

    # ----------------------------- network ------------------------------- #

    async def _download(self, target: httpx.URL, url: str) -> _Page | ToolResult:
        """GET `target`, following up to _MAX_REDIRECTS redirects by hand so that each
        hop is resolved and checked before it is requested and a redirect's body is
        never read."""
        async with _client(self._cfg) as client:
            # Only the transport for direct connections is wrapped. httpx keeps a proxy
            # (and the hosts NO_PROXY excludes from it) as it decides, in transports of
            # its own that this leaves alone.
            try:
                pinned = _pin(client)
            except _CannotPin:
                log.error("web_fetch_cannot_pin", httpx=httpx.__version__)
                return _error("web_fetch cannot pin addresses with this httpx, so it does not fetch")
            for hop in range(_MAX_REDIRECTS + 1):
                addresses = await _resolve_public(target)
                if isinstance(addresses, str):
                    return _error(addresses if hop == 0 else f"redirect blocked: {addresses}")
                pinned.addresses[target.raw_host.decode("ascii")] = addresses
                r = await client.send(client.build_request("GET", target), stream=True)
                try:
                    if not r.is_redirect:
                        return await self._read(r, url, str(target))
                    if hop == _MAX_REDIRECTS:
                        return _error(f"too many redirects (more than {_MAX_REDIRECTS})")
                    try:
                        target = target.join(r.headers["location"])
                    except (httpx.InvalidURL, ValueError) as e:
                        return _error(f"invalid redirect target: {e}")
                finally:
                    await r.aclose()
        raise AssertionError("unreachable")

    async def _read(self, r: httpx.Response, url: str, final_url: str) -> _Page | ToolResult:
        max_bytes = self._cfg.web_fetch.max_bytes
        if r.status_code >= 400:
            return _error(f"HTTP {r.status_code}", url=url, status=r.status_code)
        encoding = [t.strip().lower() for t in r.headers.get("content-encoding", "").split(",")]
        if any(t not in ("", "identity") for t in encoding):
            return _error(
                f"unsupported Content-Encoding: {r.headers['content-encoding']!r} "
                "(refusing to decompress)"
            )
        # Reject upfront if server advertises a too-large body.
        cl = r.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > max_bytes:
                    return _error(f"response too large ({cl} bytes advertised)")
            except ValueError:
                pass

        # Stream so we can abort on size-overflow without buffering the full body.
        chunks: list[bytes] = []
        total = 0
        async for chunk in r.aiter_bytes():
            total += len(chunk)
            if total > max_bytes:
                return _error(f"response too large (>{max_bytes} bytes, stopped streaming)")
            chunks.append(chunk)
        return _Page(
            url=final_url,
            status=r.status_code,
            content_type=(r.headers.get("Content-Type") or "").lower(),
            body=b"".join(chunks),
        )

    # ----------------------------- cache --------------------------------- #

    def _cache_path(self, ctx: ToolCtx, url: str) -> Path | None:
        if ctx.session_id is None:
            return None
        return (
            self._cfg.session_artifact_dir(ctx.session_id)
            / "papers"
            / f"{url_hash(url)}.json"
        )

    async def _read_cache(self, ctx: ToolCtx, url: str) -> dict[str, Any] | None:
        """The cached payload, or None: an unreadable or truncated entry is a miss."""
        p = self._cache_path(ctx, url)
        if p is None:
            return None

        def _do() -> dict[str, Any] | None:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return data if isinstance(data, dict) else None

        return await asyncio.to_thread(_do)

    async def _write_cache(
        self, ctx: ToolCtx, url: str, payload: dict[str, Any]
    ) -> None:
        """Best effort: the page was fetched, so a cache that cannot be written (disk
        full, read-only, a concurrent writer) must not turn that into a failure."""
        p = self._cache_path(ctx, url)
        if p is None:
            return

        def _do() -> None:
            p.parent.mkdir(parents=True, exist_ok=True)
            # A temp file of its own per writer, so concurrent fetches of one URL
            # cannot replace each other's file out from under the rename.
            fd, name = tempfile.mkstemp(dir=p.parent, prefix=p.name, suffix=".tmp")
            tmp = Path(name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    # ensure_ascii: text with a lone surrogate cannot be written as UTF-8
                    f.write(json.dumps(payload, default=str, ensure_ascii=True))
                tmp.replace(p)
            finally:
                tmp.unlink(missing_ok=True)

        try:
            await asyncio.to_thread(_do)
        except Exception as e:
            log.warning("web_fetch_cache_write_failed", path=str(p), error=repr(e))

    @staticmethod
    def _truncate(payload: dict[str, Any], max_chars: int) -> dict[str, Any]:
        text = payload.get("text") or ""
        if len(text) > max_chars:
            payload = {**payload, "text": text[:max_chars], "truncated": True}
        return payload


# --------------------------------------------------------------------------- #
# Content handling (sync; the extractors run via to_thread)

_CHARSET_PARAM = re.compile(r"charset\s*=\s*[\"']?([^\s;\"']+)", re.IGNORECASE)
_META_CHARSET = re.compile(rb"<meta[^>]{0,300}?charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:\-]+)", re.IGNORECASE)


def _kind(content_type: str, body: bytes) -> str:
    """"pdf", "html", "text" or "binary". The bytes decide: servers mislabel PDFs as
    octet-stream or text/html, and serve HTML without a type."""
    mime = content_type.split(";", 1)[0].strip()
    head = body[:1024]
    # The header opens the file; the spec lets it sit up to 1 KB in, which we only
    # believe from a server that calls it a PDF (an HTML page may quote "%PDF-").
    if head.lstrip(b"\xef\xbb\xbf\x00 \t\r\n").startswith(b"%PDF-") or (
        mime == "application/pdf" and b"%PDF-" in head
    ):
        return "pdf"
    if mime in ("text/html", "application/xhtml+xml"):
        return "html"
    if mime.startswith(("image/", "audio/", "video/", "font/")):
        return "binary"
    if mime.startswith("text/") or mime.endswith(("/json", "+json", "/xml", "+xml")):
        return "text"
    if body[:2048].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        return "html"
    return "binary" if b"\0" in body[:4096] else "text"


def _decode(body: bytes, content_type: str, *, html: bool) -> str:
    """Decode with the charset the server declared, then the one the page declares,
    else UTF-8. Never raises: undecodable bytes become U+FFFD."""
    labels = []
    if declared := _CHARSET_PARAM.search(content_type):
        labels.append(declared[1])
    if html and (meta := _META_CHARSET.search(body[:4096])):
        labels.append(meta[1].decode("ascii", "ignore"))
    for label in labels:
        try:
            return body.decode(label, errors="replace")
        except LookupError:
            continue
    return body.decode("utf-8", errors="replace")


def _scrub(text: str | None) -> str:
    """Replace lone UTF-16 surrogates, which PDF font maps emit and neither UTF-8 nor
    the JSON the tool result is serialised into can carry."""
    if not text:
        return ""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def _extract_html(html: str, url: str) -> tuple[str, str | None]:
    import trafilatura

    extracted = trafilatura.extract(
        html, url=url, include_comments=False, include_tables=True
    )
    title = None
    md = trafilatura.metadata.extract_metadata(html)
    if md:
        title = md.title
    return extracted or "", title


def _extract_pdf(data: bytes) -> str:
    import pypdf

    reader = pypdf.PdfReader(BytesIO(data))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n\n".join(parts)
