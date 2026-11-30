"""Web fetch: pull a URL, extract clean text, cache on disk by URL hash.

- HTML → trafilatura.extract
- PDF (recognised by its %PDF- header, not by the declared type) → pypdf text extraction
- Other text formats (plain text, JSON, XML, CSV) are returned as decoded text
- Cap: 5 MB by default, counted on the bytes the server sent: compressed responses are
  refused rather than inflated; 5 redirects max, each checked before it is requested
- Cache: data/artifacts/<session>/papers/<sha1(url)>.json (survives resume), best effort
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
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


def _is_private_ip(host: str) -> bool:
    """Return True unless every address `host` resolves to is publicly routable.

    Blocks SSRF against the metadata service and intranet targets even when the
    user-supplied URL passes the scheme check. "Publicly routable" is
    `ip.is_global`, which also excludes the shared address space (100.64.0.0/10,
    where some clouds put their metadata service) that the older private /
    loopback / link-local list missed; multicast is global but never a web server.
    A name that does not resolve is refused: we cannot show it is safe.
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError, ValueError):
        return True
    for info in infos:
        try:
            ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            return True
        if not ip.is_global or ip.is_multicast:
            return True
    return not infos


async def _check_url(url: httpx.URL) -> str | None:
    """Why `url` must not be requested, or None. The host checked is the one httpx
    will connect to, because both come from the same parsed URL."""
    if url.scheme not in ("http", "https"):
        return "URL must start with http(s)"
    if not url.host:
        return "URL has no host"
    if url.port is not None and not 0 < url.port < 65536:
        return f"invalid port {url.port}"
    if await asyncio.to_thread(_is_private_ip, url.host):
        return "URL resolves to a private/loopback address"
    return None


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

        # SSRF guard: parse once and check the very URL we will request. Redirects
        # are followed by hand in _download so every hop is checked as well.
        try:
            target = httpx.URL(url)
        except (httpx.InvalidURL, ValueError) as e:     # ValueError: a lone surrogate from JSON "\ud800"
            return _error(f"invalid URL: {e}")
        if (blocked := await _check_url(target)) is not None:
            return _error(blocked)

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
        except httpx.HTTPError as e:
            return _error(f"fetch failed: {e}")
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
        hop is checked before it is requested and a redirect's body is never read."""
        async with httpx.AsyncClient(
            timeout=self._cfg.web_fetch.timeout_seconds,
            follow_redirects=False,
            # Ask for the bytes as they are: the size cap below binds on what is read,
            # so a response that expands on decoding must not get past it.
            headers={"User-Agent": self._cfg.web_fetch.user_agent, "Accept-Encoding": "identity"},
        ) as client:
            for hop in range(_MAX_REDIRECTS + 1):
                async with client.stream("GET", target) as r:
                    if not r.is_redirect:
                        return await self._read(r, url)
                    if hop == _MAX_REDIRECTS:
                        return _error(f"too many redirects (more than {_MAX_REDIRECTS})")
                    try:
                        target = r.url.join(r.headers["location"])
                    except (httpx.InvalidURL, ValueError) as e:
                        return _error(f"invalid redirect target: {e}")
                    if (blocked := await _check_url(target)) is not None:
                        return _error(f"redirect blocked: {blocked}")
        raise AssertionError("unreachable")

    async def _read(self, r: httpx.Response, url: str) -> _Page | ToolResult:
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
            url=str(r.url),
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
