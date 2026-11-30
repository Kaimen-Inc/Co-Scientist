"""web_fetch: caps that hold, redirects that are checked, results that are never silently empty.

DNS and HTTP are faked (tests/fakes/net.py), so nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from co_scientist.config import Config
from co_scientist.tests.fakes.net import fake_dns, mock_http
from co_scientist.tools.base import ToolCtx, ToolResult
from co_scientist.tools.urls import extract_urls
from co_scientist.tools.web_fetch import WebFetchTool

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


def _ctx(cfg: Config, session: str | None = "ses_wf") -> ToolCtx:
    return ToolCtx(cfg=cfg, session_id=session)


async def _fetch(cfg: Config, url: str, **args: Any) -> ToolResult:
    return await WebFetchTool(cfg).call({"url": url, **args}, _ctx(cfg))


def _html(body: bytes = PAGE, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/html", **(headers or {})}, content=body
    )


def _page_and_record(seen: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    """A handler that answers with a page and notes the URL it was asked for."""

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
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
        seen.append(str(req.url))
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

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "doi.example":
            return httpx.Response(302, headers={"location": "https://pub.example/article"})
        return _html()

    mock_http(monkeypatch, handler)
    res = await _fetch(cfg, "https://doi.example/10.1000/x")

    assert not res.is_error
    assert lookups == ["doi.example", "pub.example"]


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
        calls.append(str(req.url))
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
        if req.url.host == "doi.example":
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
