"""SSRF guard tests for web_fetch.

We can't easily exercise the live httpx path in a unit test, but we *can*
verify that the SSRF guard rejects private/loopback/metadata-service hosts
before the network call.
"""

from __future__ import annotations

import pytest

from co_scientist.config import Config
from co_scientist.tests.fakes.net import fake_dns
from co_scientist.tools.base import ToolCtx
from co_scientist.tools.web_fetch import WebFetchTool, _public_addresses


def _blocked(host: str) -> bool:
    """A refused name comes back as the reason, an accepted one as its addresses."""
    return isinstance(_public_addresses(host, 80), str)


def test_public_addresses_blocks_loopback() -> None:
    assert _blocked("127.0.0.1")
    assert _blocked("localhost")


def test_public_addresses_blocks_link_local_metadata() -> None:
    # AWS / GCP metadata service
    assert _blocked("169.254.169.254")


def test_public_addresses_blocks_rfc1918() -> None:
    assert _blocked("10.0.0.1")
    assert _blocked("192.168.1.1")
    assert _blocked("172.16.0.1")


def test_public_addresses_blocks_shared_address_space() -> None:
    # 100.64.0.0/10 is neither "private" nor public to the ipaddress module, and some
    # clouds serve their metadata service there (Alibaba Cloud: 100.100.100.200)
    assert _blocked("100.100.100.200")
    assert _blocked("100.64.0.1")
    assert _blocked("100.127.255.254")


@pytest.mark.parametrize(
    "host",
    [
        "0.0.0.0",
        "224.0.0.1",
        "240.0.0.1",
        "192.0.2.1",
        "198.18.0.1",
        "::",
        "::1",
        "fe80::1",
        "fd00:ec2::254",
        "fec0::1",                      # site-local (RFC 3879, deprecated): is_global says True
        "feff:ffff::1",                 # the last of fec0::/10
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:100.100.100.200",
        "2002:7f00:1::",
    ],
)
def test_public_addresses_blocks_every_other_non_public_range(host: str) -> None:
    assert _blocked(host)


@pytest.mark.parametrize(
    "host",
    [
        "64:ff9b::a9fe:a9fe",           # NAT64 (RFC 6052) of 169.254.169.254
        "64:ff9b::169.254.169.254",     # the same, spelled with a dotted quad
        "64:ff9b::7f00:1",              # of 127.0.0.1
        "64:ff9b::a00:1",               # of 10.0.0.1
        "64:ff9b::6464:64c8",           # of 100.100.100.200
        "::a9fe:a9fe",                  # IPv4-compatible (RFC 4291, deprecated) of 169.254.169.254
        "::7f00:2",                     # of 127.0.0.2
        "::a00:1",                      # of 10.0.0.1
        "::ffff:0:a9fe:a9fe",           # IPv4-translated (RFC 2765) of 169.254.169.254
        "::ffff:0:7f00:1",              # of 127.0.0.1
    ],
)
def test_public_addresses_blocks_an_ipv6_form_of_a_private_ipv4_address(host: str) -> None:
    """`is_global` calls these ranges global whatever they carry, but a gateway delivers a
    packet for one of them to the IPv4 address in its last 32 bits: 64:ff9b::a9fe:a9fe is
    the metadata service as seen from a NAT64 network."""
    assert _blocked(host)


def test_public_addresses_accepts_the_ipv6_form_of_a_public_ipv4_address() -> None:
    """A DNS64 resolver answers 64:ff9b::<ipv4> for a site that has no IPv6, so refusing
    the prefix would break every fetch from an IPv6-only network. The address inside decides."""
    assert _public_addresses("64:ff9b::808:808", 443) == ["64:ff9b::808:808"]
    assert _public_addresses("64:ff9b::8.8.8.8", 443) == ["64:ff9b::808:808"]


def test_public_addresses_returns_a_public_literal_as_it_is() -> None:
    # 1.1.1.1 (Cloudflare DNS) is a stable public address
    assert _public_addresses("1.1.1.1", 443) == ["1.1.1.1"]
    assert _public_addresses("2606:4700:4700::1111", 443) == ["2606:4700:4700::1111"]


def test_public_addresses_keeps_the_resolvers_order_without_repeats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_dns(monkeypatch, {"multi.example": ["93.184.216.36", "93.184.216.34", "93.184.216.36"]})
    assert _public_addresses("multi.example", 443) == ["93.184.216.36", "93.184.216.34"]


def test_public_addresses_refuses_a_name_when_any_answer_is_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_dns(monkeypatch, {"mixed.example": ["93.184.216.34", "10.0.0.5"]})
    assert _blocked("mixed.example")


def test_public_addresses_refuses_a_name_that_does_not_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_dns(monkeypatch, {})
    assert _blocked("no-such-name.example")


@pytest.mark.asyncio
async def test_web_fetch_rejects_loopback_url() -> None:
    tool = WebFetchTool(Config())
    res = await tool.call({"url": "http://127.0.0.1/admin"}, ToolCtx(cfg=Config(), db=None))
    assert res.is_error
    assert "private" in (res.error_message or "").lower()


@pytest.mark.asyncio
async def test_web_fetch_rejects_metadata_url() -> None:
    tool = WebFetchTool(Config())
    res = await tool.call(
        {"url": "http://169.254.169.254/latest/meta-data/"},
        ToolCtx(cfg=Config(), db=None),
    )
    assert res.is_error
    assert "private" in (res.error_message or "").lower()


@pytest.mark.asyncio
async def test_web_fetch_rejects_unsupported_scheme() -> None:
    tool = WebFetchTool(Config())
    res = await tool.call({"url": "file:///etc/passwd"}, ToolCtx(cfg=Config(), db=None))
    assert res.is_error
