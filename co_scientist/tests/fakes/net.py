"""Offline stand-ins for the network: a test must never resolve a name or open a socket."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable

import httpx
import pytest


def mock_http(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Route every httpx.AsyncClient created from now on through `handler`."""
    real_init = httpx.AsyncClient.__init__

    def init(self, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)


def fake_dns(monkeypatch: pytest.MonkeyPatch, table: dict[str, list[str]]) -> list[str]:
    """Resolve names from `table`, fail every other name like NXDOMAIN, and let IP
    literals resolve to themselves. Returns the names looked up, in order."""
    lookups: list[str] = []

    def getaddrinfo(host, port=None, *args, **kwargs):
        lookups.append(host)
        if host in table:
            addrs = table[host]
        else:
            try:
                ipaddress.ip_address(host.split("%")[0])
            except ValueError:
                raise socket.gaierror(socket.EAI_NONAME, f"no such host: {host}") from None
            addrs = [host]
        out = []
        for addr in addrs:
            family = socket.AF_INET6 if ":" in addr else socket.AF_INET
            sockaddr = (addr, port or 0, 0, 0) if family == socket.AF_INET6 else (addr, port or 0)
            out.append((family, socket.SOCK_STREAM, 6, "", sockaddr))
        return out

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return lookups
