"""Request guard for the web UI: a Host allowlist and same-origin writes.

The UI has no login. It is safe only while the browser on this machine is the
sole client, and two web attacks break that without any bug in a route:

- Cross-site request forgery. Any page the user visits can auto-submit a form to
  http://127.0.0.1:7878/sessions/new and start a session that spends the budget,
  or call pause/abort/feedback on a running one.
- DNS rebinding. An attacker's domain re-resolves to 127.0.0.1, so the page is
  same-origin with the UI and can read and drive all of it.

Every request must therefore name this machine in its Host header (rebinding
always arrives under the attacker's own name), and every state-changing request
must come from the UI's own origin. Requests with no Origin header (curl,
scripts) are not browser traffic and stay allowed.

Starlette's TrustedHostMiddleware is not used because it splits the header on
":", so it can never match an IPv6 literal such as "[::1]:7878".
"""

from __future__ import annotations

import ipaddress
import re

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ..logging import get_logger

log = get_logger("web.guard")

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Strict on purpose: no userinfo, no path, no stray colons, an optional port, no
# IPv6 zone id. A name may contain underscores, which DNS does not allow but
# Docker and compose service names do, so `serve --host my_box` has to work.
_HOST_RE = re.compile(
    r"(?:\[(?P<ip6>[0-9a-f:.]+)\]|(?P<name>[a-z0-9_.-]+))(?::\d{1,5})?", re.IGNORECASE
)


def _hostname(header: str) -> str | None:
    """Host part of a Host header: "Localhost:7878" -> "localhost", "[::1]:80" -> "::1".

    One trailing dot, the root of a fully qualified name, is dropped, so
    "localhost." names the same host as "localhost". Only one is dropped:
    "localhost.." and a bare "." match nothing.
    """
    m = _HOST_RE.fullmatch(header)
    if m is None:
        return None
    if m["ip6"] is not None:
        return m["ip6"].lower()
    return m["name"].lower().removesuffix(".")


def _is_ip(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


class HostAndOriginGuard:
    """Pure ASGI middleware (no response wrapping, so SSE streams are untouched).

    A Host is accepted when it is `localhost`, one of `allowed_hosts` (the
    configured serve host), or any IP literal. IP literals cannot be rebound,
    and accepting them keeps `--host 0.0.0.0` reachable by the machine's
    addresses; a wildcard bind never admits a foreign *name*.
    """

    def __init__(self, app: ASGIApp, *, allowed_hosts: list[str] | tuple[str, ...] = ()) -> None:
        self.app = app
        configured = (h.strip("[]").lower().removesuffix(".") for h in allowed_hosts if h)
        self.allowed = {"localhost", *(h for h in configured if h)}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            reason = self._violation(scope["method"], headers)
            if reason is not None:
                log.warning(
                    "web_request_blocked", reason=reason, method=scope["method"],
                    host=headers.get("host", "")[:100], origin=headers.get("origin", "")[:100],
                )
                response = PlainTextResponse(f"Blocked: {reason}.", status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _violation(self, method: str, headers: Headers) -> str | None:
        host = headers.get("host", "")
        hostname = _hostname(host)
        if hostname is None or (hostname not in self.allowed and not _is_ip(hostname)):
            return "unexpected Host header"
        if method in _SAFE_METHODS:
            return None
        origin = headers.get("origin")
        if origin is not None and origin.partition("://")[2].lower() != host.lower():
            return "cross-origin request"
        if headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            return "cross-site request"
        return None
