"""Request guard for the web UI: a Host allowlist, same-origin writes and no framing.

The UI has no login. It is safe only while the browser on this machine is the
sole client, and three web attacks break that without any bug in a route:

- Cross-site request forgery. Any page the user visits can auto-submit a form to
  http://127.0.0.1:7878/sessions/new and start a session that spends the budget,
  or call pause/abort/feedback on a running one.
- DNS rebinding. An attacker's domain re-resolves to 127.0.0.1, so the page is
  same-origin with the UI and can read and drive all of it.
- Clickjacking. Any page can show the UI in an invisible frame and steer the
  user's clicks onto its buttons. From inside the frame the click is a
  same-origin request, so the two checks below accept it.

Every request must therefore name this machine in its Host header (rebinding
always arrives under the attacker's own name), every state-changing request
must come from the UI's own origin, and every response, including the guard's
own refusals, forbids being framed (`X-Frame-Options: DENY` and the CSP
directive `frame-ancestors 'none'`). Requests with no Origin header (curl,
scripts) are not browser traffic and stay allowed.

What this does not cover:

- Authentication. Any process on this machine can use the UI and the API, and
  so can anyone who can reach the bound address when `serve --host` is not
  loopback.
- Programs that are not browsers. The Origin and framing rules bind browsers,
  and an IP literal in the Host header is always accepted.
- Script injection. No `script-src` policy is set, because the pages carry
  inline scripts and assets from a CDN. Escaping what the UI displays, and the
  sanitizer for rendered markdown, are what keep content from running code.

Starlette's TrustedHostMiddleware is not used because it splits the header on
":", so it can never match an IPv6 literal such as "[::1]:7878".
"""

from __future__ import annotations

import ipaddress
import re

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..logging import get_logger

log = get_logger("web.guard")

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Strict on purpose: no userinfo, no path, no stray colons, an optional port, no
# IPv6 zone id. A name may contain underscores, which DNS does not allow but
# Docker and compose service names do, so `serve --host my_box` has to work.
_HOST_RE = re.compile(
    r"(?:\[(?P<ip6>[0-9a-f:.]+)\]|(?P<name>[a-z0-9_.-]+))(?::\d{1,5})?", re.IGNORECASE
)
_NO_FRAMING = b"frame-ancestors 'none'"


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


def _sets_frame_ancestors(policy: bytes) -> bool:
    """Whether a CSP policy has a `frame-ancestors` directive of its own."""
    return any(d.split(None, 1)[:1] == [b"frame-ancestors"] for d in policy.lower().split(b";"))


def _forbid_framing(message: Message) -> None:
    """Make the response that `message` starts refuse to be framed, in place.

    `X-Frame-Options` is always `DENY`. An existing Content-Security-Policy is
    extended and never replaced (the first of several, when an app sends more
    than one, is enough because the browser enforces every one), and a policy
    that already decides `frame-ancestors` is left to decide it.
    """
    headers = [(k, v) for k, v in message.get("headers", ()) if k.lower() != b"x-frame-options"]
    headers.append((b"x-frame-options", b"DENY"))
    policies = [i for i, (k, _) in enumerate(headers) if k.lower() == b"content-security-policy"]
    if not policies:
        headers.append((b"content-security-policy", _NO_FRAMING))
    elif not any(_sets_frame_ancestors(headers[i][1]) for i in policies):
        name, value = headers[policies[0]]
        value = value.strip().rstrip(b";").rstrip()
        headers[policies[0]] = (name, value + b"; " + _NO_FRAMING if value else _NO_FRAMING)
    message["headers"] = headers


class HostAndOriginGuard:
    """Pure ASGI middleware.

    It wraps `send` only to add headers to the message that starts a response, so
    no body is ever held back and SSE streams are untouched.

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
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_unframable(message: Message) -> None:
            if message["type"] == "http.response.start":
                _forbid_framing(message)
            await send(message)

        headers = Headers(scope=scope)
        reason = self._violation(scope["method"], headers)
        if reason is not None:
            log.warning(
                "web_request_blocked", reason=reason, method=scope["method"],
                host=headers.get("host", "")[:100], origin=headers.get("origin", "")[:100],
            )
            response = PlainTextResponse(f"Blocked: {reason}.", status_code=403)
            await response(scope, receive, send_unframable)
            return
        await self.app(scope, receive, send_unframable)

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
