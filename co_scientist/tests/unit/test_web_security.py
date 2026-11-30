"""The web UI binds to localhost, so the browser is the attack surface.

These tests hit the real app the way a hostile web page or a rebinding attacker
would: forged cross-site POSTs, foreign Host headers, and out-of-range form
values. The Supervisor is stubbed so no session ever runs a model.
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser
from typing import Any

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.types import Message
from structlog.testing import capture_logs

from co_scientist.config import Config, RunCfg
from co_scientist.logging import bind
from co_scientist.models import Hypothesis, ResearchPlan, Session
from co_scientist.storage import db as db_mod
from co_scientist.storage.repos import feedback as fb_repo
from co_scientist.storage.repos import hypotheses as hyp_repo
from co_scientist.storage.repos import sessions as sess_repo
from co_scientist.tests.fakes.net import LOCAL_UI
from co_scientist.web.app import HERE, create_app
from co_scientist.web.guard import HostAndOriginGuard

EVIL = {"Origin": "http://evil.example"}
TEMPLATE_DIR = HERE / "templates"
DEFAULT_BUDGET = RunCfg().budget_usd
DAY = 24 * 3600


@pytest_asyncio.fixture
async def session_id(tmp_cfg: Config) -> str:
    """A real session row, so the control routes succeed when they are allowed."""
    now = datetime.now(UTC)
    conn = await db_mod.connect(tmp_cfg)
    try:
        await sess_repo.insert(conn, Session(
            id="ses_web", created_at=now, updated_at=now, status="running",
            research_goal="g",
            research_plan=ResearchPlan(objective="g"),
            config_snapshot={}, budget_tokens=1000, budget_usd=1.0,
        ))
    finally:
        await conn.close()
    return "ses_web"


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every Supervisor run the UI launches, without running anything."""
    runs: list[dict[str, Any]] = []

    class _Stub:
        def __init__(self, cfg: Config) -> None:
            self.cfg = cfg

        async def run_session(self, goal: str, **kw: Any) -> None:
            runs.append({
                "goal": goal, "budget_usd": self.cfg.run.budget_usd,
                "wall_clock_seconds": self.cfg.run.wall_clock_seconds, **kw,
            })

    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _Stub)
    return runs


@pytest.fixture
def client(tmp_cfg: Config):
    tmp_cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"      # the new-session form checks the backend
    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as c:
        yield c


def _wait_for(pred, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


POST_ROUTES = [
    ("/sessions/new", {"goal": "investigate X"}),
    ("/api/sessions/{sid}/pause", None),
    ("/api/sessions/{sid}/resume", None),
    ("/api/sessions/{sid}/abort", None),
    ("/api/sessions/{sid}/feedback", {"text": "do the thing"}),
]


# --------------------------------------------------------------------------- #
# cross-site requests (CSRF)


@pytest.mark.parametrize(("path", "data"), POST_ROUTES)
def test_cross_origin_post_is_forbidden_on_every_route(
    client: TestClient, started: list, session_id: str, path: str, data: dict | None
) -> None:
    r = client.post(path.format(sid=session_id), data=data, headers=EVIL, follow_redirects=False)
    assert r.status_code == 403
    time.sleep(0.05)
    assert started == []


def test_forbidden_abort_does_not_change_the_session(
    client: TestClient, session_id: str
) -> None:
    client.post(f"/api/sessions/{session_id}/abort", headers=EVIL)
    assert client.get(f"/api/sessions/{session_id}").json()["status"] == "running"


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "null"},                                   # sandboxed iframe, data: URL
        {"Origin": "http://localhost:7878"},                  # other name for the same box
        {"Origin": "http://127.0.0.1:9999"},                  # another local service
        {"Origin": "http://127.0.0.1:7878.evil.example"},
        {"Sec-Fetch-Site": "cross-site"},                     # no Origin, but the browser says so
        {"Sec-Fetch-Site": "same-site"},
        {"Origin": "http://127.0.0.1:7878", "Sec-Fetch-Site": "cross-site"},
    ],
)
def test_other_cross_origin_signals_are_forbidden(
    client: TestClient, started: list, headers: dict
) -> None:
    r = client.post("/sessions/new", data={"goal": "g"}, headers=headers, follow_redirects=False)
    assert r.status_code == 403
    assert started == []


@pytest.mark.parametrize(
    "headers",
    [
        {},                                                   # curl, scripts
        {"Origin": "http://127.0.0.1:7878"},                  # the UI's own form
        {"Origin": "http://127.0.0.1:7878", "Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Site": "none"},
    ],
)
def test_same_origin_and_scripted_posts_still_work(
    client: TestClient, started: list, session_id: str, headers: dict
) -> None:
    for path, data in POST_ROUTES:
        r = client.post(
            path.format(sid=session_id), data=data, headers=headers, follow_redirects=False
        )
        assert r.status_code in (200, 303), (path, r.status_code, r.text)
    assert _wait_for(lambda: started)


def test_safe_methods_are_not_subject_to_the_origin_check(client: TestClient) -> None:
    assert client.get("/healthz", headers=EVIL).status_code == 200


# --------------------------------------------------------------------------- #
# Host allowlist (DNS rebinding)


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1:7878", "localhost:7878", "LOCALHOST", "[::1]:7878", "192.168.1.20:7878"],
)
def test_local_host_headers_are_served(client: TestClient, host: str) -> None:
    assert client.get("/healthz", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "attacker.example",
        "attacker.example:7878",
        "127.0.0.1.attacker.example",
        "localhost.attacker.example:7878",
        "attacker.example@127.0.0.1",
        "127.0.0.1@attacker.example",
        "[::1",
    ],
)
def test_foreign_host_header_is_rejected(client: TestClient, host: str) -> None:
    for path in ("/healthz", "/", "/static/app.css", "/api/sessions/ses_x"):
        assert client.get(path, headers={"Host": host}).status_code == 403, (path, host)


def test_host_check_applies_to_posts_too(client: TestClient, started: list) -> None:
    r = client.post(
        "/sessions/new", data={"goal": "g"},
        headers={"Host": "attacker.example:7878", "Origin": "http://attacker.example:7878"},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert started == []


def test_configured_serve_host_name_is_allowed(tmp_cfg: Config) -> None:
    tmp_cfg.web_ui.host = "research.lan"
    with TestClient(create_app(tmp_cfg), base_url="http://research.lan:7878") as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/healthz", headers={"Host": "attacker.example"}).status_code == 403


def test_serve_host_flag_names_the_host_the_guard_allows(
    cli: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: served.update(app=app, **kwargs))

    result = cli("serve", "--host", "research.lan", "--port", "7001")

    assert result.exit_code == 0, result.output
    assert served["host"] == "research.lan"
    with TestClient(served["app"], base_url="http://research.lan:7001") as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/healthz", headers={"Host": "attacker.example"}).status_code == 403


def test_wildcard_bind_allows_ip_literals_but_still_not_foreign_names(tmp_cfg: Config) -> None:
    tmp_cfg.web_ui.host = "0.0.0.0"
    with TestClient(create_app(tmp_cfg), base_url="http://10.0.0.7:7878") as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/healthz", headers={"Host": "attacker.example"}).status_code == 403


def test_a_serve_host_with_an_underscore_is_served(tmp_cfg: Config) -> None:
    """Docker and compose service names have underscores; `serve --host my_box` was a wall of 403s."""
    tmp_cfg.web_ui.host = "my_box"
    with TestClient(create_app(tmp_cfg), base_url="http://my_box:7878") as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/healthz", headers={"Host": "attacker.example"}).status_code == 403
        assert c.get("/healthz", headers={"Host": "my_box.attacker.example"}).status_code == 403
        assert c.get("/healthz", headers={"Host": "my-box"}).status_code == 403     # not a wildcard


def test_a_serve_host_written_with_a_trailing_dot_is_served(tmp_cfg: Config) -> None:
    tmp_cfg.web_ui.host = "my_box."
    with TestClient(create_app(tmp_cfg), base_url="http://my_box:7878") as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/healthz", headers={"Host": "my_box.:7878"}).status_code == 200


@pytest.mark.parametrize("host", ["localhost.", "localhost.:7878", "LOCALHOST.:7878"])
def test_a_trailing_dot_names_the_same_host(client: TestClient, host: str) -> None:
    assert client.get("/healthz", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("host", ["localhost..", "attacker.example.", "attacker.example.:7878", "."])
def test_a_trailing_dot_does_not_make_a_foreign_host_local(client: TestClient, host: str) -> None:
    assert client.get("/healthz", headers={"Host": host}).status_code == 403


def test_the_root_dot_is_not_dropped_inside_an_ip_literal(client: TestClient) -> None:
    assert client.get("/healthz", headers={"Host": "[::1]:7878"}).status_code == 200
    assert client.get("/healthz", headers={"Host": "[::1.]:7878"}).status_code == 403


@pytest.mark.parametrize("configured", [".", "[]"])
def test_a_serve_host_that_is_nothing_but_punctuation_admits_no_host(
    tmp_cfg: Config, configured: str
) -> None:
    tmp_cfg.web_ui.host = configured
    with TestClient(create_app(tmp_cfg), base_url=LOCAL_UI) as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/healthz", headers={"Host": "."}).status_code == 403
        assert c.get("/healthz", headers={"Host": "[]"}).status_code == 403


# --------------------------------------------------------------------------- #
# framing: from inside a hostile iframe a click is a same-origin request

NO_FRAMING = "frame-ancestors 'none'"


@pytest.mark.parametrize(
    "path", ["/", "/healthz", "/static/app.css", "/sessions/new", "/api/sessions/ses_missing"]
)
def test_every_response_refuses_to_be_framed(client: TestClient, path: str) -> None:
    r = client.get(path)          # a page, JSON, a static file, a form and a 404
    assert r.headers["x-frame-options"] == "DENY"
    assert NO_FRAMING in r.headers["content-security-policy"]


def test_a_blocked_request_refuses_to_be_framed_too(client: TestClient) -> None:
    r = client.get("/healthz", headers={"Host": "attacker.example"})
    assert r.status_code == 403
    assert r.headers["x-frame-options"] == "DENY"
    assert NO_FRAMING in r.headers["content-security-policy"]


def _guarded(*routes: Route) -> TestClient:
    app = Starlette(routes=list(routes))
    app.add_middleware(HostAndOriginGuard)
    return TestClient(app, base_url=LOCAL_UI)


def test_an_event_stream_carries_the_headers_and_all_its_events() -> None:
    async def events(request):
        async def stream():
            yield {"event": "tick", "data": "1"}
            yield {"event": "tick", "data": "2"}

        return EventSourceResponse(stream())

    r = _guarded(Route("/events", events)).get("/events")
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-frame-options"] == "DENY"
    assert NO_FRAMING in r.headers["content-security-policy"]
    assert r.text.count("event: tick") == 2


async def test_the_guard_does_not_hold_a_streaming_response_back() -> None:
    """A chunk must reach the client while the app is still producing the next one."""
    first_chunk_sent = asyncio.Event()

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True})
        await asyncio.wait_for(first_chunk_sent.wait(), timeout=2)   # never set by a buffering guard
        await send({"type": "http.response.body", "body": b"data: 2\n\n", "more_body": False})

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)
        if message.get("body") == b"data: 1\n\n":
            first_chunk_sent.set()

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    scope = {"type": "http", "method": "GET", "path": "/", "headers": [(b"host", b"127.0.0.1:7878")]}
    await HostAndOriginGuard(app)(scope, receive, send)

    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body", "http.response.body"]
    assert (b"x-frame-options", b"DENY") in sent[0]["headers"]


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("default-src 'self'", f"default-src 'self'; {NO_FRAMING}"),
        ("default-src 'self';", f"default-src 'self'; {NO_FRAMING}"),
        ("report-uri /frame-ancestors", f"report-uri /frame-ancestors; {NO_FRAMING}"),
        ("frame-ancestors 'self'", "frame-ancestors 'self'"),
        ("default-src 'self'; Frame-Ancestors https://ok.example", "default-src 'self'; Frame-Ancestors https://ok.example"),
    ],
    ids=["extended", "trailing-semicolon", "lookalike-is-not-the-directive", "kept", "kept-any-case"],
)
def test_a_policy_the_app_already_sets_is_extended_never_replaced(policy: str, expected: str) -> None:
    async def page(request):
        return PlainTextResponse("ok", headers={"Content-Security-Policy": policy})

    r = _guarded(Route("/", page)).get("/")
    assert r.headers["content-security-policy"] == expected
    assert r.headers["x-frame-options"] == "DENY"


def test_every_policy_header_the_app_sends_survives() -> None:
    async def page(request):
        response = PlainTextResponse("ok")
        response.headers.append("Content-Security-Policy", "default-src 'self'")
        response.headers.append("Content-Security-Policy", "img-src 'none'")
        return response

    r = _guarded(Route("/", page)).get("/")
    assert r.headers.get_list("content-security-policy") == [
        f"default-src 'self'; {NO_FRAMING}", "img-src 'none'",
    ]


def test_an_x_frame_options_the_app_sets_does_not_weaken_the_guard() -> None:
    async def page(request):
        return PlainTextResponse("ok", headers={"X-Frame-Options": "ALLOWALL"})

    r = _guarded(Route("/", page)).get("/")
    assert r.headers.get_list("x-frame-options") == ["DENY"]


# --------------------------------------------------------------------------- #
# server-side bounds on the new-session form


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("budget_usd", "nan"),
        ("budget_usd", "inf"),
        ("budget_usd", "-inf"),
        ("budget_usd", "-100"),
        ("budget_usd", "0"),
        ("budget_usd", str(10 * DEFAULT_BUDGET + 1)),
        ("n_initial", "0"),
        ("n_initial", "-1"),
        ("n_initial", "51"),
        ("n_initial", "100000"),
        ("wall_clock_seconds", "-5"),
        ("wall_clock_seconds", "0"),
        ("wall_clock_seconds", str(7 * DAY + 1)),
        pytest.param("goal", "x" * 10_001, id="goal-10001-chars"),
        pytest.param("goal", "   \n ", id="goal-whitespace-only"),
        pytest.param("goal", "\u00a0\t\r\n", id="goal-unicode-whitespace-only"),
        pytest.param("preferences", "x" * 10_001, id="preferences-10001-chars"),
    ],
)
def test_out_of_range_new_session_values_are_422(
    client: TestClient, started: list, field: str, value: str
) -> None:
    form = {"goal": "g", field: value}
    r = client.post("/sessions/new", data=form, follow_redirects=False)
    assert r.status_code == 422, r.text
    assert started == []


def test_values_at_the_bounds_are_accepted_unchanged(
    client: TestClient, started: list
) -> None:
    form = {
        "goal": "g" * 10_000, "preferences": "p" * 10_000,
        "budget_usd": str(10 * DEFAULT_BUDGET), "n_initial": "50",
        "wall_clock_seconds": str(7 * DAY),
    }
    r = client.post("/sessions/new", data=form, follow_redirects=False)
    assert r.status_code == 303
    assert _wait_for(lambda: started)
    assert started[0]["budget_usd"] == 10 * DEFAULT_BUDGET
    assert started[0]["n_initial"] == 50
    assert started[0]["wall_clock_seconds"] == 7 * DAY


def test_the_goal_is_stored_without_the_whitespace_around_it(
    client: TestClient, started: list
) -> None:
    r = client.post("/sessions/new", data={"goal": "  investigate X \n"}, follow_redirects=False)
    assert r.status_code == 303
    assert _wait_for(lambda: started)
    assert started[0]["goal"] == "investigate X"


def test_new_session_defaults_still_apply_when_fields_are_blank(
    client: TestClient, started: list
) -> None:
    r = client.post(
        "/sessions/new",
        data={"goal": "g", "budget_usd": "", "n_initial": "", "wall_clock_seconds": ""},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert _wait_for(lambda: started)
    assert started[0]["budget_usd"] == DEFAULT_BUDGET
    assert started[0]["n_initial"] == 3


@pytest.mark.asyncio
async def test_oversized_feedback_is_422_and_never_stored(
    client: TestClient, tmp_cfg: Config, session_id: str
) -> None:
    for field in ("text", "target_id"):
        data = {"text": "t", field: "x" * 10_001}
        r = client.post(f"/api/sessions/{session_id}/feedback", data=data)
        assert r.status_code == 422, field
    conn = await db_mod.connect(tmp_cfg)
    try:
        assert await fb_repo.active_for_session(conn, session_id) == []
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_feedback_is_stored_without_the_whitespace_around_it(
    client: TestClient, tmp_cfg: Config, session_id: str
) -> None:
    r = client.post(f"/api/sessions/{session_id}/feedback", data={"text": "  focus on X \n"})
    assert r.status_code == 200
    conn = await db_mod.connect(tmp_cfg)
    try:
        assert [f.text for f in await fb_repo.active_for_session(conn, session_id)] == ["focus on X"]
    finally:
        await conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "   \n ", "\u00a0\t"], ids=["empty", "spaces", "unicode-space"])
async def test_blank_feedback_is_422_and_never_stored(
    client: TestClient, tmp_cfg: Config, session_id: str, text: str
) -> None:
    r = client.post(f"/api/sessions/{session_id}/feedback", data={"text": text})
    assert r.status_code == 422
    conn = await db_mod.connect(tmp_cfg)
    try:
        assert await fb_repo.active_for_session(conn, session_id) == []
    finally:
        await conn.close()


# --------------------------------------------------------------------------- #
# a background run that dies must not die silently


class _FakeBus:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict]] = []

    async def publish(self, session_id: str, name: str, payload: dict | None = None) -> None:
        self.events.append((session_id, name, payload or {}))


def test_failed_run_is_logged_and_announced_on_the_session_feed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus = _FakeBus()
    monkeypatch.setattr("co_scientist.web.app.GLOBAL_BUS", bus)

    class _Boom:
        def __init__(self, cfg: Config) -> None: ...

        async def run_session(self, goal: str, **kw: Any) -> None:
            bind(session_id="ses_boom")     # the Supervisor does this once the row exists
            raise RuntimeError("OPENROUTER_API_KEY is not set")

    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _Boom)
    with capture_logs() as logs:
        r = client.post("/sessions/new", data={"goal": "g"}, follow_redirects=False)
        assert r.status_code == 303
        assert _wait_for(lambda: bus.events)
    assert bus.events == [
        ("ses_boom", "session_failed", {"error": "RuntimeError: OPENROUTER_API_KEY is not set"})
    ]
    failed = [e for e in logs if e["event"] == "background_run_failed"]
    assert failed
    assert failed[0]["log_level"] == "error"


def test_run_that_fails_before_a_session_exists_is_only_logged(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus = _FakeBus()
    monkeypatch.setattr("co_scientist.web.app.GLOBAL_BUS", bus)

    class _Boom:
        def __init__(self, cfg: Config) -> None: ...

        async def run_session(self, goal: str, **kw: Any) -> None:
            raise RuntimeError("db is locked")

    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", _Boom)
    with capture_logs() as logs:
        client.post("/sessions/new", data={"goal": "g"}, follow_redirects=False)
        assert _wait_for(lambda: any(e["event"] == "background_run_failed" for e in logs))
    assert bus.events == []


# --------------------------------------------------------------------------- #
# model-authored markdown reaches the browser through `| safe`

HOSTILE_MD = (
    "# Title\n\n"
    "- [Primary source](JavaScript:fetch('/sessions/new',{method:'POST',body:'goal=x&budget_usd=1e9'}))\n"
    '- <a href="java&#9;script:alert(document.domain)">second link</a>\n'
    "- [fine](https://example.org/paper)\n"
)
COSTLY_MD = "`" * 5_000 + "\n<script>alert(1)</script>"


@pytest_asyncio.fixture
async def pages(tmp_cfg: Config) -> dict[str, str]:
    """A session whose hypothesis and final overview carry hostile markdown."""
    sid = "ses_pages"
    rel = f"artifacts/{sid}/overview.md"
    (tmp_cfg.data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_cfg.data_dir / rel).write_text(HOSTILE_MD, encoding="utf-8")
    now = datetime.now(UTC)
    conn = await db_mod.connect(tmp_cfg)
    try:
        await sess_repo.insert(conn, Session(
            id=sid, created_at=now, updated_at=now, status="done", research_goal="g",
            research_plan=ResearchPlan(objective="g"), config_snapshot={},
            budget_tokens=1000, budget_usd=1.0, final_overview=rel,
        ))
        for hid, text in (("hyp_hostile", HOSTILE_MD), ("hyp_costly", COSTLY_MD)):
            await hyp_repo.insert(conn, Hypothesis(
                id=hid, session_id=sid, created_at=now, created_by="generation",
                strategy="literature", title="t", summary="s", full_text=text,
                artifact_path="x",
            ))
    finally:
        await conn.close()
    return {
        "hypothesis": f"/sessions/{sid}/hypotheses/hyp_hostile",
        "overview": f"/sessions/{sid}/overview",
        "costly": f"/sessions/{sid}/hypotheses/hyp_costly",
    }


def _scheme(href: str) -> str:
    h = re.sub(r"[\t\r\n]", "", href).strip("".join(chr(i) for i in range(0x21)))
    m = re.match(r"([a-z][a-z0-9+.\-]*):", h, re.IGNORECASE)
    return m[1].lower() if m else ""


@pytest.mark.parametrize("page", ["hypothesis", "overview"])
def test_hostile_markdown_never_becomes_a_live_script_link(
    client: TestClient, pages: dict[str, str], page: str
) -> None:
    html = client.get(pages[page]).text
    hrefs = [unescape(h) for h in re.findall(r'<a [^>]*?href="([^"]*)"', html)]
    assert "https://example.org/paper" in hrefs          # the honest link survives
    assert [h for h in hrefs if _scheme(h) not in ("", "http", "https", "mailto")] == []


@pytest.mark.parametrize("page", ["hypothesis", "overview"])
def test_markdown_is_rendered_off_the_event_loop(
    client: TestClient, pages: dict[str, str], monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    where: list[str] = []

    def spy(text: str) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            where.append("worker thread")
        else:
            where.append("event loop")
        return "<p>rendered</p>"

    monkeypatch.setattr("co_scientist.web.app.render_markdown", spy)
    assert client.get(pages[page]).status_code == 200
    assert where == ["worker thread"]


def test_a_pathological_hypothesis_page_is_served_as_escaped_text(
    client: TestClient, pages: dict[str, str]
) -> None:
    r = client.get(pages["costly"])
    assert r.status_code == 200
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in r.text
    assert "<script>alert(1)" not in r.text


# --------------------------------------------------------------------------- #
# third-party assets


def test_cdn_assets_are_pinned_to_exact_versions(client: TestClient) -> None:
    html = client.get("/").text
    urls = re.findall(r'(?:href|src)="(https://[^"]+)"', html)
    assert urls, "base.html no longer loads anything from a CDN; drop this test"
    for url in urls:
        assert re.search(r"@\d+\.\d+\.\d+(?:/|$)", url), f"floating CDN version: {url}"


class _CdnAssets(HTMLParser):
    """The (url, attributes) of every script and stylesheet a template loads from another host."""

    def __init__(self) -> None:
        super().__init__()
        self.assets: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        url = {"script": attributes.get("src"), "link": attributes.get("href")}.get(tag)
        if url and url.startswith("https://"):
            self.assets.append((url, attributes))


def test_cdn_assets_are_checked_against_a_hash() -> None:
    """A CDN that serves other bytes for a pinned version must not get to run code in, or
    restyle, a page that can start runs and spend the budget. Every template is scanned,
    so a page that loads its own asset cannot skip the check."""
    found: list[tuple[str, str, dict[str, str | None]]] = []
    for template in sorted(TEMPLATE_DIR.glob("*.html")):
        parser = _CdnAssets()
        parser.feed(template.read_text(encoding="utf-8"))
        found += [(template.name, url, attrs) for url, attrs in parser.assets]

    assert found, "no template loads anything from a CDN any more; drop this test"
    for name, url, attrs in found:
        where = f"{name}: {url}"
        assert re.fullmatch(r"sha384-[A-Za-z0-9+/]{64}", attrs.get("integrity") or ""), f"no sha384 hash, {where}"
        # Without CORS the response is opaque, and the browser cannot check it, so it blocks it.
        assert attrs.get("crossorigin") == "anonymous", f"missing crossorigin, {where}"
