"""`POST /sessions/new` must not start a run the configured backend cannot serve."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from co_scientist.config import Config
from co_scientist.tests.fakes.net import LOCAL_UI
from co_scientist.web.app import create_app


@pytest.fixture
def supervisor(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand-in for the Supervisor class, so no run ever starts for real."""
    cls = MagicMock()
    cls.return_value.run_session = AsyncMock(return_value="ses_x")
    monkeypatch.setattr("co_scientist.agents.supervisor.Supervisor", cls)
    return cls


def _post(cfg: Config):
    client = TestClient(create_app(cfg), base_url=LOCAL_UI)
    return client.post("/sessions/new", data={"goal": "cure x"}, follow_redirects=False)


def test_new_session_is_refused_with_the_reason_when_the_backend_is_not_ready(
    keyless: Config, supervisor: MagicMock
) -> None:
    """The run used to start anyway, and died in the background on its first
    call, leaving a `running` session and nothing in the response to say why."""
    response = _post(keyless)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Backend openrouter is not ready" in detail
    assert "OPENROUTER_API_KEY" in detail
    supervisor.assert_not_called()


def test_new_session_starts_when_the_backend_is_ready(
    keyless: Config, supervisor: MagicMock
) -> None:
    keyless.secrets.OPENROUTER_API_KEY = "sk-or-fake"

    response = _post(keyless)

    assert response.status_code == 303
    supervisor.assert_called_once()
