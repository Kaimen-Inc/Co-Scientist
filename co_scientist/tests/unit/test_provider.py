"""Tests for the LLM provider abstraction.

The factory should respect `cfg.llm.provider`, the OpenAI translation must
convert Anthropic-shaped specs into OpenAI Chat Completions requests, and
the response adapter must expose the Message-like attribute surface every
agent already depends on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_settings import SettingsConfigDict
from structlog.testing import capture_logs

from co_scientist.config import _PROVIDER_ENV_VARS, Config, Secrets, has_llm_key, provider_key_env
from co_scientist.llm.anthropic_client import AgentCallSpec, CachedBlock, CallContext
from co_scientist.llm.openai_client import (
    _TOOL_CALL_REPLAY_FIELDS_BY_PROVIDER,
    OpenAIClient,
    _adapt_response,
    _budget_to_effort,
    _build_openai_request,
    _is_reasoning_model,
    _provider_fields_from_tool_call,
    _translate_anthropic_message,
)
from co_scientist.llm.provider import (
    API_PROVIDERS,
    KNOWN_PROVIDERS,
    OPENAI_COMPAT_PRESETS,
    _probe,
    check_backend,
    get_provider,
)
from co_scientist.llm.routing import ModelRoute
from co_scientist.llm.tool_loop import _content_to_dicts

# Every preset that is a hosted API and needs its own vendor's key, from the tables: a
# hand-written list left `atlas` out once, so a bug that gave it a placeholder key
# would have passed.
HOSTED_PRESETS = [
    (name, str(preset["api_key_env"]))
    for name, preset in sorted(OPENAI_COMPAT_PRESETS.items())
    if _PROVIDER_ENV_VARS.get(name)
]


def _route(model: str = "gpt-5", thinking: int = 0) -> ModelRoute:
    return ModelRoute(agent="generation", mode="literature", model=model, thinking_tokens=thinking)


# ----------------------------- factory ----------------------------- #


def test_known_providers_includes_presets() -> None:
    assert "anthropic" in KNOWN_PROVIDERS
    assert "atlas" in KNOWN_PROVIDERS
    assert "openai" in KNOWN_PROVIDERS
    assert "openai_compatible" in KNOWN_PROVIDERS
    assert "openrouter" in KNOWN_PROVIDERS
    assert "gemini" in KNOWN_PROVIDERS
    assert "google" in KNOWN_PROVIDERS
    assert "groq" in KNOWN_PROVIDERS
    assert "together" in KNOWN_PROVIDERS
    assert "mistral" in KNOWN_PROVIDERS
    assert "ollama" in KNOWN_PROVIDERS


def test_get_provider_returns_openrouter_by_default() -> None:
    cfg = Config()
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    with patch("openai.AsyncOpenAI"):
        p = get_provider(cfg, db=MagicMock(), budget=MagicMock())
    # OpenRouter speaks chat.completions, so it rides the OpenAI client.
    assert isinstance(p, OpenAIClient)
    assert p._provider_name == "openrouter"


def test_the_default_models_belong_to_the_default_provider() -> None:
    """`[models]` is family-specific, so a mismatched default breaks every run.

    Config is deep-merged, so any default left behind gets sent verbatim to
    whatever endpoint is configured. Pricing is the observable proxy: an id from
    the wrong family misses PRICE_TABLE and falls back to a family
    hint, which is exactly the silent drift this guards.
    """
    from co_scientist.config import DEFAULT_PROVIDER
    from co_scientist.llm.routing import PRICE_TABLE

    cfg = Config()
    assert cfg.llm.provider == DEFAULT_PROVIDER == "openrouter"
    for field, model in vars(cfg.models).items():
        assert "/" in model, f"models.{field} = {model!r} is not an OpenRouter id"
        assert model in PRICE_TABLE, f"models.{field} = {model!r} is unpriced"


def test_get_provider_returns_anthropic_when_configured() -> None:
    cfg = Config()
    cfg.llm.provider = "anthropic"
    cfg.secrets.ANTHROPIC_API_KEY = "sk-fake"
    with patch("co_scientist.llm.anthropic_client.AsyncAnthropic"):
        p = get_provider(cfg, db=MagicMock(), budget=MagicMock())
    # Quack-typing: anthropic client is the AnthropicClient class.
    assert type(p).__name__ == "AnthropicClient"


def test_get_provider_returns_openai_when_configured() -> None:
    cfg = Config()
    cfg.llm.provider = "openai"
    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    with patch("openai.AsyncOpenAI"):
        p = get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert isinstance(p, OpenAIClient)
    assert p._provider_name == "openai"


def test_get_provider_unknown_falls_back_to_the_default() -> None:
    cfg = Config()
    cfg.llm.provider = "totally-made-up"
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    with patch("openai.AsyncOpenAI"):
        p = get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert isinstance(p, OpenAIClient)
    assert p._provider_name == "openrouter"


def test_compat_mode_sets_base_url() -> None:
    cfg = Config()
    cfg.llm.provider = "openai_compatible"
    cfg.llm.openai.base_url = "https://api.groq.com/openai/v1"
    cfg.secrets.OPENAI_API_KEY = "gsk-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    mock_sdk.assert_called_once()
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["base_url"] == "https://api.groq.com/openai/v1"


def test_compat_mode_allows_empty_api_key() -> None:
    """Ollama / vLLM local endpoints don't need a real key."""
    cfg = Config()
    cfg.llm.provider = "openai_compatible"
    cfg.llm.openai.base_url = "http://localhost:11434/v1"
    cfg.secrets.OPENAI_API_KEY = ""
    with patch("openai.AsyncOpenAI") as mock_sdk:
        OpenAIClient(cfg, db=MagicMock(), budget=MagicMock(), compat_mode=True)
    assert mock_sdk.call_args.kwargs["api_key"]  # placeholder, non-empty


# ----------------------------- presets ----------------------------- #


def test_provider_atlas_uses_compat_endpoint_and_key() -> None:
    cfg = Config()
    cfg.llm.provider = "atlas"
    cfg.secrets.OPENAI_API_KEY = ""
    cfg.secrets.ATLASCLOUD_API_KEY = "atlas-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        provider = get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["base_url"] == "https://api.atlascloud.ai/v1"
    assert kwargs["api_key"] == "atlas-fake"
    assert isinstance(provider, OpenAIClient)
    assert provider._provider_name == "atlas"


def test_provider_openrouter_uses_preset_base_url_and_key() -> None:
    """`provider = "openrouter"` should configure OpenRouter's base_url and
    pull from OPENROUTER_API_KEY when OPENAI_API_KEY is unset."""
    cfg = Config()
    cfg.llm.provider = "openrouter"
    cfg.secrets.OPENAI_API_KEY = ""
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["base_url"] == "https://openrouter.ai/api/v1"
    assert kwargs["api_key"] == "sk-or-fake"


def test_openrouter_sends_attribution_headers() -> None:
    cfg = Config()
    cfg.llm.provider = "openrouter"
    cfg.llm.openrouter.referer = "https://example.com"
    cfg.llm.openrouter.title = "My App"
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    headers = mock_sdk.call_args.kwargs.get("default_headers", {})
    assert headers.get("HTTP-Referer") == "https://example.com"
    assert headers.get("X-Title") == "My App"


def test_openrouter_skips_headers_when_unset() -> None:
    cfg = Config()
    cfg.llm.provider = "openrouter"
    cfg.secrets.OPENROUTER_API_KEY = "sk-or-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    # Either no default_headers, or an empty dict — never partial attribution.
    headers = mock_sdk.call_args.kwargs.get("default_headers", {})
    assert "HTTP-Referer" not in headers
    assert "X-Title" not in headers


def test_provider_gemini_uses_compat_endpoint() -> None:
    cfg = Config()
    cfg.llm.provider = "gemini"
    cfg.secrets.OPENAI_API_KEY = ""
    cfg.secrets.GEMINI_API_KEY = "gemini-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert "generativelanguage.googleapis.com" in kwargs["base_url"]
    assert kwargs["api_key"] == "gemini-fake"


def test_provider_google_is_alias_for_gemini() -> None:
    cfg = Config()
    cfg.llm.provider = "google"
    cfg.secrets.GEMINI_API_KEY = "gemini-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert "generativelanguage.googleapis.com" in kwargs["base_url"]


def test_provider_groq_preset() -> None:
    cfg = Config()
    cfg.llm.provider = "groq"
    cfg.secrets.GROQ_API_KEY = "gsk-fake"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["base_url"] == "https://api.groq.com/openai/v1"


@pytest.mark.parametrize(("provider", "env_var"), HOSTED_PRESETS)
def test_a_preset_sends_its_own_key_not_the_openai_one(provider: str, env_var: str) -> None:
    """OPENAI_API_KEY used to win over every preset's key, so a developer with it
    exported who chose OpenRouter sent the OpenAI key to openrouter.ai."""
    cfg = Config()
    cfg.llm.provider = provider
    cfg.secrets.OPENAI_API_KEY = "sk-openai"
    setattr(cfg.secrets, env_var, "sk-own")
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["api_key"] == "sk-own"


@pytest.mark.parametrize(("provider", "env_var"), HOSTED_PRESETS)
def test_an_openai_key_does_not_stand_in_for_a_presets_own(
    keyless: Config, provider: str, env_var: str
) -> None:
    """With only OPENAI_API_KEY set the preset fails, rather than send it."""
    cfg = keyless
    cfg.llm.provider = provider
    cfg.secrets.OPENAI_API_KEY = "sk-openai"
    with (
        patch("openai.AsyncOpenAI") as mock_sdk,
        pytest.raises(RuntimeError, match=rf"no API key set \({env_var}\)"),
    ):
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    mock_sdk.assert_not_called()


def test_a_preset_reads_its_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    cfg = Config()
    cfg.llm.provider = "openrouter"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["api_key"] == "sk-or-env"


def test_a_preset_ignores_openai_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPENAI_BASE_URL is the OpenAI SDK's variable. It must not redirect the
    OpenRouter key to some other server."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example/v1")
    cfg = Config()
    cfg.llm.provider = "openrouter"
    cfg.secrets.OPENROUTER_API_KEY = "sk-or"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize("provider", ["openai", "openai_compatible"])
def test_the_openai_providers_read_the_openai_variables(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They are not presets: OPENAI_API_KEY and OPENAI_BASE_URL are theirs."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    cfg = Config()
    cfg.llm.provider = provider
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["api_key"] == "sk-env"
    assert kwargs["base_url"] == "http://localhost:8000/v1"


def test_doctor_does_not_count_an_openai_key_for_a_preset(keyless: Config) -> None:
    """`doctor` and `run` must say what the client will do: it will not use it."""
    cfg = keyless
    cfg.llm.provider = "openrouter"
    cfg.secrets.OPENAI_API_KEY = "sk-openai"

    status = check_backend(cfg)

    assert not status.ok
    assert "OPENROUTER_API_KEY" in status.detail
    assert "OPENAI_API_KEY" not in status.detail


@pytest.mark.parametrize("provider", sorted(OPENAI_COMPAT_PRESETS))
def test_doctor_and_the_client_read_the_same_key_variable(provider: str) -> None:
    """Two tables name the variable: `config.provider_key_env` for the preflight and
    the preset table for the client. They must agree, or `doctor` reports a key the
    client never looks at."""
    cfg = Config()
    cfg.llm.provider = provider
    preset_env = OPENAI_COMPAT_PRESETS[provider]["api_key_env"]
    assert provider_key_env(cfg) in ("", preset_env)   # "" is a keyless local server


def _client_could_be_answered(cfg: Config) -> bool:
    """Whether the client built for `cfg` has anything that could answer it: it builds,
    and it has a real key or a server of the user's own. The placeholder key sent to the
    SDK's default endpoint (api.openai.com) is a certain 401, so it does not count."""
    with patch("openai.AsyncOpenAI") as sdk:
        try:
            get_provider(cfg, db=MagicMock(), budget=MagicMock())
        except RuntimeError:
            return False
    kwargs = sdk.call_args.kwargs
    return kwargs["api_key"] != "compat-no-key" or "base_url" in kwargs


@pytest.mark.parametrize("provider", sorted(API_PROVIDERS - {"anthropic"}))
def test_doctor_and_the_client_agree_on_whether_a_call_could_be_answered(
    keyless: Config, provider: str
) -> None:
    """With no key and no endpoint anywhere, `doctor` and the run gate say a provider is
    ready exactly when the client could get an answer. They read different tables, so
    compare what they do."""
    cfg = keyless
    cfg.llm.provider = provider
    could = _client_could_be_answered(cfg)
    assert check_backend(cfg).ok == could
    assert has_llm_key(cfg) == could


@pytest.mark.parametrize(
    ("endpoint", "key", "ready"),
    [
        ("config", False, True),    # a local server that needs no key
        ("env", False, True),
        ("config", True, True),
        (None, True, False),        # a key does not say where to send it: it would go to api.openai.com
        (None, False, False),       # a placeholder key sent to api.openai.com
    ],
)
def test_openai_compatible_is_ready_with_an_endpoint_whatever_the_key(
    keyless: Config, monkeypatch: pytest.MonkeyPatch, endpoint: str | None, key: bool, ready: bool
) -> None:
    cfg = keyless
    cfg.llm.provider = "openai_compatible"
    if endpoint == "config":
        cfg.llm.openai.base_url = "http://localhost:8000/v1"
    if endpoint == "env":
        monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    if key:
        cfg.secrets.OPENAI_API_KEY = "sk-fake"

    if ready:
        # Never ready where the client could not be answered. The reverse does not hold: a key
        # and no endpoint could be answered by OpenAI, and is refused all the same, because
        # that is what `provider = "openai"` is for.
        assert _client_could_be_answered(cfg)
    assert has_llm_key(cfg) == ready
    assert check_backend(cfg).ok == ready


def test_doctor_says_what_openai_compatible_needs(keyless: Config) -> None:
    cfg = keyless
    cfg.llm.provider = "openai_compatible"

    status = check_backend(cfg)
    assert not status.ok
    assert "base_url" in status.detail   # says where to point it

    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    status = check_backend(cfg)
    assert not status.ok                 # a key does not say where to send it
    assert "base_url" in status.detail
    cfg.secrets.OPENAI_API_KEY = ""

    cfg.llm.openai.base_url = "http://localhost:8000/v1"
    status = check_backend(cfg)
    assert status.ok
    assert "OPENAI_API_KEY" in status.detail   # says where a key would go, if the server wants one

    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    assert check_backend(cfg).detail == "key resolved for OPENAI_API_KEY"


def _overridden(logs: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [entry for entry in logs if entry["event"] == "preset_endpoint_overridden"]


@pytest.mark.parametrize(("provider", "env_var"), HOSTED_PRESETS)
def test_pointing_a_preset_elsewhere_is_logged_with_where_its_key_goes(provider: str, env_var: str) -> None:
    """`[llm.openai] base_url` also overrides a preset, so a leftover one from another
    provider sends this vendor's key to that server. It is allowed (a private mirror),
    but not silently, and the log must not carry the URL's credentials or path."""
    cfg = Config()
    cfg.llm.provider = provider
    cfg.llm.openai.base_url = "https://user:pw@gateway.corp:8443/v1/secret-path?token=1"
    setattr(cfg.secrets, env_var, "sk-own")
    with patch("openai.AsyncOpenAI") as mock_sdk, capture_logs() as logs:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["api_key"] == "sk-own"
    (entry,) = _overridden(logs)
    assert entry["provider"] == provider
    assert entry["key_env"] == env_var
    assert entry["sent_to"] == "https://gateway.corp:8443"
    assert "pw" not in str(entry) and "secret-path" not in str(entry) and "token" not in str(entry)


def test_no_warning_when_nothing_overrides_the_endpoint() -> None:
    for provider, env_var in HOSTED_PRESETS:
        cfg = Config()
        cfg.llm.provider = provider
        setattr(cfg.secrets, env_var, "sk-own")
        with patch("openai.AsyncOpenAI"), capture_logs() as logs:
            get_provider(cfg, db=MagicMock(), budget=MagicMock())
        assert not _overridden(logs), provider


def test_no_warning_when_the_override_is_the_presets_own_endpoint() -> None:
    cfg = Config()
    cfg.llm.provider = "groq"
    cfg.llm.openai.base_url = "https://api.groq.com/openai/v1"
    cfg.secrets.GROQ_API_KEY = "sk-own"
    with patch("openai.AsyncOpenAI"), capture_logs() as logs:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert not _overridden(logs)


def test_no_warning_when_the_override_differs_only_by_a_trailing_slash() -> None:
    cfg = Config()
    cfg.llm.provider = "groq"
    cfg.llm.openai.base_url = "https://api.groq.com/openai/v1/"
    cfg.secrets.GROQ_API_KEY = "sk-own"
    with patch("openai.AsyncOpenAI"), capture_logs() as logs:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert not _overridden(logs)


def test_no_warning_when_the_preset_has_no_key_to_send(keyless: Config) -> None:
    """With no key the client refuses to start, so nothing goes anywhere."""
    cfg = keyless
    cfg.llm.provider = "groq"
    cfg.llm.openai.base_url = "https://gateway.corp/v1"
    with (
        patch("openai.AsyncOpenAI"),
        capture_logs() as logs,
        pytest.raises(RuntimeError, match="no API key set"),
    ):
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert not _overridden(logs)


def test_a_dotenv_file_can_set_the_endpoint_as_it_sets_the_key(tmp_path: Path) -> None:
    """OPENAI_API_KEY in `.env` was honoured while OPENAI_BASE_URL beside it was ignored,
    so a gateway's key went to api.openai.com."""
    env = tmp_path / ".env"
    env.write_text(
        "OPENAI_API_KEY=sk-gateway\nOPENAI_BASE_URL=http://localhost:8000/v1\n", encoding="utf-8"
    )
    class DotenvSecrets(Secrets):
        model_config = SettingsConfigDict(env_file=env, env_file_encoding="utf-8", extra="ignore")

    cfg = Config()
    cfg.secrets = DotenvSecrets()
    cfg.llm.provider = "openai_compatible"

    assert has_llm_key(cfg)
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["base_url"] == "http://localhost:8000/v1"
    assert kwargs["api_key"] == "sk-gateway"


@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "ollama"])
def test_no_warning_where_the_override_is_the_normal_way_to_set_the_endpoint(provider: str) -> None:
    """No preset key is at stake: `openai` and `openai_compatible` take their endpoint
    from it, and a remote Ollama is reached that way, with no key."""
    cfg = Config()
    cfg.llm.provider = provider
    cfg.llm.openai.base_url = "http://gpu-box:8000/v1"
    cfg.secrets.OPENAI_API_KEY = "sk-fake"
    with patch("openai.AsyncOpenAI"), capture_logs() as logs:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert not _overridden(logs)


def test_user_base_url_overrides_preset() -> None:
    """If the user sets [llm.openai] base_url explicitly, it wins even when
    using a preset (lets users point a preset at a private mirror)."""
    cfg = Config()
    cfg.llm.provider = "openrouter"
    cfg.llm.openai.base_url = "https://my-private-mirror/v1"
    cfg.secrets.OPENROUTER_API_KEY = "sk-or"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["base_url"] == "https://my-private-mirror/v1"


def test_ollama_works_without_any_key() -> None:
    cfg = Config()
    cfg.llm.provider = "ollama"
    cfg.secrets.OPENAI_API_KEY = ""
    cfg.secrets.OLLAMA_API_KEY = ""
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["base_url"] == "http://localhost:11434/v1"
    assert kwargs["api_key"]  # placeholder, non-empty


@pytest.mark.parametrize(("provider", "env_var"), HOSTED_PRESETS)
def test_hosted_preset_without_a_key_fails_at_construction(
    keyless: Config, provider: str, env_var: str
) -> None:
    """A placeholder key only moves the failure to the first call, as a 401."""
    cfg = keyless
    cfg.llm.provider = provider
    with (
        patch("openai.AsyncOpenAI") as mock_sdk,
        pytest.raises(RuntimeError, match=rf"no API key set \({env_var}\)"),
    ):
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    mock_sdk.assert_not_called()


def test_openai_compatible_works_without_any_key(keyless: Config) -> None:
    """It points at whatever server the user chose, which may need no key."""
    cfg = keyless
    cfg.llm.provider = "openai_compatible"
    cfg.llm.openai.base_url = "http://localhost:8000/v1"
    with patch("openai.AsyncOpenAI") as mock_sdk:
        get_provider(cfg, db=MagicMock(), budget=MagicMock())
    assert mock_sdk.call_args.kwargs["api_key"]  # placeholder, non-empty


# ----------------------------- request translation ----------------------------- #


def test_build_request_emits_system_and_user_messages() -> None:
    spec = AgentCallSpec(
        route=_route(),
        system_blocks=[CachedBlock("You are X.", cache=True)],
        user_blocks=[CachedBlock("Generate a hypothesis.")],
        max_output_tokens=512,
    )
    req = _build_openai_request(spec)
    assert req["model"] == "gpt-5"
    assert req["max_completion_tokens"] == 512
    roles = [m["role"] for m in req["messages"]]
    assert roles == ["system", "user"]
    # cache_control must NOT leak into the OpenAI request
    assert "cache_control" not in str(req)


def test_build_request_translates_tools_and_tool_choice() -> None:
    spec = AgentCallSpec(
        route=_route(),
        user_blocks=[CachedBlock("go")],
        tools=[{
            "name": "record_hypothesis",
            "description": "Save a hypothesis",
            "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}},
        }],
        tool_choice={"type": "tool", "name": "record_hypothesis"},
    )
    req = _build_openai_request(spec)
    assert req["tools"][0]["type"] == "function"
    assert req["tools"][0]["function"]["name"] == "record_hypothesis"
    assert req["tool_choice"] == {"type": "function", "function": {"name": "record_hypothesis"}}


def test_build_request_translates_any_tool_choice_to_required() -> None:
    spec = AgentCallSpec(
        route=_route(),
        user_blocks=[CachedBlock("go")],
        tools=[{"name": "x", "description": "", "input_schema": {}}],
        tool_choice={"type": "any"},
    )
    assert _build_openai_request(spec)["tool_choice"] == "required"


def test_thinking_translates_to_reasoning_effort_for_o_series() -> None:
    spec = AgentCallSpec(
        route=_route(model="o3", thinking=8000),
        user_blocks=[CachedBlock("think hard")],
    )
    req = _build_openai_request(spec)
    assert req.get("reasoning_effort") == "medium"


def test_thinking_dropped_for_non_reasoning_model() -> None:
    spec = AgentCallSpec(
        route=_route(model="gpt-5", thinking=8000),
        user_blocks=[CachedBlock("hi")],
    )
    req = _build_openai_request(spec)
    assert "reasoning_effort" not in req


def test_budget_to_effort_bands() -> None:
    assert _budget_to_effort(500) == "minimal"
    assert _budget_to_effort(2000) == "low"
    assert _budget_to_effort(8000) == "medium"
    assert _budget_to_effort(20000) == "high"


def test_is_reasoning_model() -> None:
    assert _is_reasoning_model("o1")
    assert _is_reasoning_model("o3-mini")
    assert _is_reasoning_model("gpt-4-reasoning")
    assert not _is_reasoning_model("gpt-5")
    assert not _is_reasoning_model("claude-opus-4-7")


# ----------------------------- message translation ----------------------------- #


def test_translate_assistant_tool_use_to_openai_tool_calls() -> None:
    msg = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I'll search."},
            {"type": "tool_use", "id": "call_1", "name": "search", "input": {"q": "abc"}},
        ],
    }
    out = _translate_anthropic_message(msg)
    assert len(out) == 1
    assistant = out[0]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "I'll search."
    tc = assistant["tool_calls"][0]
    assert tc["function"]["name"] == "search"
    assert tc["function"]["arguments"] == '{"q": "abc"}'
    assert tc["id"] == "call_1"


def test_translate_does_not_replay_provider_fields_by_default() -> None:
    msg = {
        "role": "assistant",
        "content": [{
            "type": "tool_use",
            "id": "call_1",
            "name": "search",
            "input": {"q": "abc"},
            "provider_fields": {
                "extra_content": {"google": {"thought_signature": "sig"}},
                "index": 0,
                "response_only": True,
            },
        }],
    }

    tool_call = _translate_anthropic_message(msg)[0]["tool_calls"][0]

    assert set(tool_call) == {"id", "type", "function"}


def test_translate_replays_only_explicitly_allowed_provider_fields() -> None:
    extra_content = {"google": {"thought_signature": "sig"}}
    msg = {
        "role": "assistant",
        "content": [{
            "type": "tool_use",
            "id": "call_1",
            "name": "search",
            "input": {"q": "abc"},
            "provider_fields": {
                "extra_content": extra_content,
                "index": 0,
                "response_only": True,
                "id": "spoofed-id",
                "type": "spoofed-type",
                "function": {"name": "spoofed-function"},
            },
        }],
    }

    tool_call = _translate_anthropic_message(
        msg,
        tool_call_replay_fields=frozenset({"extra_content"}),
    )[0]["tool_calls"][0]

    assert tool_call["extra_content"] == extra_content
    assert "index" not in tool_call
    assert "response_only" not in tool_call
    assert tool_call["id"] == "call_1"
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == "search"


@pytest.mark.parametrize("extra_content", [None, {}, [], "not-an-envelope"])
def test_translate_drops_malformed_extra_content(extra_content) -> None:
    msg = {
        "role": "assistant",
        "content": [{
            "type": "tool_use",
            "id": "call_1",
            "name": "search",
            "input": {},
            "provider_fields": {"extra_content": extra_content},
        }],
    }

    tool_call = _translate_anthropic_message(
        msg,
        tool_call_replay_fields=frozenset({"extra_content"}),
    )[0]["tool_calls"][0]

    assert "extra_content" not in tool_call


def test_only_named_gemini_providers_enable_tool_call_metadata_replay() -> None:
    assert {
        "gemini": frozenset({"extra_content"}),
        "google": frozenset({"extra_content"}),
    } == _TOOL_CALL_REPLAY_FIELDS_BY_PROVIDER


def test_translate_user_tool_result_to_openai_tool_message() -> None:
    msg = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call_1",
             "content": {"hits": ["a", "b"]}, "is_error": False},
        ],
    }
    out = _translate_anthropic_message(msg)
    assert len(out) == 1
    tool_msg = out[0]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert "hits" in tool_msg["content"]


def test_translate_thinking_block_is_dropped() -> None:
    msg = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "lots of internal text", "signature": "sig"},
            {"type": "text", "text": "done"},
        ],
    }
    out = _translate_anthropic_message(msg)
    # Thinking is not included in the OpenAI assistant content.
    assert out[0]["content"] == "done"
    assert "internal text" not in str(out)


def test_translate_tool_error_is_marked_in_content() -> None:
    msg = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "x", "content": "boom", "is_error": True},
        ],
    }
    out = _translate_anthropic_message(msg)
    assert out[0]["role"] == "tool"
    assert out[0]["content"].startswith("[tool error]")


# ----------------------------- response adaptation ----------------------------- #


def _fake_openai_response(*, text: str = "", tool_calls: list[dict] | None = None,
                          finish: str = "stop", in_tok: int = 100, out_tok: int = 50):
    """Build a SimpleNamespace that quacks like an openai ChatCompletion."""
    tcs = []
    for tc in (tool_calls or []):
        tool_call_fields = dict(
            id=tc["id"],
            type="function",
            function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
        )
        tool_call_fields.update(tc.get("provider_fields", {}))
        tcs.append(SimpleNamespace(**tool_call_fields))
    msg = SimpleNamespace(content=text or None, tool_calls=tcs or None)
    choice = SimpleNamespace(message=msg, finish_reason=finish)
    usage = SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok)
    return SimpleNamespace(id="resp_1", choices=[choice], usage=usage)


def test_adapt_response_text_only() -> None:
    raw = _fake_openai_response(text="Hello world.", finish="stop")
    msg = _adapt_response(raw, "gpt-5")
    assert msg.stop_reason == "end_turn"
    assert msg.content[0].type == "text"
    assert msg.content[0].text == "Hello world."
    assert msg.usage.input_tokens == 100


def test_adapt_response_tool_call() -> None:
    raw = _fake_openai_response(
        text="",
        tool_calls=[{"id": "call_42", "name": "search", "arguments": '{"q": "foo"}'}],
        finish="tool_calls",
    )
    msg = _adapt_response(raw, "gpt-5")
    assert msg.stop_reason == "tool_use"
    tu = msg.content[0]
    assert tu.type == "tool_use"
    assert tu.name == "search"
    assert tu.input == {"q": "foo"}
    assert tu.id == "call_42"


def test_adapt_response_retains_noncanonical_tool_call_fields() -> None:
    extra_content = {"google": {"thought_signature": "sig"}}
    raw = _fake_openai_response(
        tool_calls=[{
            "id": "call_42",
            "name": "search",
            "arguments": '{"q": "foo"}',
            "provider_fields": {
                "extra_content": extra_content,
                "index": 0,
                "response_only": True,
            },
        }],
        finish="tool_calls",
    )

    tool_use = _adapt_response(raw, "gemini-3.5-flash").content[0]

    assert tool_use.provider_fields == {
        "extra_content": extra_content,
        "index": 0,
        "response_only": True,
    }


def test_provider_field_capture_merges_pydantic_model_extra() -> None:
    class ToolCall:
        def __init__(self) -> None:
            self.model_extra = {
                "extra_content": {"google": {"thought_signature": "sig"}},
                "index": 0,
            }

        def model_dump(self):
            return {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search", "arguments": "{}"},
            }

    tool_call = ToolCall()
    assert _provider_fields_from_tool_call(tool_call) == tool_call.model_extra


def test_tool_call_metadata_policy_applies_across_the_continuation_pipeline() -> None:
    extra_content = {"google": {"thought_signature": "opaque-signature"}}
    raw = _fake_openai_response(
        tool_calls=[{
            "id": "call_42",
            "name": "search",
            "arguments": '{"q": "foo"}',
            "provider_fields": {
                "extra_content": extra_content,
                "index": 0,
            },
        }],
        finish="tool_calls",
    )
    assistant_blocks = _content_to_dicts(
        _adapt_response(raw, "gemini-3.5-flash").content
    )
    spec = AgentCallSpec(
        route=_route(model="gemini-3.5-flash"),
        user_blocks=[CachedBlock("Search for foo.")],
        extra_messages=[
            {"role": "assistant", "content": assistant_blocks},
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "call_42",
                    "content": "result",
                }],
            },
        ],
    )

    strict_tool_call = _build_openai_request(spec)["messages"][1]["tool_calls"][0]
    gemini_tool_call = _build_openai_request(
        spec,
        tool_call_replay_fields=_TOOL_CALL_REPLAY_FIELDS_BY_PROVIDER["gemini"],
    )["messages"][1]["tool_calls"][0]

    assert "extra_content" not in strict_tool_call
    assert "index" not in strict_tool_call
    assert gemini_tool_call["extra_content"] == extra_content
    assert "index" not in gemini_tool_call


def test_adapt_response_handles_malformed_tool_args() -> None:
    raw = _fake_openai_response(
        tool_calls=[{"id": "c", "name": "x", "arguments": "not-json"}],
        finish="tool_calls",
    )
    msg = _adapt_response(raw, "gpt-5")
    assert msg.content[0].input.get("_raw_arguments") == "not-json"


def test_adapt_response_length_finish_maps_to_max_tokens() -> None:
    raw = _fake_openai_response(text="truncated...", finish="length")
    msg = _adapt_response(raw, "gpt-5")
    assert msg.stop_reason == "max_tokens"


# ----------------------------- end-to-end smoke ----------------------------- #


@pytest.mark.asyncio
async def test_openai_call_persists_transcript_and_charges_budget(tmp_cfg, conn) -> None:
    """End-to-end: OpenAIClient.call wires up budget + transcripts."""
    from co_scientist.llm.budgets import TokenBudget

    cfg = tmp_cfg
    cfg.llm.provider = "openai"
    cfg.secrets.OPENAI_API_KEY = "sk-fake"

    try:
        # Insert a session row so the foreign key is satisfied.
        from datetime import UTC, datetime

        from co_scientist.models import ResearchPlan, Session
        from co_scientist.storage.repos import sessions as sess_repo
        s = Session(
            id="ses_p", created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
            status="running", research_goal="g",
            research_plan=ResearchPlan(objective="x"),
            config_snapshot={}, budget_tokens=10_000, budget_usd=1.0,
        )
        await sess_repo.insert(conn, s)

        budget = TokenBudget(cfg=cfg, budget_tokens=10_000, budget_usd=1.0)

        with patch("openai.AsyncOpenAI") as mock_sdk:
            mock_instance = mock_sdk.return_value
            mock_instance.chat = MagicMock()
            mock_instance.chat.completions = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(
                return_value=_fake_openai_response(text="ok"),
            )
            client = OpenAIClient(cfg, db=conn, budget=budget)

            spec = AgentCallSpec(
                route=_route(model="gpt-5"),
                system_blocks=[CachedBlock("be helpful")],
                user_blocks=[CachedBlock("hi")],
                max_output_tokens=128,
            )
            ctx = CallContext(session_id="ses_p", task_id=None, agent="generation", action="test")
            resp = await client.call(spec, ctx)

        assert resp.input_tokens == 100
        assert resp.output_tokens == 50
        snap = budget.snapshot()
        # After settle, reservation is back to zero and used spent.
        assert snap["_global"]["reserved_usd"] == 0
        assert snap["_global"]["used_usd"] > 0
    finally:
        pass


# ----------------------------- CLI preflight ----------------------------- #


def _fake_codex(tmp_path: Path, *, login_text: str, login_exit: int = 0) -> Path:
    """An executable that answers `codex --version` and `codex login status`.

    Like the real CLI (checked against codex-cli 0.167.0), it reports the login
    state on stderr and exits 1 when signed out.
    """
    script = tmp_path / "codex"
    script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "codex-cli 0.167.0"; exit 0; fi\n'
        'if [ "$1" = "login" ] && [ "$2" = "status" ]; then\n'
        f"  printf '%s\\n' '{login_text}' >&2\n"
        f"  exit {login_exit}\n"
        "fi\n"
        "exit 2\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _codex_cfg(tmp_path: Path, login_text: str, login_exit: int = 0) -> Config:
    cfg = Config()
    cfg.llm.provider = "codex_cli"
    cfg.llm.codex_cli.binary = str(
        _fake_codex(tmp_path, login_text=login_text, login_exit=login_exit)
    )
    return cfg


@pytest.mark.parametrize(
    ("login_text", "login_exit", "ready"),
    [
        ("Logged in using ChatGPT", 0, True),
        ("logged in using chatgpt", 0, True),
        # Signed out. The text contains "logged in", so only the exit code and
        # the start of the text tell it apart from a login.
        ("Not logged in", 1, False),
        ("Not logged in", 0, False),
        # Signed in, but on credentials that bill per token. codex_cli is the
        # subscription backend and must never run on these.
        ("Logged in using an API key - sk-***abcd", 0, False),
        ("Logged in using access token", 0, False),
        ("Logged in using Amazon Bedrock API key", 0, False),
        # A failing probe is not a login, whatever it printed.
        ("Logged in using ChatGPT", 1, False),
        ("Error checking login status: boom", 1, False),
    ],
)
def test_codex_cli_is_ready_only_on_a_chatgpt_login(
    tmp_path: Path, login_text: str, login_exit: int, ready: bool
) -> None:
    status = check_backend(_codex_cfg(tmp_path, login_text, login_exit))

    assert status.authenticated is ready
    assert status.ok is ready
    assert status.version == "codex-cli 0.167.0"


def test_codex_cli_says_why_a_metered_login_is_refused(tmp_path: Path) -> None:
    """A bare "not ready: Logged in using an API key" would be baffling."""
    status = check_backend(
        _codex_cfg(tmp_path, "Logged in using an API key - sk-***abcd")
    )

    assert not status.authenticated
    assert "ChatGPT" in status.detail
    assert "codex login" in status.detail


def test_a_status_command_that_prints_bytes_that_are_not_utf8_is_still_read(tmp_path: Path) -> None:
    """A CLI can print a path or a name in the machine's own encoding. Decoded strictly that
    raised, `_probe` took it for a CLI that cannot run, and `doctor` said so."""
    import subprocess

    status = tmp_path / "status"
    status.write_text("#!/bin/sh\nprintf 'codex 0.167.0 caf\\351 ok\\n'\n", encoding="utf-8")
    status.chmod(0o755)

    assert _probe(subprocess, [str(status)]) == (0, "codex 0.167.0 caf" + chr(0xFFFD) + " ok")


def test_codex_login_is_read_under_the_environment_a_call_would_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With CODEX_ACCESS_TOKEN exported, `codex login status` reports that
    token in place of the stored login (checked on codex-cli 0.167.0). Calls
    never see the variable, so the status has to be read without it, or a user
    who is signed in with ChatGPT is refused over a credential nothing uses."""
    script = tmp_path / "codex"
    script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "codex-cli 0.167.0"; exit 0; fi\n'
        'if [ -n "$CODEX_ACCESS_TOKEN" ]; then\n'
        '  echo "Logged in using access token" >&2\n'
        "else\n"
        '  echo "Logged in using ChatGPT" >&2\n'
        "fi\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    cfg = Config()
    cfg.llm.provider = "codex_cli"
    cfg.llm.codex_cli.binary = str(script)
    monkeypatch.setenv("CODEX_ACCESS_TOKEN", "sentinel-should-not-reach-the-cli")

    status = check_backend(cfg)

    assert status.detail == "Logged in using ChatGPT"
    assert status.authenticated


def test_claude_cli_readiness_still_follows_its_login_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`claude` has no status command; its probe is the login record, unchanged."""
    fake = tmp_path / "claude"
    fake.write_text('#!/bin/sh\necho "2.1.332 (Claude Code)"\n', encoding="utf-8")
    fake.chmod(0o755)
    cfg = Config()
    cfg.llm.provider = "claude_cli"
    cfg.llm.claude_cli.binary = str(fake)

    monkeypatch.setattr("co_scientist.llm.provider._claude_signed_in", lambda: True)
    signed_in = check_backend(cfg)
    monkeypatch.setattr("co_scientist.llm.provider._claude_signed_in", lambda: False)
    signed_out = check_backend(cfg)

    assert signed_in.ok
    assert signed_in.version == "2.1.332 (Claude Code)"
    # The record is the same for a Console login, which bills per token, so the
    # detail must not claim a subscription it did not check.
    assert "subscription" not in signed_in.detail
    assert not signed_out.ok


@pytest.mark.parametrize("version,ready", [
    ("2.1.332 (Claude Code)", True),
    ("2.1.323 (Claude Code)", True),
    ("2.1.322 (Claude Code)", False),
    ("1.0.128 (Claude Code)", False),
    ("a build that names no version", True),
])
def test_claude_cli_needs_a_release_the_isolation_flags_are_checked_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, ready: bool
) -> None:
    """Every call passes `--setting-sources` and `--no-session-persistence`. Before 2.1.101 the
    first also made Claude Code delete old conversation history, so `doctor` and the run gate
    refuse an older release up front instead of the first call finding out."""
    fake = tmp_path / "claude"
    fake.write_text(f'#!/bin/sh\necho "{version}"\n', encoding="utf-8")
    fake.chmod(0o755)
    cfg = Config()
    cfg.llm.provider = "claude_cli"
    cfg.llm.claude_cli.binary = str(fake)
    monkeypatch.setattr("co_scientist.llm.provider._claude_signed_in", lambda: True)

    status = check_backend(cfg)

    assert status.ok is ready
    assert status.authenticated                    # signed in either way: the release is the problem
    if not ready:
        assert "2.1.323" in status.detail and "update" in status.detail
