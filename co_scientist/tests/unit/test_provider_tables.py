"""The provider tables must agree with each other.

What a provider needs is declared in several places: `API_PROVIDERS` and
`OPENAI_COMPAT_PRESETS` in llm/provider.py, `_PROVIDER_ENV_VARS` and the
`Secrets` fields in config.py, and `_EXPECTS_VENDOR_PREFIX`. Adding a preset
touches all of them. Missing one fails late and quietly: a key in `.env` that is
never read, or a provider `doctor` reports as unusable. These tests fail the
moment the tables disagree, so the next preset cannot forget one.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from co_scientist.config import (
    _PROVIDER_ENV_VARS,
    Config,
    Secrets,
    has_llm_key,
    provider_key_env,
)
from co_scientist.llm.openai_client import OpenAIClient
from co_scientist.llm.provider import (
    _EXPECTS_VENDOR_PREFIX,
    API_PROVIDERS,
    KNOWN_PROVIDERS,
    OPENAI_COMPAT_PRESETS,
    get_provider,
)

PRESETS = sorted(OPENAI_COMPAT_PRESETS)
KEYED_PRESETS = [n for n in PRESETS if _PROVIDER_ENV_VARS.get(n)]


def _blank_cfg(provider: str, monkeypatch: pytest.MonkeyPatch) -> Config:
    """A config with no key anywhere, whatever the developer's shell holds."""
    cfg = Config()
    cfg.llm.provider = provider
    for name in Secrets.model_fields:
        monkeypatch.delenv(name, raising=False)
        setattr(cfg.secrets, name, "")
    return cfg


def test_every_known_provider_has_a_key_entry_and_a_prefix_rule() -> None:
    assert set(_PROVIDER_ENV_VARS) == set(KNOWN_PROVIDERS)
    assert set(_EXPECTS_VENDOR_PREFIX) == set(KNOWN_PROVIDERS)


@pytest.mark.parametrize("name", PRESETS)
def test_a_preset_is_an_api_provider_with_a_declared_secret(name: str) -> None:
    preset = OPENAI_COMPAT_PRESETS[name]
    key_env = str(preset["api_key_env"])

    assert name in API_PROVIDERS
    # `.env` is only read into declared Secrets fields.
    assert key_env in Secrets.model_fields
    # Keyless presets (a local Ollama) opt out in _PROVIDER_ENV_VARS; every
    # other preset must name the same variable in both tables.
    assert _PROVIDER_ENV_VARS.get(name, "<missing>") in ("", key_env)
    assert str(preset["base_url"]).startswith(("https://", "http://localhost"))


@pytest.mark.parametrize("name", KEYED_PRESETS)
def test_a_presets_own_key_is_what_unlocks_it(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    key_env = str(OPENAI_COMPAT_PRESETS[name]["api_key_env"])
    cfg = _blank_cfg(name, monkeypatch)

    assert provider_key_env(cfg) == key_env
    assert not has_llm_key(cfg)

    setattr(cfg.secrets, key_env, "fake-key")
    assert has_llm_key(cfg)


@pytest.mark.parametrize("name", KEYED_PRESETS)
def test_a_preset_sends_its_key_to_its_own_endpoint(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    preset = OPENAI_COMPAT_PRESETS[name]
    cfg = _blank_cfg(name, monkeypatch)
    setattr(cfg.secrets, str(preset["api_key_env"]), "fake-key")

    with patch("openai.AsyncOpenAI") as sdk:
        provider = get_provider(cfg, db=MagicMock(), budget=MagicMock())

    assert isinstance(provider, OpenAIClient)
    assert provider._provider_name == name
    assert sdk.call_args.kwargs["base_url"] == preset["base_url"]
    assert sdk.call_args.kwargs["api_key"] == "fake-key"
