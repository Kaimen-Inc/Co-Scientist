"""LLMProvider — the interface every backend implements, and its factory.

Three families of backend serve the same six agents. Each takes a normalized
`AgentCallSpec` and returns an `LLMResponse` whose `.raw` is
Anthropic-Message-shaped (`.content` blocks, `.stop_reason`, `.usage`) — see
`llm/types.py` for why that shape is the contract.

**Metered API, Anthropic** (`anthropic`) — passes through to
`anthropic.AsyncAnthropic.messages.create`. The only backend with prompt-cache
breakpoints.

**Metered API, OpenAI-shaped** (`openai`, `openai_compatible`, and the named
presets `atlas` / `openrouter` / `gemini` / `google` / `groq` / `together` /
`mistral` / `ollama`) — translates to `openai.chat.completions.create` against the
appropriate base_url.

**Subscription CLI** (`claude_cli`, `codex_cli`) — drives a locally installed
agent harness (`claude -p`, `codex exec`) over its own OAuth login. No API key
is involved, and any that are present in the environment are stripped from the
subprocess so a call can never silently fall back to metered billing. These
run their own agentic loop, so they set `runs_own_loop` and `tool_loop.py`
reads their captured tool use rather than driving turns.

Provider-specific features:
- cache_control: honored only on Anthropic. Stripped before sending elsewhere;
  advisory under the CLI backends, whose harness manages its own cache.
- thinking / extended reasoning: the `[thinking]` budgets are token counts.
  Anthropic models older than 4.6 take one as `budget_tokens`; newer ones get
  adaptive thinking at the effort tier the budget maps to, and `max_tokens` is
  raised to make room. OpenAI reasoning models get `reasoning_effort`; the named
  Gemini provider accepts optional semantic levels under `[llm.gemini]`; the CLI
  backends map the budget onto `--effort` tiers.
- provider-owned tool-call fields: retained as opaque metadata by the
  OpenAI-compatible adapter; only provider-documented request fields are
  replayed (currently Gemini's thought-signature envelope).
- batch API: none. Every match runs synchronously, on every provider.

Users select a backend in `[llm] provider = "..."` and per-agent models in
`[models]`. Model strings are passed verbatim to the configured backend, so
they are vendor model ids for the API providers and whatever the CLI's
`--model` accepts for the CLI backends (Claude Code takes both aliases like
`"opus"` and full ids like `"claude-sonnet-4-6"`).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

from ..config import DEFAULT_PROVIDER, has_llm_key, provider_key_env
from .types import AgentCallSpec, CallContext, LLMResponse


@runtime_checkable
class LLMProvider(Protocol):
    """Common interface every backend implements."""

    async def call(
        self,
        spec: AgentCallSpec,
        ctx: CallContext,
        *,
        est_input_tokens: int | None = None,
    ) -> LLMResponse:
        ...


# Backends that drive a local agent CLI on a subscription login.
CLI_BACKENDS = frozenset({"claude_cli", "codex_cli"})

# Backends that call a metered HTTP API with a key.
API_PROVIDERS = frozenset({
    "anthropic",
    "openai",
    "openai_compatible",
    "atlas",          # convenience preset
    "openrouter",
    "gemini",
    "google",         # alias for "gemini"
    "groq",           # convenience preset
    "together",       # convenience preset
    "mistral",        # convenience preset
    "ollama",         # convenience preset
})

# Everything accepted in `[llm] provider`.
KNOWN_PROVIDERS = API_PROVIDERS | CLI_BACKENDS


class BackendUnavailable(RuntimeError):
    """The configured backend cannot be used (missing CLI, missing key)."""


# Built-in presets for OpenAI-compatible endpoints. `api_key_env` is the
# environment variable / cfg.secrets attribute we look up for that vendor;
# `default_headers` are extra HTTP headers passed to AsyncOpenAI for that
# vendor's accounting / attribution conventions.
OPENAI_COMPAT_PRESETS: dict[str, dict[str, str | dict[str, str] | None]] = {
    "atlas": {
        "base_url": "https://api.atlascloud.ai/v1",
        "api_key_env": "ATLASCLOUD_API_KEY",
        "default_headers_factory": None,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        # OpenRouter recommends Referer + X-Title for attribution.
        # Override via [llm.openrouter] referer = "..." / title = "...".
        "default_headers_factory": "_openrouter_headers",
    },
    "gemini": {
        # Google's Gemini OpenAI-compat endpoint. Speaks chat.completions,
        # accepts tools/function calling, and tracks the same usage shape.
        # Model ids look like "gemini-3-flash", "gemini-2.5-pro".
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "default_headers_factory": None,
    },
    "google": {  # alias for gemini
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "default_headers_factory": None,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_headers_factory": None,
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "api_key_env": "TOGETHER_API_KEY",
        "default_headers_factory": None,
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "default_headers_factory": None,
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "OLLAMA_API_KEY",   # usually unset; allow blank
        "default_headers_factory": None,
    },
}


def _openrouter_headers(cfg) -> dict[str, str]:
    """Build OpenRouter attribution headers from `[llm.openrouter]` config."""
    h: dict[str, str] = {}
    or_cfg = getattr(cfg.llm, "openrouter", None)
    if or_cfg is None:
        return h
    referer = getattr(or_cfg, "referer", "") or ""
    title = getattr(or_cfg, "title", "") or ""
    if referer:
        h["HTTP-Referer"] = referer
    if title:
        h["X-Title"] = title
    return h


def _origin(url: str) -> str:
    """scheme://host[:port] of `url`: enough to say where requests go, with none of
    the credentials, path or query a URL can carry."""
    parts = urlsplit(url)
    host = parts.hostname or "?"
    if ":" in host:  # an IPv6 literal
        host = f"[{host}]"
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:  # not a number
        port = ""
    return f"{parts.scheme}://{host}{port}"


def get_provider(
    cfg,
    *,
    db,
    budget,
    retry_policy=None,
) -> LLMProvider:
    """Construct the backend configured in `cfg.llm.provider`.

    Selection is case-insensitive. A blank value selects `DEFAULT_PROVIDER`
    (currently `openrouter`, see config.py); an unknown value falls back to the
    same provider with a warning. It does not fall back to `anthropic`.
    """
    from ..logging import get_logger

    log = get_logger("llm.provider")

    name = (getattr(cfg.llm, "provider", DEFAULT_PROVIDER) or DEFAULT_PROVIDER).strip().lower()
    if name not in KNOWN_PROVIDERS:
        log.warning("unknown_llm_provider", configured=name, fallback=DEFAULT_PROVIDER)
        name = DEFAULT_PROVIDER

    # Subscription CLI backends. Imported lazily so an API-only install never
    # pays for the subprocess machinery, and vice versa.
    if name == "claude_cli":
        from .cli_backend.claude_code import ClaudeCliProvider

        return ClaudeCliProvider(cfg, db=db, budget=budget, retry_policy=retry_policy)

    if name == "codex_cli":
        from .cli_backend.codex import CodexCliProvider

        return CodexCliProvider(cfg, db=db, budget=budget, retry_policy=retry_policy)

    if name == "anthropic":
        from .anthropic_client import AnthropicClient

        return AnthropicClient(cfg, db=db, budget=budget, retry_policy=retry_policy)

    if name in ("openai", "openai_compatible"):
        from .openai_client import OpenAIClient

        return OpenAIClient(
            cfg, db=db, budget=budget, retry_policy=retry_policy,
            compat_mode=(name == "openai_compatible"),
            provider_name=name,
        )

    # Named OpenAI-compat preset (openrouter, gemini, groq, together, ...).
    preset = OPENAI_COMPAT_PRESETS.get(name)
    if preset is not None:
        from .openai_client import OpenAIClient

        # Headers come from a named factory so we can keep the table JSON-ish.
        headers_factory = preset.get("default_headers_factory")
        default_headers: dict[str, str] = {}
        if headers_factory == "_openrouter_headers":
            default_headers = _openrouter_headers(cfg)

        # `[llm.openai] base_url` overrides a preset's endpoint (a private mirror),
        # and the preset's own key goes there. A leftover one from another provider
        # would send this vendor's key to a server the user forgot about, so say so.
        override = getattr(cfg.llm.openai, "base_url", None)
        if (
            override
            and override.rstrip("/") != str(preset["base_url"]).rstrip("/")
            and provider_key_env(cfg)
            and has_llm_key(cfg)      # a key that is set: with none, nothing is sent
        ):
            log.warning(
                "preset_endpoint_overridden",
                provider=name,
                key_env=preset["api_key_env"],
                sent_to=_origin(override),
            )

        return OpenAIClient(
            cfg,
            db=db, budget=budget, retry_policy=retry_policy,
            compat_mode=True,
            provider_name=name,
            preset_base_url=preset["base_url"],   # type: ignore[arg-type]
            preset_api_key_env=preset["api_key_env"],  # type: ignore[arg-type]
            default_headers=default_headers,
        )

    # Unreachable
    raise ValueError(f"unsupported LLM provider {name!r}")


# --------------------------------------------------------------------------- #
# preflight


@dataclass
class BackendStatus:
    """What `co-scientist doctor` and `init` report."""

    backend: str
    binary: str
    binary_path: str | None
    version: str | None
    authenticated: bool
    detail: str
    supported: bool = True
    """False for a CLI release this backend cannot drive (see `claude_code.MIN_VERSION`)."""

    @property
    def ok(self) -> bool:
        return (
            self.supported
            and self.authenticated
            and (self.binary_path is not None or not self.binary)
        )


def check_backend(cfg) -> BackendStatus:
    """Verify the configured backend is usable before a run starts.

    Deliberately cheap: for a CLI backend it probes `--version` and the login
    state, never a model call, so `doctor` costs nothing against the
    subscription. For an API provider it checks that a key is resolvable — the
    only preflight possible without spending money.
    """
    name = (getattr(cfg.llm, "provider", DEFAULT_PROVIDER) or DEFAULT_PROVIDER).strip().lower()
    if name not in KNOWN_PROVIDERS:
        name = DEFAULT_PROVIDER
    if name in API_PROVIDERS:
        return _check_api_provider(cfg, name)
    return _check_cli_backend(cfg, name)


def _check_api_provider(cfg, name: str) -> BackendStatus:
    """An API provider is ready when its own key resolves.

    `openai_compatible` is ready with a key or with an endpoint of its own.
    Which variable a key is read from lives in `config.provider_key_env`, and what
    makes a provider ready in `config.has_llm_key`; this only reports them.
    `OpenAIClient` reads the same variable (a test keeps the two tables equal, and
    another that doctor and the client agree on what would work).
    """
    env_var = provider_key_env(cfg)
    authenticated = has_llm_key(cfg)
    key_set = bool(env_var and (getattr(cfg.secrets, env_var, "") or os.environ.get(env_var)))
    if not env_var:
        detail = "local endpoint, no key required"
    elif name == "openai_compatible" and not authenticated:
        detail = (
            "no endpoint: set [llm.openai] base_url (or OPENAI_BASE_URL) to the server to use; "
            'provider = "openai" is for OpenAI itself.'
        )
    elif key_set:
        detail = f"key resolved for {env_var}"
    elif authenticated:   # openai_compatible with an endpoint: a key is optional
        detail = f"no key set; none is needed unless the server asks for one ({env_var})."
    else:
        detail = f"no API key: set {env_var}."

    return BackendStatus(
        backend=name, binary="", binary_path=None, version=None,
        authenticated=authenticated, detail=detail,
    )


def _check_cli_backend(cfg, name: str) -> BackendStatus:
    """A CLI backend is ready when its binary is on PATH and signed in."""
    import subprocess

    if name == "codex_cli":
        binary = cfg.llm.codex_cli.binary
        auth_cmd = [binary, "login", "status"]
    else:
        name = "claude_cli"
        binary = cfg.llm.claude_cli.binary
        auth_cmd = None

    path = shutil.which(binary)
    if path is None:
        return BackendStatus(
            backend=name, binary=binary, binary_path=None, version=None,
            authenticated=False,
            detail=f"{binary!r} not found on PATH — install it and sign in.",
        )

    version = _probe(subprocess, [path, "--version"])[1] or None
    supported = True

    if auth_cmd is not None:
        code, status_text = _probe(subprocess, [path, *auth_cmd[1:]])
        authenticated, detail = _codex_login(code, status_text)
    else:
        from .cli_backend.claude_code import MIN_VERSION, is_too_old

        if is_too_old(version):
            supported = False
            # Not asked who is signed in: a release this old may not know `auth status`, and a
            # subcommand it does not know can be taken for a prompt.
            authenticated = _claude_signed_in()
            detail = (
                f"Claude Code is too old ({version}): update to {'.'.join(map(str, MIN_VERSION))} "
                "or newer. Calls keep your own hooks, MCP servers and CLAUDE.md out of them, "
                "which needs flags that older releases do not all handle."
            )
        else:
            authenticated, detail = _claude_login(path)

    return BackendStatus(
        backend=name, binary=binary, binary_path=path, version=version,
        authenticated=authenticated, detail=detail, supported=supported,
    )


# Whether a backend's model ids are vendor-prefixed ("anthropic/claude-opus-4-7"
# vs "claude-opus-4-7"). `None` means the backend has no convention we can check
# — `openai_compatible` points wherever `[llm.openai] base_url` says.
#
# This is the one cross-cutting misconfiguration the layered config invites:
# `[models]` is deep-merged, so switching `[llm] provider` without replacing
# every key leaves ids from the previous family in place. Nothing notices until
# the first real model call, which 404s after a session has already started.
_EXPECTS_VENDOR_PREFIX: dict[str, bool | None] = {
    "atlas": True,
    "openrouter": True,
    "together": True,           # e.g. "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    "openai_compatible": None,
    "anthropic": False,
    "openai": False,
    "gemini": False,
    "google": False,
    "groq": False,
    "mistral": False,
    "ollama": False,
    "claude_cli": False,
    "codex_cli": False,
}


def check_models(cfg) -> list[str]:
    """Flag `[models]` entries that look like another provider's ids.

    Returns one message per offending entry, empty when everything matches (or
    when the backend has no naming convention to check against). A heuristic, so
    callers should warn rather than refuse to run.
    """
    name = (getattr(cfg.llm, "provider", DEFAULT_PROVIDER) or DEFAULT_PROVIDER).strip().lower()
    if name not in KNOWN_PROVIDERS:
        name = DEFAULT_PROVIDER
    expects_prefix = _EXPECTS_VENDOR_PREFIX.get(name)
    if expects_prefix is None:
        return []

    problems: list[str] = []
    for field, model in vars(cfg.models).items():
        if not isinstance(model, str) or not model:
            continue
        has_prefix = "/" in model
        if has_prefix and not expects_prefix:
            problems.append(
                f"models.{field} = {model!r} is vendor-prefixed, which "
                f"{name!r} does not accept — drop the prefix"
            )
        elif not has_prefix and expects_prefix:
            problems.append(
                f"models.{field} = {model!r} has no vendor prefix, which "
                f"{name!r} requires — e.g. 'anthropic/{model}'"
            )
    return problems


# What `claude auth status` calls the login of a Claude subscription and the long-lived token
# `claude setup-token` makes from one. The other kinds (`api_key`, `api_key_helper`,
# `third_party`) bill per token.
_SUBSCRIPTION_LOGINS = frozenset({"claude.ai", "oauth_token"})

_LOGIN_UNCHECKED = "Claude Code login found (account type not checked; a Console login bills per token)"
_NOT_SIGNED_IN = (
    "not signed in: a call would find no login (`claude --setting-sources project auth status` "
    "says so). An apiKeyHelper or API key in your own settings does not count, because a call "
    "does not load them. Run `claude` once and complete the login; over ssh or in cron, a locked "
    "macOS keychain reads as signed out too."
)
_NOT_SIGNED_IN_FILES = "not signed in: run `claude` once and complete the login."


def _claude_login(path: str) -> tuple[bool, str]:
    """Ask `claude auth status` whether a call would find a login: (signed in, detail).

    The CLI answers for itself. That is not what `~/.claude.json` says: when the macOS keychain is
    out of reach (an ssh session, cron, a launchd job) the file still names the account while every
    call stops at "Not logged in", so `doctor` passed and `run` started a session that failed on
    its first call. The question is put the way a call puts it: under the same scrubbed environment,
    with `--setting-sources project` and from an empty directory. A call loads no `apiKeyHelper` or
    `env` from the settings in your home directory or in the project it was started from, and the
    plain command counts them, so it called a login that no call could use a good one.
    A signed-out CLI says `loggedIn: false` (and exits 1); `authMethod` names the kind of login.
    It makes no model call.

    Only the CLI saying so refuses a login. An answer that is missing or not understood falls back
    on the login files, because a wrong refusal stops every run and a wrong pass only moves the
    failure to the first call.
    """
    import json
    import subprocess
    import tempfile

    # The path may be relative to this directory, and the question is asked from another one.
    argv = [os.path.abspath(path), "--setting-sources", "project", "auth", "status"]
    try:
        with tempfile.TemporaryDirectory(prefix="cosci-auth-") as empty:
            code, text = _probe(subprocess, argv, cwd=empty)
    except OSError:                         # nowhere to ask from
        code, text = None, ""
    try:
        status = json.loads(text)
    except ValueError:
        status = None
    if not isinstance(status, dict):
        status = {}
    if status.get("loggedIn") is False:
        return False, _NOT_SIGNED_IN
    if code != 0:
        # It did not run, or failed without saying why: the login files are the next best evidence.
        return (True, _LOGIN_UNCHECKED) if _claude_signed_in() else (False, _NOT_SIGNED_IN_FILES)
    method = status.get("authMethod")
    if not isinstance(method, str) or not method:
        return True, _LOGIN_UNCHECKED
    if method in _SUBSCRIPTION_LOGINS:
        return True, f"Claude Code login found ({method}, a subscription login)"
    return True, (
        f"Claude Code login found ({method}), which bills per token: "
        "claude_cli is meant for a subscription login"
    )


def _claude_signed_in() -> bool:
    """The login files, for when `claude auth status` cannot answer: True if one names an account.

    Where Claude Code keeps the OAuth token is platform-dependent: the macOS keychain, or a
    credentials file elsewhere. `~/.claude.json` carries an `oauthAccount` record on every platform
    once login completes, and the file check covers installs that store credentials on disk.
    Neither says that the CLI can read the token now, which is why this is the fallback.
    """
    import json
    from pathlib import Path

    config = Path.home() / ".claude.json"
    if config.exists():
        try:
            if json.loads(config.read_text(encoding="utf-8")).get("oauthAccount"):
                return True
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    return (Path.home() / ".claude" / ".credentials.json").exists()


def _codex_login(code: int | None, status_text: str) -> tuple[bool, str]:
    """Judge `codex login status`: (signed in on a ChatGPT subscription, detail).

    Signed out, the command prints "Not logged in" and exits 1, which a plain
    substring test for "logged in" accepts. Every signed-in state prints
    "Logged in using <credential>", including API keys, access tokens and
    Bedrock logins that bill per token. codex_cli is the subscription backend
    and must never run on those, so only a ChatGPT login passes.
    """
    text = status_text.lower()
    signed_in = code == 0 and text.startswith("logged in")
    if signed_in and not text.startswith("logged in using chatgpt"):
        return False, (
            f"{status_text}. codex_cli runs on a ChatGPT subscription, not metered "
            "credentials: run `codex login` and sign in with ChatGPT."
        )
    return signed_in, status_text or "no auth status reported"


def _probe(
    subprocess_mod, argv: list[str], *, cwd: str | None = None
) -> tuple[int | None, str]:
    """Run a status command: (exit code, output), or (None, "") if it cannot run.

    It gets the same scrubbed environment as a real call. `codex login status`
    reports an exported CODEX_ACCESS_TOKEN in place of the stored login, but a
    call never sees that variable, so the unscrubbed answer would describe a
    credential the backend does not use. It reads no terminal: a command that
    stopped to ask something would hold `doctor` until the timeout.
    """
    from .cli_backend.base import sanitized_env

    try:
        out = subprocess_mod.run(
            argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=20, check=False, env=sanitized_env(), cwd=cwd, stdin=subprocess_mod.DEVNULL,
        )
    except (OSError, ValueError, subprocess_mod.SubprocessError):
        return None, ""
    return out.returncode, (out.stdout or out.stderr or "").strip()
