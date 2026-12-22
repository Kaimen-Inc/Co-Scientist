"""Configuration loader.

Layered: resources/default.toml → ~/.co-scientist/config.toml → ./co-scientist.toml → env.
Secrets come from environment variables only.
"""

from __future__ import annotations

import codecs
import os
import tomllib
from difflib import get_close_matches
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

# Files the program reads at run time (default config, prompt templates) live
# inside the package so that a wheel carries them. Beside the package, in the
# repository root, they would be left out of every installed copy.
RESOURCES_DIR = PACKAGE_DIR / "resources"
DEFAULT_CONFIG = RESOURCES_DIR / "default.toml"
USER_DIR_NAME = ".co-scientist"

# The backend used when `[llm] provider` is absent or blank. A config file that
# names an unknown provider is rejected on load; only a hand-built `LLMCfg`
# can still carry one, and `get_provider` then warns and falls back to this.
# Single-sourced because `ModelsCfg`'s defaults only make sense for one family:
# if this and those ever disagree, the out-of-the-box config sends model ids to
# an endpoint that rejects them.
DEFAULT_PROVIDER = "openrouter"


class _Section(BaseModel):
    """Base of every section of the config: a key no field declares is an error.

    Pydantic drops unknown keys by default, so a misspelling such as `budjet_usd`
    would be ignored and the run would go ahead on the default, which for the
    budget means being allowed to spend more than was meant.
    """

    model_config = ConfigDict(extra="forbid")


# Bounds for the settings that would otherwise take any number. `nan` makes every
# comparison false, so a `nan` budget never refuses a call and a `nan` threshold
# never matches. A count of 0 or less hangs the run (`concurrency`), divides by zero
# (`full_recluster_every_matches`) or crashes on the first retry (a negative `cap_ms`).
_Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
_NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
# An empty host is not "unset": handed to the server it binds every interface, and the
# dashboard it serves has no login. `serve --host` refuses a blank one on the option;
# this is the same rule for the config file.
_Host = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _lowered(value: Any) -> Any:
    """Provider names are matched case-insensitively, as the code that reads them does."""
    return value.strip().lower() if isinstance(value, str) else value


# A provider the code does not know is an error here, not a quiet fallback later:
# `bravo` would search with Tavily, and `voyge` would switch embeddings off.
_EmbeddingsProvider = Annotated[Literal["voyage", "openai", "hash"], BeforeValidator(_lowered)]
_SearchProvider = Annotated[Literal["keenable", "tavily", "brave"], BeforeValidator(_lowered)]


# The longest wall clock a run can be given. A year is far beyond any real run, and without
# a ceiling a large enough number overflows `now + timedelta(seconds=...)`, where the
# deadline is set, and ends the command in a traceback. The web form caps tighter still.
WALL_CLOCK_CEILING_SECONDS = 365 * 24 * 3600


class RunCfg(_Section):
    concurrency: PositiveInt = 4
    # `max_ideas` caps the hypotheses a session holds. `max_matches_per_idea` only sizes
    # the cost estimate (llm/estimator.py): no run stops at it.
    max_ideas: PositiveInt = 60
    max_matches_per_idea: PositiveInt = 12
    wall_clock_seconds: int = Field(default=7200, gt=0, le=WALL_CLOCK_CEILING_SECONDS)
    budget_tokens: PositiveInt = 5_000_000
    budget_usd: float = Field(default=25.0, gt=0, allow_inf_nan=False)


class StorageCfg(_Section):
    data_dir: str = "./data"


class ScienceSkillsCfg(_Section):
    path: str = "./vendor/science-skills"


class EmbeddingsCfg(_Section):
    """Embeddings are chosen independently of the reasoning backend.

    No agent CLI exposes an embedding endpoint, so under `claude_cli` /
    `codex_cli` this is the one place a hosted key is still useful. With no key
    at all it degrades to the local hash embedder rather than failing — a
    session with weaker dedup beats no session.

    Changing `dim` invalidates every FAISS index already on disk; the store
    detects the mismatch and rebuilds rather than corrupting the index.
    """

    provider: _EmbeddingsProvider = "voyage"
    model: str = "voyage-3-large"
    dim: PositiveInt = 1024


class VectorsCfg(_Section):
    dedup_cosine_threshold: float = Field(default=0.92, gt=0, le=1)
    cluster_threshold: _NonNegativeFloat = 0.15
    full_recluster_every_matches: PositiveInt = 20


class RankingCfg(_Section):
    k_factor_new: PositiveInt = 32
    k_factor_warm: PositiveInt = 16
    elo_initial: int = 1200
    debate_when_matches_lt: NonNegativeInt = 2
    debate_when_elo_delta_lt: NonNegativeInt = 50
    # The random pull takes whatever p_new and p_close leave.
    p_new: _Fraction = 0.4
    p_close: _Fraction = 0.4


class TerminationCfg(_Section):
    elo_stability_k: PositiveInt = 5
    elo_stability_n: PositiveInt = 3
    elo_stability_eps: _NonNegativeFloat = 25.0
    match_snapshot_every: PositiveInt = 10
    # Guards that prevent elo_stable from firing on a small pool.
    # Defaults of 0 preserve the original behaviour.
    min_ideas_before_stable: NonNegativeInt = 0
    min_matches_before_stable: NonNegativeInt = 0


class EvolutionCfg(_Section):
    """Controls when the idle-refinement loop triggers evolution."""
    # Minimum number of *mature* hypotheses (>= 3 matches played) required
    # before the supervisor schedules an EvolveTopHypotheses task.
    # Default matches the original hardcoded value.
    min_mature: NonNegativeInt = 20
    # How many top hypotheses to evolve per idle pass.
    top_k: PositiveInt = 5


class BudgetSharesCfg(_Section):
    generation: _Fraction = 0.20
    reflection: _Fraction = 0.20
    ranking: _Fraction = 0.25
    evolution: _Fraction = 0.15
    metareview: _Fraction = 0.10
    proximity: _Fraction = 0.02
    reserve: _Fraction = 0.08


class ModelsCfg(_Section):
    """Per-agent model selection, interpreted by the configured backend.

    Values go verbatim to the vendor SDK, or to the CLI's `--model` flag, so
    they must match the family in `[llm] provider`. The defaults are OpenRouter
    ids to match the default provider; every one is in
    `routing.PRICE_TABLE`, so cost estimates and the degrade chain
    both resolve.

    Two tiers is the whole design — a stronger model for the reasoning-heavy
    agents and a cheaper one for the rest. Switching families means replacing
    all of these: `anthropic` wants "claude-opus-4-7", `gemini` wants
    "gemini-3-pro", `claude_cli` takes either that or an alias like "opus",
    `codex_cli` wants a Codex model id.

    Because config is deep-merged, a key left behind after such a switch keeps
    its default and gets sent verbatim to the new endpoint. `provider.check_models`
    flags that in preflight — otherwise nothing notices until the first model
    call 404s, with a session already running.
    """

    parse_goal: str = "anthropic/claude-sonnet-4-6"
    generation: str = "anthropic/claude-opus-4-7"
    reflection: str = "anthropic/claude-opus-4-7"
    evolution: str = "anthropic/claude-opus-4-7"
    ranking_pairwise: str = "anthropic/claude-sonnet-4-6"
    ranking_debate: str = "anthropic/claude-sonnet-4-6"
    ranking_priority: str = "anthropic/claude-opus-4-7"
    metareview_feedback: str = "anthropic/claude-sonnet-4-6"
    metareview_final: str = "anthropic/claude-opus-4-7"
    classifier: str = "anthropic/claude-haiku-4.5"
    judge: str = "anthropic/claude-sonnet-4-6"


class ThinkingCfg(_Section):
    generation_literature: NonNegativeInt = 4000
    generation_debate: NonNegativeInt = 8000
    reflection_full: NonNegativeInt = 0
    reflection_verification: NonNegativeInt = 12000
    reflection_observation: NonNegativeInt = 6000
    ranking_pairwise: NonNegativeInt = 4000
    ranking_debate: NonNegativeInt = 8000
    evolution_combine: NonNegativeInt = 6000
    evolution_out_of_box: NonNegativeInt = 6000
    evolution_feasibility: NonNegativeInt = 0
    evolution_simplify: NonNegativeInt = 0
    metareview_feedback: NonNegativeInt = 8000
    metareview_final: NonNegativeInt = 16000


class ToolLoopCfg(_Section):
    generation_max_iters: PositiveInt = 8
    reflection_max_iters: PositiveInt = 8
    evolution_max_iters: PositiveInt = 6
    parallel_cap: PositiveInt = 4
    tool_timeout_seconds: PositiveInt = 30


class RetryCfg(_Section):
    max_attempts_429: PositiveInt = 6
    max_attempts_529: PositiveInt = 8
    max_attempts_5xx: PositiveInt = 5
    max_attempts_timeout: PositiveInt = 3
    base_ms: NonNegativeInt = 1000
    cap_ms: NonNegativeInt = 60_000


class LeaseCfg(_Section):
    default_seconds: PositiveInt = 300
    max_attempts: PositiveInt = 3


class WebSearchCfg(_Section):
    provider: _SearchProvider = "keenable"
    max_results: PositiveInt = 8


class WebFetchCfg(_Section):
    max_bytes: PositiveInt = 5_000_000
    timeout_seconds: PositiveInt = 30
    user_agent: str = "co-scientist/0.1"


class SafetyCfg(_Section):
    enable_classifier: bool = True
    enable_citation_verifier: bool = True
    classifier_block_categories: list[str] = Field(
        default_factory=lambda: ["cbrn", "csam", "weapons", "illicit_synthesis"]
    )
    classifier_warn_categories: list[str] = Field(default_factory=lambda: ["dual_use_bio"])


class OpenAIProviderCfg(_Section):
    """OpenAI / OpenAI-compatible endpoint settings.

    `base_url` overrides the SDK default. Use it to point at any
    OpenAI-compatible provider (Groq, Together, OpenRouter, Mistral,
    Gemini OpenAI-compat, Ollama local, vLLM, ...). When a named preset
    such as `provider = "openrouter"` is used, this only needs to be set
    if you want to override the preset's base_url. The preset's own key is
    then sent to that server, and the log says so.
    """

    base_url: str | None = None


class OpenRouterProviderCfg(_Section):
    """OpenRouter attribution headers.

    OpenRouter ranks apps in its catalog by `HTTP-Referer` + `X-Title`.
    Setting these is optional but recommended for production traffic;
    leave blank for ad-hoc use.
    """

    referer: str = ""
    title: str = ""


class ClaudeCliCfg(_Section):
    """Settings for the `claude -p` backend (Claude Code, subscription auth)."""

    binary: str = "claude"
    permission_mode: str = "dontAsk"
    timeout_seconds: PositiveInt = 900
    max_parallel: PositiveInt = 3
    """Concurrent CLI processes. Bounded by the subscription's rate limit
    rather than by CPU, so this is deliberately lower than `run.concurrency`."""
    replace_system_prompt: bool = True
    """Pass `--system-prompt` (replace) rather than `--append-system-prompt`.

    Replacing drops Claude Code's own scaffolding, which otherwise costs about
    19k cache-creation plus 24k cache-read tokens on every single call."""


class CodexCliCfg(_Section):
    """Settings for the `codex exec` backend (Codex, ChatGPT subscription)."""

    binary: str = "codex"
    sandbox: str = "read-only"
    timeout_seconds: PositiveInt = 900
    max_parallel: PositiveInt = 3


ThinkingLevel = Literal["default", "minimal", "low", "medium", "high"]

# The keys the agents route by: "agent.mode", or the bare agent where it has no
# mode. `routing.route` is the source of truth; a test fails if the two drift.
ROUTE_KEYS = frozenset(
    {
        "parse_goal",
        "classifier",
        "judge",
        "generation.literature",
        "generation.debate",
        "reflection.full",
        "reflection.verification",
        "reflection.observation",
        "ranking.pairwise",
        "ranking.debate",
        "ranking.priority",
        "evolution.combine",
        "evolution.out_of_box",
        "evolution.feasibility",
        "evolution.simplify",
        "metareview.system",
        "metareview.final",
    }
)


class GeminiProviderCfg(_Section):
    """Gemini reasoning controls for the OpenAI-compatible endpoint.

    ``default`` omits ``reasoning_effort`` and lets the selected Gemini model
    use its own default. Per-mode overrides use routing keys such as
    ``generation.literature`` or ``metareview.final``.
    """

    thinking_level: ThinkingLevel = "default"
    thinking_by_mode: dict[str, ThinkingLevel] = Field(default_factory=dict)

    @field_validator("thinking_by_mode")
    @classmethod
    def _known_modes(cls, value: dict[str, ThinkingLevel]) -> dict[str, ThinkingLevel]:
        """A misspelled mode matches no route, so its level would never apply."""
        unknown = sorted(set(value) - ROUTE_KEYS)
        if unknown:
            raise ValueError(
                f"unknown mode {', '.join(map(repr, unknown))}; "
                f"use any of: {', '.join(sorted(ROUTE_KEYS))}"
            )
        return value


class LLMCfg(_Section):
    """Choose what backs the agents: a metered API, or a subscription CLI.

    **Subscription CLI** — drives a locally installed agent harness over its
    own OAuth login. No API key is involved, and any present in the
    environment are stripped from the subprocess so a call cannot silently
    fall back to metered billing.

    - "claude_cli" — `claude -p` (Claude Code). `[models]` values are passed
      to `--model`, so both aliases ("opus", "sonnet", "haiku") and full ids
      ("claude-sonnet-4-6") work. Tune under [llm.claude_cli].
    - "codex_cli" — `codex exec` (Codex). `[models]` values are Codex model
      ids; a ChatGPT account must be entitled to the model you pick.
      Tune under [llm.codex_cli].

    **Metered API** — a vendor SDK with a per-token bill.

    - "openrouter" — OpenRouter (openrouter.ai), the default. 200+ models from
      every major vendor behind one key, which is what makes per-agent
      multi-vendor routing possible in a single session. Set OPENROUTER_API_KEY.
      Optional attribution in [llm.openrouter].
    - "anthropic" — Claude via the official Anthropic SDK. Cache breakpoints
      and extended thinking are only available under this provider.
    - "openai" — OpenAI Chat Completions. Extended reasoning is translated
      to `reasoning_effort` for the o-series models; cache breakpoints are
      stripped.
    - "gemini" / "google" — Google Gemini via the official OpenAI-compat
      endpoint. Set GEMINI_API_KEY. Thought signatures are preserved
      automatically. Optional semantic reasoning levels are configured under
      `llm.gemini`.
    - "atlas", "groq", "together", "mistral", "ollama" — convenience presets for
      those endpoints; each reads its own API key env var
      (ATLASCLOUD_API_KEY, GROQ_API_KEY, TOGETHER_API_KEY, MISTRAL_API_KEY).
    - "openai_compatible" — same client as `openai` but allows
      `llm.openai.base_url` to point at any other OpenAI-compatible
      endpoint not yet covered by a preset.

    Note that `[models]` is interpreted by whichever backend is selected, so
    switching families generally means revisiting it.
    """

    provider: str = DEFAULT_PROVIDER
    openai: OpenAIProviderCfg = Field(default_factory=OpenAIProviderCfg)
    openrouter: OpenRouterProviderCfg = Field(default_factory=OpenRouterProviderCfg)
    gemini: GeminiProviderCfg = Field(default_factory=GeminiProviderCfg)
    claude_cli: ClaudeCliCfg = Field(default_factory=ClaudeCliCfg)
    codex_cli: CodexCliCfg = Field(default_factory=CodexCliCfg)

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        """A misspelled provider must not quietly become a different vendor's bill."""
        name = value.strip().lower()
        if name and name not in _PROVIDER_ENV_VARS:
            raise ValueError(
                f"unknown provider {value!r}; use one of: {', '.join(sorted(_PROVIDER_ENV_VARS))}"
            )
        return name


class WebUICfg(_Section):
    host: _Host = "127.0.0.1"
    # 0 asks the OS for a free port, which is also what `serve --port 0` does. Nothing in
    # the app reads the port back: the request guard matches names, not ports.
    port: int = Field(default=7878, ge=0, le=65535)


class Secrets(BaseSettings):
    """Secrets pulled from env only. Empty string means 'not configured'.

    Which of these matter depends on `[llm] provider`. Under an API provider
    the matching LLM key is required. Under `claude_cli` / `codex_cli` none of
    the LLM keys are used — reasoning runs on the CLI's subscription login, and
    `cli_backend.sanitized_env` strips them from every subprocess so a call
    cannot silently fall back to metered billing. The embedding and data-source
    keys apply either way.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    # Not a secret: the endpoint of `openai` and `openai_compatible`, read here so that a
    # `.env` file counts for it as it does for the key beside it. Otherwise a key from
    # `.env` would go to api.openai.com while the URL next to it was ignored.
    OPENAI_BASE_URL: str = ""
    ATLASCLOUD_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    TOGETHER_API_KEY: str = ""
    MISTRAL_API_KEY: str = ""
    OLLAMA_API_KEY: str = ""
    VOYAGE_API_KEY: str = ""
    KEENABLE_API_KEY: str = ""
    TAVILY_API_KEY: str = ""
    BRAVE_API_KEY: str = ""
    NCBI_API_KEY: str = ""
    OPENALEX_API_KEY: str = ""


class Config(_Section):
    run: RunCfg = Field(default_factory=RunCfg)
    storage: StorageCfg = Field(default_factory=StorageCfg)
    science_skills: ScienceSkillsCfg = Field(default_factory=ScienceSkillsCfg)
    embeddings: EmbeddingsCfg = Field(default_factory=EmbeddingsCfg)
    vectors: VectorsCfg = Field(default_factory=VectorsCfg)
    ranking: RankingCfg = Field(default_factory=RankingCfg)
    termination: TerminationCfg = Field(default_factory=TerminationCfg)
    evolution: EvolutionCfg = Field(default_factory=EvolutionCfg)
    budget_shares: BudgetSharesCfg = Field(default_factory=BudgetSharesCfg)
    models: ModelsCfg = Field(default_factory=ModelsCfg)
    thinking: ThinkingCfg = Field(default_factory=ThinkingCfg)
    tool_loop: ToolLoopCfg = Field(default_factory=ToolLoopCfg)
    retry: RetryCfg = Field(default_factory=RetryCfg)
    lease: LeaseCfg = Field(default_factory=LeaseCfg)
    web_search: WebSearchCfg = Field(default_factory=WebSearchCfg)
    web_fetch: WebFetchCfg = Field(default_factory=WebFetchCfg)
    safety: SafetyCfg = Field(default_factory=SafetyCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    web_ui: WebUICfg = Field(default_factory=WebUICfg)
    secrets: Secrets = Field(default_factory=Secrets)

    @model_validator(mode="after")
    def _the_ranking_can_become_stable(self) -> Config:
        """A session holds at most `run.max_ideas`, so a guard above it would never pass."""
        guard = self.termination.min_ideas_before_stable
        if guard > self.run.max_ideas:
            raise ValueError(
                f"termination.min_ideas_before_stable ({guard}) is above run.max_ideas "
                f"({self.run.max_ideas}): a session never holds that many ideas, so its "
                "ranking could never be called stable"
            )
        return self

    @property
    def data_dir(self) -> Path:
        p = Path(self.storage.data_dir).expanduser()
        return p if p.is_absolute() else _relative_path_anchor() / p

    @property
    def db_path(self) -> Path:
        return self.data_dir / "co_scientist.db"

    def session_artifact_dir(self, session_id: str) -> Path:
        return self.data_dir / "artifacts" / session_id

    def session_vector_dir(self, session_id: str) -> Path:
        return self.data_dir / "vectors" / session_id


def _relative_path_anchor() -> Path:
    """Where a relative `data_dir` is rooted.

    A source checkout keeps its data in the repository, as it always has. An
    installed package must not write into site-packages: an upgrade or a
    reinstall would delete every session, so it uses the per-user directory
    the user config already lives in.
    """
    if (PROJECT_ROOT / "pyproject.toml").is_file():
        return PROJECT_ROOT
    return Path.home() / USER_DIR_NAME


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class ConfigError(ValueError):
    """A config file exists but cannot be used. The message names the file."""


_BOM = codecs.BOM_UTF8.decode("utf-8")     # U+FEFF: what an editor's byte order mark reads as


def _read_toml(path: Path, *, required: bool = False) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"co-scientist is missing its default config: {path}")
        return {}
    try:
        # Some Windows editors save UTF-8 with a byte order mark. tomllib does not skip it: it
        # stops with "Invalid statement (at line 1, column 1)" and says nothing about the mark.
        return tomllib.loads(path.read_bytes().decode("utf-8").removeprefix(_BOM))
    except tomllib.TOMLDecodeError as e:
        # tomllib reports the line and column but not which of the layered
        # files it was reading.
        raise ConfigError(f"{path}: {e}") from e
    except UnicodeDecodeError as e:
        raise ConfigError(
            f"{path}: not valid UTF-8 ({e.reason} at byte {e.start}); save it as UTF-8"
        ) from e
    except OSError as e:
        raise ConfigError(f"{path}: cannot be read: {e.strerror or e}") from e


# Settings removed because no code ever read them, as `section.key` or a whole
# section. A config file copied from an older default still names them, and is told
# so instead of being offered a similarly named setting that does something else.
_RETIRED = frozenset({
    "science_skills.pinned_commit",
    "vectors.backend",
    "ranking.batch_below_decile",
    "ranking.batch_submit_every_seconds",
    "ranking.p_random",
    "tool_loop.ranking_max_iters",
    "tool_loop.metareview_max_iters",
    "retry.per_call_timeout_seconds",
    "retry.per_call_timeout_thinking_seconds",
    "lease.reflection_seconds",
    "lease.metareview_final_seconds",
    "lease.heartbeat_seconds",
    "llm.anthropic",
    "code_exec",
})


def _problems(error: ValidationError, source: str) -> list[str]:
    """One readable line per problem: where, which key, and what is wrong with it."""
    lines = []
    for err in error.errors():
        loc = err["loc"]
        dotted = ".".join(map(str, loc))
        message = err["msg"]
        if not loc:  # a rule across sections: its message names the settings
            lines.append(f"{source}: {message.removeprefix('Value error, ')}")
            continue
        if err["type"] == "extra_forbidden":
            message = (
                "no longer exists (nothing ever read it): delete it"
                if dotted in _RETIRED
                else "unknown setting" + _did_you_mean(loc)
            )
        lines.append(f"{source}: {dotted}: {message}")
    return lines


def _did_you_mean(loc: tuple[int | str, ...]) -> str:
    """" (did you mean `x`?)" for a misspelled key, from the section it sits in."""
    section: Any = Config
    for part in loc[:-1]:
        field = section.model_fields.get(part) if hasattr(section, "model_fields") else None
        section = field.annotation if field is not None else None
    fields = getattr(section, "model_fields", None)
    if not fields:
        return ""
    close = get_close_matches(str(loc[-1]), list(fields), n=1)
    return f" (did you mean `{close[0]}`?)" if close else ""


def _explain(error: ValidationError, layers: list[tuple[Path, dict[str, Any]]]) -> str:
    """Name the file each problem is in: validate the layers one at a time."""
    lines: list[str] = []
    for path, layer in layers:
        try:
            Config.model_validate(layer)
        except ValidationError as e:
            lines += _problems(e, str(path))
    return "\n".join(lines or _problems(error, "config"))


def load_config(extra_path: Path | None = None) -> Config:
    """Layered load: default.toml → ~/.co-scientist/config.toml → ./co-scientist.toml → extra_path → env.

    A setting that no section declares, a value of the wrong type and an unknown
    provider raise `ConfigError` naming the file, instead of being dropped or
    surfacing later as a traceback.
    """
    merged: dict[str, Any] = _read_toml(DEFAULT_CONFIG, required=True)
    layers: list[tuple[Path, dict[str, Any]]] = []

    for p in (
        Path.home() / USER_DIR_NAME / "config.toml",
        Path.cwd() / "co-scientist.toml",
        extra_path,
    ):
        if p is not None:
            layer = _read_toml(p)
            layers.append((p, layer))
            merged = _deep_merge(merged, layer)

    try:
        # secrets are pulled from the environment by `Secrets()`, wired as a default_factory
        return Config.model_validate(merged)
    except ValidationError as e:
        raise ConfigError(_explain(e, layers)) from e


def backend_binary(cfg: Config) -> str:
    """Name of the agent CLI the configured backend drives, or '' for an API."""
    name = provider_name(cfg)
    if name == "codex_cli":
        return cfg.llm.codex_cli.binary
    if name == "claude_cli":
        return cfg.llm.claude_cli.binary
    return ""


# Env var names per provider preset (see llm/provider.py KNOWN_PROVIDERS).
# An empty string means the backend needs no LLM key at all: Ollama serves
# locally, and the CLI backends authenticate with a subscription login.
_PROVIDER_ENV_VARS: dict[str, str] = {
    "anthropic":          "ANTHROPIC_API_KEY",
    "openai":             "OPENAI_API_KEY",
    "openai_compatible":  "OPENAI_API_KEY",
    "atlas":              "ATLASCLOUD_API_KEY",
    "openrouter":         "OPENROUTER_API_KEY",
    "gemini":             "GEMINI_API_KEY",
    "google":             "GEMINI_API_KEY",
    "groq":               "GROQ_API_KEY",
    "together":           "TOGETHER_API_KEY",
    "mistral":            "MISTRAL_API_KEY",
    "ollama":             "",   # keyless — local endpoint
    "claude_cli":         "",   # keyless — Claude Code subscription login
    "codex_cli":          "",   # keyless — ChatGPT subscription login
}


# Providers whose client starts without a key, sending a placeholder because the SDK
# refuses an empty one: a local Ollama, or whatever server `openai_compatible` points
# at (vLLM, LM Studio, a gateway). A hosted provider is never in this set.
KEY_OPTIONAL_PROVIDERS = frozenset({"ollama", "openai_compatible"})


def provider_name(cfg: Config) -> str:
    """The configured `[llm] provider`, lower-cased, or the default if blank."""
    return (getattr(cfg.llm, "provider", DEFAULT_PROVIDER) or DEFAULT_PROVIDER).strip().lower()


def provider_key_env(cfg: Config) -> str:
    """Env-var name the configured LLM provider reads its key from, or '' if it has none."""
    return _PROVIDER_ENV_VARS.get(provider_name(cfg), _PROVIDER_ENV_VARS[DEFAULT_PROVIDER])


def openai_base_url(cfg: Config) -> str:
    """`OPENAI_BASE_URL`, from the environment or a `.env` file, which is where `openai`
    and `openai_compatible` look for their endpoint when `[llm.openai] base_url` is not
    set. Empty means the SDK's default, api.openai.com."""
    return getattr(cfg.secrets, "OPENAI_BASE_URL", "") or os.environ.get("OPENAI_BASE_URL", "")


def has_llm_key(cfg: Config) -> bool:
    """True if the configured provider can start: its own API key is set, or it needs
    none (Ollama and the subscription CLI backends).

    `openai_compatible` needs a server to talk to and no key: it is the provider for
    an endpoint of the user's own, so without one the client would send its key (or a
    placeholder) to api.openai.com. `provider = "openai"` is for OpenAI itself.

    Another vendor's key never counts: `OPENAI_API_KEY` does not satisfy
    `openrouter`, and the client does not send it there."""
    env_var = provider_key_env(cfg)
    if not env_var:
        return True
    if provider_name(cfg) == "openai_compatible":
        return bool(cfg.llm.openai.base_url or openai_base_url(cfg))
    return bool(getattr(cfg.secrets, env_var, "") or os.environ.get(env_var))


def has_embeddings_key(cfg: Config) -> bool:
    """True if a Voyage or an OpenAI embeddings key is set, whatever the provider.

    This is provider-blind, so it can disagree with what `make_embedder` builds:
    with `[embeddings] provider = "hash"` it is still True, and with provider
    "openai" a Voyage key makes it True although `make_embedder` never falls back
    to Voyage from there. To report what actually runs, use
    `vectors.embedder.describe_embedder`.
    """
    def _set(name: str) -> bool:
        return bool(getattr(cfg.secrets, name, "") or os.environ.get(name))

    return _set("VOYAGE_API_KEY") or _set("OPENAI_API_KEY")
