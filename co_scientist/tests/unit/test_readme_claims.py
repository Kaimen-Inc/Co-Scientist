"""Pin README claims that went stale once, so drifting again fails loudly."""

from __future__ import annotations

import re
import subprocess
import tomllib

import pytest

from co_scientist.config import DEFAULT_CONFIG, PROJECT_ROOT, Config, _deep_merge
from co_scientist.llm.provider import check_models

README = PROJECT_ROOT / "README.md"


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _toml_blocks(text: str) -> list[str]:
    return re.findall(r"```toml\n(.*?)```", text, flags=re.DOTALL)


def test_readme_claude_cli_snippet_is_a_working_config() -> None:
    """Merged over default.toml, the claude_cli snippet must pass check_models.

    `[models]` is deep-merged, so a snippet that sets only some keys leaves the
    rest as OpenRouter ids ("anthropic/..."), which `claude --model` rejects and
    `co-scientist doctor` flags. The snippet once overrode three of eleven keys
    and told readers the defaults "work unchanged".
    """
    blocks = [b for b in _toml_blocks(_readme()) if 'provider = "claude_cli"' in b]
    assert len(blocks) == 1, "expected exactly one claude_cli config snippet in the README"

    defaults = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg = Config.model_validate(_deep_merge(defaults, tomllib.loads(blocks[0])))

    assert cfg.llm.provider == "claude_cli"
    assert check_models(cfg) == []


def _tracked_files() -> set[str] | None:
    """Paths git tracks, or None when this is not a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "ls-files"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return set(out.splitlines()) or None


def test_readme_relative_links_point_at_tracked_files() -> None:
    """A fresh clone only has tracked files, so a link to an ignored path is dead.

    `reference/` is gitignored; the README used to link into it three times.
    Existence on disk is not enough here: the author's checkout has the ignored
    directory, so the link looks fine locally and 404s for everyone else.
    """
    tracked = _tracked_files()
    if tracked is None:
        pytest.skip("not a git checkout")

    links = re.findall(r"\]\(([^)\s]+)\)", _readme())
    dead: list[str] = []
    for link in links:
        if link.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path = link.split("#", 1)[0].rstrip("/")
        if path in tracked or any(f.startswith(path + "/") for f in tracked):
            continue
        dead.append(link)

    assert not dead, f"README links to paths a fresh clone does not have: {dead}"


def test_readme_does_not_hardcode_a_unit_test_count() -> None:
    """The count drifts with every test added ("213" was already stale by 100+)."""
    assert not re.search(r"\b\d+ unit tests\b", _readme())
