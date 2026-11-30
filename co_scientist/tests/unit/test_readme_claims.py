"""Pin README and `.gitignore` claims that went stale once, so drifting again fails loudly."""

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


def test_readme_names_the_commands_that_refuse_to_run_on_an_unusable_backend() -> None:
    """It said `start` and `resume`: there is no `start`, and `bench` and `eval` refuse too."""
    from typer.main import get_group

    from co_scientist.cli import app

    [line] = [ln for ln in _readme().splitlines() if "refuse to run" in ln]
    named = set(re.findall(r"`([a-z]+)`", line))

    assert named <= set(get_group(app).commands), "the README names a command that does not exist"
    assert {"run", "resume", "bench", "eval"} <= named


def test_readme_does_not_call_the_science_skills_clone_pinned() -> None:
    """`pinned_commit` is not read by the code, so the clone is neither pinned nor checked."""
    assert "pinned clone" not in _readme()


def test_gitignore_does_not_call_the_vendor_clone_pinned() -> None:
    """Nothing reads a pinned commit, so `vendor/` is a plain clone and the comment says no more."""
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "pinned" not in gitignore.lower()


def test_readme_does_not_call_a_bench_isolated_from_regular_sessions() -> None:
    """Each bench leaves a session row that `list` and the web index show."""
    assert "Bench runs are **isolated from regular sessions**" not in _readme()


def test_cli_module_docstring_names_every_command() -> None:
    """It said run, resume, report and feedback "land in M3+", long after they shipped."""
    from typer.main import get_group

    from co_scientist import cli
    from co_scientist.cli import app

    missing = [name for name in get_group(app).commands if name not in (cli.__doc__ or "")]
    assert not missing
    assert "M3" not in (cli.__doc__ or "")


def test_nothing_calls_max_ideas_a_limit_of_a_run() -> None:
    """No run stops at `max_ideas` or `max_matches_per_idea`: they size the cost estimate.
    The README and default.toml said they were the real limits under a subscription."""
    from co_scientist.config import RESOURCES_DIR

    for name, text in (
        ("README.md", _readme()),
        ("default.toml", (RESOURCES_DIR / "default.toml").read_text(encoding="utf-8")),
    ):
        flat = " ".join(text.replace("#", " ").split())
        assert "limits are `wall_clock_seconds` and `max_ideas`" not in flat, name
        assert "limits are wall_clock_seconds and max_ideas" not in flat, name
        # Comments that treated a run as having `max_ideas` ideas.
        assert "max_ideas / 2" not in flat, name
        assert "60-idea session" not in flat, name

