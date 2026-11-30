"""Path-traversal hardening and write-safety tests for storage.artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from co_scientist.config import Config
from co_scientist.storage import artifacts


def _cfg(tmp_path: Path) -> Config:
    c = Config()
    c.storage.data_dir = str(tmp_path)
    return c


@pytest.mark.asyncio
async def test_write_json_rejects_dotdot_in_id(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError):
        await artifacts.write_json(cfg, "sess1", "transcripts", "../../etc/passwd", {})


@pytest.mark.asyncio
async def test_write_json_rejects_dotdot_in_kind(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError):
        await artifacts.write_json(cfg, "sess1", "../escape", "abc", {})


@pytest.mark.asyncio
async def test_write_json_rejects_absolute_kind(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError):
        await artifacts.write_json(cfg, "sess1", "/etc", "abc", {})


@pytest.mark.asyncio
async def test_write_json_rejects_session_dotdot(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError):
        await artifacts.write_json(cfg, "..", "transcripts", "abc", {})


@pytest.mark.asyncio
async def test_write_json_accepts_slash_in_kind(tmp_path: Path) -> None:
    """Legitimate callers use kinds like 'transcripts/generation'."""
    cfg = _cfg(tmp_path)
    rel = await artifacts.write_json(cfg, "sess1", "transcripts/generation", "abc", {"k": 1})
    assert "transcripts/generation" in rel
    assert (tmp_path / rel).is_file()


@pytest.mark.asyncio
async def test_read_json_rejects_path_escape(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    # Create a target outside data_dir
    secret = tmp_path.parent / "secret.json"
    secret.write_text('{"x": 1}')
    with pytest.raises(ValueError):
        await artifacts.read_json(cfg, "../secret.json")


def _files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


@pytest.mark.asyncio
async def test_write_json_replaces_a_lone_surrogate_instead_of_failing(tmp_path: Path) -> None:
    """A model's JSON escape (`\\ud835`, half of a UTF-16 pair) decodes to a lone surrogate,
    which UTF-8 cannot carry. The write failed after the response had been paid for,
    and left a temp file behind. Only the character is lost: the rest stays readable."""
    cfg = _cfg(tmp_path)
    payload = {"url": "https://x.org/a\ud835b", "text": "\u03b1-synuclein \U0001f600 ok", "n": 1}

    rel = await artifacts.write_json(cfg, "sess1", "transcripts/x", "trn_1", payload)

    written = (tmp_path / rel).read_text(encoding="utf-8")
    assert "https://x.org/a\ufffdb" in written
    assert "\u03b1-synuclein \U0001f600 ok" in written, "readable, not escaped"
    assert await artifacts.read_json(cfg, rel) == {**payload, "url": "https://x.org/a\ufffdb"}
    assert _files(tmp_path) == [rel]


@pytest.mark.asyncio
async def test_write_text_replaces_a_lone_surrogate_instead_of_failing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)

    rel = await artifacts.write_text(
        cfg, "sess1", "final", "overview", ".md", "# T\n\nhalf \ud835 pair, whole \ud83d\ude00"
    )

    assert (tmp_path / rel).read_text(encoding="utf-8") == "# T\n\nhalf \ufffd pair, whole \U0001f600"
    assert _files(tmp_path) == [rel]


@pytest.mark.asyncio
async def test_a_write_that_fails_leaves_no_temp_file_behind(tmp_path: Path) -> None:
    """Where the file should go there is a directory, so the final rename fails."""
    cfg = _cfg(tmp_path)
    for name in ("a.json", "b.md"):
        blocker = tmp_path / "artifacts" / "sess1" / "k" / name
        (blocker / "inside").mkdir(parents=True)
        (blocker / "inside" / "f").write_text("x")

    with pytest.raises(OSError):
        await artifacts.write_json(cfg, "sess1", "k", "a", {"a": 1})
    with pytest.raises(OSError):
        await artifacts.write_text(cfg, "sess1", "k", "b", ".md", "text")

    assert [f for f in _files(tmp_path) if f.endswith(".tmp")] == []
    assert _files(tmp_path) == ["artifacts/sess1/k/a.json/inside/f", "artifacts/sess1/k/b.md/inside/f"]


@pytest.mark.asyncio
async def test_a_payload_that_cannot_be_serialised_creates_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    loop: dict[str, object] = {}
    loop["self"] = loop

    with pytest.raises(ValueError, match="Circular"):
        await artifacts.write_json(cfg, "sess1", "k", "a", loop)

    assert _files(tmp_path) == []

