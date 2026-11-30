"""Path-traversal hardening and write-safety tests for storage.artifacts."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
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


def test_a_lone_surrogate_in_text_is_replaced_and_a_whole_pair_stays() -> None:
    replace = artifacts.replace_lone_surrogates

    assert replace("a\ud835b") == "a\ufffdb"                   # a high half
    assert replace("a\udc00b") == "a\ufffdb"                   # a low half
    assert replace("\ud800 first, last \udfff") == "\ufffd first, last \ufffd"
    assert replace("\ud83d\ude00") == "\U0001f600"            # high then low: one character
    assert replace("\ude00\ud83d") == "\ufffd\ufffd"         # low then high: two lone halves
    assert replace("\ud800\ud800") == "\ufffd\ufffd"
    assert replace("\u03b1-synuclein \U0001f600 \ufeff") == "\u03b1-synuclein \U0001f600 \ufeff"
    assert replace("") == ""


def test_a_lone_surrogate_is_replaced_in_every_string_and_key_of_a_nested_value() -> None:
    value = {
        "a\ud835": ["x\udc00", {"deep": ["y\ud800", 1]}],
        "ok": 2.5, "flag": True, "nothing": None, 3: "int key \ud835",
    }

    out = artifacts.replace_lone_surrogates(value)

    assert out == {
        "a\ufffd": ["x\ufffd", {"deep": ["y\ufffd", 1]}],
        "ok": 2.5, "flag": True, "nothing": None, 3: "int key \ufffd",
    }
    assert list(out) == ["a\ufffd", "ok", "flag", "nothing", 3], "order kept"


def test_replacing_lone_surrogates_builds_a_new_value_and_leaves_the_old_one_alone() -> None:
    inner = ["x\ud835"]
    value = {"k": inner}

    out = artifacts.replace_lone_surrogates(value)

    assert out["k"] is not inner and out is not value
    assert value == {"k": ["x\ud835"]} and inner == ["x\ud835"]


def test_of_two_keys_that_become_the_same_the_later_one_wins() -> None:
    two_ways = {"a" + chr(0xD800): 1, "a" + chr(0xD801): 2}

    assert artifacts.replace_lone_surrogates(two_ways) == {"a\ufffd": 2}


def test_a_value_nested_deeper_than_the_interpreter_recurses_is_still_cleaned() -> None:
    """A model's JSON can nest arbitrarily deep; a recursive walk would raise RecursionError."""
    depth = 20_000
    value: list = ["leaf \ud835"]
    for _ in range(depth):
        value = [value]

    out = artifacts.replace_lone_surrogates(value)

    for _ in range(depth):
        (out,) = out
    assert out == ["leaf \ufffd"]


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


# Two writers of one path: a task retried while its first attempt still runs, the final
# overview written by two finalizers. They used to share `<name>.tmp`, so one renamed or
# removed the file the other was still working on.


@pytest.mark.asyncio
@pytest.mark.parametrize("second_fails", [False, True], ids=["second succeeds", "second fails"])
async def test_a_writer_is_not_hurt_by_another_writer_of_the_same_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_fails: bool
) -> None:
    """The first writer waits at its rename while the second writes the same path, from
    its own write to its rename (or its failure). Then the first goes on."""
    cfg = _cfg(tmp_path)
    target = tmp_path / "artifacts" / "sess1" / "k" / "same.json"
    first_at_its_rename = threading.Event()
    second_is_over = threading.Event()
    real_replace = os.replace
    renames = 0

    def replace(src: os.PathLike[str], dst: os.PathLike[str]) -> None:
        nonlocal renames
        if Path(dst) != target:
            return real_replace(src, dst)
        renames += 1
        if renames == 1:
            first_at_its_rename.set()
            assert second_is_over.wait(30), "the second writer never finished"
        elif second_fails:
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    first = asyncio.create_task(artifacts.write_json(cfg, "sess1", "k", "same", {"who": "first"}))
    assert await asyncio.to_thread(first_at_its_rename.wait, 30)

    try:
        if second_fails:
            with pytest.raises(OSError, match="disk full"):
                await artifacts.write_json(cfg, "sess1", "k", "same", {"who": "second"})
        else:
            await artifacts.write_json(cfg, "sess1", "k", "same", {"who": "second"})
    finally:
        second_is_over.set()
    rel = await first

    assert await artifacts.read_json(cfg, rel) == {"who": "first"}, "the last rename wins, whole"
    assert _files(tmp_path) == [rel], "and nobody leaves a temp file"


def test_writers_of_one_path_and_a_reader_never_fail_or_see_half_a_file(tmp_path: Path) -> None:
    target = tmp_path / "k" / "same.json"
    target.parent.mkdir()
    problems: list[BaseException] = []
    stop = threading.Event()

    def writer(i: int) -> None:
        for n in range(40):
            try:
                artifacts._write(target, {"writer": i, "pad": "x" * (10 + 40_000 * ((i + n) % 2))})
            except BaseException as e:
                problems.append(e)

    def reader() -> None:
        while not stop.is_set():
            try:
                json.loads(target.read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass                                    # before the first rename
            except BaseException as e:
                problems.append(e)

    watcher = threading.Thread(target=reader)
    writers = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    watcher.start()
    for t in writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    watcher.join()

    assert problems == []
    assert [f.name for f in target.parent.iterdir()] == ["same.json"]


def test_a_written_artifact_has_the_mode_a_plain_write_gives_it(tmp_path: Path) -> None:
    """A temp file made by `mkstemp` is owner-only and would have changed every artifact."""
    old = os.umask(0o022)
    try:
        artifacts._atomic_write(tmp_path / "written.json", b"{}")
        (tmp_path / "plain.json").write_bytes(b"{}")
    finally:
        os.umask(old)

    assert stat.S_IMODE((tmp_path / "written.json").stat().st_mode) == 0o644
    assert stat.S_IMODE((tmp_path / "plain.json").stat().st_mode) == 0o644


@pytest.mark.asyncio
async def test_a_payload_that_cannot_be_serialised_creates_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    loop: dict[str, object] = {}
    loop["self"] = loop

    with pytest.raises(ValueError, match="Circular"):
        await artifacts.write_json(cfg, "sess1", "k", "a", loop)

    assert _files(tmp_path) == []

