"""The per-session lock: a held lock means a live run, a free one means it is gone."""

from __future__ import annotations

import errno
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from co_scientist.config import Config, StorageCfg
from co_scientist.storage import session_lock
from co_scientist.storage.session_lock import SessionLock

pytest.importorskip("fcntl", reason="the lock is an flock, which this platform lacks")

# What another `co-scientist` process looks like to the lock: it holds the file.
_HOLDER = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)
fcntl.flock(fd, fcntl.LOCK_EX)
print("held", flush=True)
time.sleep(60)
"""


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(storage=StorageCfg(data_dir=str(tmp_path)))


def test_a_second_holder_is_refused_until_the_first_lets_go(cfg: Config) -> None:
    first, second = SessionLock(cfg, "ses_a"), SessionLock(cfg, "ses_a")

    assert first.acquire() is True
    assert second.acquire() is False
    first.release()
    assert second.acquire() is True
    second.release()


def test_sessions_do_not_lock_each_other(cfg: Config) -> None:
    a, b = SessionLock(cfg, "ses_a"), SessionLock(cfg, "ses_b")

    assert a.acquire() is True
    assert b.acquire() is True
    a.release()
    b.release()


def test_release_keeps_the_file_and_is_safe_to_repeat(cfg: Config) -> None:
    lock = SessionLock(cfg, "ses_a")
    lock.release()                                  # never taken

    assert lock.acquire() is True
    lock.release()
    lock.release()

    assert lock.path.exists(), "removing it would let two processes both hold 'the' lock"
    assert lock.path == cfg.data_dir / "locks" / "ses_a.lock"


def test_the_lock_dies_with_the_process_that_holds_it(cfg: Config) -> None:
    """A killed run leaves no one to release anything. The kernel drops its lock,
    so the next `resume` can take the session back."""
    lock = SessionLock(cfg, "ses_a")
    lock.path.parent.mkdir(parents=True)
    holder = subprocess.Popen(
        [sys.executable, "-I", "-c", _HOLDER, str(lock.path)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        assert lock.acquire() is False, "another process holds the session"

        holder.send_signal(signal.SIGKILL)
        holder.wait(timeout=10)

        assert lock.acquire() is True
        lock.release()
    finally:
        holder.kill()
        holder.wait()


def test_a_file_system_without_flock_runs_unfenced_instead_of_not_at_all(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_locks(fd: int, operation: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(session_lock.fcntl, "flock", no_locks)
    first, second = SessionLock(cfg, "ses_a"), SessionLock(cfg, "ses_a")

    with capture_logs() as logs:
        assert first.acquire() is True
        assert second.acquire() is True

    assert [e["event"] for e in logs] == ["session_lock_unavailable"] * 2
    assert "No locks available" in logs[0]["err"]


def test_a_platform_without_fcntl_runs_unfenced_and_says_so(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two loops on one queue run, and pay for, every task twice, which is what the lock
    is for. Without a word in the log nobody running `resume` on such a platform knows
    that nothing stops them."""
    monkeypatch.setattr(session_lock, "fcntl", None)
    first, second = SessionLock(cfg, "ses_a"), SessionLock(cfg, "ses_a")

    with capture_logs() as logs:
        assert first.acquire() is True
        assert second.acquire() is True

    assert [e["event"] for e in logs] == ["session_lock_unavailable"] * 2
    assert logs[0]["session_id"] == "ses_a"
    assert logs[0]["log_level"] == "warning"
    assert "no flock" in logs[0]["err"]
