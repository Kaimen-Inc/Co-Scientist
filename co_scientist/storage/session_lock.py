"""One process runs a session at a time.

`resume` takes a session back from the run that owned it, and requeues the tasks
that run held. If that run is still alive, both loops claim from one queue and
every task is done, and paid for, twice.

The fence is an `flock` on a file named for the session, held for as long as a
Supervisor runs it. The kernel drops the lock when the process exits however it
exits (a `kill -9` included), so a held lock means a live run and a free one
means the run is gone. There is no heartbeat to age out and nothing to clean up.
"""

from __future__ import annotations

import os

from ..config import Config
from ..logging import get_logger

try:
    import fcntl
except ImportError:  # no flock on this platform (Windows): there is then no fence between processes
    fcntl = None  # type: ignore[assignment]

log = get_logger("storage.session_lock")


class SessionBusy(RuntimeError):
    """Another process is running the session."""


class SessionLock:
    """The lock on one session: `acquire` it once, `release` it once."""

    def __init__(self, cfg: Config, session_id: str) -> None:
        self.session_id = session_id
        self.path = cfg.data_dir / "locks" / f"{session_id}.lock"
        self._fd: int | None = None

    def acquire(self) -> bool:
        """Take the lock without waiting. False if another holder has it.

        A second `SessionLock` on the same session conflicts even inside one
        process: the lock belongs to the open file, not to the process.
        """
        if self._fd is not None:
            return True
        if fcntl is None:
            # Windows: nothing stops `resume` from starting a second loop beside a live run.
            log.warning(
                "session_lock_unavailable", session_id=self.session_id,
                err="no flock on this platform",
            )
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The descriptor is not inherited by child processes (Python's default), so
        # a subprocess that outlives this one cannot keep the lock held.
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except OSError as e:
            # A file system without flock (some network mounts). Running unfenced,
            # as every release before this one did, beats refusing to run at all.
            os.close(fd)
            log.warning("session_lock_unavailable", session_id=self.session_id, err=str(e))
            return True
        self._fd = fd
        return True

    def release(self) -> None:
        """Drop the lock. Safe to call when it was never taken.

        The file stays: removing it would let a process that already opened it
        and one that creates it anew both hold "the" lock.
        """
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
