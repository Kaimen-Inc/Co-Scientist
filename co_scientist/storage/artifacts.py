"""JSON-on-disk helpers.

Artifacts live under `<data_dir>/artifacts/<session_id>/<kind>/<id>.json`.
The DB stores the path *relative* to `data_dir` for portability.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from ..config import Config

# Identifiers used as path components. We refuse anything outside this charset
# so a caller can't smuggle "../../etc/passwd" through `kind` or `id_`.
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_./-]+$")


def _validate_component(value: str, *, label: str) -> str:
    if not value or value in ("..", ".") or value.startswith("/"):
        raise ValueError(f"{label}={value!r} is not a valid path component")
    if not _SAFE_COMPONENT_RE.fullmatch(value):
        raise ValueError(f"{label}={value!r} contains disallowed characters")
    parts = [p for p in value.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"{label}={value!r} contains '..' segment")
    return value


def _resolved_under(base: Path, candidate: Path) -> Path:
    """Resolve `candidate` and assert it stays under `base` (after both are
    resolved). Raises ValueError on escape.
    """
    base_resolved = base.resolve()
    # We resolve without strict=True so non-existent leaves are allowed; the
    # call still normalizes "../" segments and any symlink hops.
    candidate_resolved = candidate.resolve()
    try:
        candidate_resolved.relative_to(base_resolved)
    except ValueError as e:
        raise ValueError(f"path {candidate} escapes {base}") from e
    return candidate_resolved


def _rel(cfg: Config, p: Path) -> str:
    return str(p.relative_to(cfg.data_dir))


def session_root(cfg: Config, session_id: str) -> Path:
    _validate_component(session_id, label="session_id")
    return cfg.data_dir / "artifacts" / session_id


def replace_lone_surrogates(value: Any) -> Any:
    """`value` with each lone surrogate replaced by U+FFFD: in a string, or in every string
    and key of the dicts and lists it holds. Anything else comes back as it is.

    A model's JSON escape ("\\ud835", half of a UTF-16 pair) decodes to a lone surrogate,
    which neither UTF-8 nor SQLite can carry. Refusing it threw away a response that had
    already been paid for, so only the character is lost. A complete pair is one character
    and stays. A container comes back as a new one and `value` is left as it was. The walk
    is a loop because a model's JSON can nest deeper than the interpreter recurses.
    """
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        return value
    if not isinstance(value, dict | list):
        return value
    copy: Any = {} if isinstance(value, dict) else []
    todo = [(value, copy)]
    while todo:
        source, into = todo.pop()
        for key, item in source.items() if isinstance(source, dict) else enumerate(source):
            if isinstance(item, dict | list):
                inner: Any = {} if isinstance(item, dict) else []
                todo.append((item, inner))
                item = inner
            else:
                item = replace_lone_surrogates(item)
            if isinstance(into, dict):
                into[replace_lone_surrogates(key)] = item
            else:
                into.append(item)
    return copy


def _utf8(text: str) -> bytes:
    return replace_lone_surrogates(text).encode("utf-8")


def _atomic_write(p: Path, data: bytes) -> None:
    """Write `data` to `p` so that a reader sees all of it or none, and a failed write
    leaves no temp file behind.

    Each write has a temp file of its own, next to `p` so the rename stays on one filesystem.
    Two writers of one path (a task retried while its first attempt still runs) used to share
    `<name>.tmp`: one renamed the file the other was still writing, so a reader saw half a
    file and the other writer failed at its rename, and a writer whose write failed removed
    the other's file. Now the last rename wins and every one is a whole file.
    The mode is the one a plain write gives (`mkstemp` would make every artifact owner-only).
    """
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(p)  # atomic on POSIX
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _write(p: Path, payload: Any) -> None:
    _atomic_write(p, _utf8(json.dumps(payload, indent=2, default=str, ensure_ascii=False)))


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


async def write_json(cfg: Config, session_id: str, kind: str, id_: str, payload: Any) -> str:
    """Persist a JSON artifact; return its relative path."""
    _validate_component(kind, label="kind")
    _validate_component(id_, label="id")
    root = session_root(cfg, session_id)
    p = root / kind / f"{id_}.json"
    # Defence-in-depth: even if the regex misses some pathological case,
    # confirm the final path is inside the session root.
    _resolved_under(root.parent, p)
    await asyncio.to_thread(_write, p, payload)
    return _rel(cfg, p)


async def read_json(cfg: Config, rel_path: str) -> Any:
    p = cfg.data_dir / rel_path
    _resolved_under(cfg.data_dir, p)
    return await asyncio.to_thread(_read, p)


async def write_text(cfg: Config, session_id: str, kind: str, id_: str, suffix: str, body: str) -> str:
    _validate_component(kind, label="kind")
    _validate_component(id_, label="id")
    if "/" in suffix or ".." in suffix:
        raise ValueError(f"suffix={suffix!r} is not a valid filename suffix")
    root = session_root(cfg, session_id)
    p = root / kind / f"{id_}{suffix}"
    _resolved_under(root.parent, p)

    await asyncio.to_thread(lambda: _atomic_write(p, _utf8(body)))
    return _rel(cfg, p)
