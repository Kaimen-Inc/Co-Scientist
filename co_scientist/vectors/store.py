"""Per-session FAISS index wrapper.

Uses `IndexFlatIP` over L2-normalized vectors → exact cosine similarity.
Tradeoff: O(N) search, fine for N < ~10k hypotheses per session. If a session
ever grows past that, swap to `IndexHNSWFlat` (changes file format; bump
embeddings_meta migration).
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path

import faiss
import numpy as np

from ..config import Config
from ..logging import get_logger

# One lock per index file, shared by every FaissStore on it in this process.
# Each agent builds its own FaissStore for a session, so a lock that belongs to
# the instance protects nothing between them. This is a threading lock because
# the file work runs on worker threads, and it works across event loops.
_file_locks: dict[Path, threading.Lock] = {}
_file_locks_guard = threading.Lock()


def _file_lock(path: Path) -> threading.Lock:
    with _file_locks_guard:
        return _file_locks.setdefault(path.resolve(), threading.Lock())


class FaissStore:
    def __init__(self, cfg: Config, session_id: str, dim: int) -> None:
        self.cfg = cfg
        self.session_id = session_id
        self.dim = dim
        self._index: faiss.Index | None = None
        self._dir = cfg.session_vector_dir(session_id)
        self._index_path = self._dir / "index.faiss"
        self._meta_path = self._dir / "index.meta.json"
        self._ordered_ids: list[str] = []   # hypothesis_id at each faiss offset
        self._offset_by_id: dict[str, int] = {}  # mirror of _ordered_ids for O(1) offset_of()
        # FAISS itself is not thread-safe. `search` and `cosine_matrix` read the
        # loaded index from worker threads; this keeps them from overlapping the
        # swap in `add`.
        self._lock = asyncio.Lock()

    @property
    def index(self) -> faiss.Index:
        """The live FAISS index. Raises until `load_or_create()` has run."""
        if self._index is None:
            raise RuntimeError("FaissStore.load_or_create() must be awaited before use")
        return self._index

    # ------------------------- lifecycle -------------------------------- #

    async def load_or_create(self) -> None:
        """Load the session's index, or start a fresh one.

        An index whose width no longer matches `embeddings.dim` is discarded and
        rebuilt. Changing the embedding model or its `dimensions` invalidates
        every vector already stored, and FAISS would otherwise fail deep inside
        `add`/`search` with an assertion that says nothing about the cause.
        Rebuilding costs re-embedding; keeping it would mean silent nonsense.
        """
        self._dir.mkdir(parents=True, exist_ok=True)

        def _do() -> tuple[faiss.Index, list[str]]:
            with _file_lock(self._index_path):
                return self._read()

        self._index, self._ordered_ids = await asyncio.to_thread(_do)
        self._offset_by_id = {hid: i for i, hid in enumerate(self._ordered_ids)}

    def _read(self) -> tuple[faiss.Index, list[str]]:
        """The persisted index and its ids, or an empty index. Hold the file lock."""
        if self._index_path.exists() and self._meta_path.exists():
            idx = faiss.read_index(str(self._index_path))
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            # `idx.d` is authoritative; meta["dim"] is only a record of what
            # wrote it, and predates this check on older indices.
            stored_dim = getattr(idx, "d", None) or meta.get("dim")
            if stored_dim == self.dim:
                return self._aligned(idx, list(meta.get("ordered_ids", [])))
            get_logger("vectors.store").warning(
                "faiss_index_dim_mismatch_rebuilding",
                session_id=self.session_id,
                found_dim=stored_dim,
                expected_dim=self.dim,
                path=str(self._index_path),
            )
        return faiss.IndexFlatIP(self.dim), []

    def _aligned(
        self, index: faiss.Index, ordered_ids: list[str]
    ) -> tuple[faiss.Index, list[str]]:
        """Make the vectors and the ids line up again, as `_write` can leave them.

        The ids name the vectors by position, so a count that differs shifts every
        id added afterwards onto its neighbour's vector. The surplus, vectors or
        ids, belongs to an add that never finished. Drop it: a hypothesis with no
        vector (`offset_of` is None) is embedded again.
        """
        n_vectors, n_ids = index.ntotal, len(ordered_ids)
        if n_vectors == n_ids:
            return index, ordered_ids
        keep = min(n_vectors, n_ids)
        get_logger("vectors.store").warning(
            "vector_index_repaired",
            session_id=self.session_id,
            vectors=n_vectors,
            ids=n_ids,
            kept=keep,
        )
        if n_vectors > keep:
            index.remove_ids(faiss.IDSelectorRange(keep, n_vectors))
        return index, ordered_ids[:keep]

    def _write(self, index: faiss.Index, ordered_ids: list[str]) -> None:
        """Replace the persisted files. Hold the file lock."""
        self._dir.mkdir(parents=True, exist_ok=True)
        # Write to *.tmp then os.replace so a crash mid-write doesn't leave a
        # corrupted index file behind. The two replaces are not atomic together:
        # a crash between them leaves the index one add ahead of the ids, which
        # `_read` repairs through `_aligned`.
        idx_tmp = self._index_path.with_suffix(self._index_path.suffix + ".tmp")
        meta_tmp = self._meta_path.with_suffix(self._meta_path.suffix + ".tmp")
        faiss.write_index(index, str(idx_tmp))
        meta_tmp.write_text(
            json.dumps({"dim": self.dim, "ordered_ids": ordered_ids}), encoding="utf-8"
        )
        os.replace(idx_tmp, self._index_path)
        os.replace(meta_tmp, self._meta_path)

    # ------------------------- ops -------------------------------------- #

    @property
    def n(self) -> int:
        return self._index.ntotal if self._index is not None else 0

    async def add(self, hypothesis_id: str, vec: np.ndarray) -> int:
        """Append one vector and write it to disk. Returns its FAISS offset.

        An id that is already indexed is left alone and its offset returned, so
        a retried task does not index its hypothesis twice.

        This re-reads the files under the file lock, adds to what it finds and
        writes that back, rather than appending to this instance's copy. Other
        agents hold copies of their own for the same session, so appending to a
        stale copy and saving it dropped whatever they had added since.
        """
        if vec.ndim == 1:
            vec = vec[None, :]

        def _do() -> tuple[faiss.Index, list[str], int]:
            with _file_lock(self._index_path):
                index, ordered_ids = self._read()
                if hypothesis_id in ordered_ids:
                    return index, ordered_ids, ordered_ids.index(hypothesis_id)
                offset = index.ntotal
                index.add(vec.astype("float32"))
                ordered_ids.append(hypothesis_id)
                self._write(index, ordered_ids)
                return index, ordered_ids, offset

        index, ordered_ids, offset = await asyncio.to_thread(_do)
        async with self._lock:
            self._index, self._ordered_ids = index, ordered_ids
            self._offset_by_id = {hid: i for i, hid in enumerate(ordered_ids)}
        return offset

    async def search(
        self, query: np.ndarray, k: int = 5
    ) -> list[tuple[str, float]]:
        """Return [(hypothesis_id, cosine_sim)] best matches.

        Vectors are L2-normalized so inner product == cosine.
        """
        if self.index.ntotal == 0:
            return []
        if query.ndim == 1:
            query = query[None, :]

        def _do(qk: int) -> tuple[np.ndarray, np.ndarray]:
            dists, idxs = self.index.search(query.astype("float32"), qk)
            return dists, idxs

        async with self._lock:
            k = min(k, self.n)
            dists, idxs = await asyncio.to_thread(_do, k)
            ordered = list(self._ordered_ids)
        out: list[tuple[str, float]] = []
        for sim, idx in zip(dists[0], idxs[0], strict=True):
            if idx < 0 or idx >= len(ordered):
                continue
            out.append((ordered[int(idx)], float(sim)))
        return out

    async def cosine_matrix(self) -> np.ndarray:
        """Full N×N cosine similarity matrix. Used for clustering."""
        if self.index.ntotal == 0:
            return np.zeros((0, 0), dtype="float32")

        def _do() -> np.ndarray:
            vecs = self.index.reconstruct_n(0, self.n)
            return vecs @ vecs.T

        async with self._lock:
            return await asyncio.to_thread(_do)

    def offset_of(self, hypothesis_id: str) -> int | None:
        return self._offset_by_id.get(hypothesis_id)

    def hypothesis_at(self, offset: int) -> str | None:
        if 0 <= offset < len(self._ordered_ids):
            return self._ordered_ids[offset]
        return None
