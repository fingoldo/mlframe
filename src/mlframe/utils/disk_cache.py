"""Shared content-addressable disk cache for repeated heavy computations.

Used by:
  - ShapProxiedFS OOF-SHAP (``_shap_proxy_explain.compute_shap_matrix``)
  - MRMR per-column bin edges (``filters.discretization.categorize_dataset``)

Both consumers share the same usage pattern: a deterministic transform of
(X, y, params) whose cost dominates a single fit, called repeatedly across
hyperparam sweeps / ablations / incremental data updates where (X, y, params)
recur exactly or near-exactly. Caching the result amortises the cost across
re-fits with zero correctness loss FOR PERMUTATION-INVARIANT consumers. ``hash_array_summary`` is deliberately sub-O(N) -- shape, dtype, the first and last 64 rows, and per-column sum/min/max -- so two arrays differing only by a permutation of their INTERIOR rows hash identically WHEN THE PER-COLUMN SUM IS EXACT, i.e. for integer dtypes. On FLOATING-POINT data the invariance is approximate only: addition is not associative, so a reordering shifts the column sum by a few ulp (measured 2.8e-14 on a 400x3 standard-normal block) and the key changes. That direction is safe -- an unnecessary cache MISS and a recompute, never a wrong hit -- but a caller must not rely on a float frame hitting the cache after its rows are reordered. The design is right for a consumer whose output does not depend on row order (MRMR bin edges), and wrong for one whose output does; such a consumer must fold an order-sensitive term of its own into the key.

Design:

* Content-addressable, NOT path-keyed. Two processes writing the same key
  end up with bit-identical bytes (last-writer-wins via atomic rename), so
  no locking is needed. The cache is safe under parallel workers.

* Hashing avoids reading the full payload bytes. ``hash_array_summary``
  computes a stable summary from (shape, dtype, first/last N rows, per-column
  sum/min/max). The summary avoids hashing the raw bytes, but it is not
  sub-linear: the per-column sum/min/max read every element, so the key cost
  is O(rows * cols) reads, just without the SHA pass over the full payload
  (10000x20000 -> 1.6 GB of bytes that would otherwise flow through SHA on
  every cache lookup).

* Atomic writes: write to ``tmp_<uuid>.pkl``, ``os.replace`` to the final
  path. ``os.replace`` is atomic on both POSIX and Windows (when on the same
  filesystem); a crash mid-write leaves the orphan ``tmp_`` file but never a
  truncated final file.

* LRU eviction by file mtime when total size exceeds ``max_size_bytes``.
  Eviction is best-effort (no global lock) and only triggered on ``put``;
  worst case a parallel ``put`` race leaves the cache transiently over cap.

* Pickle protocol 5 + numpy buffer protocol for fast (de)serialisation of
  numpy arrays (zero-copy where possible).

* Cache miss is silent (just return None and the caller computes). Cache hit
  logs at DEBUG so production logs stay quiet but ``-v`` shows the speedup.

Not a replacement for ``functools.lru_cache`` (in-process, hash-keyed by
identity-of-args) or for ``joblib.Memory`` (persists pickled function
arguments, slow for large arrays). This is the niche: numpy/pandas inputs,
content-addressable, summary-hashed, multi-process safe.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle  # nosec B403 - pickle used only for trusted same-process/dev-local round-trips, see call sites in this file
import struct
import threading
import uuid
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from mlframe.utils.safe_pickle import PickleVerificationError, safe_load, write_sidecar
from mlframe._array_buffer import array_buffer

logger = logging.getLogger(__name__)

__all__ = [
    "DiskCache",
    "hash_array_summary",
    "hash_object",
    "compose_key",
]


# Number of leading + trailing rows fed into the array summary hash. 64 is
# enough to discriminate practical near-collisions (random row shuffles change
# the head/tail bytes) without making the hash O(rows). The column-axis
# coverage comes from per-column min/max/sum below, so even a single-row
# change to a middle row is caught when the column-sum changes.
_DEFAULT_SUMMARY_ROWS = 64

# Default cache cap: ~1 GB. ShapProxiedFS OOF-SHAP at C4 is ~80 MB per phi
# matrix (10000 rows * 1000 features * 8 bytes); MRMR per-column bins are
# ~80 KB per (column, params). 1 GB holds ~12 phi matrices or thousands of
# bin entries -- enough for a typical hyperparam sweep without dominating
# disk.
_DEFAULT_MAX_SIZE_BYTES = 1_000_000_000

# Pickle protocol. 5 (PEP 574) supports out-of-band buffers for numpy arrays.
_PICKLE_PROTOCOL = 5

# Hash backend. blake2b is faster than sha256 and collision-resistant for the
# summary-bytes regime; outputs are truncated to 32 hex chars (128 bits) which
# is plenty for content addressing.
_HASH_DIGEST_BYTES = 16


def _hasher() -> Any:
    """New blake2b hasher truncated to ``_HASH_DIGEST_BYTES``."""
    return hashlib.blake2b(digest_size=_HASH_DIGEST_BYTES)


def hash_array_content(arr: np.ndarray) -> str:
    """Stable hash of an ndarray's FULL content (shape, dtype and every byte); a 32-character hex string.

    For keys whose cached value depends on every element - supervised bin edges depend on the whole column-to-target
    pairing, quantile edges on the whole column - where ``hash_array_summary``'s head/tail/sum/min/max summary lets two
    arrays that differ only in the middle rows share a key and replay each other's result. xxh3 when available.
    """
    arr = np.ascontiguousarray(arr)
    if arr.dtype == object:
        return hash_array_summary(arr, n_summary_rows=max(1, arr.shape[0] if arr.ndim else 1))
    head = f"{arr.shape}|{arr.dtype.str}|".encode("ascii")
    try:
        import xxhash

        # Hash incrementally: ``head + arr.tobytes()`` made two full copies of the array per lookup. The digest is the same as the one-shot
        # digest of the concatenation, so existing cache keys are unchanged (audit 29-F12).
        hasher = xxhash.xxh3_128()
        hasher.update(head)
        hasher.update(arr.data.cast("B"))
        return str(hasher.hexdigest())
    except ImportError:
        h = _hasher()
        h.update(head)
        h.update(arr.data.cast("B"))
        return str(h.hexdigest())


def hash_array_summary(arr: np.ndarray, n_summary_rows: int = _DEFAULT_SUMMARY_ROWS) -> str:
    """Stable content hash of an ndarray from a sub-O(N) summary.

    Hash inputs (in order, length-tagged so concatenation can't collide):
      1. shape tuple
      2. dtype.str (e.g. ``'<f8'``)
      3. First ``n_summary_rows`` rows' raw bytes
      4. Last ``n_summary_rows`` rows' raw bytes
      5. Per-column ``sum``, ``min``, ``max`` (float64 cast for stability)

    For 1-D arrays the row slicing degrades to head/tail slices. For 0-D
    (scalar) arrays the slice is the whole array.

    Returns a 32-character hex string.
    """
    arr = np.ascontiguousarray(arr)
    h = _hasher()
    # Shape + dtype: length-prefixed so the boundary is unambiguous.
    h.update(struct.pack("<I", len(arr.shape)))
    for dim in arr.shape:
        h.update(struct.pack("<q", int(dim)))
    dtype_bytes = arr.dtype.str.encode("ascii")
    h.update(struct.pack("<I", len(dtype_bytes)))
    h.update(dtype_bytes)
    # Empty array: shape+dtype is the whole identity.
    if arr.size == 0:
        return str(h.hexdigest())
    # Object arrays hold POINTERS, not values. Their buffer is PyObject* addresses, which differ in
    # every process, so a key built from it can never hit -- the entry is written under one address
    # layout and looked up under another. Hash the element values instead, and feed the whole array
    # rather than head/tail: there is no numeric reduction below for this dtype, so head/tail would
    # be the only content-bearing input and every middle-row difference would collide.
    if arr.dtype.kind == "O":
        h.update(repr(arr.tolist()).encode("utf-8", "backslashreplace"))
        return str(h.hexdigest())
    # Head / tail row bytes. ndim==0 cannot be sliced; hash the raw bytes.
    if arr.ndim == 0:
        h.update(array_buffer(arr))
    else:
        head_n = min(n_summary_rows, arr.shape[0])
        tail_n = min(n_summary_rows, arr.shape[0])
        h.update(array_buffer(arr[:head_n]))
        h.update(array_buffer(arr[-tail_n:]))
    # Fixed-width strings, bytes and datetimes have no numeric reduction below, so head/tail would be the only content-bearing input and every middle-row
    # difference would collide (as for object arrays above): hash the whole buffer.
    if arr.dtype.kind in ("U", "S", "M", "m", "V"):  # "V": structured/void rows have no numeric reduction either (audit 29-F4)
        h.update(array_buffer(np.ascontiguousarray(arr)))
        return str(h.hexdigest())
    # NaN / inf make the per-column sum/min/max below NaN/inf, so interior rows would go unhashed: hash the whole buffer instead (53-F7).
    if arr.dtype.kind in ("f", "c") and not bool(np.isfinite(arr).all()):
        h.update(b"nonfinite")
        h.update(array_buffer(np.ascontiguousarray(arr)))
        return str(h.hexdigest())
    if arr.dtype.kind == "b":
        arr = arr.astype(np.uint8)  # bool: sums over the 0/1 values, like any numeric column
    # Per-column statistics. For numeric dtypes use sum/min/max; for non-numeric
    # (object/string) fall back to a representative-bytes hash of each column.
    if arr.ndim >= 2 and np.issubdtype(arr.dtype, np.number):
        # Promote to float64 once for numerical stability (sums of small floats can
        # accumulate differently in float32 between machines).
        col_axis = tuple(range(arr.ndim - 1))
        col_sum = np.asarray(arr.sum(axis=col_axis, dtype=np.float64)).ravel()
        col_min = np.asarray(arr.min(axis=col_axis)).astype(np.float64, copy=False).ravel()
        col_max = np.asarray(arr.max(axis=col_axis)).astype(np.float64, copy=False).ravel()
        h.update(array_buffer(col_sum))
        h.update(array_buffer(col_min))
        h.update(array_buffer(col_max))
    elif arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
        # 1-D numeric: a single sum/min/max triplet.
        triplet = np.array(
            [float(arr.sum(dtype=np.float64)), float(arr.min()), float(arr.max())],
            dtype=np.float64,
        )
        h.update(array_buffer(triplet))
    return str(h.hexdigest())


def hash_object(obj: Any) -> str:
    """Deterministic hash for hashable / JSON-able objects (params dicts, etc).

    Keys are sorted before encoding, so dict ordering does not change the hash. The bytes come from the hand-rolled ``_feed`` encoder in this module, NOT from pickle -- an earlier docstring said "pickle protocol 0", which would imply pickle's stability guarantees. ``_feed``'s last-resort branch is ``repr(obj)``, which is NOT stable across runs for most objects, so a new type added to a params dict needs an explicit ``_feed`` branch rather than being assumed handled
    of dicts/sets. For the input regime here (params dicts of scalars, tuples,
    booleans, ints) the pickle bytes are deterministic across Python runs.
    For dicts specifically we sort keys to avoid hash drift between dict-insertion
    orders.
    """
    h = _hasher()
    _feed(h, obj)
    return str(h.hexdigest())


def _feed(h: "hashlib._Hash", obj: Any) -> None:
    """Recursively feed an object into the hasher with a stable byte encoding."""
    if obj is None:
        h.update(b"N\0")
    elif isinstance(obj, bool):
        h.update(b"B" + (b"\x01" if obj else b"\x00"))
    elif isinstance(obj, int):
        h.update(b"I")
        # Variable-length signed encoding so arbitrary-size python ints (e.g. PCG64 bit-generator
        # state values, which are 128-bit and overflow a fixed 16-byte signed slot) hash without
        # raising ``OverflowError``. Length-prefixed so concatenation cannot collide.
        n = int(obj)
        nbytes = max(1, (n.bit_length() + 8) // 8)
        h.update(struct.pack("<I", nbytes))
        h.update(n.to_bytes(nbytes, "little", signed=True))
    elif isinstance(obj, float):
        h.update(b"F")
        h.update(struct.pack("<d", obj))
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        b = bytes(obj)
        h.update(b"b" + struct.pack("<Q", len(b)) + b)
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        h.update(b"s" + struct.pack("<Q", len(b)) + b)
    elif isinstance(obj, dict):
        h.update(b"D" + struct.pack("<Q", len(obj)))
        # Sort by repr of key for deterministic order even across mixed-type keys.
        for k in sorted(obj, key=lambda x: repr(x)):
            _feed(h, k)
            _feed(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        tag = b"L" if isinstance(obj, list) else b"T"
        h.update(tag + struct.pack("<Q", len(obj)))
        for item in obj:
            _feed(h, item)
    elif isinstance(obj, set):
        h.update(b"S" + struct.pack("<Q", len(obj)))
        for item in sorted(obj, key=lambda x: repr(x)):
            _feed(h, item)
    elif isinstance(obj, np.ndarray):
        # Defer to the summary hasher so arrays nested inside dicts/tuples
        # don't drag the full bytes into the hash.
        h.update(b"A")
        h.update(hash_array_summary(obj).encode("ascii"))
    elif hasattr(obj, "tolist"):
        # numpy scalars (np.int64, np.float32, ...) and 0-D arrays.
        _feed(h, obj.tolist())
    else:
        # Last resort: repr() the object. Not stable across Python runs for
        # arbitrary types -- caller should only pass hashable primitives.
        h.update(b"R")
        h.update(repr(obj).encode("utf-8", errors="replace"))


def compose_key(*parts: str) -> str:
    """Compose multiple hash parts into one stable cache key.

    Joins with a separator that never appears in a hex digest, then re-hashes
    so the final filename is fixed-width. Re-hashing also means the cache
    filename doesn't grow with the number of parts; long composite keys stay
    short on disk.
    """
    if not parts:
        raise ValueError("compose_key requires at least one part")
    h = _hasher()
    for p in parts:
        b = str(p).encode("utf-8")
        h.update(struct.pack("<Q", len(b)))
        h.update(b)
    return str(h.hexdigest())


class DiskCache:
    """Content-addressable disk cache with LRU eviction.

    All entries live under ``cache_dir`` as files named ``<key>.pkl``. Hits
    use ``pickle.load`` with protocol 5 buffer support; misses return ``None``
    (the caller is responsible for the actual compute + ``put``).

    Eviction is best-effort: on ``put``, if the total directory size exceeds
    ``max_size_bytes`` after the write, the oldest files (by mtime) are
    removed until the cap is met. Two parallel writers may transiently push
    the cache over cap; the next ``put`` from either reclaims.

    ``put`` for the SAME key is safe across threads in this process: the
    payload's ``os.replace`` and its ``write_sidecar`` call are serialized
    per-key (see ``_key_locks``), so a thread's stale digest can never land
    after a later thread's payload replace (which would otherwise make
    ``get`` intermittently raise ``PickleVerificationError`` for an entry
    that was, in fact, written correctly by the last writer). This mirrors
    ``pyutilz.core.safe_pickle.safe_dump``'s per-path lock. Across processes
    the contract is unchanged: atomic rename means a partial write never wins.

    Create (or reuse) a disk cache rooted at ``cache_dir`` with an LRU cap of ``max_size_bytes``.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = int(max_size_bytes)
        # Track hit / miss / evict counts so callers can report the cache impact
        # without instrumenting every site.
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        # Per-key locks so a (payload replace, sidecar write) pair is atomic as a unit across
        # threads sharing this instance -- see the class docstring.
        self._key_locks: dict = {}
        self._key_locks_guard = threading.Lock()

    def __getstate__(self):
        """Excludes the unpicklable ``threading.Lock`` objects (``_key_locks`` holds per-key
        locks too); ``__setstate__`` rebuilds both fresh."""
        state = self.__dict__.copy()
        del state["_key_locks"]
        del state["_key_locks_guard"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._key_locks = {}
        self._key_locks_guard = threading.Lock()

    def _get_key_lock(self, key: str) -> threading.Lock:
        """Return the lock for ``key``, creating it on first use."""
        with self._key_locks_guard:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[key] = lock
            return lock

    def _key_path(self, key: str) -> Path:
        """File path under ``cache_dir`` for ``key``.

        ``key`` is meant to be a content-addressable hash (per the module docstring: "Content-addressable,
        NOT path-keyed"), but nothing previously enforced that -- a key containing ``..``/path separators
        (e.g. ``"../evil"``) resolved OUTSIDE ``cache_dir``, writing/reading the pickle (and its .sha256
        sidecar) wherever the traversal pointed. Every internal caller already produces safe hex digests
        via ``hash_object``/``compose_key``/``hash_array_summary``, so this never fired in-repo, but the
        class is a shared, widely-reused (99+ call sites) public utility whose ``get``/``put`` accept an
        arbitrary ``str``.
        """
        candidate = (self.cache_dir / f"{key}.pkl").resolve()
        cache_root = self.cache_dir.resolve()
        if cache_root not in candidate.parents:
            raise ValueError(f"DiskCache: key {key!r} resolves outside cache_dir ({candidate} not under {cache_root}); refusing.")
        return candidate

    def get(self, key: str) -> Optional[Any]:
        """Return the cached value for ``key``, or ``None`` on miss.

        On hit, the file's mtime is touched (best-effort) so LRU eviction
        considers it recently-used. Touch failure is non-fatal.
        """
        path = self._key_path(key)
        if not path.exists():
            self.misses += 1
            return None
        try:
            # Fail CLOSED by default: a cache file with no .sha256 sidecar is refused so a payload planted in the cache dir is never
            # unpickled silently. The MLFRAME_ALLOW_UNVERIFIED_PICKLE env var remains the only opt-in to the legacy permissive path.
            value = safe_load(str(path))
        except PickleVerificationError as exc:
            # Sidecar digest mismatch -- payload bytes diverged from the
            # hash recorded at put-time. Treat as a corrupt cache entry
            # (third-party tampering, mid-rename crash on a non-atomic
            # FS, or just a truncated copy) and drop both files so the
            # next put rebuilds cleanly. Mirrors the legacy bare-pickle
            # corrupt-entry handling that the safe_pickle migration
            # otherwise side-steps.
            logger.debug("DiskCache: sidecar verification failed for %s: %s; removing", path, exc)
            try:
                path.unlink()
            except OSError:
                pass
            try:
                Path(str(path) + ".sha256").unlink()
            except OSError:
                pass
            self.misses += 1
            return None
        except (pickle.UnpicklingError, EOFError, OSError, AttributeError, ImportError, TypeError, ValueError, IndexError, KeyError) as exc:
            # Corrupt entry (e.g. mid-rename crash on a non-atomic FS), or one whose class was renamed or removed since it was written
            # (AttributeError / ImportError while unpickling). Drop the file so the next put rebuilds cleanly, instead of raising out of get()
            # in the middle of a run (audit 29-F11).
            logger.debug("DiskCache: corrupt entry %s (%s); removing", path, exc)
            try:
                path.unlink()
            except OSError:
                pass
            try:
                Path(str(path) + ".sha256").unlink()
            except OSError:
                pass
            self.misses += 1
            return None
        try:
            os.utime(path, None)
        except OSError:
            pass
        self.hits += 1
        logger.debug("DiskCache: hit key=%s", key)
        return value

    def put(self, key: str, value: Any) -> None:
        """Atomically write ``value`` under ``key`` and LRU-evict if over cap.

        Write strategy:
          1. Pickle to a ``tmp_<uuid>.pkl`` file in the same directory.
          2. ``os.replace`` to the final ``<key>.pkl``. Atomic on POSIX and
             on Windows when source + destination share the filesystem.

        If the post-write directory size exceeds the cap, oldest files (by
        mtime) are removed until back under cap. The just-written file is
        protected from eviction in the same call (it would be wasteful to
        evict the entry the caller just paid to compute).
        """
        path = self._key_path(key)
        tmp_name = f"tmp_{uuid.uuid4().hex}.pkl"
        tmp_path = self.cache_dir / tmp_name
        # The payload goes to a uuid-named temp file that no other thread can touch, so the write runs outside the key lock.
        # Only the publish (rename and sidecar) is serialised under it.
        try:
            with open(tmp_path, "wb") as f:
                pickle.dump(value, f, protocol=_PICKLE_PROTOCOL)
        except Exception as exc:  # any pickling failure (a TypeError on a lock included), not only the two it was written for (audit 29-F10)
            # The temp file is removed here: eviction never reclaims tmp_ files, so a leftover one would stay in the cache dir for good.
            logger.warning("DiskCache: could not pickle the value for key=%s (%s); nothing was cached", key, exc)
            try:
                tmp_path.unlink()
            except OSError:
                pass
            return
        with self._get_key_lock(key):
            try:
                os.replace(tmp_path, path)
                try:
                    write_sidecar(str(path))
                except OSError as exc:
                    logger.debug("DiskCache: sidecar write failed for %s: %s", path, exc)
            except OSError as exc:
                logger.debug("DiskCache: put failed for key=%s: %s", key, exc)
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
                return
        self._evict_if_needed(protect=path)

    def _evict_if_needed(self, protect: Optional[Path] = None) -> None:
        """LRU-evict by file mtime until total size <= max_size_bytes."""
        files = []
        total = 0
        try:
            with os.scandir(self.cache_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    # Skip tmp files mid-write (not part of the durable cache yet).
                    if entry.name.startswith("tmp_"):
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    files.append((st.st_mtime, st.st_size, Path(entry.path)))
                    total += st.st_size
        except OSError as _exc:
            logger.debug("_evict_if_needed fell back to its default after %s", type(_exc).__name__)
            return
        if total <= self.max_size_bytes:
            return
        files.sort(key=lambda r: r[0])  # oldest first
        _protected: set = set()
        if protect is not None:
            _p = protect.resolve()
            _protected = {_p, _p.with_suffix(_p.suffix + ".sha256")}
        for _mtime, size, fpath in files:
            if total <= self.max_size_bytes:
                break
            # Protect the entry's SIDECAR too, not just its payload. `<key>.sha256` is a separate file, so an
            # eviction pass triggered by the very `put` that wrote it could delete the sidecar while sparing the
            # payload -- and the next `get` then fails closed with PickleVerificationError, deletes BOTH files,
            # and the expensive compute the caller just paid for is repeated.
            if protect is not None and fpath.resolve() in _protected:
                continue
            try:
                fpath.unlink()
                total -= size
                self.evictions += 1
            except OSError:
                pass

    def clear(self) -> None:
        """Remove every entry in the cache directory.

        Used by tests and by callers that want to invalidate everything on
        a schema migration. Does not touch the directory itself, so the
        instance stays valid for subsequent puts.
        """
        try:
            with os.scandir(self.cache_dir) as it:
                for entry in it:
                    if entry.is_file():
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            pass
        except OSError:
            pass

    def total_size(self) -> int:
        """Sum of file sizes under cache_dir, ignoring tmp_ in-flight writes."""
        total = 0
        try:
            with os.scandir(self.cache_dir) as it:
                for entry in it:
                    if entry.is_file() and not entry.name.startswith("tmp_"):
                        try:
                            total += entry.stat().st_size
                        except OSError:
                            pass
        except OSError:
            pass
        return total
