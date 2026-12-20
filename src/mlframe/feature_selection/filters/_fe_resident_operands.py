"""Fit-constant FE operand resident-device cache.

Under ``MLFRAME_FE_GPU_STRICT`` the GPU twins are applied, but several of them re-upload the SAME host fit-constant operands (the label ``y``, the conditioning
support ``z``, and the base feature columns the candidate matrices are built from) on EVERY call. An H2D instrumentation of a 250k F2 strict fit (monkeypatch of
``cupy.asarray``/``cupy.array`` logging shape/dtype/caller) showed the leak concretely: the fit-constant operands are uploaded dozens of times per fit (e.g.
``_resident_candidate_mi.py:153`` base operand columns 80x / 140 MB, ``_orth_mi_backends.py:315`` y 54x / 86 MB, the ``_mi_greedy_cmi_fe`` y/z sites ~120x). The
candidate matrices themselves are generated ON device (no host source) and are transient - they MUST NOT be cached. Only the fit-constant base operands / y / z
are uploaded once and reused.

The cache is keyed PURELY on a content fingerprint (shape + dtype + a cheap copy-free O(n) content hash), NOT on the caller's role discriminator. An H2D audit
of a 1M strict-resident fit (monkeypatch of ``resident_operand`` counting misses by content signature) showed 615 MB / 90 ops - 65% of the operand H2D - were
CROSS-ROLE re-uploads of IDENTICAL content: the label ``y`` is uploaded by ~6 roles (``cmi_y`` / ``card_y`` / ``fixedyz_y`` / ``y_mi_classif`` / ``orth_uni_y``
/ ``cmi_greedy_y_fixed``) and the conditioning support ``z`` by 3 (``cmi_z`` / ``card_z`` / ``fixedyz_z``), each a separate upload under the old ``(role, shape,
dtype)`` key. Keying on the content signature collapses every same-content upload to ONE resident device buffer shared across all roles. The content hash is
exactly what already guarded against id recycling (a recycled ``id()`` with different VALUES aliasing a stale buffer), so keying on it directly is strictly
safer than the old key. Operands are fit-constant INPUTS consumed READ-ONLY by the MI / CMI / entropy / ``.max()`` kernels (FE generation writes to fresh output
buffers, never the operands - verified: no in-place mutation of any ``resident_operand`` result), so one shared buffer per content is correct and
selection-IDENTICAL.

This mirrors the proven y/z resident cache in ``info_theory/_cmi_cuda.py`` (``_resident_upload`` / ``_CMI_RESIDENT_CACHE``). On a hit the cached device array is
returned; on a miss the operand is uploaded in the FINAL kernel dtype (so repeated ``astype`` collapse) and cached. Bounded by an LRU (the single COLDEST entry
is evicted on overflow, NOT the whole table - a clear-all forces a re-upload storm of the still-hot operands); NEVER ``free_all_blocks`` (that is the mempool
teardown's job). Cleared at FE-step teardown alongside the mempool free + the cmi resident cache.

Pickle-safe: this cache is module-level and NEVER stored on an MRMR instance (mirrors ``_cmi_cuda``'s note).
"""

import contextlib as _contextlib
import functools
import logging
from mlframe.utils.env_flags import env_reader
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional
from collections.abc import Sequence

import numpy as _np

from mlframe.utils.log_throttle import log_throttle

from . import _fe_placement_ledger as _ledger
from ._device_row_split import split_rows

logger = logging.getLogger(__name__)

# _FE_RESIDENT_OPERANDS used to be read/evicted with no lock while multi_gpu_fe_batch_mi's ThreadPoolExecutor calls into it concurrently from every device
# thread - the same unlocked-cache class flagged repeatedly elsewhere this audit wave.
_FE_RESIDENT_OPERANDS_LOCK = threading.RLock()

try:
    from numba import njit as _njit

    @_njit(cache=True, nogil=True)
    def _njit_content_hash(words: "_np.ndarray", tail: "_np.ndarray") -> int:
        """MurmurHash3-finalizer-mixed 64-bit hash over a buffer viewed as uint64 words + <=7 tail bytes. Copy-free (numba reads the array buffer directly) and ~3x the
        ``hash(tobytes())`` fallback (677 vs 2054 us on a 300k-f64 operand) with strong avalanche so the stale-alias collision guard is preserved."""
        h = _np.uint64(1469598103934665603)
        prime = _np.uint64(1099511628211)
        for i in range(words.shape[0]):
            k = words[i]
            k ^= k >> _np.uint64(33)
            k *= _np.uint64(0xFF51AFD7ED558CCD)
            h ^= k
            h *= prime
        for j in range(tail.shape[0]):
            h ^= _np.uint64(tail[j])
            h *= prime
        h ^= h >> _np.uint64(33)
        h *= _np.uint64(0xC4CEB9FE1A85EC53)
        h ^= h >> _np.uint64(33)
        return int(h)

except Exception as e:  # best-effort: numba optional; the tobytes fallback below is the same content hash, only slower
    logger.debug("numba unavailable, falling back to tobytes-based content hash: %s", e)
    _njit_content_hash = None

# Copy-free content hash. The signature must O(n)-hash the WHOLE operand buffer to guard against a same-shape/dtype operand with different VALUES aliasing a stale
# device buffer (see resident_operand). The old ``hash(host.tobytes())`` walked the buffer AND allocated a full host copy first (an ~8 MB tobytes churn for a
# 1M-row f64 operand). ``xxh3_64`` walks the array buffer directly via the buffer protocol - no intermediate bytes copy - at ~8x the throughput, and stays in the
# SAME 64-bit collision domain as the old key (shape + dtype-str still split the space; a 64-bit content hash collides no more than Python's siphash-based
# ``hash(bytes)`` did), so keying on it is exactly as safe against a stale-buffer alias. If xxhash is absent, or the array is not C-contiguous (buffer protocol
# would reject it), fall back to the original tobytes hash.
_xxh3_64: Optional[Callable] = None
try:
    import xxhash as _xxhash

    _xxh3_64 = _xxhash.xxh3_64_intdigest
except Exception as e:  # nosec B110 - xxhash optional: correctness identical via the tobytes fallback, only the copy churn returns
    logger.debug("xxhash unavailable, falling back to njit/tobytes content hash: %s", e)


def _content_hash(host: Any) -> int:
    """O(n) content hash of a host operand, copy-free when possible (see module note on the collision domain).

    Accepted risk: the key is 64 bits (the key also carries shape and dtype), so two same-shape same-dtype operands whose hashes collide
    would share a stale device buffer, with probability about 2**-64 per pair. This is deliberate for a per-upload hot path; the sibling
    ``_fe_accuracy_gate._baseline_cv_key`` uses a 128-bit-or-wider digest because a wrong hit there returns a cached score for a whole fit.
    """
    if _xxh3_64 is not None and host.flags["C_CONTIGUOUS"]:
        return int(_xxh3_64(host))
    # xxhash-absent fallback: copy-free njit word hash (~3x the tobytes path) when the array is C-contiguous.
    if _njit_content_hash is not None and host.flags["C_CONTIGUOUS"]:
        b = host.view(_np.uint8).reshape(-1)
        nwords = b.shape[0] // 8
        words = b[: nwords * 8].view(_np.uint64)
        tail = b[nwords * 8 :]
        return int(_njit_content_hash(words, tail))
    return hash(host.tobytes())


# HASH MEMO (.md #6): the docstring below used to document this as unaddressed - "the fit-constant y/z are re-hashed on every role's call". A full caller-side
# handle-threading rewrite (upload y/z ONCE at the FE-step entry and hand every one of the ~9 documented roles the same resident cupy array by reference) would
# touch every call site in this file AND _cmi_cuda.py; instead, memoize the O(n) HASH itself keyed on the host array's id(), mirroring the identical
# id()-plus-weakref-plus-shape/dtype guard convention info_theory._cmi_cuda._cmi_forder_view already uses for its own per-fit cache. When the SAME y/z object is
# handed to ``resident_operand``/``resident_qbin_codes`` across every role each round (the common case: same dtype request, already contiguous ->
# ``np.asarray``/``astype(copy=False)``/ ``ascontiguousarray`` all return the identical object, not a fresh copy), the hash is computed ONCE per fit instead of
# once per role-call. A recycled id (the original array GC'd, a new one allocated at the same address) fails the ``ref() is host`` check and falls back to a full
# recompute - never a stale hash for different content.
import weakref as _weakref

_HASH_MEMO: "OrderedDict" = OrderedDict()  # id(host) -> (weakref, shape, dtype_str, hash)
_HASH_MEMO_MAX_ENTRIES = 65536  # safety bound only: an entry is a weakref and a hash and goes away with its array (weakref callback below), so the table follows the number of live columns
# Callers hash outside _FE_RESIDENT_OPERANDS_LOCK (the hash is the O(n) part), so concurrent FE threads reorder and evict this
# OrderedDict at once. This lock covers only the dict operations, never the hash itself.
_HASH_MEMO_LOCK = threading.Lock()


def _forget_hash(key: int, ref: Any) -> None:  # called as partial(key)(ref)
    """Weakref callback: drop the memo entry of a collected array (only when the entry is still the one this reference made, not a newer array at the recycled id)."""
    with _HASH_MEMO_LOCK:
        ent = _HASH_MEMO.get(key)
        if ent is not None and ent[0] is ref:
            del _HASH_MEMO[key]


_PROBE_POINTS = 257


@functools.lru_cache(maxsize=64)
def _probe_index(n: int) -> Any:
    """The ~257 evenly spaced element positions (first and last included) probed in an operand of ``n`` elements; they depend on ``n`` alone."""
    return _np.unique(_np.linspace(0, n - 1, min(n, _PROBE_POINTS)).astype(_np.intp))


def _content_probe(host: Any) -> bytes:
    """Bytes of ~257 evenly spaced elements (incl. first and last): a cheap O(1) check that catches an in-place refill of a memoized operand."""
    n = int(host.size)
    if n == 0:
        return b""
    idx = _probe_index(n)
    flat = host.reshape(-1) if host.flags["C_CONTIGUOUS"] else host.flat  # a view for a contiguous array, never a copy of the whole operand
    return bytes(flat[idx].tobytes())


def _content_hash_memoized(host: Any) -> int:
    """``_content_hash(host)``, memoized on ``id(host)`` with a weakref+shape/dtype recycled-id guard. Falls back to a full recompute whenever the object identity,
    shape, or dtype does not match the cached entry (a genuinely different array, or the SAME id recycled with different content)."""
    key = id(host)
    with _HASH_MEMO_LOCK:
        ent = _HASH_MEMO.get(key)
        if ent is not None:
            ref, shape, dtype_str, h, probe = ent
            # The probe re-reads a sample of the live buffer: an operand refilled IN PLACE (same object, same shape/dtype) must not keep its old hash,
            # or the resident cache would hand back the stale device buffer. (A sampled check: a refill that leaves every probed element unchanged is not seen.)
            if ref() is host and shape == host.shape and dtype_str == host.dtype.str and probe == _content_probe(host):
                _HASH_MEMO.move_to_end(key)  # LRU: this identity is hot
                return int(h)
        h = _content_hash(host)
        _HASH_MEMO[key] = (_weakref.ref(host, functools.partial(_forget_hash, key)), host.shape, host.dtype.str, h, _content_probe(host))
        if len(_HASH_MEMO) > _HASH_MEMO_MAX_ENTRIES:
            # evict-ok: memo; a miss recomputes the value
            _HASH_MEMO.popitem(last=False)  # evict ONLY the coldest entry, never the whole table
    return h


def clear_hash_memo() -> None:
    """Drop the id()-keyed hash memo (call at FE-step teardown; mirrors the other resident caches)."""
    with _HASH_MEMO_LOCK:
        _HASH_MEMO.clear()


# content signature (shape + dtype-str + content hash)  ->  device_array. OrderedDict gives O(1) LRU: hits
# move-to-end (hot), overflow pops the front (coldest).
_FE_RESIDENT_OPERANDS: "OrderedDict" = OrderedDict()
_RESIDENT_BYTES = [
    0
]  # bytes held by _FE_RESIDENT_OPERANDS, kept under its lock at every insert / pop / clear (the eviction check summed all entries on every upload: 245 us at 190 entries)
_BIGGEST_SEEN = [0]  # the largest operand uploaded so far (an upper bound of any entry's size; only grows)


# Bound: content-keyed, so entries == DISTINCT fit-constant operands live this fit. A 1M strict-resident fit touched 118 distinct contents (~330 MB) over its
# lifetime; 192 holds that whole working set with headroom so nothing hot is ever evicted (and the operands are <=200k-row subsample columns, a few MB each ->
# ~330 MB of VRAM worst case, comfortable alongside the chunked candidate buffers on a 4 GB card). On overflow the LRU evicts only the single coldest entry (a
# fit-scoped re-upload of that one if reused), never the whole table.
def _entries_from_env() -> int:
    """Entry cap of the operand cache: ``MLFRAME_FE_RESIDENT_MAX_ENTRIES`` (default 192). The byte budget still applies, so a larger cap only lets a frame's raw columns stay resident through the fit."""
    import os

    raw = os.environ.get("MLFRAME_FE_RESIDENT_MAX_ENTRIES", "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else 192


_MAX_ENTRIES = _entries_from_env()


#: Share of the device memory the resident operands may hold together.


def _resident_bytes_budget(cp: Any) -> int:
    """Bytes the resident-operand cache may hold: what it holds now plus the memory free above the cushion and the headroom of the next dispatch (a fixed 1 GB without device information)."""
    from ._device_budget import cache_budget

    return cache_budget(cp, _RESIDENT_BYTES[0])


_read_resident_operands_switch = env_reader(
    "MLFRAME_FE_RESIDENT_OPERANDS"
)  # read on every resident_operand call (about 10 000 per fit): the live reader, not os.environ.get


def _disabled() -> bool:
    """Whether the resident-operand cache is disabled via ``MLFRAME_FE_RESIDENT_OPERANDS`` (diagnostic A/B switch, default on)."""
    # Diagnostic A/B switch only (default ON): MLFRAME_FE_RESIDENT_OPERANDS=0 forces a fresh upload every call
    # to reproduce the pre-cache H2D churn for the wall/util A/B. NOT a perf gate - always on in prod.
    raw = _read_resident_operands_switch()
    return raw is not None and raw.strip().lower() in ("0", "false", "off", "no")


_CACHE_POOL: dict = {}


def _cache_allocator(cp: Any) -> Any:
    """Context in which the cache's device arrays are allocated: a pool of their own, outside the memory limit of the stage pool the calling thread works in, so a resident column neither takes its share nor trips its limit (``MLFRAME_FE_RESIDENT_OWN_POOL=0`` turns it off). Inside the limit the cache took the room of the ensemble scorers at 1000 columns and sent copula, KSG, dCor and HSIC to the host: 2000 columns took 16, 36, 8 and 6 s there, 4.4, 4.1, 2.3 and 0.5 s on the device."""
    import contextlib
    import os

    if os.environ.get("MLFRAME_FE_RESIDENT_OWN_POOL", "1").strip().lower() in ("0", "false", "off", "no"):
        return contextlib.nullcontext()
    with _FE_RESIDENT_OPERANDS_LOCK:
        pool = _CACHE_POOL.get("pool")
        if pool is None:
            pool = _CACHE_POOL["pool"] = cp.cuda.MemoryPool()
    return cp.cuda.using_allocator(pool.malloc)


#: Largest narrow + wide pair (bytes) of one operand that is widened on the device: both are alive at once there, so a big array keeps the host-side conversion.
_DEVICE_WIDEN_MAX_BYTES = 64 << 20


def _widens_on_device(src: Any, target: Any) -> bool:
    """Whether the host array ``src`` is best converted to ``target`` on the device: the conversion is an exact widening (single to double precision, ``int8`` to ``int64``) and the narrow plus the wide copy
    are small enough to sit on the device together. The bus then carries the narrow bytes."""
    s, t = _np.dtype(src.dtype), _np.dtype(target)
    return bool(s != t and s.itemsize < t.itemsize and _np.can_cast(s, t, "safe") and int(src.size) * (s.itemsize + t.itemsize) <= _DEVICE_WIDEN_MAX_BYTES)


def _upload_as(cp: Any, src: Any, target: Any, contiguous: bool = True) -> Any:
    """The device array of the host array ``src`` as ``target``: an exact widening happens on the device (the narrow bytes cross the bus), anything else is converted on the host first."""
    if _widens_on_device(src, target):
        return cp.asarray(_np.ascontiguousarray(src) if contiguous else src).astype(target)
    host = src.astype(target, copy=False)
    return cp.asarray(_np.ascontiguousarray(host) if contiguous else host)


def resident_operand(arr: Any, key: Any, *, dtype: Any = None, contiguous: bool = True) -> Any:
    """Return a cached device copy of host ``arr`` (uploaded ONCE per fit), keyed on its CONTENT.

    ``key`` is a ROLE label (e.g. ``"cmi_y"``, ``("op", col_name)``) retained only for call-site readability and A/B tracing: it is NOT part of the cache key. The
    key is the content signature (shape + dtype + a copy-free content hash), so the SAME fit-constant content uploaded under different roles (the label ``y`` by
    cmi_y / card_y / fixedyz_y / y_mi_classif / ...; the support ``z`` by cmi_z / card_z / fixedyz_z) shares ONE resident device buffer instead of one upload per
    role - the 65%-of-operand-H2D cross-role re-upload leak (see module docstring). The content hash is copy-free (``xxh3_64`` over the array buffer, tobytes
    fallback for non-contiguous / no-xxhash), in the same 64-bit collision domain as before.
    NOTE (2026-07-21,.md #6): the O(n) HASH of the fit-constant
    ``y`` / ``z`` is now memoized on the host array's ``id()`` (``_content_hash_memoized``, weakref
    + shape/dtype recycled-id guard) - when the SAME object is handed to this function across every
    role each round (the common case), the hash is computed ONCE per fit instead of once per role-call. A full caller-side upload-dedup (upload y/z ONCE at the
    FE-step entry and pass the resident handle directly, skipping ``resident_operand`` entirely for them) would still remove the dict-lookup itself; that is a
    bigger caller-side plumbing change across ~9 call sites in this file and ``_cmi_cuda.py``, left as further future work. ``dtype`` (optional) is the FINAL dtype
    the kernel needs (e.g. the device float dtype / ``np.int64``); caching in that dtype collapses repeated ``astype(copy=False)`` calls AND keeps two roles that
    want the same values in different dtypes as distinct (correct) entries.

    The content hash both deduplicates and guards correctness: a same-shape operand with different VALUES (or a recycled host id) gets a different signature -> a
    fresh upload, never a stale-buffer alias. The hash is pure CPU and far cheaper than the H2D it guards. Operands are read-only inputs, so the shared buffer is
    safe; returned bytes are identical -> selection-IDENTICAL.
    """
    import cupy as cp
    from mlframe.utils.cupy_pinned import install_pinned_policy

    install_pinned_policy()
    import numpy as np

    if isinstance(arr, cp.ndarray):  # already on the device: nothing to upload or cache, only the dtype and layout the caller asked for (np.asarray of it raised, and the caller fell back to the host)
        dev = arr.astype(np.dtype(dtype), copy=False) if dtype is not None else arr
        return cp.ascontiguousarray(dev) if contiguous else dev
    src = np.asarray(arr)
    target = np.dtype(dtype) if dtype is not None else src.dtype

    if _disabled():
        return _upload_as(cp, src, target, contiguous)

    # The key is the content of the array the caller passed, with its dtype and the target dtype: the conversion is a pure function of those, so equal keys
    # give equal device bytes. Hashing the caller's array (not the converted copy) lets ``_content_hash_memoized`` serve a fit-constant column passed again by
    # identity; a float32 column asked for as float64 used to be copied and hashed in full on every call. The copy and the upload happen only on a miss.
    device_id = int(cp.cuda.Device().id)
    sig = (device_id, src.shape, target.str, src.dtype.str, bool(contiguous), _content_hash_memoized(src))
    with _FE_RESIDENT_OPERANDS_LOCK:
        g = _FE_RESIDENT_OPERANDS.get(sig)
        if g is not None:
            _FE_RESIDENT_OPERANDS.move_to_end(sig)  # LRU: this content is hot
            return g
    with _cache_allocator(cp):
        g = _upload_as(cp, src, target, contiguous)
    return _insert_resident(cp, sig, g)


#: Sigs of the entries kept as ``low_value`` (a second reader of a small block, 25-35 MB at 100000 x 1000): the first to go when another dispatch or a larger shared matrix needs the room.
_LOW_VALUE_SIGS: set = set()


def _headroom_bytes(nbytes: int) -> int:
    """The room the cache leaves free above the cushion when it keeps ``nbytes`` more: what the next stage is likely to ask, measured on this fit and not a share of the card. It is the larger of the biggest request a
    dispatch has made so far (``peak_request_bytes``) and room for two more operands of the biggest size the cache has seen. A card of any size reads the same rule: 100 MB matrices leave 200 MB or a stage's own peak, not
    a quarter of 180 GB. What the headroom misses is covered by the pressure valve (the cushion check evicts cache entries, low-value ones first, before it declines a dispatch).
    """
    from ._fe_gpu_vram import peak_request_bytes

    return max(int(peak_request_bytes()), 2 * max(int(_BIGGEST_SEEN[0]), int(nbytes)))


def _may_grow(cp: Any, nbytes: int, headroom: "int | None" = None) -> bool:
    """Whether the cache may hold one more operand of ``nbytes``: the card has ``nbytes`` plus the headroom (``_headroom_bytes`` unless given) free above the cushion."""
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    reserve = _headroom_bytes(int(nbytes)) if headroom is None else int(headroom)
    return bool(fe_gpu_has_vram_cushion(int(nbytes) + reserve, sizing=True))


def _is_resident(cp: Any, src: Any) -> bool:
    """Whether the cache already holds the device copy of ``src`` (a contiguous host array uploaded as its own dtype)."""
    sig = (int(cp.cuda.Device().id), src.shape, src.dtype.str, src.dtype.str, True, _content_hash_memoized(src))
    with _FE_RESIDENT_OPERANDS_LOCK:
        return sig in _FE_RESIDENT_OPERANDS


def resident_cached(arr: Any) -> Any:
    """The device copy of the host array ``arr`` the cache already holds (as its own dtype), or ``None``; nothing is uploaded."""
    import cupy as cp

    src = _np.asarray(arr)
    if _disabled() or not src.flags.c_contiguous or not src.size:
        return None
    sig = (int(cp.cuda.Device().id), src.shape, src.dtype.str, src.dtype.str, True, _content_hash_memoized(src))
    with _FE_RESIDENT_OPERANDS_LOCK:
        g = _FE_RESIDENT_OPERANDS.get(sig)
        if g is not None:
            _FE_RESIDENT_OPERANDS.move_to_end(sig)
        return g


def resident_if_room(arr: Any, role: str, derive: "Callable[[], Any] | None" = None, *, low_value: bool = False) -> Any:
    """The device copy of the host array ``arr`` for a consumer that reads it in place; kept in the resident cache, so a second consumer of the same bytes (another stage's code matrix) does not cross the bus again, while the card keeps its reserve.

    ``derive`` builds the same bytes on the device from an array that is resident already (a transposed or padded form of a code matrix), or returns ``None``; it runs only when the cache misses and the card has the room, so the
    bytes of ``arr`` do not cross the bus. A device array of another shape or dtype than ``arr`` is not used.

    ``low_value`` marks a repeat that saves little (one more reader of a small block): it is the first entry evicted when a larger shared matrix or another dispatch needs the room, and a refusal for lack of room is not
    a warning (the ledger counts a ``skipped_low_value``). A matrix that is not ``low_value`` evicts the low-value entries before it is refused.

    Without the room (``arr`` plus the headroom free above the cushion, after the low-value entries went) the array is uploaded for this caller only, as before, and the placement ledger logs the refusal.
    """
    import cupy as cp

    src = _np.asarray(arr)
    if can_keep_resident(src, evict_low_value=not low_value, quiet=low_value):
        if derive is not None and resident_cached(src) is None:
            try:
                built = derive()
            except Exception as exc:  # best-effort: a device fault or no memory for the transient, the bytes are uploaded instead (same values)
                logger.debug("device derivation of a resident operand failed (%s: %s); uploading it", type(exc).__name__, exc)
                built = None
            if built is not None and tuple(built.shape) == tuple(src.shape) and built.dtype == src.dtype:
                sig = (int(cp.cuda.Device().id), src.shape, src.dtype.str, src.dtype.str, True, _content_hash_memoized(src))
                _ledger.note("resident_operands", "derived_on_device", int(src.nbytes))
                kept = _insert_resident(cp, sig, built)
                _mark_low_value(sig, low_value)
                return kept
        kept = resident_operand(src, role)
        if low_value:
            _mark_low_value((int(cp.cuda.Device().id), src.shape, src.dtype.str, src.dtype.str, True, _content_hash_memoized(src)), True)
        return kept
    return cp.asarray(src)


def _mark_low_value(sig: tuple, low_value: bool) -> None:
    """Remember that the entry ``sig`` is a low-value repeat (when it is in the cache)."""
    if not low_value:
        return
    with _FE_RESIDENT_OPERANDS_LOCK:
        if sig in _FE_RESIDENT_OPERANDS:
            _LOW_VALUE_SIGS.add(sig)


def can_keep_resident(arr: Any, *, evict_low_value: bool = True, quiet: bool = False) -> bool:
    """Whether :func:`resident_if_room` would keep ``arr`` on the card: it is there already, or the card has its bytes plus the headroom free above the cushion; with ``evict_low_value`` the low-value entries are evicted first
    when that makes the room (a refusal is logged by the placement ledger: a warning, or with ``quiet`` the plain ``skipped_low_value`` count of a repeat that was never worth the room).
    """
    import cupy as cp

    src = _np.asarray(arr)
    if _disabled() or not src.flags.c_contiguous or not src.size:
        return False
    if _is_resident(cp, src) or _may_grow(cp, int(src.nbytes)):
        return True
    if evict_low_value and _LOW_VALUE_SIGS and _evict_low_value(int(src.nbytes) + _headroom_bytes(int(src.nbytes))) > 0 and _may_grow(cp, int(src.nbytes)):
        return True
    _ledger.note("resident_operands", "skipped_low_value" if quiet else "refused", int(src.nbytes))
    return False


def _evict_coldest() -> int:
    """Drop the coldest resident operand (the lock is held by the caller), keep the byte total and tell the placement ledger; returns its bytes."""
    with _FE_RESIDENT_OPERANDS_LOCK:  # re-entrant: the callers already hold it
        sig, old = _FE_RESIDENT_OPERANDS.popitem(last=False)
        _LOW_VALUE_SIGS.discard(sig)
        nbytes = int(getattr(old, "nbytes", 0))
        _RESIDENT_BYTES[0] -= nbytes
        _ledger.note_evicted("resident_operands", sig, nbytes)
    return nbytes


def _evict_low_value(bytes_wanted: int) -> int:
    """Drop the coldest low-value entries until about ``bytes_wanted`` bytes are gone and give the pools' idle blocks back to the device; returns the bytes dropped."""
    freed = 0
    with _FE_RESIDENT_OPERANDS_LOCK:
        for sig in [s for s in _FE_RESIDENT_OPERANDS if s in _LOW_VALUE_SIGS]:  # the table is in least-recently-used order
            if freed >= bytes_wanted:
                break
            old = _FE_RESIDENT_OPERANDS.pop(sig)
            _LOW_VALUE_SIGS.discard(sig)
            nbytes = int(getattr(old, "nbytes", 0))
            _RESIDENT_BYTES[0] -= nbytes
            _ledger.note_evicted("resident_operands", sig, nbytes)
            freed += nbytes
    if freed:
        from ._fe_gpu_vram import _release_own_pool

        _release_own_pool()
    return freed


def _release_under_pressure(bytes_wanted: int) -> int:
    """Evict operands until about ``bytes_wanted`` bytes are dropped (a dispatch elsewhere cannot get its cushion), the low-value repeats first, then the coldest; returns the bytes dropped. What a reader still holds is
    freed when it lets go."""
    freed = _evict_low_value(bytes_wanted)
    with _FE_RESIDENT_OPERANDS_LOCK:
        while _FE_RESIDENT_OPERANDS and freed < bytes_wanted:
            freed += _evict_coldest()
    return freed


def _register_pressure_release() -> None:
    """Let the cushion check evict this cache before it declines a dispatch, and report what it holds (its operands and its pool's idle blocks)."""
    from functools import partial

    from ._fe_gpu_vram import cache_held_bytes, register_pressure_release

    register_pressure_release("resident_operands", _release_under_pressure, partial(cache_held_bytes, _FE_RESIDENT_OPERANDS_LOCK, _RESIDENT_BYTES, _CACHE_POOL))


_register_pressure_release()


def _insert_resident(cp: Any, sig: tuple, g: Any) -> Any:
    """Store the device array ``g`` under ``sig`` (the entry another thread stored meanwhile wins), evict the coldest entries past the count and byte bounds and return the stored array."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        hit = _FE_RESIDENT_OPERANDS.get(sig)
        if hit is not None:  # another thread uploaded the same content meanwhile
            return hit
        g = _FE_RESIDENT_OPERANDS.setdefault(sig, g)
        _RESIDENT_BYTES[0] += int(getattr(g, "nbytes", 0))
        _ledger.note("resident_operands", "reupload_after_evict" if _ledger.was_evicted("resident_operands", sig) else "placed", int(getattr(g, "nbytes", 0)))
        if len(_FE_RESIDENT_OPERANDS) > _MAX_ENTRIES:
            if _may_grow(cp, int(getattr(g, "nbytes", 0))):
                _ledger.note("resident_operands", "grown", int(getattr(g, "nbytes", 0)))  # the card keeps its reserve with one more operand resident
            else:
                _ledger.note("resident_operands", "refused", int(getattr(g, "nbytes", 0)))
                # evict-ok: a miss re-uploads the operand
                _evict_coldest()  # evict ONLY the coldest entry, never the whole table
        # bounded in bytes as well: 192 entries were fine at 100000 rows but up to 15 GB of columns at 10 million on a 4 GB card; the coldest go first, the newest stays
        budget = _resident_bytes_budget(cp)
        biggest = max(_BIGGEST_SEEN[0], int(getattr(g, "nbytes", 0)))
        _BIGGEST_SEEN[0] = biggest
        # the byte total is checked only when the table could exceed the budget at all: no entry seen so far is larger than ``biggest``
        while len(_FE_RESIDENT_OPERANDS) * biggest > budget and len(_FE_RESIDENT_OPERANDS) > 1 and _RESIDENT_BYTES[0] > budget:
            _evict_coldest()  # evict-ok: a miss re-uploads the operand
        return g


#: Host bytes of the columns one block upload of :func:`resident_operands` carries.
_BLOCK_UPLOAD_BYTES = 64 << 20


def _stored_frame_columns(frame: Any, names: Sequence[Any], dtype: Any) -> "list | None":
    """The frame store's device columns of ``frame[names]`` in ``dtype`` (uploaded into the store when it lacks them), or ``None`` when the store does not apply: a frame that is not pandas, a ``dtype`` left to
    the columns, a frame too big for the store's budget, a name the frame lacks."""
    if dtype is None or not hasattr(frame, "attrs"):
        return None
    try:
        from ._fe_frame_device_store import ROWS_ATTR, frame_columns, frame_fits

        if not frame_fits(len(frame), frame.shape[1], _np.dtype(dtype).itemsize):
            return None
        token = frame.attrs.get(ROWS_ATTR)
        from ._fe_frame_ops import fe_column_values
        got = frame_columns([fe_column_values(frame, c) for c in names], dtype, None if token is None else [(token, str(c)) for c in names])
    except Exception as exc:  # a name the frame lacks, a device fault: the operands are uploaded as before
        log_throttle(logger, "resident_operands.frame_store_unused", logging.WARNING, "frame store columns not used for the operands (%s: %s); they are uploaded", type(exc).__name__, exc)
        return None
    return got


def resident_operands(arrs: Sequence[Any], *, dtype: Any = None, frame: Any = None, names: "Sequence[Any] | None" = None) -> list:
    """:func:`resident_operand` of every 1-D column in ``arrs`` (same content-keyed cache and the same entries), with the columns the cache misses uploaded in blocks: one host-to-device copy per
    ``_BLOCK_UPLOAD_BYTES`` of missing columns instead of one per column (a 100000-row float32 column is 400 KB, a copy of it costs 0.4 ms of mostly call overhead). Each missing column is cached as its own
    device array (a device copy out of the block), so eviction and the byte budget account for it as before.

    ``frame`` and ``names`` (column ``j`` of ``arrs`` is ``frame[names[j]]``) let the columns the cache misses come from the frame store: the store's device column itself is entered in the cache, so the column
    is on the device once for both and crosses the bus once for every stage of the fit."""
    import cupy as cp
    import numpy as np

    from mlframe.utils.cupy_pinned import install_pinned_policy

    from ._fe_gpu_vram import staging_block_bytes

    arrs = list(arrs)
    if _disabled() or len(arrs) < 2 or any(isinstance(a, cp.ndarray) for a in arrs):  # device columns pass through resident_operand as they are
        return [resident_operand(a, ("op", j), dtype=dtype) for j, a in enumerate(arrs)]
    install_pinned_policy()
    device_id = int(cp.cuda.Device().id)
    srcs = [np.asarray(a) for a in arrs]
    if any(x.ndim != 1 for x in srcs):
        return [resident_operand(a, ("op", j), dtype=dtype) for j, a in enumerate(arrs)]
    targets = [np.dtype(dtype) if dtype is not None else x.dtype for x in srcs]
    sigs = [(device_id, x.shape, tg.str, x.dtype.str, True, _content_hash_memoized(x)) for x, tg in zip(srcs, targets)]
    out: list = [None] * len(arrs)
    missing: list = []
    with _FE_RESIDENT_OPERANDS_LOCK:
        for j, sig in enumerate(sigs):
            g = _FE_RESIDENT_OPERANDS.get(sig)
            if g is not None:
                _FE_RESIDENT_OPERANDS.move_to_end(sig)
                out[j] = g
            else:
                missing.append(j)
    pending = missing
    block_limit = staging_block_bytes(cp, _BLOCK_UPLOAD_BYTES)  # the caps, or a sixteenth of the room the pool has now when that is less
    widen_limit = staging_block_bytes(cp, _DEVICE_WIDEN_MAX_BYTES)
    if frame is not None and names is not None and len(names) == len(arrs) and missing:
        stored = _stored_frame_columns(frame, [names[j] for j in missing], dtype)
        if stored is not None and all(g.dtype == targets[j] for j, g in zip(missing, stored)):
            for j, g in zip(missing, stored):
                out[j] = _insert_resident(cp, sigs[j], g)  # the store's array itself: one copy on the device
            pending = []
    pos = 0
    while pos < len(pending):
        group = [pending[pos]]
        size = int(srcs[pending[pos]].shape[0]) * targets[pending[pos]].itemsize
        pos += 1
        while pos < len(pending):
            j = pending[pos]
            same = srcs[j].shape == srcs[group[0]].shape and targets[j] == targets[group[0]]
            if not same or size + srcs[j].shape[0] * targets[j].itemsize > block_limit:
                break
            group.append(j)
            size += srcs[j].shape[0] * targets[j].itemsize
            pos += 1
        if len(group) == 1:
            j = group[0]
            with _cache_allocator(cp):
                single = _upload_as(cp, srcs[j], targets[j])
            out[j] = _insert_resident(cp, sigs[j], single)
            continue
        with _cache_allocator(cp):
            first = srcs[group[0]]
            if (
                all(srcs[j].dtype == first.dtype for j in group)
                and _widens_on_device(first, targets[group[0]])
                and len(group) * int(first.size) * (first.dtype.itemsize + targets[group[0]].itemsize) <= widen_limit
            ):
                block = cp.asarray(np.stack([srcs[j] for j in group])).astype(
                    targets[group[0]]
                )  # one host-to-device copy of the narrow bytes, widened here (exact)
            else:
                block = cp.asarray(np.stack([srcs[j].astype(targets[j], copy=False) for j in group]))  # one host-to-device copy for the group
            copies = split_rows(cp, block)  # one scatter launch for the group, each column its own allocation
        for j, one in zip(group, copies):
            out[j] = _insert_resident(cp, sigs[j], one)
        del block, copies
        own = _CACHE_POOL.get("pool")
        if own is not None:
            own.free_all_blocks()  # the staging block is not kept in the cache pool: only the cached columns hold its memory
    return out


@_contextlib.contextmanager
def raised_capacity(entries: int) -> "Any":
    """Allow ``entries`` resident operands for the duration of the block, then trim back to the usual cap (the coldest go first).

    The pair emission of the FE step draws its external factors from all raw columns and the usual 192-entry LRU cycled through them (13 s of host-to-device copies at 1000 columns); the same
    capacity held for the whole fit, while the concurrent cascades run, took the memory of their slot pools and cost more than it saved. The byte budget still applies inside the block.
    """
    global _MAX_ENTRIES
    with _FE_RESIDENT_OPERANDS_LOCK:
        previous = _MAX_ENTRIES
        _MAX_ENTRIES = max(previous, int(entries))
    try:
        yield
    finally:
        with _FE_RESIDENT_OPERANDS_LOCK:
            _MAX_ENTRIES = previous
            while len(_FE_RESIDENT_OPERANDS) > previous:
                _evict_coldest()  # evict-ok: a miss re-uploads the operand


def with_raised_capacity(entries: int) -> "Any":
    """Decorator form of :func:`raised_capacity`."""

    def decorate(fn: Any) -> Any:
        """Wrap ``fn`` so it runs inside ``raised_capacity(entries)``."""

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Run the wrapped function with the raised capacity."""
            with raised_capacity(entries):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


_ASSEMBLE_BLOCK_BYTES = 128 << 20  # the transposed host block of a row-major matrix uploaded per resident_operands call


def assemble_resident_matrix(
    host: "_np.ndarray | None",
    names: Sequence[str] | None,
    fallback_key: Any,
    *,
    dtype: type | None = None,
    columns: "Sequence[_np.ndarray] | None" = None,
    frame: Any = None,
) -> Any:
    """Return a resident ``(n, k)`` device matrix DEVICE-ASSEMBLED from its per-column resident operands.

    Several FE scorers upload a fit-constant raw baseline matrix WHOLE via a single ``resident_operand`` keyed on the ``(n, k)`` blob's content - but that blob is a
    distinct fingerprint that never dedups, even though every one of its columns is the SAME raw source column already uploaded ONCE elsewhere (the basis /
    cross-basis device builders upload each source column column-by-column). Stacking the resident PER-COLUMN operands on device instead lets each column
    content-hit the operand cache, so the whole matrix never crosses H2D (only the few distinct columns upload once, shared with every other consumer of that
    column).

    ``host`` is the ``(n, k)`` (or ``(n,)``) host matrix; column ``j`` MUST be exactly the raw column named ``names[j]`` (same float bytes) so the per-column upload
    is the SAME content -> content-keyed dedup -> selection-IDENTICAL. When ``names`` is missing / length-mismatched / STRICT-residency is off / any per-column
    upload faults, falls back to uploading the whole matrix under ``fallback_key`` (the prior behaviour, so a layout mismatch is a perf no-op, never a correctness
    change). ``dtype`` is the final kernel dtype (folded into every per-column upload so all consumers of a column share one buffer).

    ``columns``: the columns as separate 1-D host arrays, when the caller has them (``host`` may then be ``None``). They are handed to the operand cache as they are, so the host
    matrix is neither stacked by the caller nor sliced back into contiguous columns here (1486 strided column copies in a 100000 x 100 fit); it is built only for the fallback.

    ``frame``: the pandas frame whose columns ``names`` are, when they are: a column the operand cache misses is then taken from the frame store (see :func:`resident_operands`).
    """
    import cupy as cp
    import numpy as np

    if columns is not None and (not _disabled()) and names is not None and len(names) == len(columns) and len(columns) >= 1:
        try:
            # contiguous, in the requested dtype: the form the matrix route hands over, so a column hits the operand another consumer uploaded (a strided view hashes in another domain)
            cols = resident_operands(
                [np.ascontiguousarray(c if dtype is None or c.dtype == np.dtype(dtype) else c.astype(dtype)) for c in columns],
                dtype=dtype,
                frame=frame,
                names=names,
            )
            return cp.stack(cols, axis=1) if len(cols) > 1 else cols[0][:, None]
        except Exception as e:  # nosec B110 - best-effort path
            logger.debug("per-column resident-operand assembly failed, falling back to whole-matrix upload: %s", e)
    if host is None:
        from ._fe_frame_ops import fe_stack_columns

        given = [] if columns is None else list(columns)
        host = fe_stack_columns(given, dtype if dtype is not None else np.result_type(*(given if given else [np.zeros(0)])))
    host = np.asarray(host)
    if dtype is not None:
        host = host.astype(dtype, copy=False)
    from ._fast_host_ops import c_contiguous

    if host.ndim == 1:
        host = host[:, None]
    _n, _k = host.shape
    if columns is None and (not _disabled()) and names is not None and len(names) == _k and _k >= 1:
        try:
            # Each row of the transposed matrix is one column. A column-major host (what DataFrame.to_numpy gives) already has contiguous rows there, so it is used as is:
            # making it row-major first and then transposing that copy took two copies of the matrix (2.8 GB at 33000 x 10000 single precision) for the same columns.
            # Any other layout takes one tiled transpose (a strided copy per column took 1.8 s at 100000 x 1000).
            if host.flags.f_contiguous:
                cols = resident_operands(list(host.T), dtype=dtype, frame=frame, names=names)
            else:
                # a row-major host is transposed and uploaded a block of columns at a time: the transposed copy of the whole matrix sat beside it (1 GB at 100000 x 2500
                # in the gate's prune, where the fit aborted on host memory); the columns hash to the same cache entries in any block
                cols = []
                block = max(2, _ASSEMBLE_BLOCK_BYTES // max(1, _n * host.dtype.itemsize))
                for j0 in range(0, _k, block):
                    j1 = _k if _k - j0 - block <= 1 else j0 + block  # a last lone column joins this block (resident_operands keys a lone column by position)
                    rows = c_contiguous(host[:, j0:j1].T)
                    cols.extend(resident_operands(list(rows), dtype=dtype, frame=frame, names=list(names[j0:j1])))
                    del rows
                    if j1 == _k:
                        break
            return cp.stack(cols, axis=1) if _k > 1 else cols[0][:, None]
        except Exception as e:  # nosec B110 - best-effort path
            log_throttle(
                logger,
                "_fe_resident_operands.assemble",
                logging.WARNING,
                "per-column resident-operand assembly failed, falling back to whole-matrix upload: %s",
                e,
            )
    g = resident_operand(c_contiguous(host), fallback_key, dtype=dtype)
    return g[:, None] if g.ndim == 1 else g


#: ``(role, id(array))`` -> ``(array, probe, narrow resident codes)`` of the arrays :func:`resident_code_operand` met last; a few entries (the label codes of the fit and the anchors of a pass).
_CODE_OPERAND_MEMO: "dict" = {}
_CODE_OPERAND_MEMO_MAX = 8
_CODE_OPERAND_MEMO_LOCK = threading.Lock()


def _code_probe(codes: Any) -> tuple:
    """Shape, dtype and 16 sampled values of ``codes``: what has to agree for a remembered array to stand for the same codes (an array changed in place between two calls would differ here with overwhelming likelihood)."""
    a = _np.asarray(codes)
    n = int(a.size)
    flat = a.reshape(-1) if a.flags.c_contiguous else a.ravel()
    step = max(1, n // 16)
    return (a.shape, a.dtype.str, tuple(flat[::step][:16].tolist()))


def resident_code_operand(codes: _np.ndarray, role: str, keep_wide: bool = False) -> Any:
    """Upload candidate BIN CODES once as int16 (with an int64 escape for genuinely high-cardinality inputs) and
    return them cast to int64 on the device for the joint-histogram kernels.

    Candidate codes are equi-frequency bin indices in ``0..nbins-1`` (nbins a few dozen), so int16 (2 B) holds them with a wide safety margin (up to 32767 bins) -
    uploading them as int64 (8 B) was 4x the bytes at every ``cmi_cand_x`` / ``card_cand_x`` / ``permnull_cand_x`` (and the fit-constant y-code) re-upload site.
    int16 is chosen over int8 deliberately: int8 would save another 2x but only holds 0..127, so a higher-resolution binning (or a code array that is not a plain
    per-column bin index) would need a per-array range check to stay safe; int16 needs no such reasoning and is robust to any realistic nbins. The rare array whose
    max does not fit int16 (e.g. a densified high-cardinality JOINT accidentally routed here) falls back to int64. Upload the narrow codes (content-keyed, so
    identical content still dedups) and return the int64 cast the CMI / entropy kernels index histograms with. BIT-IDENTICAL: int16 holds ``0..nbins-1`` exactly and
    the widening cast restores the same int64 values the kernels saw before, so the partition - and every downstream MI / cardinality - is unchanged, not merely
    selection-equivalent. The narrow array is cached + reused across calls; only the transient int64 view is rebuilt per call (a cheap device widen), so the H2D
    shrinks 4x with no re-upload.

    ``keep_wide``: keep the int64 cast in the memo entry too and hand that same array back on a hit (the fit-constant label codes were widened once per call, 133 casts in the 100000 x 1000
    fit). The caller must only read it."""
    import cupy as cp
    import numpy as np

    # The lock guards the memo only: the probe, the range scan and the upload run outside it, so concurrent FE stages do not queue behind one upload.
    memo_key = (role, id(codes))
    probe = _code_probe(codes)
    with _FE_RESIDENT_OPERANDS_LOCK:
        hit = _CODE_OPERAND_MEMO.get(memo_key)
    if (
        hit is not None and hit[0] is codes and hit[1] == probe
    ):  # the same array again (the fit-constant label codes, read thousands of times): no range scan, no content hash
        dev = hit[2]
        if dev.dtype == cp.int64:
            return dev
        if hit[3] is not None:
            return hit[3]
        wide = dev.astype(cp.int64)
        if keep_wide:
            fresh = (hit[0], hit[1], hit[2], wide)
            with _FE_RESIDENT_OPERANDS_LOCK:
                if _CODE_OPERAND_MEMO.get(memo_key) is hit:
                    _CODE_OPERAND_MEMO[memo_key] = fresh
        return wide
    host = np.ascontiguousarray(np.asarray(codes).ravel())
    _m = int(host.max()) if host.size else 0
    _mn = int(host.min()) if host.size else 0
    _dt = np.int16 if (0 <= _mn and _m < 32768) else np.int64
    dev = resident_operand(host, role, dtype=_dt)
    with _FE_RESIDENT_OPERANDS_LOCK:
        if len(_CODE_OPERAND_MEMO) >= _CODE_OPERAND_MEMO_MAX and memo_key not in _CODE_OPERAND_MEMO:
            _CODE_OPERAND_MEMO.pop(next(iter(_CODE_OPERAND_MEMO)))  # evict-ok: a miss re-uploads the codes from the host array the caller still holds
        _CODE_OPERAND_MEMO[memo_key] = (codes, probe, dev, None)  # the entry holds the host array, so its id cannot be reused while the entry lives; the int64 cast joins it on a keep_wide hit
    return dev.astype(cp.int64) if dev.dtype != cp.int64 else dev


# content signature (shape + dtype-str + content hash + nbins + bin-dtype)  ->  RESIDENT int16 bin codes. The
# same candidate column is re-binned across greedy steps with IDENTICAL content (H2D audit of a 1M strict fit:
# 42 qbin calls / 20 distinct contents), yet each call re-ran the full O(n log n) ``cp.sort`` in ``_sync_free_qbin_codes`` (the cub DeviceMergeSort at 5.6% of GPU
# time). The float operand was already content-deduped (``qbin_x`` via ``resident_operand``), but nothing cached the CODES, so a repeat bin of identical content
# re-sorted from scratch. Caching the codes on the SAME content signature skips the sort ENTIRELY on the ~half of calls that re-bin an already-seen column: same
# float bytes + same nbins + same bin dtype -> same sorted order -> same edges -> BIT-IDENTICAL codes (not merely selection-equivalent), with NO device->host sync
# (the key is a pure host content hash, the same one the operand cache computes). Stored as int16 (codes are ``0..nbins-1``, a few dozen bins; the widening cast
# on retrieval restores the exact int64 the kernels index - the same narrow-store/widen discipline as ``resident_code_operand``), so the whole 20-content working
# set is a few MB of VRAM, not the 160 MB an int64 store would cost. Same LRU + teardown as the operand cache below.
_FE_RESIDENT_QBIN_CODES: "OrderedDict" = OrderedDict()
_MAX_QBIN_CODE_ENTRIES = 64


def resident_qbin_codes(a: Any, nbins: int, dtype: Any, compute_fn: Any) -> Any:
    """Return RESIDENT int64 equi-frequency bin codes for host column ``a``, content-cached to skip a repeat sort.

    ``compute_fn(cp, xd, nbins)`` is the sync-free device binner (``_sync_free_qbin_codes``): called only on a cache MISS, on the content-deduped resident float
    column ``xd`` (uploaded via ``resident_operand`` in the ``dtype`` the binner needs). On a HIT the previously computed codes are returned WITHOUT re-uploading
    the float or re-running the sort. The cache key is the host content signature (shape + dtype + copy-free content hash) plus ``nbins`` and the bin dtype, so only
    genuinely identical bin requests share a result - a different column, a different nbins, or a different bin dtype gets a fresh compute. Codes are stored int16
    and widened to int64 on return (values are ``0..nbins-1`` -> bit-identical), mirroring ``resident_code_operand``. Fully sync-free: the key is a host hash,
    ``compute_fn`` is the sync-free binner, and the widen is a device op - nothing scalar crosses the bus."""
    import cupy as cp
    import numpy as np

    host = np.ascontiguousarray(np.asarray(a))
    if _disabled():
        xd = resident_operand(host, "qbin_x", dtype=dtype)
        return compute_fn(cp, xd, int(nbins))

    sig = (int(cp.cuda.Device().id), host.shape, host.dtype.str, _content_hash_memoized(host), int(nbins), str(dtype))
    with _FE_RESIDENT_OPERANDS_LOCK:
        dev = _FE_RESIDENT_QBIN_CODES.get(sig)
        if dev is not None:
            _FE_RESIDENT_QBIN_CODES.move_to_end(sig)  # LRU: this content is hot
            return dev.astype(cp.int64)  # widen the narrow store to the int64 the kernels index
        xd = resident_operand(host, "qbin_x", dtype=dtype)
        codes = compute_fn(cp, xd, int(nbins))  # sync-free binner, resident int64 codes
        # Store narrow: codes are 0..nbins-1 (a few dozen bins), int16 holds them exactly (int64 escape only if some
        # binner ever emits a value outside int16, keeping the store bit-identical either way).
        narrow = codes.astype(cp.int16) if (int(nbins) <= 32767) else codes
        _FE_RESIDENT_QBIN_CODES[sig] = narrow
        if len(_FE_RESIDENT_QBIN_CODES) > _MAX_QBIN_CODE_ENTRIES:
            # evict-ok: a miss re-bins on the device
            _FE_RESIDENT_QBIN_CODES.popitem(last=False)  # evict ONLY the coldest entry, never the whole table
    return codes


_QBIN_HOST_CODES: "OrderedDict" = OrderedDict()
_MAX_QBIN_HOST_ENTRIES = 32


def resident_qbin_codes_host(a: Any, nbins: int, dtype: Any, compute_fn: Any) -> Any:
    """Host int64 equi-frequency bin codes of host column ``a``: :func:`resident_qbin_codes` brought back to the host, narrow.

    The codes are ``0..nbins-1``, so they cross the bus as int16 (a quarter of the bytes of the int64 the kernels index) and are widened on the host; the narrow host copy is cached
    by the same content signature, so a repeat bin of identical content moves nothing at all. Values are identical to ``cp.asnumpy(resident_qbin_codes(...))``.
    """
    import cupy as cp
    import numpy as np

    host = np.ascontiguousarray(np.asarray(a))
    if _disabled() or int(nbins) > 32767:
        return cp.asnumpy(resident_qbin_codes(host, nbins, dtype, compute_fn))
    sig = (host.shape, host.dtype.str, _content_hash_memoized(host), int(nbins), str(dtype))
    with _FE_RESIDENT_OPERANDS_LOCK:  # the test and the write are one step, as in ``resident_qbin_codes`` (the lock is reentrant)
        hit = _QBIN_HOST_CODES.get(sig)
        if hit is not None:
            _QBIN_HOST_CODES.move_to_end(sig)
            return hit.astype(np.int64)
        narrow = cp.asnumpy(resident_qbin_codes(host, nbins, dtype, compute_fn).astype(cp.int16))
        _QBIN_HOST_CODES[sig] = narrow
        if len(_QBIN_HOST_CODES) > _MAX_QBIN_HOST_ENTRIES:
            _QBIN_HOST_CODES.popitem(last=False)  # evict-ok: a miss copies the codes back again
    return narrow.astype(np.int64)


_SHARED_LEGS: "OrderedDict" = OrderedDict()  # (device, operand signature, basis, degree, robust_axis) -> (n,) device leg values
_SHARED_LEGS_MAX_BYTES = 192 * 1024 * 1024


def operand_signature(host: Any) -> tuple:
    """``(dtype, shape, content hash)`` of a host operand: equal signatures mean equal values (the key of the shared basis legs)."""
    return (host.dtype.str, host.shape, _content_hash(host))


def shared_leg_get(key: tuple) -> Any:
    """The device basis leg stored under ``key`` by an earlier cross-basis call of this fit, or ``None``."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        leg = _SHARED_LEGS.get(key)
        if leg is not None:
            _SHARED_LEGS.move_to_end(key)
        return leg


def shared_leg_put(key: tuple, leg: Any) -> None:
    """Keep a device basis leg for the later cross-basis calls of this fit (pair, triplet, quadruplet and adaptive-arity families rebuild the same legs); bounded in bytes, coldest first."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        _SHARED_LEGS[key] = leg
        total = sum(int(v.nbytes) for v in _SHARED_LEGS.values())
        while len(_SHARED_LEGS) > 1 and total > _SHARED_LEGS_MAX_BYTES:
            _, old = _SHARED_LEGS.popitem(last=False)  # evict-ok: a miss re-evaluates the leg
            total -= int(old.nbytes)


_COLUMN_MI: dict = {}  # (device, column signature, label signature, nbins) -> plug-in MI of that column
_COLUMN_MI_MAX_ENTRIES = 32768  # a float and a key per entry; the table outlives the FE-step teardowns (it holds values, not device memory), so the raw columns scored in one stage are known to the next


def clear_column_mi_memo() -> None:
    """Forget every stored per-column MI (the table is content-keyed, so this is for tests and for a caller that changes the scorer under the same data)."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        _COLUMN_MI.clear()


def column_mi_lookup(keys: Sequence[tuple]) -> list:
    """The plug-in MI stored for each key (``None`` where an earlier cross-basis call of this fit did not score that column)."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        return [_COLUMN_MI.get(k) for k in keys]


def column_mi_store(keys: Sequence[tuple], values: Sequence[float]) -> None:
    """Remember the plug-in MI of each column; the table is bounded and starts over when full (a miss only re-scores the column)."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        if len(_COLUMN_MI) + len(keys) > _COLUMN_MI_MAX_ENTRIES:
            _COLUMN_MI.clear()
        _COLUMN_MI.update(zip(keys, (float(v) for v in values)))


# column-major device views of resident matrices: (device, buffer pointer, shape, dtype) -> (row-major buffer, its column-major copy). The row-major buffer is held in the entry,
# so a recycled pointer never aliases a different matrix; the entry check ``held is src`` makes that explicit.
_COLUMN_MAJOR_VIEWS: "OrderedDict" = OrderedDict()
_MAX_COLUMN_MAJOR_VIEWS = 8


def resident_column_major(arr: Any, key: Any = "colmajor", *, dtype: Any = None) -> Any:
    """Return the transposed, contiguous device copy of the 2-D host matrix ``arr``: the copy is made once and shared by every consumer of the same content.

    Kernels with one thread per row read ``m[r * F + c]``, rows apart. On the column-major copy the same read is contiguous: joint_counts at F = 32 takes 0.73 ms on the row-major
    matrix against 0.36 ms on this copy, while building the copy costs 25 ms at n = 2000000, so it pays when two or more consumers read the matrix.
    """
    import cupy as cp

    src = resident_operand(arr, key, dtype=dtype)
    ck = (int(cp.cuda.Device().id), int(src.data.ptr), tuple(src.shape), src.dtype.str)
    with _FE_RESIDENT_OPERANDS_LOCK:
        hit = _COLUMN_MAJOR_VIEWS.get(ck)
        if hit is not None and hit[0] is src:
            _COLUMN_MAJOR_VIEWS.move_to_end(ck)
            return hit[1]
    cm = cp.ascontiguousarray(src.T)
    with _FE_RESIDENT_OPERANDS_LOCK:
        hit = _COLUMN_MAJOR_VIEWS.get(ck)
        if hit is not None and hit[0] is src:
            return hit[1]
        _COLUMN_MAJOR_VIEWS[ck] = (src, cm)
        if len(_COLUMN_MAJOR_VIEWS) > _MAX_COLUMN_MAJOR_VIEWS:
            _COLUMN_MAJOR_VIEWS.popitem(last=False)  # evict-ok: a miss rebuilds the copy
    return cm


def clear_fe_resident_operands() -> None:
    """Drop the fit-constant FE operand + qbin-code device caches (call at FE-step teardown; mirrors mempool free)."""
    with _FE_RESIDENT_OPERANDS_LOCK:
        _FE_RESIDENT_OPERANDS.clear()
        _LOW_VALUE_SIGS.clear()
        _RESIDENT_BYTES[0] = 0
        _FE_RESIDENT_QBIN_CODES.clear()
        _CODE_OPERAND_MEMO.clear()
        _QBIN_HOST_CODES.clear()
        _SHARED_LEGS.clear()
        _COLUMN_MAJOR_VIEWS.clear()
    clear_hash_memo()
    from ._fe_frame_device_store import clear_frame_store

    clear_frame_store()


__all__ = [
    "resident_operand",
    "resident_operands",
    "resident_if_room",
    "can_keep_resident",
    "resident_cached",
    "resident_code_operand",
    "resident_column_major",
    "resident_qbin_codes",
    "assemble_resident_matrix",
    "clear_fe_resident_operands",
    "clear_column_mi_memo",
    "clear_hash_memo",
]
