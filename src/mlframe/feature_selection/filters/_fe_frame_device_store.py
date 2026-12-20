"""Fit-scoped device store of the raw columns of the frame: a column is copied to the device once and every later stage that asks for it reads the resident copy.

The stages of an FE fit each took their raw columns from the host again (``X[cols].to_numpy()`` and an upload: 13 GB of host-to-device traffic at 100000 x 1000 over a 400 MB frame). The operand cache
of ``_fe_resident_operands`` is keyed by content, and hashing a strided 400 KB column costs about what copying it does, so it cannot serve a matrix built afresh from the frame.

Here the key is the identity of the column's memory: the live array that owns the buffer (the block of the frame), the address, the strides, the shape and the dtype. A column handed over as a VIEW
of the frame's block (``X[c].to_numpy()`` of a numpy-backed pandas frame) has the same key at every call; a copy (a stacked matrix, a fresh array) has a base of its own, which dies with it, and its
entry is dropped. A 257-element sample of the live column is compared on every hit, so a column refilled in place is re-uploaded. Entries sit in a device pool of their own, outside the memory limit of the
stage pools, and are bounded by what the card has free beyond its cushion (the coldest go first).

Measured 2026-12-05 on the 4 GB card (``audits/2026-12-05/raw_column_residency_experiment.md``): with only three sites reading through the store, 400 MB of it at 100000 x 1000 cost 56 s (the family pass of the
code batches ran on the host). With the sites wired by (frame, column name) the same fit takes as long as without it and sends 6 to 13 percent fewer bytes (100000 x 100, 250, 1000 and 20000 x 1000).
It is therefore on by default for frames that fit its budget (``frame_fits``); ``MLFRAME_FE_FRAME_STORE=0`` switches it off and ``1`` forces it for any frame size.

``frame_columns`` returns ``None`` whenever the store does not apply (cupy missing, a column that is not a view, the store switched off by ``MLFRAME_FE_FRAME_STORE=0``), and the caller then uploads as before.
"""

from __future__ import annotations

import functools
import logging

from mlframe.utils.log_throttle import log_throttle
import threading
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Callable, cast

import numpy as np

from . import _fe_placement_ledger as _ledger
from ._device_row_split import split_rows as _split_rows
from ._fe_gpu_vram import staging_block_bytes
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

#: Host bytes of the columns one block upload carries.
_BLOCK_BYTES = 64 << 20
_PROBE_POINTS = 257
#: ``DataFrame.attrs`` key under which the row-subsample frames of a fit carry the signature of their rows (pandas hands ``attrs`` on to slices and copies of a frame).
ROWS_ATTR = "mlframe_fe_rows"

_LOCK = threading.RLock()
_STORE: "OrderedDict[tuple, tuple]" = OrderedDict()  # key -> (weak reference to the owning array, probe bytes, device column)
_BYTES = [0]
_POOL: dict = {}


def _mode() -> str:
    """``"on"`` / ``"off"`` / ``"auto"`` from ``MLFRAME_FE_FRAME_STORE`` (``1`` / ``0`` / unset or ``auto``)."""
    import os

    raw = os.environ.get("MLFRAME_FE_FRAME_STORE", "auto").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return "on"
    return "off" if raw in ("0", "false", "off", "no") else "auto"


def _enabled() -> bool:
    """Whether the store may be used at all (``MLFRAME_FE_FRAME_STORE`` is not ``0``); whether a frame of a given size uses it is :func:`frame_fits`."""
    return _mode() != "off"


@oom_resilient
def frame_fits(n_rows: int, n_cols: int, itemsize: int = 4) -> bool:
    """Whether a frame of ``n_rows`` x ``n_cols`` cells is served by the store: always with ``MLFRAME_FE_FRAME_STORE=1``, never with ``0``, and by default when the frame fits the store's budget
    (with its margin, in the memory the card has free beyond the cushion and the next dispatch's headroom), so that the stored columns do not push each other out and the stage pools keep their room.
    """
    mode = _mode()
    if mode != "auto":
        return mode == "on"
    try:
        import cupy as cp

        from ._device_budget import with_margin

        return with_margin(int(n_rows) * int(n_cols) * int(itemsize)) <= _budget(cp)
    except Exception as exc:  # no device: nothing to store  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        reraise_oom(exc)
        logger.debug("frame store size gate: no device (%s: %s)", type(exc).__name__, exc)
        return False


def _owner(a: np.ndarray) -> "np.ndarray | None":
    """The array that owns the buffer ``a`` views, or ``None`` when ``a`` is not a view of an array."""
    root = a
    while isinstance(root.base, np.ndarray):
        root = root.base
    return root if root is not a else None


def _root(a: np.ndarray) -> np.ndarray:
    """The array that owns the memory of ``a``: ``a`` itself when it owns it."""
    owner = _owner(a)
    return a if owner is None else owner


@functools.lru_cache(maxsize=64)
def _probe_rows(n: int) -> np.ndarray:
    """The row indices of about ``_PROBE_POINTS`` evenly spaced elements of an ``n``-element column (first and last included); one array per length, read-only."""
    idx = np.unique(np.linspace(0, n - 1, min(n, _PROBE_POINTS)).astype(np.intp))
    idx.flags.writeable = False
    return idx


def _content_probe(a: np.ndarray) -> bytes:
    """Bytes of about 257 evenly spaced elements of ``a`` (first and last included)."""
    return bytes(a[_probe_rows(int(a.size))].tobytes())


def _key(a: np.ndarray, owner: np.ndarray, target: np.dtype, device: int) -> tuple:
    """Identity of the column's memory and of the form it is stored in."""
    return (device, id(owner), int(a.__array_interface__["data"][0]), a.shape, a.strides, a.dtype.str, target.str)


def _budget(cp: Any) -> int:
    """Bytes the stored columns may hold: what they hold now plus the memory free above the cushion and the headroom of the next dispatch (a fixed 512 MB without device information)."""
    from ._device_budget import cache_budget

    return cache_budget(cp, _BYTES[0], 512 << 20)


def _pool(cp: Any) -> Any:
    """The device pool of the store (created once)."""
    with _LOCK:
        pool = _POOL.get("pool")
        if pool is None:
            pool = _POOL["pool"] = cp.cuda.MemoryPool()
        return pool


def _dropper(key: tuple) -> "Callable[[Any], None]":
    """The weakref callback that removes the entry ``key`` when its owner array dies."""
    return lambda ref: _drop(key, ref)


def _drop(key: tuple, ref: Any) -> None:
    """Weakref callback: forget the entry of a collected owner (only when it is still the entry this reference made)."""
    with _LOCK:
        ent = _STORE.get(key)
        if ent is not None and ent[0] is ref:
            _BYTES[0] -= int(ent[2].nbytes)
            del _STORE[key]


def _store_copies(group: "list[int]", copies: list, keys: list, owners: list, probes: list, out: list, budget: int) -> None:
    """Put the device copies of the columns ``group`` into ``out`` and into the store (a column bigger than the budget is not stored), then evict the coldest entries past the budget."""
    with _LOCK:
        for j, dev in zip(group, copies):
            out[j] = dev
            if int(dev.nbytes) > budget:
                _ledger.note("frame_store", "refused", int(dev.nbytes))
                continue
            if keys[j] in _STORE:
                _BYTES[0] -= int(_STORE[keys[j]][2].nbytes)
            _STORE[keys[j]] = (None if owners[j] is None else weakref.ref(owners[j], _dropper(keys[j])), probes[j], dev)
            _BYTES[0] += int(dev.nbytes)
            _ledger.note("frame_store", "placed", int(dev.nbytes))
        while _BYTES[0] > budget and len(_STORE) > 1:
            old_key, old = _STORE.popitem(last=False)  # evict-ok: a miss uploads the column again
            _BYTES[0] -= int(old[2].nbytes)
            _ledger.note_evicted("frame_store", old_key, int(old[2].nbytes))


def _adjacent_rows(arrs: "list[np.ndarray]", target: np.dtype) -> "np.ndarray | None":
    """The ``(len(arrs), n)`` read-only view over the 1-D ``arrs`` when they are contiguous columns of ``target`` dtype laid end to end in memory (consecutive columns of a frame held in one block),
    else ``None``: the group is then sent in one host-to-device copy without the host copy ``np.stack`` makes first (1000 columns of 100000 rows: 0.07 s against 0.16 s with the stack)."""
    a0 = arrs[0]
    if a0.dtype != target or not a0.flags.c_contiguous:
        return None
    step = a0.nbytes
    base = a0.ctypes.data
    for i, a in enumerate(arrs):
        if a.dtype != target or a.shape != a0.shape or not a.flags.c_contiguous or a.ctypes.data != base + i * step:
            return None
    # every row of the view is the memory of one of ``arrs``, all alive while the caller holds them
    return np.lib.stride_tricks.as_strided(a0, shape=(len(arrs), a0.size), strides=(step, a0.itemsize), writeable=False)


def _host_group(cols: list, group: list, target: np.dtype) -> np.ndarray:
    """The host ``(len(group), n)`` staging block of the columns ``group`` in ``target``: adjacent rows of one matrix as they are, columns of a row-major matrix by the tiled transpose, else a stack."""
    host = _adjacent_rows([cols[j] for j in group], target)
    if host is None and (target.kind == "f" or all(cols[j].dtype == target for j in group)):
        # columns of one row-major frame matrix go by the tiled transpose, cast to a float target as they are copied: np.stack of the strided views read a cache line per
        # element (295 ms a group of a 100000 x 1000 fit), and a float64 frame cast to float32 column by column first took 0.41 s more there
        from ._fast_host_ops import rows_of_columns

        host = rows_of_columns([cols[j] for j in group], dtype=target)
    if host is None:
        host = np.stack([cols[j].astype(target, copy=False) for j in group])
    return host


def _upload_missing(cp: Any, missing: list, cols: list, targets: list, keys: list, owners: list, probes: list, out: list) -> None:
    """Upload the columns ``missing`` in groups (neighbours of one shape and target dtype, up to the staging block size; a column alone may exceed it), one host-to-device copy a group, and store
    their device copies (filling ``out``); each staging block goes back to the pool (only the stored columns hold device memory)."""
    pool = _pool(cp)
    block_limit = staging_block_bytes(cp, _BLOCK_BYTES)  # the cap, or a sixteenth of the room the pool has now when that is less
    pos = 0
    while pos < len(missing):
        group = [missing[pos]]
        pos += 1
        size = cols[group[0]].size * targets[group[0]].itemsize
        while pos < len(missing):
            j = missing[pos]
            if cols[j].shape != cols[group[0]].shape or targets[j] != targets[group[0]] or size + cols[j].size * targets[j].itemsize > block_limit:
                break
            group.append(j)
            size += cols[j].size * targets[j].itemsize
            pos += 1
        with cp.cuda.using_allocator(pool.malloc):
            host = _host_group(cols, group, targets[group[0]])
            block = cp.asarray(host)  # one host-to-device copy for the group
            del host
            copies = _split_rows(cp, block)
        del block
        _store_copies(group, copies, keys, owners, probes, out, _budget(cp))
        del copies
        pool.free_all_blocks()


def frame_columns(columns: Sequence[Any], dtype: Any = None, tags: "Sequence[Any] | None" = None, lookup_only: bool = False) -> "list | None":
    """Device copies of the 1-D host ``columns`` (each a view of the frame's memory), in ``dtype`` (each column's own when ``None``), uploaded once per fit: the columns the store holds are returned
    as they are, the others go up in blocks and are stored. ``None`` when the store does not apply to these columns.

    ``tags`` (one hashable per column, e.g. ``(rows signature, column name)``) key the columns by what they ARE instead of where their memory sits: the frames of the stages of a fit are copies of one
    subsample, each with a memory of its own, and a tagged column is found again in any of them (the 257-point probe still has to agree).

    ``lookup_only`` takes the columns the store holds and uploads nothing: ``None`` unless every column is stored (a caller whose columns may be copies that nothing else reads must not fill the store with them).
    """
    if not _enabled():
        return None
    try:
        import cupy as cp
    except ImportError:
        return None
    cols = [np.asarray(c) for c in columns]
    if not cols or any(c.ndim != 1 or c.size == 0 for c in cols):
        return None
    owners = [_owner(c) for c in cols]
    if tags is None and any(o is None for o in owners):
        return None
    device = int(cp.cuda.Device().id)
    targets = [np.dtype(dtype) if dtype is not None else c.dtype for c in cols]
    if tags is None:
        keys = [_key(c, cast(np.ndarray, o), t, device) for c, o, t in zip(cols, owners, targets)]
    else:
        keys = [(device, "tag", tag, c.shape, c.dtype.str, t.str) for c, tag, t in zip(cols, tags, targets)]
        owners = [None] * len(cols)
    probes = [_content_probe(c) for c in cols]
    out: list = [None] * len(cols)
    with _LOCK:
        for j, key in enumerate(keys):
            ent = _STORE.get(key)
            if ent is not None and (ent[0]() if ent[0] is not None else None) is owners[j] and ent[1] == probes[j]:
                _STORE.move_to_end(key)
                out[j] = ent[2]
    missing = [j for j, g in enumerate(out) if g is None]
    if lookup_only and missing:
        return None
    for j in missing:
        if _ledger.was_evicted("frame_store", keys[j]):
            _ledger.note("frame_store", "reupload_after_evict", int(cols[j].size * targets[j].itemsize))
    _upload_missing(cp, missing, cols, targets, keys, owners, probes, out)
    return out


def frame_tags(frame: Any, names: Sequence[Any]) -> "list | None":
    """The ``tags`` of :func:`frame_columns` for the columns ``names`` of ``frame``: ``(rows signature, name)`` each when the frame is a tagged copy of the fit's row subsample, else ``None``."""
    token = frame.attrs.get(ROWS_ATTR) if hasattr(frame, "attrs") else None
    return None if token is None else [(token, str(c)) for c in names]


def frame_matrix(frame: Any, names: Sequence[str], dtype: Any = None, rows: bool = False) -> Any:
    """The ``(n, k)`` device matrix (``(k, n)`` with ``rows``) of the columns ``names`` of the pandas ``frame`` (column ``j`` is ``frame[names[j]]``), assembled on the device from the stored columns; ``None`` when the store does
    not apply (the caller builds and uploads the host matrix). The matrix is a fresh array in the caller's pool; the stored columns stay."""
    try:
        import cupy as cp

        if not frame_fits(len(frame), frame.shape[1], np.dtype(dtype).itemsize if dtype is not None else 4):
            return None
        from ._fe_frame_ops import fe_column_values
        views = [fe_column_values(frame, c) for c in names]
    except Exception as exc:  # cupy missing, a name the frame lacks or a frame without a numpy view: the host path  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("frame store not used (%s: %s)", type(exc).__name__, exc)
        return None
    try:
        cols = frame_columns(views, dtype, frame_tags(frame, names))
    except Exception as exc:  # a column that does not cast (nullable dtype with NA), a device fault: the caller uploads the host matrix  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("frame store not used (%s: %s)", type(exc).__name__, exc)
        return None
    if cols is None:
        return None
    if rows:
        return cp.stack(cols, axis=0)
    return cp.stack(cols, axis=1) if len(cols) > 1 else cols[0][:, None]


_MATRICES: "dict[int, tuple]" = {}  # id(owner of a host matrix) -> (weak reference to the owner, weak reference to the frame, column names, dtype, shape, strides, data address of the registered view)


def _matrix_forgetter(key: int) -> "Callable[[Any], None]":
    """The weakref callback that forgets the registration ``key`` when its host matrix dies."""
    return lambda ref: _forget_matrix(key, ref)


def _forget_matrix(key: int, ref: Any) -> None:
    """Weakref callback: forget the registration of a collected host matrix (only when it is still the one this reference made)."""
    with _LOCK:
        ent = _MATRICES.get(key)
        if ent is not None and ent[0] is ref:
            del _MATRICES[key]


def register_matrix(host: np.ndarray, frame: Any, names: Sequence[Any]) -> None:
    """Record that column ``j`` of the host matrix ``host`` (rows, columns) is ``frame[names[j]]`` in the dtype of ``host``: the key ``(frame, column name)`` of its columns. Sites that upload a block of ``host``
    (:func:`upload_block`) then read the stored device columns of the frame instead of crossing the bus again. A no-op unless the store is on; a matrix that is not 2-D, a frame that cannot be weakly
    referenced or a name count that differs from the column count are ignored."""
    if host.ndim != 2 or len(names) != host.shape[1] or not frame_fits(host.shape[0], host.shape[1], host.dtype.itemsize):
        return
    root = _root(host)
    try:
        frame_ref = weakref.ref(frame)
    except TypeError:  # best-effort: a frame that cannot be weakly referenced is simply not registered, its columns upload as before
        return
    key = id(root)
    entry = (weakref.ref(root, _matrix_forgetter(key)), frame_ref, tuple(names), host.dtype, host.shape, host.strides, int(host.__array_interface__["data"][0]))
    with _LOCK:
        _MATRICES[key] = entry


def columns_of(block: np.ndarray) -> "tuple[Any, tuple, Any] | None":
    """``(frame, names, dtype)`` of the registered matrix whose whole-height column slice ``block`` is, with ``names`` those of the block's columns; ``None`` when ``block`` is not such a slice (a row slice, a
    copy, another dtype or layout)."""
    if block.ndim != 2:
        return None
    root = _root(block)
    with _LOCK:
        ent = _MATRICES.get(id(root))
    if ent is None or ent[0]() is not root:
        return None
    _, frame_ref, names, dtype, shape, strides, addr = ent
    frame = frame_ref()
    col_stride = int(strides[1])
    off = int(block.__array_interface__["data"][0]) - addr
    if frame is None or block.dtype != dtype or block.strides != strides or block.shape[0] != shape[0] or col_stride <= 0 or off < 0 or off % col_stride:
        return None
    c0 = off // col_stride
    return (frame, names[c0 : c0 + block.shape[1]], dtype) if c0 + block.shape[1] <= shape[1] else None


def select_columns(host: np.ndarray, idx: Any) -> np.ndarray:
    """``np.ascontiguousarray(host[:, idx])`` that stays registered: the copy is recorded under the names of the columns it holds."""
    from ._fast_host_ops import take_columns

    index = np.asarray(idx)
    sub: np.ndarray = take_columns(host, index) if index.ndim == 1 and index.dtype.kind in "iu" else np.ascontiguousarray(host[:, idx])
    if _enabled():
        got = columns_of(host)
        if got is not None:
            register_matrix(sub, got[0], [got[1][int(j)] for j in np.arange(host.shape[1])[idx]])
        else:
            from ._fe_cells_device import cells_of, register_cells

            cells = cells_of(host)
            if cells is not None:
                register_cells(sub, cells[0], [cells[1][int(j)] for j in np.arange(host.shape[1])[idx]])
    return sub


def matches_frame(columns: Sequence[np.ndarray], frame: Any, names: Sequence[Any]) -> bool:
    """Whether the host ``columns`` still hold the values of ``frame[names]``: a sample of their rows is compared with the frame (a matrix edited in place after registration, or a column a frame computes on
    demand, is not served from the frame)."""
    if not len(columns) or len(columns) != len(names):
        return False
    n = int(columns[0].shape[0])
    rows = _probe_rows(n)
    from ._fe_frame_ops import fe_column_values

    try:
        for col, name in zip(columns, names):
            have = fe_column_values(frame, name)[rows].astype(col.dtype, copy=False)
            if not np.array_equal(have, np.asarray(col)[rows], equal_nan=col.dtype.kind == "f"):
                return False
    except Exception as exc:  # a name the frame lost: not served from the frame
        log_throttle(logger, "frame_store_columns_not_comparable", logging.WARNING, "frame store: columns not comparable (%s: %s); not served from the frame", type(exc).__name__, exc)
        return False
    return True


def device_block(block: np.ndarray) -> Any:
    """The ``(n, w)`` device matrix of ``block``, a whole-height column slice of a registered host matrix, assembled from the stored device columns of the frame; ``None`` when the store does not apply
    (off, a block that is not a registered slice, a frame that changed): the caller uploads ``block``."""
    return _device_block(block, rows=False)


def device_block_rows(block: np.ndarray) -> Any:
    """:func:`device_block` laid out ``(w, n)``, one contiguous row per column, as the column scans take it: the stored columns are stacked as rows (one coalesced copy each), where the ``(n, w)``
    matrix was assembled and then transposed by a strided copy (22 ms a 84-column block of 100000 rows); an engineered block goes through the tiled transpose. ``None`` as for ``device_block``."""
    return _device_block(block, rows=True)


def _device_block(block: np.ndarray, rows: bool) -> Any:
    """:func:`device_block` (``rows`` False) or :func:`device_block_rows` (``rows`` True): a block sent ahead (:func:`register_rows_mirror`) first, then the stored frame columns."""
    mirrored = _mirror_rows(block)
    if mirrored is not None:
        if rows:
            return mirrored
        from ._gpu_resident_select_kernels import _transpose_cm_to_rm

        return _transpose_cm_to_rm(mirrored)
    if not _enabled():
        return None
    got = columns_of(block)
    if got is None:
        from ._fe_cells_device import cells_block

        dev = cells_block(block)  # a registered engineered matrix: its cells are built on the device from the stored raw columns
        if dev is None or not rows:
            return dev
        from ._gpu_resident_select_kernels import _transpose_to_cm

        return _transpose_to_cm(dev)
    if block.shape[1] == 0:
        return None
    frame, names, dtype = got
    if not frame_fits(len(frame), frame.shape[1], np.dtype(dtype).itemsize):
        return None  # frame_matrix declines such a frame: checked first, the sampled comparison of every column was 0.49 s of a 100000 x 10000 fit for blocks then uploaded anyway
    if not matches_frame([block[:, j] for j in range(block.shape[1])], frame, names):
        return None
    return frame_matrix(frame, names, dtype, rows=rows)


def upload_block(cp: Any, host: np.ndarray, c0: int, c1: int) -> Any:
    """The device copy of the columns ``c0:c1`` of ``host`` (rows, columns), C-contiguous: the frame store's when ``host`` is a registered frame matrix, else the upload of ``np.ascontiguousarray(host[:, c0:c1])``."""
    sl = host[:, c0:c1]
    dev = device_block(sl)
    if dev is not None:
        return dev
    from ._fe_resident_operands import resident_if_room

    return resident_if_room(np.ascontiguousarray(sl), "frame_block", low_value=True)  # kept while the card has plenty of room: a second stage reading the same candidate block finds it there


def mi_block(frame: Any, names: Sequence[str], dtype: Any) -> Any:
    """The ``(n, k)`` matrix of the columns ``names`` of ``frame`` for a batch MI call: the device matrix of the stored columns when the strict-resident MI will take it (it reads a device matrix as it is),
    else the host matrix ``frame[names].to_numpy(dtype)`` as before."""
    try:
        from ._fe_gpu_strict import fe_gpu_strict_enabled

        if fe_gpu_strict_enabled(n=len(frame), p=len(names)):
            dev = frame_matrix(frame, names, dtype)
            if dev is not None:
                return dev
    except Exception as exc:  # strict mode off or the device unusable: the host matrix
        logger.debug("frame store MI block not used (%s: %s)", type(exc).__name__, exc)
    return frame[list(names)].to_numpy(dtype=dtype)


def _release_under_pressure(bytes_wanted: int) -> int:
    """Evict the coldest stored columns until about ``bytes_wanted`` bytes are dropped (a dispatch elsewhere cannot get its cushion) and return the pool's idle blocks to the device; returns the bytes dropped."""
    freed = 0
    with _LOCK:
        while _STORE and freed < bytes_wanted:
            old_key, old = _STORE.popitem(last=False)  # evict-ok: a miss uploads the column again
            nbytes = int(old[2].nbytes)
            _BYTES[0] -= nbytes
            freed += nbytes
            _ledger.note_evicted("frame_store", old_key, nbytes)
        pool = _POOL.get("pool")
    if freed and pool is not None:
        pool.free_all_blocks()
    return freed


def _register_pressure_release() -> None:
    """Let the cushion check evict the store before it declines a dispatch, and report what it holds (its columns and its pool's idle blocks)."""
    from functools import partial

    from ._fe_gpu_vram import cache_held_bytes, register_pressure_release

    register_pressure_release("frame_store", _release_under_pressure, partial(cache_held_bytes, _LOCK, _BYTES, _POOL))


_register_pressure_release()


_MIRRORS: "dict[int, tuple]" = {}  # id(host rows block) -> (weak reference to it, data address, shape, dtype, device copy, copy-done event or None)


def _settle(entry: "tuple | None") -> None:
    """Wait for the copy of a dropped mirror ``entry`` to finish: its device buffer goes back to the pool, and an unfinished copy would still write into it (and read its host block)."""
    if entry is not None and entry[5] is not None:
        entry[5].synchronize()


def _mirror_forgetter(key: int) -> "Callable[[Any], None]":
    """The weakref callback that drops the device copy of the host block ``key`` when the block dies."""
    return lambda ref: _forget_mirror_entry(key, ref)


def _forget_mirror_entry(key: int, ref: Any) -> None:
    """Drop the mirror ``key`` if it still belongs to the dead block ``ref`` (the id may have been reused by a later block)."""
    with _LOCK:
        got = _MIRRORS.get(key)
        if got is not None and got[0] is ref:
            del _MIRRORS[key]
        else:
            got = None
    _settle(got)


def register_rows_mirror(rows: np.ndarray, dev: Any, ready: Any = None) -> None:
    """Hold ``dev``, the device copy of the C-contiguous host ``(columns, rows)`` block ``rows``, so :func:`device_block_rows` / :func:`device_block` of its transpose's column slices read it
    instead of uploading. The caller drops it with :func:`forget_rows_mirror` once the block is done (or changed in place); it also goes when ``rows`` dies.

    ``ready``: the event recorded after the copy into ``dev`` when it is still running: a reader's stream waits for it, and dropping the mirror waits for it on the host."""
    if rows.ndim != 2 or not rows.flags.c_contiguous:
        return
    root = _root(rows)  # views of views keep the owner of the memory as their base: the key every slice of the block reaches
    key = id(root)
    ref = weakref.ref(root, _mirror_forgetter(key))
    with _LOCK:
        old = _MIRRORS.get(key)
        _MIRRORS[key] = (ref, int(rows.__array_interface__["data"][0]), tuple(rows.shape), rows.dtype, dev, ready)
    _settle(old)


def forget_rows_mirror(block: "np.ndarray | None") -> None:
    """Drop the mirror of ``block`` (the host rows block or its transpose view); no-op when it has none."""
    if block is None:
        return
    root = _root(block)
    with _LOCK:
        got = _MIRRORS.get(id(root))
        if got is not None and got[0]() is root:
            del _MIRRORS[id(root)]
        else:
            got = None
    _settle(got)


def _mirror_rows(block: np.ndarray) -> Any:
    """The device rows of the column slice ``block`` (``(n, w)``, a view of the transpose of a mirrored ``(k, n)`` block), or ``None``."""
    if not _MIRRORS or block.ndim != 2:
        return None
    root = _root(block)
    with _LOCK:
        got = _MIRRORS.get(id(root))
    if got is None or got[0]() is not root:
        return None
    _ref, addr, (k, n), dtype, dev, ready = got
    item = dtype.itemsize
    if block.dtype != dtype or block.shape[0] != n or (block.shape[1] > 1 and block.strides != (item, n * item)) or (block.shape[1] == 1 and block.strides[0] != item):
        return None
    off = int(block.__array_interface__["data"][0]) - addr
    if off < 0 or off % (n * item):
        return None
    j0 = off // (n * item)
    if j0 + block.shape[1] > k:
        return None
    if ready is not None:
        import cupy as cp

        cp.cuda.get_current_stream().wait_event(ready)  # the reader's kernels start once the copy is in; the host does not wait
    return dev[j0 : j0 + block.shape[1]]


def clear_frame_store() -> None:
    """Drop every stored column and return the pool's memory (call at the end of an FE step, with the operand cache)."""
    with _LOCK:
        _STORE.clear()
        _MATRICES.clear()
        mirrors = list(_MIRRORS.values())
        _MIRRORS.clear()
        _BYTES[0] = 0
        pool = _POOL.get("pool")
    for entry in mirrors:
        _settle(entry)
    if pool is not None:
        pool.free_all_blocks()


__all__ = ["ROWS_ATTR", "clear_frame_store", "columns_of", "device_block", "forget_rows_mirror", "frame_columns", "frame_fits", "frame_matrix", "frame_tags", "matches_frame", "mi_block", "register_matrix", "register_rows_mirror", "select_columns", "upload_block"]
