"""Fit-scoped device store of the raw columns of the frame: a column is copied to the device once and every later stage that asks for it reads the resident copy.

The stages of an FE fit each took their raw columns from the host again (``X[cols].to_numpy()`` and an upload: 13 GB of host-to-device traffic at 100000 x 1000 over a 400 MB frame). The operand cache
of ``_fe_resident_operands`` is keyed by content, and hashing a strided 400 KB column costs about what copying it does, so it cannot serve a matrix built afresh from the frame.

Here the key is the identity of the column's memory: the live array that owns the buffer (the block of the frame), the address, the strides, the shape and the dtype. A column handed over as a VIEW
of the frame's block (``X[c].to_numpy()`` of a numpy-backed pandas frame) has the same key at every call; a copy (a stacked matrix, a fresh array) has a base of its own, which dies with it, and its
entry is dropped. A 257-element sample of the live column is compared on every hit, so a column refilled in place is re-uploaded. Entries sit in a device pool of their own, outside the memory limit of the
stage pools, and are bounded by ``_FRAME_FRACTION`` of the device memory (the coldest go first).

Measured 2026-12-05 at 100000 x 1000 on the 4 GB card (``audits/2026-12-05/raw_column_residency_experiment.md``): off by default. The stored 400 MB leaves 1.2 to 1.7 GB of free memory to the stage pools,
the family pass of the code batches then runs on the host (D2H 1.0 to 4.7 GB) and the fit takes 277 s against 221 s; the stages also hold their own copies of the frame (a subsample, a cast), each a
different owner, so the dedup is smaller than the frame count suggests.

``frame_columns`` returns ``None`` whenever the store does not apply (cupy missing, a column that is not a view, the store not switched on by ``MLFRAME_FE_FRAME_STORE=1`` or by ``auto`` on a device of 8 GB or more), and the caller then uploads as before.
"""

from __future__ import annotations

import logging
import threading
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Callable, cast

import numpy as np

logger = logging.getLogger(__name__)

#: Share of the device memory the stored columns may take together.
_FRAME_FRACTION = 0.15
#: Host bytes of the columns one block upload carries.
_BLOCK_BYTES = 64 << 20
_PROBE_POINTS = 257

_LOCK = threading.RLock()
_STORE: "OrderedDict[tuple, tuple]" = OrderedDict()  # key -> (weak reference to the owning array, probe bytes, device column)
_BYTES = [0]
_POOL: dict = {}


#: Device memory from which ``MLFRAME_FE_FRAME_STORE=auto`` switches the store on: the 4 GB card lost 56 s of 221 because the stored 400 MB left the stage pools too little room; a card with twice the memory keeps
#: several GB free beside it. Not yet measured on such a card, which is why ``auto`` is opt-in and the default stays off.
_AUTO_MIN_DEVICE_BYTES = 8 << 30
_DEVICE_TOTAL: "dict[int, int]" = {}


def _device_total_bytes() -> int:
    """Total memory of the current device in bytes (0 when it cannot be read), read once per device."""
    try:
        import cupy as cp

        device = int(cp.cuda.Device().id)
        total = _DEVICE_TOTAL.get(device)
        if total is None:
            total = _DEVICE_TOTAL[device] = int(cp.cuda.Device().mem_info[1])
        return total
    except Exception as exc:
        logger.debug("device memory query failed (%r); the auto frame store stays off", exc)
        return 0


def _enabled() -> bool:
    """Whether the store is on: ``MLFRAME_FE_FRAME_STORE=1`` switches it on, ``auto`` switches it on for a device of at least ``_AUTO_MIN_DEVICE_BYTES``, anything else (the default) leaves it off.
    Measured at 100000 x 1000 on the 4 GB card it cost more than it saved (see the module note)."""
    import os

    value = os.environ.get("MLFRAME_FE_FRAME_STORE", "0").strip().lower()
    if value == "auto":
        return _device_total_bytes() >= _AUTO_MIN_DEVICE_BYTES
    return value in ("1", "true", "on", "yes")


def _owner(a: np.ndarray) -> "np.ndarray | None":
    """The array that owns the buffer ``a`` views, or ``None`` when ``a`` is not a view of an array."""
    root = a
    while isinstance(root.base, np.ndarray):
        root = root.base
    return root if root is not a else None


def _probe(a: np.ndarray) -> bytes:
    """Bytes of about 257 evenly spaced elements of ``a`` (first and last included)."""
    n = int(a.size)
    idx = np.unique(np.linspace(0, n - 1, min(n, _PROBE_POINTS)).astype(np.intp))
    return bytes(a[idx].tobytes())


def _key(a: np.ndarray, owner: np.ndarray, target: np.dtype, device: int) -> tuple:
    """Identity of the column's memory and of the form it is stored in."""
    return (device, id(owner), int(a.__array_interface__["data"][0]), a.shape, a.strides, a.dtype.str, target.str)


def _budget(cp: Any) -> int:
    """Bytes the stored columns may hold."""
    try:
        return int(_FRAME_FRACTION * cp.cuda.Device().mem_info[1])
    except Exception as exc:  # no device information: a fixed budget
        logger.debug("device memory query failed (%r); using a fixed 512 MB frame-store budget", exc)
        return 512 << 20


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


def frame_columns(columns: Sequence[Any], dtype: Any = None) -> "list | None":
    """Device copies of the 1-D host ``columns`` (each a view of the frame's memory), in ``dtype`` (each column's own when ``None``), uploaded once per fit: the columns the store holds are returned
    as they are, the others go up in blocks and are stored. ``None`` when the store does not apply to these columns."""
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
    if any(o is None for o in owners):
        return None
    device = int(cp.cuda.Device().id)
    targets = [np.dtype(dtype) if dtype is not None else c.dtype for c in cols]
    keys = [_key(c, cast(np.ndarray, o), t, device) for c, o, t in zip(cols, owners, targets)]
    probes = [_probe(c) for c in cols]
    out: list = [None] * len(cols)
    with _LOCK:
        for j, key in enumerate(keys):
            ent = _STORE.get(key)
            if ent is not None and ent[0]() is owners[j] and ent[1] == probes[j]:
                _STORE.move_to_end(key)
                out[j] = ent[2]
    missing = [j for j, g in enumerate(out) if g is None]
    pos = 0
    pool = _pool(cp)
    while pos < len(missing):
        group = [missing[pos]]
        pos += 1
        size = cols[group[0]].size * targets[group[0]].itemsize
        while pos < len(missing):
            j = missing[pos]
            if cols[j].shape != cols[group[0]].shape or targets[j] != targets[group[0]] or size + cols[j].size * targets[j].itemsize > _BLOCK_BYTES:
                break
            group.append(j)
            size += cols[j].size * targets[j].itemsize
            pos += 1
        with cp.cuda.using_allocator(pool.malloc):
            block = cp.asarray(np.stack([cols[j].astype(targets[j], copy=False) for j in group]))  # one host-to-device copy for the group
            copies = [block[r].copy() for r in range(len(group))]
        del block
        budget = _budget(cp)
        with _LOCK:
            for j, dev in zip(group, copies):
                out[j] = dev
                if int(dev.nbytes) > budget:
                    continue
                if keys[j] in _STORE:
                    _BYTES[0] -= int(_STORE[keys[j]][2].nbytes)
                _STORE[keys[j]] = (weakref.ref(owners[j], _dropper(keys[j])), probes[j], dev)
                _BYTES[0] += int(dev.nbytes)
            while _BYTES[0] > budget and len(_STORE) > 1:
                _BYTES[0] -= int(_STORE.popitem(last=False)[1][2].nbytes)  # evict-ok: a miss uploads the column again
        del copies
        pool.free_all_blocks()  # the staging block is not kept: only the stored columns hold device memory
    return out


def frame_matrix(frame: Any, names: Sequence[str], dtype: Any = None) -> Any:
    """The ``(n, k)`` device matrix of the columns ``names`` of the pandas ``frame`` (column ``j`` is ``frame[names[j]]``), assembled on the device from the stored columns; ``None`` when the store does
    not apply (the caller builds and uploads the host matrix). The matrix is a fresh array in the caller's pool; the stored columns stay."""
    try:
        import cupy as cp

        views = [frame[c].to_numpy() for c in names]
    except Exception as exc:  # cupy missing, a name the frame lacks or a frame without a numpy view: the host path
        logger.debug("frame store not used (%s: %s)", type(exc).__name__, exc)
        return None
    cols = frame_columns(views, dtype)
    if cols is None:
        return None
    return cp.stack(cols, axis=1) if len(cols) > 1 else cols[0][:, None]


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


def clear_frame_store() -> None:
    """Drop every stored column and return the pool's memory (call at the end of an FE step, with the operand cache)."""
    with _LOCK:
        _STORE.clear()
        _BYTES[0] = 0
        pool = _POOL.get("pool")
    if pool is not None:
        pool.free_all_blocks()


__all__ = ["clear_frame_store", "frame_columns", "frame_matrix", "mi_block"]
