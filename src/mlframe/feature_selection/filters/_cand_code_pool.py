"""Bounded resident store for the binned candidate pool of the greedy CMI construction.

At 500000 rows x ~3900 candidates the int64 codes are 15 GB, and even the int16 ones (3.9 GB) do not fit a 4 GB card; the whole pool resident left no room for any other stage, which fell to the host path
(a 6800 s fit). The pool here keeps the codes in the narrowest unsigned dtype (one byte for up to 250 bins) and, once the device share is used up, in host memory; reading a candidate widens it back to the
int64 device array every consumer expects, so a block of candidates costs one small upload and cast each instead of keeping the pool resident.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

#: The most device memory the narrow codes of one pool may take, whatever the room is.
_DEVICE_POOL_BYTES = 512 * 1024 * 1024


class CandidateCodePool(dict):
    """``name -> int64 device codes``, stored narrow (device while the budget lasts, host after) and widened on read; ``bool(pool)`` is true once a candidate is stored. Built on the cupy module ``cp`` with at most ``device_budget`` bytes of narrow codes on the device."""

    def __init__(self, cp: Any, device_budget: int) -> None:
        super().__init__()
        self._cp = cp
        self._device_left = int(device_budget)

    def put(self, name: str, codes: Any, narrow_dtype: Any) -> None:
        """Store the device ``codes`` of candidate ``name`` as ``narrow_dtype`` (chosen by the caller from the bin count: no value-range read-back)."""
        cp = self._cp
        narrow = codes.astype(narrow_dtype, copy=False)
        if int(narrow.nbytes) <= self._device_left:
            self._device_left -= int(narrow.nbytes)
            super().__setitem__(name, narrow if narrow is not codes else cp.array(narrow, copy=True))
        else:
            super().__setitem__(name, cp.asnumpy(narrow))

    def put_block(self, names: Sequence[str], codes: Sequence[Any], narrow_dtype: Any) -> None:
        """:meth:`put` of a block of candidates: those that fit the device share stay on the device, the others are read back as ONE ``(k, n)`` narrow block (one transfer instead of one per candidate)."""
        cp = self._cp
        if len(codes) > 1 and len({(tuple(c.shape), c.dtype) for c in codes}) == 1:
            # one stack and one narrowing for the whole block instead of a copy per candidate: the columns that fit stay as rows of one contiguous device block, the rest are read back in one transfer
            narrow_block = cp.stack(list(codes)).astype(narrow_dtype, copy=False)
            each = int(narrow_block[0].nbytes)
            fit = min(len(names), max(0, self._device_left // max(1, each)))
            self._device_left -= fit * each
            kept = narrow_block if fit == len(names) else cp.ascontiguousarray(narrow_block[:fit])
            for i in range(fit):
                super().__setitem__(names[i], kept[i])
            if fit < len(names):
                host_rows = cp.asnumpy(narrow_block[fit:])
                for nm, row in zip(names[fit:], host_rows):
                    super().__setitem__(nm, row)
            return
        spilled: "list[tuple[str, Any]]" = []
        for nm, c in zip(names, codes):
            narrow = c.astype(narrow_dtype, copy=False)
            if int(narrow.nbytes) <= self._device_left:
                self._device_left -= int(narrow.nbytes)
                super().__setitem__(nm, narrow if narrow is not c else cp.array(narrow, copy=True))  # astype already made a private copy when the dtype changed
            else:
                spilled.append((nm, narrow))
        if spilled:
            host = cp.asnumpy(cp.stack([nr for _nm, nr in spilled]))
            for row, (nm, _nr) in zip(host, spilled):
                super().__setitem__(nm, row)

    def _widen(self, stored: Any) -> Any:
        """The int64 device array of one stored narrow column."""
        cp = self._cp
        dev = stored if isinstance(stored, cp.ndarray) else cp.asarray(stored)
        return dev.astype(cp.int64)

    def stack(self, names: Sequence[str]) -> Any:
        """The ``(n, len(names))`` int64 device matrix of the candidates ``names``: the columns kept on the host go up as ONE ``(k, n)`` narrow block (one upload instead of one per column), the device-resident ones are widened in place."""
        cp = self._cp
        stored = [super(CandidateCodePool, self).__getitem__(nm) for nm in names]
        if stored and all(isinstance(st, cp.ndarray) for st in stored):
            return cp.stack(stored, axis=1).astype(cp.int64)  # one stack pass and one widening (a column-by-column copy took 101 ms against 21 ms at 100000 x 753)
        n = int(stored[0].shape[0]) if stored else 0
        out = cp.empty((n, len(stored)), dtype=cp.int64)
        host = [i for i, st in enumerate(stored) if not isinstance(st, cp.ndarray)]
        if host:
            block = cp.asarray(np.stack([stored[i] for i in host]))  # (hosted columns, n) in the narrow dtype
            out[:, cp.asarray(np.asarray(host))] = block.T.astype(cp.int64)
        for i, st in enumerate(stored):
            if isinstance(st, cp.ndarray):
                out[:, i] = st
        return out

    def __getitem__(self, name: str) -> Any:
        """Widened device codes of ``name`` (``KeyError`` when absent)."""
        return self._widen(super().__getitem__(name))

    def get(self, name: str, default: Any = None) -> Any:
        """Widened device codes of ``name``, or ``default``."""
        stored = super().get(name)
        return default if stored is None else self._widen(stored)


def bin_candidate_pool(
    cp: Any, names: Sequence[str], columns: Sequence[Any], nbins: int, qbin_dtype: Any, block_codes: Callable[..., "list | None"], fingerprints: Callable[..., "list[int]"], budget_rows_bytes: int, n_rows: "int | None" = None
) -> "tuple[CandidateCodePool, dict[str, int]] | None":
    """Bin the candidate ``columns`` in blocks, fingerprint each block while its int64 codes are alive and keep only the narrow codes in a :class:`CandidateCodePool`.

    ``block_codes(columns, nbins, qbin_dtype)`` is ``resident_qbin_codes_block``, ``fingerprints(cp, columns)`` is ``pool_fingerprints``; ``budget_rows_bytes`` bounds the int64 bytes of one block; ``columns`` may be any handles ``block_codes`` understands (positions of device-made candidates) when ``n_rows`` gives the row count. ``None`` when
    a block cannot be binned on the device (the caller keeps its own fallback)."""
    from ._device_sort_safe import device_room

    n = int(columns[0].shape[0]) if n_rows is None else int(n_rows)
    per_col = max(1, 8 * n)
    step = max(2, int(max(per_col, int(budget_rows_bytes)) // per_col))
    room = int(device_room(cp))
    narrow_dtype = np.uint8 if int(nbins) + 1 <= 255 else np.int32  # codes are 0..nbins (NaN code nbins + 1 at most)
    pool = CandidateCodePool(cp, min(_DEVICE_POOL_BYTES, room // 8))
    fps: "dict[str, int]" = {}
    for c0 in range(0, len(columns), step):
        part_cols = list(columns[c0 : c0 + step])
        part_names = list(names[c0 : c0 + step])
        codes = block_codes(part_cols, nbins, qbin_dtype)
        if codes is None:
            return None
        for nm, fp in zip(part_names, fingerprints(cp, codes)):
            fps[nm] = int(fp)
        pool.put_block(part_names, list(codes), narrow_dtype)
        del codes
    return pool, fps


def stack_candidates(pool: Any, names: Sequence[str]) -> Any:
    """``(n, len(names))`` device matrix of the candidate codes ``names`` of ``pool``: one block upload for a :class:`CandidateCodePool`, a plain stack for a dict of device arrays."""
    if isinstance(pool, CandidateCodePool):
        return pool.stack(names)
    import cupy as cp

    return cp.stack([pool[nm] for nm in names], axis=1)
