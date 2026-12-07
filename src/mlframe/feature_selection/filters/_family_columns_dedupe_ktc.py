"""Kernel-tuning entry of the partition hashes of a family of integer-coded columns (FNV-1a of each column's first-appearance relabelling): the parallel njit pass against the device twin, swept in
every placement. The hashes travel as int64 bit patterns (the sweep compares signed values); the key is the number of columns."""

from __future__ import annotations

import numpy as np

from ._numba_utils_fe_kernels import _partition_hashes
from ._family_columns_dedupe_twin_gpu import partition_hashes_dev as _dev_fn
from ._ktc_entry import column_entry

_SWEEP_ROWS = [16, 64, 512]
_N = 20_000
_CODES = 64
_MAX_SCRATCH = 1 << 25


def _host(cols, n_codes):
    """The host partition hashes of the ``(K, n)`` code rows as int64 bit patterns."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        return _partition_hashes(np.ascontiguousarray(cols), int(n_codes)).view(np.int64)


def _dev(cols, n_codes):
    """The device partition hashes as int64 bit patterns (None without a device or when the label scratch would be too large)."""
    if int(cols.shape[0]) * int(n_codes) > _MAX_SCRATCH:
        return None
    res = _dev_fn(cols, int(n_codes))
    return None if res is None else res.view("int64")


def _sweep_inputs(dims: dict) -> tuple:
    """``K`` code rows, the second one a relabelling of the first (fixed seed)."""
    rng = np.random.default_rng(0)
    cols = rng.integers(0, _CODES, (int(dims["n_samples"]), _N))
    cols[1] = rng.permutation(_CODES)[cols[0]]
    return cols, _CODES


_SPEC, _auto = column_entry(__name__, "partition_hashes_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def partition_hashes_auto(cols: np.ndarray, n_codes: int) -> np.ndarray:
    """``(K,)`` uint64 partition hashes of the ``(K, n)`` code rows on the side the cache picks for ``K``."""
    return np.ascontiguousarray(_auto(cols, int(n_codes)), dtype=np.int64).view(np.uint64)


__all__ = ["_SPEC", "_SWEEP_ROWS", "partition_hashes_auto"]
