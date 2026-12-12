"""Kernel-tuning entry of ``average_ranks_many`` (average ranks of a batch of finite columns): host parallel radix ranking against the device bitonic ranking, swept in every
placement. The sweep input is the batch as an ``(n, k)`` matrix (so the row count is its first axis, the key); ``average_ranks_auto`` takes the list of columns.
"""

from __future__ import annotations

import logging

from typing import Sequence

import numpy as np

from ._eng_dedup_batch_corr_twin_gpu import average_ranks_many_dev as _dev_fn
from ._ktc_entry import column_entry
from ._mrmr_fit_impl._eng_dedup_batch_corr import average_ranks_many as _host_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
logger = logging.getLogger(__name__)


_SWEEP_ROWS = [20_000, 200_000, 1_000_000]
_K = 8


def _sweep_inputs(dims: dict) -> tuple:
    """Eight columns with ties, as an (n, 8) double matrix (fixed seed)."""
    return (np.round(np.random.default_rng(0).standard_normal((int(dims["n_samples"]), _K)), 2),)


def _host_rows(cols: Sequence[np.ndarray]) -> np.ndarray:
    """The host ranks of a list of columns, as a (k, n) matrix."""
    from ._numba_utils_typed_containers import append_array, new_f32_c_list, new_f64_c_list

    typed = new_f32_c_list() if cols[0].dtype == np.float32 else new_f64_c_list()
    for a in cols:
        append_array(typed, np.ascontiguousarray(a))
    out = np.empty((len(cols), cols[0].shape[0]), dtype=np.float64)  # Intentional float64: rank values kept at the width pandas ranks have
    _host_fn(typed, out)
    return out


def _host(m):
    """The host ranks of the columns of ``m``."""
    m = np.asarray(m)
    return _host_rows([np.ascontiguousarray(m[:, j]) for j in range(m.shape[1])])


def _dev(m):
    """The device ranks of the columns of ``m`` (None without a device)."""
    return _dev_fn([m[:, j] for j in range(m.shape[1])])


_SPEC, _auto = column_entry(__name__, "average_ranks_many_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def average_ranks_auto(cols: Sequence[np.ndarray]) -> np.ndarray:
    """``(k, n)`` average ranks of the columns on the side the cache picks for their row count."""
    n = int(cols[0].shape[0])
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=n)) == "device":
                dev = _dev_fn(list(cols))
                if dev is not None:
                    return np.asarray(dev, dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double
        except Exception as exc:  # the cache is optional: the host ranking stands
            logger.debug("device cache unavailable (%s: %s); the host ranking stands", type(exc).__name__, exc)
    return _host_rows(list(cols))


__all__ = ["_SPEC", "_SWEEP_ROWS", "average_ranks_auto"]
