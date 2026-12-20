"""Device twin of the shared-Z conditional MI of the DCD member ranking: ``I(X_j; Y | Z)`` of every candidate for a conditioning set ``Z`` of ANY width.

The batched CUDA CMI of ``info_theory._cmi_cuda`` keeps the joint table of (X, Y, Z) in shared memory and takes ONE conditioning column, so a ``Z`` of 20 to 50 selected columns (the production calls) never reached the
device: the host loop ``_cmi_loop_shared_z`` melts ``Z`` once and adds two histograms per candidate, 6.1 s of the main thread of a 500000 x 1000 fit and, for the two single-candidate calls of the relevance stage, 5.8 s.

Here ``Z`` and ``(Y, Z)`` are melted ONCE on the device into dense class codes (a joint of columns renumbered by the sorted distinct values: the same partition as ``merge_vars``), and the candidates go in blocks:
with ``S(keys) = sum over distinct keys of c ln c`` the plug-in ``I = (S(Z) + S(XYZ) - S(XZ) - S(YZ)) / n`` (the four entropies share ``ln n``), and each ``S`` is read off ONE radix sort of the 64-bit keys
``column | class * nbins_x + x`` of the block, so no table of ``classes x bins`` cells exists whatever the width of ``Z``. Equal to the host loop to the summation order (1e-12). Host or device is chosen by the
kernel-tuning entry ``dcd_member_relevance_backend`` (work = rows x candidates).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from .._device_budget import fit_items

from .._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from .._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["cmi_columns_shared_z_device", "cmi_from_class_codes_device", "member_relevance_device_chosen"]

#: rows x candidates from which the device takes the call before a sweep has run.
DEVICE_FALLBACK_ROWS = 4_000_000
_SWEEP_ROWS = [500_000, 2_000_000, 8_000_000, 32_000_000]
_SWEEP_WIDTH = 24
_SWEEP_COLS = 12
_SALT = 1
#: device bytes per cell of a candidate block: the keys, their sorted copy, the sort scratch and the run bookkeeping.
_BYTES_PER_CELL = 56
_COL_SHIFT = 44  # the column of a block sits above the 44 bits of ``class * nbins + x`` (classes < 2^26 at 4 million rows x 64 bins)


def _melt(cp: Any, columns: Any) -> "tuple[Any, int]":
    """Dense class codes of the joint of the ``(m, n)`` integer ``columns`` (rows of the matrix): the classes are the distinct value combinations, as ``merge_vars`` gives them, and their count.

    Columns are packed into one 64-bit key while the product of their widths stays below 2^60 and the key is made dense (one sort) only then: 30 columns of 10 bins take 3 sorts, not 30.
    """
    limit = 1 << 60
    codes = cp.zeros(int(columns.shape[1]), dtype=cp.int64)
    span = 1  # the key of the rows is below ``span``
    for j in range(int(columns.shape[0])):
        col = columns[j].astype(cp.int64)
        width = int(col.max()) + 1
        if span * width >= limit:
            _u, codes = cp.unique(codes, return_inverse=True)
            codes = codes.astype(cp.int64).ravel()
            span = int(_u.shape[0])
        codes = codes * width + col
        span *= width
    _u, codes = cp.unique(codes, return_inverse=True)
    return codes.astype(cp.int64).ravel(), int(_u.shape[0])


def _xlogx_sum(cp: Any, sorted_keys: Any) -> Any:
    """``sum over runs of equal keys of c ln c`` per column of the block, from the sorted flat keys (the column is the bits above ``_COL_SHIFT``): a ``(columns,)`` double array."""
    total = int(sorted_keys.shape[0])
    boundary = cp.empty(total, dtype=cp.bool_)
    boundary[0] = True
    boundary[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = cp.flatnonzero(boundary)
    counts = cp.diff(cp.concatenate([starts, cp.asarray([total], dtype=starts.dtype)])).astype(cp.float64)  # Intentional float64: the entropy sums are double, as the host's
    run_col = (sorted_keys[starts] >> _COL_SHIFT).astype(cp.int64)
    return cp.bincount(run_col, weights=counts * cp.log(counts))


@oom_resilient
def cmi_columns_shared_z_device(factors_data: np.ndarray, cand_indices: np.ndarray, target: np.ndarray, z: np.ndarray, factors_nbins: np.ndarray) -> "Optional[np.ndarray]":
    """``(len(cand_indices),)`` plug-in ``I(X_j; Y | Z)`` for the columns ``cand_indices`` of ``factors_data``, ``Y`` the joint of the columns ``target`` and ``Z`` the joint of the columns ``z`` (disjoint sets,
    the caller checks), or ``None`` when the device cannot take it (no cupy, an allocation failure): the host loop then runs."""
    try:
        import cupy as cp

        from .._device_sort_safe import device_room, device_sort, release_cached_blocks

        from .._column_gather_ktc import gather_columns_cm_auto as gather_columns_cm

        data = np.asarray(factors_data)
        cand = np.asarray(cand_indices, dtype=np.int64)
        n = int(factors_data.shape[0])
        p = int(cand.shape[0])
        if p == 0 or n < 2:
            return np.zeros(p, dtype=np.float64)  # Intentional float64: MI statistic output vector
        try:
            nb = np.asarray(factors_nbins, dtype=np.int64)
            # the columns are gathered by the tiled parallel gather: ``factors_data[:, cols].T`` reads each column of a wide row-major code matrix through a cache line an element (0.35 s for 35 columns of 500000 rows)
            z_d = cp.asarray(gather_columns_cm(data, np.asarray(z, dtype=np.int64), dtype=data.dtype))
            y_d = cp.asarray(gather_columns_cm(data, np.asarray(target, dtype=np.int64), dtype=data.dtype))
            z_code, kz = _melt(cp, z_d)
            yz_code, _kyz = _melt(cp, cp.concatenate([y_d, z_d], axis=0))
            del z_d, y_d
            if kz * int(nb[cand].max()) >= (1 << _COL_SHIFT) or n >= (1 << 30):
                return None
            s_z = float(_xlogx_sum(cp, device_sort(z_code.astype(cp.int64)))[0]) if kz else 0.0
            s_yz = float(_xlogx_sum(cp, device_sort(yz_code.astype(cp.int64)))[0])
            out = np.empty(p, dtype=np.float64)  # Intentional float64: MI statistic output vector
            col_block = fit_items(device_room(cp), n * _BYTES_PER_CELL, p, slack=3.4)
            for c0 in range(0, p, col_block):
                block = cand[c0 : c0 + col_block]
                b = int(block.shape[0])
                x = cp.asarray(gather_columns_cm(data, block, dtype=data.dtype)).astype(cp.int64)  # (b, n)
                nbx = cp.asarray(nb[block])[:, None]
                col = (cp.arange(b, dtype=cp.int64) << _COL_SHIFT)[:, None]
                s_xz = _xlogx_sum(cp, device_sort((col + z_code[None, :] * nbx + x).ravel()))
                s_xyz = _xlogx_sum(cp, device_sort((col + yz_code[None, :] * nbx + x).ravel()))
                res = (s_z + s_xyz - s_xz - s_yz) / float(n)
                out[c0 : c0 + b] = np.maximum(cp.asnumpy(res[:b]), 0.0)
                del x, col
            return out
        finally:
            release_cached_blocks(cp)
    except Exception as exc:  # no device / out of memory: the host loop answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "dcd_cmi_long_z_gpu_unavailable", logging.WARNING, "device shared-Z CMI unavailable (%s: %s); the host loop runs", type(exc).__name__, exc)
        return None


@oom_resilient
def cmi_from_class_codes_device(cand_rows: np.ndarray, z_code: np.ndarray, yz_code: np.ndarray) -> "Optional[np.ndarray]":
    """``(p,)`` plug-in ``I(X_j; Y | Z)`` of the code rows ``cand_rows`` ``(p, n)`` (small non-negative integers) given the dense class codes of ``Z`` and of ``(Y, Z)`` (both ``(n,)``), the same sort-based
    sums as :func:`cmi_columns_shared_z_device`; ``None`` when the device cannot take it. With ``Z`` one class (all zeros) and ``(Y, Z)`` the classes of ``Y`` this is ``I(X_j; Y)``.
    """
    try:
        import cupy as cp

        from .._device_sort_safe import device_room, device_sort, release_cached_blocks

        p, n = int(cand_rows.shape[0]), int(cand_rows.shape[1])
        if p == 0 or n < 2:
            return np.zeros(p, dtype=np.float64)  # Intentional float64: MI statistic output vector
        try:
            z_d = cp.asarray(np.ascontiguousarray(z_code, dtype=np.int64))
            yz_d = cp.asarray(np.ascontiguousarray(yz_code, dtype=np.int64))
            kz, kyz = int(z_d.max()) + 1, int(yz_d.max()) + 1
            nbx = np.asarray(cand_rows.max(axis=1), dtype=np.int64) + 1
            if max(kz, kyz) * int(nbx.max()) >= (1 << _COL_SHIFT) or n >= (1 << 30):
                return None
            s_z = float(_xlogx_sum(cp, device_sort(z_d))[0])
            s_yz = float(_xlogx_sum(cp, device_sort(yz_d))[0])
            out = np.empty(p, dtype=np.float64)  # Intentional float64: MI statistic output vector
            col_block = fit_items(device_room(cp), n * _BYTES_PER_CELL, p, slack=3.4)
            for c0 in range(0, p, col_block):
                x = cp.asarray(np.ascontiguousarray(cand_rows[c0 : c0 + col_block])).astype(cp.int64)
                b = int(x.shape[0])
                nb = cp.asarray(nbx[c0 : c0 + b])[:, None]
                col = (cp.arange(b, dtype=cp.int64) << _COL_SHIFT)[:, None]
                s_xz = _xlogx_sum(cp, device_sort((col + z_d[None, :] * nb + x).ravel()))
                s_xyz = _xlogx_sum(cp, device_sort((col + yz_d[None, :] * nb + x).ravel()))
                out[c0 : c0 + b] = np.maximum(cp.asnumpy((s_z + s_xyz - s_xz - s_yz) / float(n))[:b], 0.0)
                del x, col
            return out
        finally:
            release_cached_blocks(cp)
    except Exception as exc:  # no device / out of memory: the host loop answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "dcd_cmi_codes_gpu_unavailable", logging.WARNING, "device CMI of code rows unavailable (%s: %s); the host loop runs", type(exc).__name__, exc)
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _sweep_inputs(dims: dict) -> tuple:
    """``(factors_data, candidates, target, z, nbins)``: ``dims["n_samples"] / 12`` rows, 12 candidates, a target column and 24 conditioning columns of 8 bins."""
    n = max(2_000, int(dims["n_samples"]) // _SWEEP_COLS)
    k = _SWEEP_COLS + 1 + _SWEEP_WIDTH
    rng = np.random.default_rng(0)
    data = rng.integers(0, 8, (n, k)).astype(np.int8)
    data[:, 0] = (data[:, _SWEEP_COLS + 1] + data[:, 1] + rng.integers(0, 3, n)) % 8
    return (data, np.arange(1, 1 + _SWEEP_COLS, dtype=np.int64), np.asarray([_SWEEP_COLS], dtype=np.int64), np.arange(_SWEEP_COLS + 1, k, dtype=np.int64), np.full(k, 8, dtype=np.int64))


def _sweep_host(data: np.ndarray, cand: np.ndarray, target: np.ndarray, z: np.ndarray, nbins: np.ndarray) -> np.ndarray:
    """The host loop's values."""
    from ._dcd_member_rank_batch import _cmi_loop_shared_z

    return np.asarray(_cmi_loop_shared_z(data, cand, target, z, nbins), dtype=np.float64)  # Intentional float64: comparison vector


def _sweep_device(data: np.ndarray, cand: np.ndarray, target: np.ndarray, z: np.ndarray, nbins: np.ndarray) -> np.ndarray:
    """The device values; a failure raises, so it is never recorded as a host time."""
    got = cmi_columns_shared_z_device(data, cand, target, z, nbins)
    if got is None:
        raise RuntimeError("dcd_member_relevance_backend: the device path declined the sweep input")
    return got


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="dcd_member_relevance_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-9, atol=1e-11, residency=False),  # the matrix lives in host memory in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="dcd_member_relevance_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for dcd_member_relevance_backend failed: %s", e)
    _SPEC = None

member_relevance_device_chosen = ktc_device_chooser(__name__, "dcd_member_relevance_backend", env="MLFRAME_DCD_MEMBER_RELEVANCE_DEVICE")
