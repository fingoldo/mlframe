"""Device scan of the floor-parity period grid for many columns at once (twin of ``_parity_fe._parity_mi_grid_njit``).

Win axis: the host scan counts a ``2 x n_classes`` table per (column, period) with one pass over the rows each; at 100 columns x 120 periods x 100000 rows that is 12 000 passes (2.6 s on 8 cores). Here one block owns a
column and ``PB`` consecutive periods: its threads stride over the column ONCE, load each value and class once and update ``PB`` periods from registers. The table needs no 2-D histogram: for a period the rows of
parity 1 per class are counted (``ones``), the parity-0 counts are the class totals minus them, so each thread keeps ``PB * NC`` plain counters. A block reduces them into shared memory and the MI of its periods is
finished in the same kernel, with the host's formula and term order.

Values stay double precision (a float32 timestamp cannot resolve a small period; ``floor(v * inv)`` is taken in double as on the host); the class codes are one byte and only ``n_classes <= NC`` is handled (the host
scan stays for more classes). Columns with a non-finite value keep the host path (they are scanned on their own finite rows there).
"""

from __future__ import annotations

import logging
from typing import Any
import os

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe.utils.log_throttle import log_throttle

from ._raw_module_cache import RawModuleCache
from ._fast_host_ops import rows_of_columns
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

PB = 8  # periods per block
NC = 4  # largest class count the kernel handles
COLUMN_BLOCK = 32  # columns per launch: bounds the double copy of the block on the device (32 x n x 8 bytes); the columns go up in column blocks of this size

_SRC = r"""
#define PB 8
#define NC 4
// dtype-ok: Intentional wide type, reviewed 2026-11-05: on purpose, floor(v * inv) of a timestamp needs the wide type as on the host; the host uploads the wide type explicitly.
extern "C" __global__ void parity_mi_grid(const {ACC}* __restrict__ V, const unsigned char* __restrict__ Y, const {ACC}* __restrict__ INV,
                                          const long long* __restrict__ cls_tot, const long long n, const int G, const int nc, {ACC}* __restrict__ out) {
    const int col = blockIdx.x;
    const int p0 = blockIdx.y * PB;
    const {ACC}* v = V + (long long)col * n;
    {ACC} inv[PB];
    for (int p = 0; p < PB; ++p) inv[p] = (p0 + p < G) ? INV[(long long)col * G + p0 + p] : 1.0;
    unsigned int ones[PB][NC];
    for (int p = 0; p < PB; ++p) for (int k = 0; k < NC; ++k) ones[p][k] = 0u;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const {ACC} x = v[i];
        const int y = (int)Y[i];
#pragma unroll
        for (int p = 0; p < PB; ++p) {
            const unsigned int c = (unsigned int)((long long)floor(x * inv[p]) & 1LL);
#pragma unroll
            for (int k = 0; k < NC; ++k) ones[p][k] += c & (unsigned int)(y == k);
        }
    }
    __shared__ unsigned long long hist[PB * NC];
    for (int s = threadIdx.x; s < PB * NC; s += blockDim.x) hist[s] = 0ull;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < PB; ++p)
#pragma unroll
        for (int k = 0; k < NC; ++k) atomicAdd(&hist[p * NC + k], (unsigned long long)ones[p][k]);
    __syncthreads();
    if (threadIdx.x < PB && p0 + (int)threadIdx.x < G) {
        const int p = threadIdx.x;
        const {ACC} nn = ({ACC})n;
        {ACC} mi = 0.0;
        long long row[2] = {0, 0};
        for (int k = 0; k < nc; ++k) { const long long o = (long long)hist[p * NC + k]; row[1] += o; row[0] += cls_tot[k] - o; }
        for (int c = 0; c < 2; ++c) {
            if (row[c] == 0) continue;
            for (int k = 0; k < nc; ++k) {
                const long long o = (long long)hist[p * NC + k];
                const long long nij = c == 1 ? o : cls_tot[k] - o;
                if (nij == 0) continue;
                mi += (({ACC})nij / nn) * log((({ACC})nij * nn) / (({ACC})row[c] * ({ACC})cls_tot[k]));
            }
        }
        out[(long long)col * G + p0 + p] = mi;
    }
}
"""

_MODULE = RawModuleCache(_SRC.replace("{ACC}", "double"))


@oom_resilient
def parity_mi_grids_gpu(columns: "list[np.ndarray]", y_codes: np.ndarray, n_classes: int, grids: "list[np.ndarray]", frame: Any = None, names: "list | None" = None) -> "list[np.ndarray] | None":
    """MI of ``floor(v / p) mod 2`` against ``y_codes`` for every period ``p`` of each column's grid, one array per column (or ``None`` when the device path does not apply: more than ``NC`` classes, no cupy, a device fault).

    ``columns`` are all-finite double-precision vectors of one length; ``y_codes`` is the dense class code of every row (the same rows for every column); ``grids[j]`` is the period grid of column ``j``.
    ``frame`` and ``names`` (column ``j`` is ``frame[names[j]]``, the whole column) let single-precision columns come from the frame store.
    """
    if not columns or n_classes > NC or n_classes < 1:
        return None
    try:
        import cupy as cp
    except Exception as exc:
        logger.debug("device parity scan unavailable (%s)", exc)
        return None
    n = int(columns[0].shape[0])
    G = int(grids[0].shape[0])
    try:
        kernel = _MODULE.get(cp).get_function("parity_mi_grid")
        y_dev = cp.asarray(np.ascontiguousarray(y_codes, dtype=np.uint8))
        cls_tot = cp.asarray(np.bincount(np.asarray(y_codes, dtype=np.int64), minlength=NC).astype(np.int64))
        results: "list[np.ndarray]" = []
        for c0 in range(0, len(columns), COLUMN_BLOCK):
            block = columns[c0 : c0 + COLUMN_BLOCK]
            stored = None
            if frame is not None and names is not None and all(np.asarray(c).dtype == np.float32 for c in block):
                from ._fe_frame_device_store import frame_matrix

                stored = frame_matrix(frame, list(names[c0 : c0 + COLUMN_BLOCK]), np.float32, rows=True)
            if stored is not None:
                v_dev = stored.astype(cp.float64)  # Intentional float64: float32 widens exactly, so the kernel's double values are the same
            elif all(np.asarray(c).dtype == np.float32 for c in block):
                # Intentional float64: float32 widens exactly, so the kernel's double values are the same for half the upload bytes
                v_dev = cp.asarray(rows_of_columns([np.asarray(c) for c in block])).astype(cp.float64)
            else:
                # Intentional float64: floor(v / period) needs double precision on large values
                v_dev = cp.asarray(rows_of_columns([np.asarray(c) for c in block], dtype=np.float64))
            inv_dev = cp.asarray(np.ascontiguousarray(np.stack([1.0 / np.asarray(g, dtype=np.float64) for g in grids[c0 : c0 + COLUMN_BLOCK]])))  # Intentional float64: the host multiplies by the double reciprocal of the period
            out = cp.zeros((len(block), G), dtype=cp.float64)  # Intentional float64: MI statistic vector compared with the host's
            kernel((len(block), (G + PB - 1) // PB), (block_size_for(kernel, work_items=n),), (v_dev, y_dev, inv_dev, cls_tot, np.int64(n), np.int32(G), np.int32(n_classes), out))
            results.extend(list(cp.asnumpy(out)))
        return results
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "parity_gpu.scan_failed", logging.WARNING, "device parity scan failed (%r), using the host scan", exc)
        return None


def use_device_parity(n_rows: int, *, operands: object = None) -> bool:
    """Whether a parity scan over ``n_rows`` rows runs on the device: ``MLFRAME_PARITY_DEVICE=0|1`` forces a path, else the per-host kernel-tuning entry ``parity_scan_backend`` (swept over the row count),
    else ``PARITY_DEVICE_MIN_ROWS`` rows (the measured crossover, see the profile note)."""
    forced = os.environ.get("MLFRAME_PARITY_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    if _SPEC is not None:
        try:
            return str(_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n_rows))) == "device"
        except Exception as exc:
            logger.debug("parity_scan_backend: KTC choose() failed, using the floor: %s", exc)
    return int(n_rows) >= PARITY_DEVICE_MIN_ROWS


PARITY_DEVICE_MIN_ROWS = 5_000


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Kernel-tuning entry ``parity_scan_backend``: the numba scan against the device scan of 16 columns, swept over the row count
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_SWEEP_ROWS = [2_000, 5_000, 20_000, 100_000]
_SWEEP_COLUMNS = 16
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """``_SWEEP_COLUMNS`` timestamp-like double columns of ``dims["n_samples"]`` rows, a two-class target with a period-7 parity pattern, and each column's period grid."""
    from ._parity_fe import _parity_grid

    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    cols = [np.sort(rng.random(n)) * 1e6 + 1.6e9 for _ in range(_SWEEP_COLUMNS)]
    y = (np.floor(cols[0] / 7.0) % 2).astype(np.int64)
    return (cols, y, [_parity_grid(c) for c in cols])


def _sweep_host(cols: list, y: np.ndarray, grids: list) -> np.ndarray:
    """The numba prange kernel per column."""
    from ._parity_fe import _parity_mi_grid_njit

    return np.concatenate([np.asarray(_parity_mi_grid_njit(c, y, int(y.max()) + 1, g)) for c, g in zip(cols, grids)])


def _sweep_device(cols: list, y: np.ndarray, grids: list) -> np.ndarray:
    """The device scan; a failed launch raises, so the sweep never records a host fallback as a device time."""
    out = parity_mi_grids_gpu(cols, y, int(y.max()) + 1, grids)
    if out is None:
        raise RuntimeError("device parity scan unavailable")
    return np.concatenate(out)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from ._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="parity_scan_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-9, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__, "PARITY_DEVICE_MIN_ROWS"),
        gpu_capable=True,
        salt=_SALT,
        cli_label="parity_scan_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for parity_scan_backend failed: %s", e)
    _SPEC = None

__all__ = ["parity_mi_grids_gpu", "use_device_parity"]
