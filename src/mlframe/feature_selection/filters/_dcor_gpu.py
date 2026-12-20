"""Device twin of ``_orthogonal_dcor_fe._dcor_columns_kernel``: ``dcov2[j] = mean(a_j * B)`` and ``dvar2_x[j]`` of the double-centred distances of every column.

One block per column, the column's subsample in shared memory; thread ``i`` owns the rows ``i`` it strides over and accumulates the row sum, ``sum d^2``, ``sum d B[i, q]``
and ``(row / m)^2``; the block reduces the four totals and the host forms the same expressions as the host kernel. Everything is double: ``dvar2_x`` is
``sum d^2 - 2 m sum r^2 + m^2 g^2``, a cancellation that float32 sums would not survive (CUDA.md ``{ACC}``; the host kernel's note records the same for the dense form). The columns go up in column blocks bounded by a quarter of the free VRAM.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_SRC = r"""
// dtype-ok: Intentional wide accumulator type, reviewed 2026-11-05: narrow values with wide sums measured 45 ms against 46-49 ms (no gain, the {ACC} accumulations set the time); the host loads the wide type on purpose (dvar2_x is a cancellation).
extern "C" __global__ void dcor_cols(const {ACC}* __restrict__ xs, const {ACC}* __restrict__ b, const int m, const int k, {ACC}* __restrict__ sums) {
    extern __shared__ {ACC} sm[];
    {ACC}* sx = sm;                     // this column's m values
    {ACC}* red = sm + m;                // 4 * blockDim.x partials
    const int j = blockIdx.x;
    if (j >= k) return;
    for (int a = threadIdx.x; a < m; a += blockDim.x) sx[a] = xs[(long long)j * m + a];
    __syncthreads();
    {ACC} total = 0.0, sq = 0.0, cross = 0.0, sum_r2 = 0.0;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const {ACC} xi = sx[i];
        {ACC} row = 0.0;
        for (int q = 0; q < m; ++q) {
            const {ACC} d = fabs(xi - sx[q]);
            row += d;
            sq += d * d;
            cross += d * b[(long long)q * m + i];  // b is symmetric (twice-centred distances): column i of row q is row i of column q, so neighbouring threads (i, i+1) read consecutive words
        }
        total += row;
        const {ACC} r = row / m;
        sum_r2 += r * r;
    }
    const int t = threadIdx.x, nt = blockDim.x;
    red[t] = total; red[nt + t] = sq; red[2 * nt + t] = cross; red[3 * nt + t] = sum_r2;
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (t < s) { red[t] += red[t + s]; red[nt + t] += red[nt + t + s]; red[2 * nt + t] += red[2 * nt + t + s]; red[3 * nt + t] += red[3 * nt + t + s]; }
        __syncthreads();
    }
    if (t == 0) { sums[j * 4] = red[0]; sums[j * 4 + 1] = red[nt]; sums[j * 4 + 2] = red[2 * nt]; sums[j * 4 + 3] = red[3 * nt]; }
}
"""

_MAX_BLOCK = 256  # widest block the kernel's dynamic partials allow
_MAX_M = 4096  # shared memory: m doubles + 4 x 256 partials (40 KB at m = 4096)
_KERNEL: list = []
_DCOR_DEVICE_MIN_WORK = 1_000_000  # k * m * m pair terms from which the device wins without a tuning-cache measurement (GTX 1050 Ti)


def _dcor_kernel() -> Any:
    """The compiled kernel (compiled once)."""
    import cupy as cp

    if not _KERNEL:
        _KERNEL.append(cp.RawKernel(_SRC.replace("{ACC}", "double"), "dcor_cols"))
    return _KERNEL[0]


def _f64_on_device(cp: Any, a: Any) -> Any:
    """``a`` as a contiguous double array on the device: a device array (a stage whose block is already resident) is widened in place of a host round trip, a host array is uploaded."""
    if isinstance(a, cp.ndarray):
        return cp.ascontiguousarray(a, dtype=cp.float64)  # Intentional float64: dCor moments in double
    from ._device_upload_f64 import upload_as_float64

    return upload_as_float64(cp, a)  # a float32 host block crosses the bus as float32 and is widened here (exact); Intentional float64: dCor moments in double


def subsample_rows_device(device_block: Any, idx: np.ndarray, dtype: Any) -> Any:
    """The ``(k, len(idx))`` subsample ``device_block[:, idx]`` of a resident ``(k, n)`` block as a contiguous device array of ``dtype`` (a gather and a widening on the device: the
    values of the host gather ``X[idx].T`` cast to ``dtype``), or ``None`` without cupy or on a device fault (the caller gathers on the host)."""
    try:
        import cupy as cp

        cut = cp.take(device_block, cp.asarray(np.ascontiguousarray(idx, dtype=np.int64)), axis=1)
        return cp.ascontiguousarray(cut, dtype=dtype)
    except Exception as exc:
        log_throttle(logger, "_dcor_gpu.subsample_rows_device", logging.WARNING, "subsample cut on the device failed (%s: %s); host gather", type(exc).__name__, exc)
        return None


def dcor_columns_gpu(xs: np.ndarray, b: np.ndarray) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """``(dcov2, dvar2_x)`` of every row of ``xs`` ``(k, m)`` against the double-centred ``b`` ``(m, m)``, as ``_dcor_columns_kernel`` fills them; ``None`` on a device
    fault or a subsample over ``_MAX_M`` (the caller runs the host kernel). The columns go up in blocks bounded by a quarter of the free VRAM."""
    try:
        import cupy as cp

        k, m = int(xs.shape[0]), int(xs.shape[1])
        # Intentional float64: dCor moments in double (cancellation in dvar2_x)
        dcov2, dvar2 = np.empty(k, dtype=np.float64), np.empty(k, dtype=np.float64)
        if k == 0:
            return dcov2, dvar2
        if m < 1 or m > _MAX_M:
            return None
        kern = _dcor_kernel()
        b_d = _f64_on_device(cp, b)
        free = int(cp.cuda.Device().mem_info[0])
        col_block = max(1, min(k, (free // 4) // max(1, m * 8)))
        # the reduction halves blockDim.x over 4 dynamic partials per thread: a power of two; 256 keeps m doubles + the partials within the 48 KB block limit at m = 4096
        threads = block_size_for(kern, dyn_smem=(m + 4 * _MAX_BLOCK) * 8, work_items=m, pow2=True, max_width=_MAX_BLOCK)
        shared = (m + 4 * threads) * 8
        mm = float(m) * float(m)
        for start in range(0, k, col_block):
            stop = min(k, start + col_block)
            xs_d = _f64_on_device(cp, xs[start:stop])
            sums = cp.empty((stop - start) * 4, dtype=cp.float64)  # Intentional float64: dCor moments in double
            kern((stop - start,), (threads,), (xs_d, b_d, np.int32(m), np.int32(stop - start), sums), shared_mem=shared)
            s = sums.get().reshape(-1, 4)
            total, sq, cross, sum_r2 = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
            g = total / mm
            dcov2[start:stop] = cross / mm
            dvar2[start:stop] = (sq - 2.0 * m * sum_r2 + mm * g * g) / mm  # moment-ok: distances are translation-invariant, as in the host kernel
        return dcov2, dvar2
    except Exception as exc:
        log_throttle(logger, "_dcor_gpu.except_103", logging.WARNING, "device dCor not used (%s: %s); host kernel", type(exc).__name__, exc)
        return None


def dcor_backend(m: int, k: int) -> str:
    """'device' or 'cpu' for one dCor batch, from the per-host kernel-tuning cache (async sweep), else the work crossover; 'cpu' without a usable GPU or with
    ``MLFRAME_DCOR_DEVICE=0``."""
    import os

    from ._gpu_policy import gpu_globally_disabled

    if gpu_globally_disabled() or os.environ.get("MLFRAME_DCOR_DEVICE", "1").strip() == "0":
        return "cpu"
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return "cpu"
    except Exception as _silent_exc:
        log_throttle(logger, "_dcor_gpu.except_122", logging.INFO, "_dcor_gpu.py: suppressed %r", _silent_exc)
        return "cpu"
    fallback = "device" if int(k) * int(m) * int(m) >= _DCOR_DEVICE_MIN_WORK else "cpu"
    try:
        from pyutilz.performance.kernel_tuning.cache import KernelTuningCache

        res = KernelTuningCache.load_or_create().get_or_tune(
            "dcor_columns_backend",
            dims={"m": int(m), "k": int(k)},
            tuner=_run_dcor_sweep,
            axes=["m", "k"],
            fallback={"kernel_choice": fallback},
            code_version=_SPEC.code_version(),  # the registry entry's version: the fit's lookup and retune_all read and write one entry
            async_sweep=True,
        )
        if isinstance(res, str):
            return res
        if res:
            return str(res.get("kernel_choice", fallback))
    except Exception as exc:
        log_throttle(logger, "_dcor_gpu.backend_selection_failed", logging.WARNING, "dCor backend selection failed (%s: %s); using the work-crossover choice %r", type(exc).__name__, exc, fallback)
    return fallback


def _run_dcor_sweep():
    """Per-host host-vs-device sweep of the dCor batch over (m, k); [] when the sweep helper is unavailable."""
    try:
        from pyutilz.dev.benchmarking import sweep_backend_grid
    except Exception as exc:
        logger.debug("dCor sweep unavailable (%s: %s); no regions recorded", type(exc).__name__, exc)
        return []
    from ._orthogonal_dcor_fe import _dcor_columns_kernel, _u_centered_distance_matrix

    def _cpu(xs, b):
        """Host kernel."""
        dcov2, dvar2 = np.empty(xs.shape[0]), np.empty(xs.shape[0])
        _dcor_columns_kernel(xs, b, dcov2, dvar2)
        return np.concatenate([dcov2, dvar2])

    def _device(xs, b):
        """Device kernel, uploads included."""
        r = dcor_columns_gpu(xs, b)
        return None if r is None else np.concatenate(r)

    def _make_inputs(dims):
        """Random columns and a double-centred binary-label distance matrix."""
        m, k = int(dims["m"]), int(dims["k"])
        rng = np.random.default_rng(0)
        return (np.ascontiguousarray(rng.standard_normal((k, m))), np.ascontiguousarray(_u_centered_distance_matrix(rng.integers(0, 2, m).astype(np.float64))))  # Intentional float64: the statistic is computed in double

    return list(
        sweep_backend_grid(
            {"cpu": _cpu, "device": _device},
            {"m": [200, 500, 1000], "k": [8, 100, 400, 1000]},
            _make_inputs,
            reference="cpu",
            repeats=2,
            equiv_rtol=1e-9,
            equiv_atol=1e-12,
            decision_key="kernel_choice",
        )
        or []
    )


# The sweep is also registered with the central kernel-tuning registry under the name ``dcor_backend`` reads through ``get_or_tune`` (same tuner function and axes), so ``retune_all`` and the tuning CLI see
# and refresh it; the lazy asynchronous sweep above is unchanged.
from pyutilz.performance.kernel_tuning.registry import kernel_tuner

_SPEC = kernel_tuner(
    kernel_name="dcor_columns_backend",
    variant_fns=(),  # the two backends are timed by the sweep callable
    extra_fns=(_run_dcor_sweep,),  # the sweep and its grid: an edit of either re-tunes
    tuner=_run_dcor_sweep,
    axes={"m": [200, 500, 1000], "k": [8, 100, 400, 1000]},
    fallback={"kernel_choice": "cpu"},
    gpu_capable=True,
    salt=3,
    cli_label="dcor_columns_backend",
)
