"""Device twin of the occupied joint-cell count of a pair pool (the Miller-Madow bias terms of the order-2 maxT floor and of the pair gate).

``_pairwise_occupied_joint_k`` counts, for every pair ``(a, b)``, the distinct codes ``x_a * nbins_b + x_b`` over the rows (a host ``prange`` marking pass: 3.2 s for 499500 pairs of the 20000-row subsample of the scaled
floor, 6.6 s on the full rows of a 500000 x 1000 fit, both on the main thread). Here one block takes a pair, its threads mark the cells of a shared-memory table over the rows and the cells are counted by a block
reduction; the columns go up once as one ``(columns, rows)`` byte matrix. A pair whose table does not fit the shared memory (``nbins_a * nbins_b`` above ``_MAX_CELLS``) is counted by the host kernel, so every pair
has the host's integer count. Host or device is chosen by the kernel-tuning entry ``occupied_joint_k_backend`` (work = rows x pairs).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, cast

import numpy as np

from ._device_sort_safe import releases_cached_blocks
from ._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["occupied_joint_k_device", "occupied_joint_k_device_chosen"]

_MAX_CELLS = 12288
#: rows x pairs from which the device takes the count before a sweep has run.
DEVICE_FALLBACK_ROWS = 50_000_000
_SWEEP_ROWS = [5_000_000, 50_000_000, 500_000_000, 5_000_000_000]
_SWEEP_COLS = 200
_SALT = 2  # 2: the device path stops a pair once its table is full (occupied_joint_k_early)

_SRC = r"""
extern "C" __global__ void occupied_joint_k(const unsigned char* __restrict__ cols, const long long n, const long long* __restrict__ slot_a, const long long* __restrict__ slot_b,
                                            const int* __restrict__ nb_b, const int* __restrict__ cells, long long* __restrict__ out, const int n_pairs) {
    __shared__ unsigned char seen[MAXC];
    __shared__ int partial[256];
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const int nc = cells[p];
    for (int c = threadIdx.x; c < nc; c += blockDim.x) seen[c] = 0;
    __syncthreads();
    const unsigned char* a = cols + slot_a[p] * n;
    const unsigned char* b = cols + slot_b[p] * n;
    const int w = nb_b[p];
    for (long long i = threadIdx.x; i < n; i += blockDim.x) seen[(int)a[i] * w + (int)b[i]] = 1;
    __syncthreads();
    int cnt = 0;
    for (int c = threadIdx.x; c < nc; c += blockDim.x) cnt += seen[c];
    partial[threadIdx.x] = cnt;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[p] = partial[0];
}

// occupied_joint_k with the host kernel's early stop: the rows are marked in chunks (the first max(2048, 6 x cells) rows, then max(2048, cells) at a time) and the table is counted after each
// chunk, so a pair whose table fills in the first few thousand rows reads those rows only (occupied_joint_k reads every row of every pair).
extern "C" __global__ void occupied_joint_k_early(const unsigned char* __restrict__ cols, const long long n, const long long* __restrict__ slot_a, const long long* __restrict__ slot_b,
                                                  const int* __restrict__ nb_b, const int* __restrict__ cells, long long* __restrict__ out, const int n_pairs) {
    __shared__ unsigned char seen[MAXC];
    __shared__ int partial[256];
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const int nc = cells[p];
    for (int c = threadIdx.x; c < nc; c += blockDim.x) seen[c] = 0;
    __syncthreads();
    const unsigned char* a = cols + slot_a[p] * n;
    const unsigned char* b = cols + slot_b[p] * n;
    const int w = nb_b[p];
    long long i0 = 0;
    long long i1 = (long long)max(2048, 6 * nc);
    if (i1 > n) i1 = n;
    const long long step = (long long)max(2048, nc);
    int total = 0;
    while (true) {
        for (long long i = i0 + threadIdx.x; i < i1; i += blockDim.x) seen[(int)a[i] * w + (int)b[i]] = 1;
        __syncthreads();
        int cnt = 0;
        for (int c = threadIdx.x; c < nc; c += blockDim.x) cnt += seen[c];
        partial[threadIdx.x] = cnt;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
            __syncthreads();
        }
        total = partial[0];
        __syncthreads();  // every thread has read the total before partial is written again
        if (total >= nc || i1 >= n) break;
        i0 = i1;
        i1 = i1 + step < n ? i1 + step : n;
    }
    if (threadIdx.x == 0) out[p] = total;
}
"""
_MODULE: dict = {}
_MODULE_LOCK = threading.Lock()


def _kernel(cp: Any, name: str = "occupied_joint_k_early") -> Any:
    """The compiled kernel ``name`` (once): ``occupied_joint_k_early`` by default, ``occupied_joint_k`` (reads every row) kept as the earlier form."""
    with _MODULE_LOCK:
        if "m" not in _MODULE:
            _MODULE["m"] = cp.RawModule(code=_SRC.replace("MAXC", str(_MAX_CELLS)))
        if name not in _MODULE:
            _MODULE[name] = _MODULE["m"].get_function(name)
        return _MODULE[name]


@releases_cached_blocks
@oom_resilient
def occupied_joint_k_device(factors_data: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray) -> "Optional[np.ndarray]":
    """The occupied joint-cell count of every pair as an int64 vector (the host kernel's counts), or ``None`` when the device cannot take the call (no cupy, codes above 255, an allocation failure)."""
    try:
        import cupy as cp

        from ._column_gather_ktc import gather_columns_cm_auto as gather_columns_cm
        from ._permutation_null import _occupied_joint_k_cm_twophase_njit  # the host kernel, for the pairs whose table does not fit

        pa = np.ascontiguousarray(pair_a, dtype=np.int64)
        pb = np.ascontiguousarray(pair_b, dtype=np.int64)
        nb = np.ascontiguousarray(nbins, dtype=np.int64)
        if pa.size == 0:
            return np.empty(0, dtype=np.int64)
        data = np.asarray(factors_data)
        if int(nb.max()) > 255 or data.dtype.itemsize > 4:
            return None
        used, inverse = np.unique(np.concatenate([pa, pb]), return_inverse=True)
        n_pairs = int(pa.shape[0])
        slot_a, slot_b = inverse[:n_pairs].astype(np.int64), inverse[n_pairs:].astype(np.int64)
        cells = nb[pa] * nb[pb]
        fits = cells <= _MAX_CELLS
        cols = gather_columns_cm(data, used, dtype=np.uint8)
        out = np.empty(n_pairs, dtype=np.int64)
        idx = np.flatnonzero(fits)
        if idx.size:
            cols_d = cp.asarray(cols)
            n = int(cols.shape[1])
            for p0 in range(0, idx.size, 1 << 20):
                sel = idx[p0 : p0 + (1 << 20)]
                res = cp.empty(sel.shape[0], dtype=cp.int64)
                _kernel(cp)((int(sel.shape[0]),), (256,), (cols_d, np.int64(n), cp.asarray(slot_a[sel]), cp.asarray(slot_b[sel]), cp.asarray(nb[pb][sel].astype(np.int32)), cp.asarray(cells[sel].astype(np.int32)), res, np.int32(sel.shape[0])))  # launch-ok: the kernel's shared partial[256] and its tree reduction are written for exactly 256 threads a block
                out[sel] = cp.asnumpy(res)
        rest = np.flatnonzero(~fits)
        if rest.size:
            out[rest] = _occupied_joint_k_cm_twophase_njit(cols, slot_a[rest], slot_b[rest], nb[pa][rest], nb[pb][rest])
        return out
    except Exception as exc:  # no device / out of memory: the host kernel answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "occupied_joint_k_gpu_unavailable", logging.WARNING, "device occupied-cell count unavailable (%s: %s); the host kernel runs", type(exc).__name__, exc)
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _sweep_inputs(dims: dict) -> tuple:
    """``(codes, pair_a, pair_b, nbins)``: 200 columns of 24 bins and the pairs of their upper triangle, rows chosen so rows x pairs is ``dims["n_samples"]``."""
    ii, jj = np.triu_indices(_SWEEP_COLS, 1)
    n = max(500, int(dims["n_samples"]) // ii.size)
    data = np.random.default_rng(0).integers(0, 24, (n, _SWEEP_COLS)).astype(np.int8)
    return (data, ii.astype(np.int64), jj.astype(np.int64), np.full(_SWEEP_COLS, 24, dtype=np.int64))


def _sweep_host(data: np.ndarray, pa: np.ndarray, pb: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """The host kernel's counts."""
    from ._permutation_null import _pairwise_occupied_joint_k_host

    return np.asarray(_pairwise_occupied_joint_k_host(data, pa, pb, nb), dtype=np.int64)


def _sweep_device(data: np.ndarray, pa: np.ndarray, pb: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """The device counts; a failure raises, so it is never recorded as a host time."""
    got = occupied_joint_k_device(data, pa, pb, nb)
    if got is None:
        raise RuntimeError("occupied_joint_k_backend: the device path declined the sweep input")
    return cast(np.ndarray, got)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="occupied_joint_k_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0, residency=False),  # the codes live in a host matrix in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="occupied_joint_k_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for occupied_joint_k_backend failed: %s", e)
    _SPEC = None

occupied_joint_k_device_chosen = ktc_device_chooser(__name__, "occupied_joint_k_backend", env="MLFRAME_OCCUPIED_K_DEVICE")
