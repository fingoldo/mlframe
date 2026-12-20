"""Device twin of ``_searchsorted_2d_right_njit_parallel`` for a finite float32 frame: the codes of every column against its inner bin edges.

The host kernel compares each value with the padded edge matrix of its column (a binary search, parallel over rows); at 500000 x 1000 that is the last host pass of ``categorize_dataset`` after the edges
(``_partition_edges_gpu``). Here a block of columns goes up as float32 rows and one launch counts, per value, the edges not above it (``searchsorted(side="right")``) by binary search over the column's edges in
shared memory, comparing in double precision as the host does; the codes come back in the narrow code dtype of the frame. Equal to the host kernel for every finite input. Host or device is chosen by the
kernel-tuning entry ``partition_codes_backend`` (work = rows x columns).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, cast

import numpy as np
from .._device_budget import fit_items

from .._device_sort_safe import releases_cached_blocks

from .._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from .._oom_retry import oom_resilient, reraise_oom
from .._fast_host_ops import take_columns

logger = logging.getLogger(__name__)

__all__ = ["edge_codes_block_device", "edge_codes_rows_device", "partition_codes_device", "partition_codes_device_chosen"]

#: cells (rows x columns) from which the device takes the frame before a sweep has run.
DEVICE_FALLBACK_ROWS = 4_000_000
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [200_000, 1_000_000, 4_000_000, 16_000_000, 64_000_000]
_SWEEP_COLS = 100
_SALT = 1


_CODES_SRC = r"""
extern "C" __global__ void edge_codes(const float* x, const double* edges, const int n_edges, const long long n, CODE_T* out) {  // dtype-ok: the edges are double (padded by the caller), compared in double as the host kernel does
    extern __shared__ double edge_s[];
    const long long col = blockIdx.y;
    for (int e = threadIdx.x; e < n_edges; e += blockDim.x) edge_s[e] = edges[col * n_edges + e];
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const double v = (double)x[col * n + i];
        int lo = 0, hi = n_edges;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (edge_s[mid] <= v) lo = mid + 1; else hi = mid;
        }
        out[col * n + i] = (CODE_T)lo;
    }
}
"""
_C_TYPES = {1: "signed char", 2: "short", 4: "int", 8: "long long"}
_CODE_MODULES: dict = {}
_CODE_MODULES_LOCK = threading.Lock()


def _codes_kernel(cp: Any, itemsize: int) -> Any:
    """The compiled ``edge_codes`` kernel writing codes of ``itemsize`` bytes."""
    with _CODE_MODULES_LOCK:
        if itemsize not in _CODE_MODULES:
            _CODE_MODULES[itemsize] = cp.RawModule(code=_CODES_SRC.replace("CODE_T", _C_TYPES[itemsize]))
        module = _CODE_MODULES[itemsize]
    return module.get_function("edge_codes")


def edge_codes_block_device(cp: Any, xd: Any, edges_padded: np.ndarray, dt: Any) -> Any:
    """``(b, n)`` device codes of the ``(b, n)`` device float32 rows ``xd`` against the host ``(b, n_edges)`` double edges ``edges_padded`` (ascending, padded with ``inf``), in the integer type ``dt``."""
    dt = np.dtype(dt)
    b, n = int(xd.shape[0]), int(xd.shape[1])
    n_edges = int(edges_padded.shape[1])
    threads = 256
    grid_x = int(min((n + threads - 1) // threads, 256))
    ed = cp.asarray(np.ascontiguousarray(edges_padded, dtype=np.float64))  # Intentional float64: the edges are compared in double, as the host kernel does
    codes = cp.empty((b, n), dtype=dt)
    _codes_kernel(cp, dt.itemsize)((grid_x, b), (threads,), (xd, ed, np.int32(n_edges), np.int64(n), codes), shared_mem=8 * n_edges)  # launch-ok: a grid-stride loop over the rows with no per-block layout; any multiple of the warp size works
    return codes


# Row-major twin of ``edge_codes`` for the fused quantile path: the block's codes were written column-major and then transposed by a cupy copy for the read-back (3.2 + 1.95 ms
# a 167-column block of 100000 rows), comparing in double, which a consumer card runs at 1/32 of its float rate. Here a tile of 32 rows x 64 columns is coded through
# shared memory and written row-major, and each double edge is rounded up to the nearest float32 on the host: for a float32 value v, ``e <= v`` exactly when
# ``ceil32(e) <= v``, so the codes are the double comparison's. 2.58 ms for the same block (GTX 1050 Ti); a 32-column tile 3.15 ms, a linear edge count 2.84 ms.
_CODES_RM_SRC = r"""
#define TR 32
#define TC 64
extern "C" __global__ void __launch_bounds__(256) edge_codes_rm(const float* __restrict__ x, const float* __restrict__ edges, const int n_edges, const long long n, const int b, CODE_T* __restrict__ out) {
    __shared__ CODE_T tile[TC][TR + 4];
    extern __shared__ float edge_s[];  // TC columns x n_edges
    const int c0 = blockIdx.y * TC;
    const long long r0 = (long long)blockIdx.x * TR;
    const int tx = threadIdx.x, ty = threadIdx.y;  // 32 x 8
    for (int e = ty * 32 + tx; e < TC * n_edges; e += 256) {
        const int c = c0 + e / n_edges;
        edge_s[e] = c < b ? edges[(long long)c * n_edges + e % n_edges] : 0.0f;
    }
    __syncthreads();
    for (int cc = ty; cc < TC; cc += 8) {
        const int c = c0 + cc;
        const long long i = r0 + tx;
        int lo = 0;
        if (c < b && i < n) {
            const float v = x[(long long)c * n + i];
            const float* ec = edge_s + cc * n_edges;
            int hi = n_edges;
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (ec[mid] <= v) lo = mid + 1; else hi = mid; }
        }
        tile[cc][tx] = (CODE_T)lo;
    }
    __syncthreads();
    for (int rr = ty; rr < TR; rr += 8) {
        const long long i = r0 + rr;
        for (int cx = tx; cx < TC; cx += 32) {
            const int c = c0 + cx;
            if (i < n && c < b) out[i * b + c] = tile[cx][rr];
        }
    }
}
"""
_CODES_RM_COLS = 64  # TC of the kernel


def _ceil_float32(edges: np.ndarray) -> np.ndarray:
    """Each double of ``edges`` rounded up to the nearest float32 (``inf`` above the float32 range): ``e <= v`` exactly when ``_ceil_float32(e) <= v`` for every float32 ``v``."""
    # Intentional float64: the edges are double; the rounding is decided against them
    e = np.ascontiguousarray(edges, dtype=np.float64)
    with np.errstate(over="ignore"):
        f = e.astype(np.float32)
    below = f.astype(np.float64) < e  # Intentional float64: compares the rounded edge with the double one
    f[below] = np.nextafter(f[below], np.float32(np.inf))
    return f


def _codes_rm_kernel(cp: Any, itemsize: int) -> Any:
    """The compiled ``edge_codes_rm`` kernel writing codes of ``itemsize`` bytes."""
    key = ("rm", itemsize)
    with _CODE_MODULES_LOCK:
        if key not in _CODE_MODULES:
            _CODE_MODULES[key] = cp.RawModule(code=_CODES_RM_SRC.replace("CODE_T", _C_TYPES[itemsize]))
        module = _CODE_MODULES[key]
    return module.get_function("edge_codes_rm")


def edge_codes_rows_device(cp: Any, xd: Any, edges: np.ndarray, dt: Any) -> Any:
    """``(n, b)`` C-contiguous device codes (row-major, as the host matrix takes them) of the ``(b, n)`` device float32 rows ``xd`` against the host ``(b, n_edges)`` double edges ``edges``
    (ascending), in the integer type ``dt``: :func:`edge_codes_block_device` transposed, from one kernel."""
    dt = np.dtype(dt)
    b, n = int(xd.shape[0]), int(xd.shape[1])
    n_edges = int(edges.shape[1])
    ed = cp.asarray(_ceil_float32(edges))
    codes = cp.empty((n, b), dtype=dt)
    grid = ((n + 31) // 32, (b + _CODES_RM_COLS - 1) // _CODES_RM_COLS)
    _codes_rm_kernel(cp, dt.itemsize)(grid, (32, 8), (xd, ed, np.int32(n_edges), np.int64(n), np.int32(b), codes), shared_mem=4 * _CODES_RM_COLS * max(1, n_edges))  # launch-ok: the 32 x 8 block is the geometry of the 64 x 32 shared tile (TR, TC defines; each thread moves its rows in steps of 8)
    return codes


@releases_cached_blocks
@oom_resilient
def partition_codes_device(arr: np.ndarray, edges_per_col: list, code_dtype: Any) -> "Optional[np.ndarray]":
    """The ``(n, k)`` codes of the finite float32 matrix ``arr`` against the inner edges of each column (``searchsorted(edges, x, side="right")``: the number of edges not above the value), as the host
    kernel ``_searchsorted_2d_right_njit_parallel`` gives them, computed per column block on the device; ``None`` when the device cannot take it (not float32, no device, no room).
    """
    try:
        import cupy as cp

        dt = np.dtype(code_dtype)
        if arr.ndim != 2 or arr.dtype != np.float32 or dt.itemsize not in _C_TYPES or dt.kind != "i":
            return None
        n, k = int(arr.shape[0]), int(arr.shape[1])
        n_edges = max((int(np.size(e)) for e in edges_per_col), default=0)
        if k == 0 or n == 0:
            return None
        padded = np.full((k, max(n_edges, 1)), np.inf, dtype=np.float64)  # Intentional float64: the edges are compared in double, as the host kernel does
        for j, e in enumerate(edges_per_col):
            if np.size(e):
                padded[j, : np.size(e)] = e
        from .._device_sort_safe import device_room

        free = device_room(cp)  # the room under THIS stage's pool limit (concurrent stages share the card; a device-wide free count over-asks and WDDM then pages the device into host commit)
        col_block = fit_items(free, n * (4 + 2 * dt.itemsize), k, slack=3.4)
        out = np.empty((n, k), dtype=dt)
        rows_in = arr.T if (arr.flags.f_contiguous and not arr.flags.c_contiguous) else None
        for j0 in range(0, k, col_block):
            j1 = min(k, j0 + col_block)
            xd = cp.asarray(rows_in[j0:j1]) if rows_in is not None else cp.ascontiguousarray(cp.asarray(take_columns(arr, slice(j0, j1))).T)
            if not bool(cp.isfinite(xd).all()):
                return None  # the host kernel walks a NaN past every edge; this one has no such contract
            codes = edge_codes_block_device(cp, xd, np.ascontiguousarray(padded[j0:j1]), dt)
            out[:, j0:j1] = cp.ascontiguousarray(codes.T).get()
        return out
    except Exception as exc:  # no device / out of memory: the host kernel answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "partition_codes_gpu_unavailable", logging.WARNING, "device edge codes unavailable (%s: %s); the host kernel runs", type(exc).__name__, exc)
        return None


def _sweep_inputs(dims: dict) -> tuple:
    """``(matrix, inner edges (columns, 47))`` of ``dims["n_samples"]`` cells: 100 standard-normal float32 columns with their quantile edges."""
    n = max(500, int(dims["n_samples"]) // _SWEEP_COLS)
    arr = np.random.default_rng(0).standard_normal((n, _SWEEP_COLS)).astype(np.float32)
    edges = np.quantile(arr.astype(np.float64), np.linspace(0.0, 1.0, 49)[1:-1], axis=0).T  # Intentional float64: edges are double
    return (arr, np.ascontiguousarray(edges))


def _sweep_host(arr: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The host kernel's codes."""
    from ._kernels import _searchsorted_2d_right_njit_parallel

    out = np.empty(arr.shape, dtype=np.int8)
    _searchsorted_2d_right_njit_parallel(np.ascontiguousarray(edges.T), arr, out)
    return out


def _sweep_device(arr: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The device codes; a failure raises, so it is never recorded as a host time."""
    got = partition_codes_device(arr, list(edges), np.int8)
    if got is None:
        raise RuntimeError("partition_codes_backend: the device path declined the sweep input")
    return cast(np.ndarray, got)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="partition_codes_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0, residency=False),  # the frame lives in host memory in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="partition_codes_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for partition_codes_backend failed: %s", e)
    _SPEC = None

partition_codes_device_chosen = ktc_device_chooser(__name__, "partition_codes_backend", env="MLFRAME_PARTITION_CODES_DEVICE", pairs=False)
