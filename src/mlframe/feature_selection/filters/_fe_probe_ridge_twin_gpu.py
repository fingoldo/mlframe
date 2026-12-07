"""GPU twin of ``_fe_probe_ridge.fit_ridge_closed_form``: the ridge fit of ``y`` on ``X`` with an unpenalised intercept.

The host centres the columns and the target, forms the centred Gram matrix with ``alpha`` on its diagonal and the right-hand side, and solves. The
twin takes the column means on the device, then one fused kernel fills the ``p x (p + 1)`` block ``[Gram + alpha I | rhs]`` by thread ``(i, j)``,
summing over the rows. The solve and the finiteness test follow the host: a singular system or a non-finite weight gives ``None``.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar.

The design and the target go up in row blocks of at most ``_BLOCK_BYTES``: the column sums and the split kernel's centred products add over the blocks (the kernel merges into a double buffer already), so a
design larger than the device is not held whole; a single block is uploaded once and reused by both passes. The one-thread-per-entry kernel writes its entries (it does not add), so it runs only when the
design is one block.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the design and the target

_SRC = r"""
// block (i, j), j < p: centred Gram entry plus alpha on the diagonal; j == p: the centred right-hand side against the centred target
extern "C" __global__ void ridge_centred_gram_{REAL}(const {REAL}* __restrict__ X, const {ACC}* __restrict__ y, const long long n, const int p,
        const {REAL}* __restrict__ mu, const {ACC} ym, const {ACC} alpha, {ACC}* __restrict__ B)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = (long long)p * (p + 1);
    if (idx >= total) return;
    const int i = (int)(idx / (p + 1)), j = (int)(idx - (long long)i * (p + 1));
    // Intentional float64: statistic kept in 64-bit precision for the selection comparison
    // Intentional float64: the centred products are accumulated in 64-bit, the normal equations square the conditioning
    {ACC} acc = 0.0;
    if (j < p) {
        for (long long r = 0; r < n; ++r) acc += (({ACC})X[r * p + i] - ({ACC})mu[i]) * (({ACC})X[r * p + j] - ({ACC})mu[j]);
        if (i == j) acc += ({ACC})alpha;
    } else {
        for (long long r = 0; r < n; ++r) acc += (({ACC})X[r * p + i] - ({ACC})mu[i]) * (y[r] - ym);
    }
    B[idx] = acc;
}

// grid S row chunks, block p*(p+1) threads (i, j): each accumulates its chunk of the centred products and merges into the 64-bit buffer by atomicAdd
extern "C" __global__ void ridge_centred_gram_split_{REAL}(const {REAL}* __restrict__ X, const {ACC}* __restrict__ y, const long long n, const int p,
        const {REAL}* __restrict__ mu, const {ACC} ym, {ACC}* __restrict__ B)
{
    const int idx = threadIdx.x;
    if (idx >= p * (p + 1)) return;
    const int i = idx / (p + 1), j = idx - i * (p + 1);
    const {ACC} mi = ({ACC})mu[i], mj = (j < p) ? ({ACC})mu[j] : ym;
    {ACC} acc = 0.0;
    for (long long r = blockIdx.x; r < n; r += gridDim.x) {
        const {ACC} a = ({ACC})X[r * p + i] - mi;
        const {ACC} b = (j < p) ? (({ACC})X[r * p + j] - mj) : (y[r] - mj);
        acc += a * b;
    }
    atomicAdd(&B[idx], acc);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()
_RAW: dict = {}


def _kernel(cp: Any, real: str, name: str = "ridge_centred_gram") -> Any:
    """The kernel ``name`` compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _RAW:
            _RAW[real] = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("{ACC}", "double"), options=("--std=c++14",))
        if (real, name) not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[(real, name)] = _RAW[real].get_function(f"{name}_{real}")
        return _MODULES_BY_REAL[(real, name)]


def fit_ridge_closed_form_dev(X: Any, y: Any, alpha: float, real: str = "auto", variant: str = "auto") -> "tuple[Any, float] | None":
    """Device twin of ``fit_ridge_closed_form(X, y, alpha)``: ``(weights, intercept)`` as a device array and a float, or ``None`` on a singular or non-finite fit.

    ``real`` is the value type of the design on the device: ``"auto"`` keeps a float32 design in float32 (half the bytes over the bus; the kernels widen every value to 64 bits, which is what the host
    does to the same values), anything else is carried as double-precision. The target is always double-precision."""
    import cupy as cp

    if real == "auto":
        # Intentional float64: the pivots, the column sums and the penalty of the centred Gram are double precision, as the host's
        real = "float" if np.dtype(getattr(X, "dtype", np.float64)) == np.float32 else "double"
    # Intentional float64: the normal equations square the conditioning of the columns, so they are formed and solved in double precision
    dtype = cp.float64 if real == "double" else cp.float32
    X2 = X if len(X.shape) == 2 else X[:, None]
    y1 = y.ravel()
    n, p = int(X2.shape[0]), int(X2.shape[1])
    blocks = item_blocks(cp, n, p * np.dtype(dtype).itemsize + 8, _BLOCK_BYTES)
    kept: "dict[int, tuple]" = {}  # a single block stays on the device between the two passes

    def block_of(r0: int, r1: int) -> tuple:
        """Rows ``r0:r1`` of the design and the target on the device in the value type (the one resident block when there is just one)."""
        if kept:
            return kept[0]
        A = cp.ascontiguousarray(cp.asarray(X2[r0:r1], dtype=dtype))
        tt = cp.ascontiguousarray(cp.asarray(y1[r0:r1], dtype=cp.float64))  # Intentional float64: the target stays in double precision
        if len(blocks) == 1:
            kept[0] = (A, tt)
        return A, tt

    # One pass over the row blocks: the products are centred on a pivot (the mean of the first block, a close estimate of the column means), and the exact centred system follows from the pivoted one:
    # sum (x - m)(x - m)' = sum (x - c)(x - c)' - n (m - c)(m - c)' with m the exact mean, so the design is uploaded once whatever its size.
    one_block = len(blocks) == 1
    col_sum = cp.zeros(p, dtype=cp.float64)  # Intentional float64: sums in double precision
    y_sum = 0.0
    pivot_x: Any = None
    pivot_y: Any = None
    split = variant == "split" or not one_block or (variant == "auto" and p * (p + 1) <= 1024)
    Bd: Any = cp.zeros(p * (p + 1), dtype=cp.float64) if split else None  # Intentional float64: partial products merge into a double buffer
    B: Any = None
    for r0, r1 in blocks:
        A, tt = block_of(r0, r1)
        if pivot_x is None:
            pivot_x = cp.ascontiguousarray(A.mean(axis=0))
            pivot_y = float(tt.mean())
        # Intentional float64: the pivots, the column sums and the penalty of the centred Gram are double precision, as the host's
        col_sum += A.sum(axis=0, dtype=cp.float64)
        # Intentional float64: the pivots, the column sums and the penalty of the centred Gram are double precision, as the host's
        y_sum += float(tt.sum(dtype=cp.float64))
        if split:
            # row chunks across blocks: the serial form launches 272 threads that each walk every row
            # Intentional float64: the pivots, the column sums and the penalty of the centred Gram are double precision, as the host's
            _kernel(cp, real, "ridge_centred_gram_split")((256,), (p * (p + 1),), (A, tt, cp.int64(r1 - r0), cp.int32(p), pivot_x, np.float64(pivot_y), Bd))  # launch-ok: one thread per (i, j) entry, rows split over 256 blocks; the kernel keeps no per-block layout
        else:
            B = cp.empty((p, p + 1), dtype=cp.float64)  # Intentional float64: the Gram entries are written in double precision
            total = p * (p + 1)
            threads = threads_for(_kernel(cp, real), total)
            # Intentional float64: the pivots, the column sums and the penalty of the centred Gram are double precision, as the host's
            _kernel(cp, real)(((total + threads - 1) // threads,), (threads,), (A, tt, cp.int64(n), cp.int32(p), pivot_x, np.float64(pivot_y), np.float64(alpha), B))
    mu64 = col_sum / n  # Intentional float64: the means are carried in double precision
    ym = y_sum / n
    if split:
        B64 = Bd.reshape(p, p + 1)
        B64[cp.arange(p), cp.arange(p)] += float(alpha)
    else:
        B64 = B  # the Gram entries are already double precision
    shift = mu64 - pivot_x.astype(cp.float64)  # Intentional float64: pivot offset of the column means
    B64[:, :p] -= n * cp.outer(shift, shift)
    B64[:, p] -= n * shift * (ym - pivot_y)
    mu = mu64
    try:
        w = cp.linalg.solve(B64[:, :p], B64[:, p])
    except (np.linalg.LinAlgError, cp.linalg.LinAlgError) as exc:
        logger.debug("fit_ridge_closed_form_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    if not bool(cp.isfinite(w).all()):
        return None
    # Intentional float64: statistic kept in double precision for the selection comparison
    intercept = ym - float(mu @ w)
    return w, intercept
