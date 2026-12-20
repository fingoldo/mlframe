"""GPU twin of ``_fe_credit_parsimony.oof_squared_error``: the per-row out-of-fold squared error of a ridge fit on the intercept and the design.

The host forms, for every fold, the training Gram and moment as the total minus the held-out part. The twin does the same: ``Z = [1, design, y]``, and block ``(chunk, fold, tile)`` sums ``Z[r, i] * Z[r, j]`` over
the rows of its chunk that belong to its fold, one thread per ``(i, j)`` entry, the rows walked by a warp-uniform loop (every lane reads the same row, so the fold test does not diverge) and one atomic add per
entry at the end of the chunk; the training system of a fold is the total of the held-out sums minus its own. The per-fold ridge systems are solved in one batched call, and a second kernel gives every row's squared
error under its own fold's weights. The penalty is the host's ``RIDGE * n`` on the slopes, none on the intercept.

The earlier form (one thread per ``(fold, i, j)`` entry, each looping over all the rows outside its fold) is kept as ``gram="serial"``: it launches ``F * p1 * p1`` threads, so at 500k rows it ran 110 ms, 94 % of the call.

The design, the target and the folds go up in row blocks of at most ``_BLOCK_BYTES`` (the sums add over blocks; the squared errors are written block by block), so a design larger than the device is not held whole.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import threading

from ._device_blocks import item_blocks
from ._twin_launch import threads_for

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the design, target and folds
_ROWS_PER_CHUNK = 512  # rows one block of the held-out sum kernel walks
_TILE = 128  # (i, j) entries per block of that kernel

_SRC = r"""
// block (f, i, j): sum over the rows outside fold f of Z[r, i] * Z[r, j]; Z has width p1 (the intercept, the design, then y)
extern "C" __global__ void parsimony_fold_gram_{REAL}(const {REAL}* __restrict__ Z, const int* __restrict__ folds,
        const long long n, const int p1, const int F, {ACC}* __restrict__ T)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = (long long)F * p1 * p1;
    if (idx >= total) return;
    const int f = (int)(idx / ((long long)p1 * p1));
    const int rem = (int)(idx - (long long)f * p1 * p1);
    const int i = rem / p1, j = rem - i * p1;
    // Intentional float64: statistic kept in 64-bit precision for the selection comparison
    // Intentional float64: the fold Gram is accumulated in 64-bit, as the host solves in 64-bit
    {ACC} acc = 0.0;
    for (long long r = 0; r < n; ++r) {
        if (folds[r] != f) acc += ({ACC})Z[r * p1 + i] * ({ACC})Z[r * p1 + j];
    }
    T[idx] = acc;
}

// block (chunk, fold f, tile): the held-out sums of Z[r, i] * Z[r, j] over the rows of the chunk whose fold is f; one thread per (i, j) entry of the tile
extern "C" __global__ void parsimony_fold_held_{REAL}(const {REAL}* __restrict__ Z, const int* __restrict__ folds,
        const long long n, const int p1, const long long chunk, {ACC}* __restrict__ T)
{
    const int f = blockIdx.y;
    const int q = blockIdx.z * blockDim.x + threadIdx.x;
    const int pp = p1 * p1;
    if (q >= pp) return;
    const int i = q / p1, j = q - i * p1;
    const long long r0 = (long long)blockIdx.x * chunk;
    const long long r1 = min(n, r0 + chunk);
    // Intentional float64: the fold Gram is accumulated in 64-bit, as the host solves in 64-bit
    {ACC} acc = 0.0;
    for (long long r = r0; r < r1; ++r) {
        if (folds[r] == f) acc += ({ACC})Z[r * p1 + i] * ({ACC})Z[r * p1 + j];
    }
    if (acc != 0.0) atomicAdd(&T[(long long)f * pp + q], acc);
}

// as parsimony_fold_held over the upper triangle only (i <= j: the sums are symmetric), one thread per entry of the triangle; the lower triangle is mirrored by the host
extern "C" __global__ void parsimony_fold_held_tri_{REAL}(const {REAL}* __restrict__ Z, const int* __restrict__ folds,
        const long long n, const int p1, const long long chunk, {ACC}* __restrict__ T)
{
    const int f = blockIdx.y;
    const int q = blockIdx.z * blockDim.x + threadIdx.x;
    if (q >= p1 * (p1 + 1) / 2) return;
    int i = 0, rem = q;
    while (rem >= p1 - i) { rem -= p1 - i; ++i; }
    const int j = i + rem;
    const long long r0 = (long long)blockIdx.x * chunk;
    const long long r1 = min(n, r0 + chunk);
    // Intentional float64: the fold Gram is accumulated in 64-bit, as the host solves in 64-bit
    {ACC} acc = 0.0;
    for (long long r = r0; r < r1; ++r) {
        if (folds[r] == f) acc += ({ACC})Z[r * p1 + i] * ({ACC})Z[r * p1 + j];
    }
    if (acc != 0.0) atomicAdd(&T[((long long)f * p1 + i) * p1 + j], acc);
}

// row r: squared error of y under its own fold's weights W (F, p) on [1, design]
extern "C" __global__ void parsimony_row_sqerr_{REAL}(const {REAL}* __restrict__ Z, const int* __restrict__ folds,
        const long long n, const int p1, const {REAL}* __restrict__ W, {REAL}* __restrict__ out)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    const int f = folds[r];
    const int p = p1 - 1;
    // Intentional float64: statistic kept in 64-bit precision for the selection comparison
    // Intentional float64: the prediction is accumulated in 64-bit
    {ACC} pred = 0.0;
    for (int i = 0; i < p; ++i) pred += ({ACC})Z[r * p1 + i] * ({ACC})W[f * p + i];
    const {ACC} e = ({ACC})Z[r * p1 + p] - pred;
    out[r] = ({REAL})(e * e);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> tuple:
    """The three kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type: the serial fold Gram, the row-split held-out sums, the row squared errors."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES_BY_REAL[real] = tuple(mod.get_function(f"parsimony_{n}_{real}") for n in ("fold_gram", "fold_held", "row_sqerr", "fold_held_tri"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _fold_sums(cp: Any, kernels: tuple, Zb: Any, fb: Any, nb: int, p1: int, F: int, gram: str, T: Any) -> None:
    """Add the fold sums of one row block ``Zb`` to ``T`` ``(F, p1, p1)``: the held-out sums of the upper triangle (``gram="rows"``), of every entry (``gram="rows_full"``), or the training sums (``gram="serial"``)."""
    k_gram, k_held, _, k_tri = kernels
    pp = p1 * p1
    if gram == "serial":
        Tb = cp.empty((F, p1, p1), dtype=cp.float64)  # Intentional float64: per-fold training sums in double precision
        threads = 128  # launch-ok: one thread per (fold, i, j) entry; the kernel has no per-block layout, any multiple of the warp size works
        k_gram(((F * pp + threads - 1) // threads,), (threads,), (Zb, fb, cp.int64(nb), cp.int32(p1), cp.int32(F), Tb))  # launch-ok: one thread per (fold, i, j) entry; no per-block layout
        T += Tb
        return
    chunks = (nb + _ROWS_PER_CHUNK - 1) // _ROWS_PER_CHUNK
    if gram == "rows":
        tri_tiles = (p1 * (p1 + 1) // 2 + _TILE - 1) // _TILE
        k_tri((chunks, F, tri_tiles), (_TILE,), (Zb, fb, cp.int64(nb), cp.int32(p1), cp.int64(_ROWS_PER_CHUNK), T))  # launch-ok: one thread per upper-triangle entry of a tile; the kernel has no per-block layout
        return
    tiles = (pp + _TILE - 1) // _TILE
    k_held((chunks, F, tiles), (_TILE,), (Zb, fb, cp.int64(nb), cp.int32(p1), cp.int64(_ROWS_PER_CHUNK), T))  # launch-ok: one thread per (i, j) entry of a tile; the kernel has no per-block layout


def oof_squared_error_dev(design: Any, y: Any, folds: Any, ridge: float, folds_count: int, real: str = "double", gram: str = "rows") -> Any:
    """Device twin of ``oof_squared_error(design, y, folds)``: ``(n,)`` device array of the per-row out-of-fold squared errors.

    ``ridge`` is the host's ``RIDGE`` and ``folds_count`` its ``FOLDS``, passed so the twin does not import the host module. ``gram="serial"`` selects the earlier one-thread-per-entry fold Gram kernel, ``gram="rows_full"`` the row-split held-out sums over every (i, j) entry (the upper triangle suffices: the sums are symmetric).
    """
    import cupy as cp

    # Intentional float64: statistic kept in double precision for the selection comparison
    dtype = cp.float64 if real == "double" else cp.float32
    n, k = int(design.shape[0]), int(design.shape[1])
    p1 = k + 2  # the intercept, the design and the target
    F = int(folds_count)
    p = k + 1
    kernels = _kernels(cp, real)
    blocks = item_blocks(cp, n, (p1 + 3) * np.dtype(dtype).itemsize + 4, _BLOCK_BYTES)

    def block_matrix(r0: int, r1: int) -> tuple:
        """``Z = [1, design, y]`` and the fold ids of the rows ``r0:r1`` on the device."""
        Z = cp.empty((r1 - r0, p1), dtype=dtype)
        Z[:, 0] = 1.0
        Z[:, 1 : k + 1] = cp.asarray(design[r0:r1], dtype=dtype)
        Z[:, k + 1] = cp.asarray(y[r0:r1], dtype=dtype).ravel()
        return Z, cp.ascontiguousarray(cp.asarray(folds[r0:r1], dtype=cp.int32).ravel())

    kept: dict = {}  # a single block stays on the device between the two passes, so the design is uploaded once
    T = cp.zeros((F, p1, p1), dtype=cp.float64)  # Intentional float64: fold sums in double precision
    for r0, r1 in blocks:
        Zb, fb = block_matrix(r0, r1)
        if len(blocks) == 1:
            kept[0] = (Zb, fb)
        _fold_sums(cp, kernels, Zb, fb, r1 - r0, p1, F, gram, T)
    if gram == "rows":
        upper = cp.triu(cp.ones((p1, p1), dtype=cp.float64))  # Intentional float64: mask of the sums' dtype
        T = T * upper + (T * (upper - cp.eye(p1, dtype=cp.float64))).swapaxes(1, 2)  # mirror the upper triangle into the lower
    if gram != "serial":
        T = T.sum(axis=0, keepdims=True) - T  # the training sums of a fold: the total of the held-out sums minus its own
    # Intentional float64: the penalty and the batched solve are in double precision
    pen = np.zeros((p, p), dtype=np.float64)
    pen[1:, 1:] = float(ridge) * n * np.eye(k)
    A = T[:, :p, :p] + cp.asarray(pen)
    rhs = T[:, :p, p]
    W = cp.linalg.solve(A, rhs[..., None])[..., 0]
    Wd = cp.ascontiguousarray(W.astype(dtype))
    out = cp.empty(n, dtype=dtype)
    k_row = kernels[2]
    for r0, r1 in blocks:
        Zb, fb = kept[0] if kept else block_matrix(r0, r1)
        nb = r1 - r0
        tb = threads_for(k_row, nb)
        k_row(((nb + tb - 1) // tb,), (tb,), (Zb, fb, cp.int64(nb), cp.int32(p1), Wd, out[r0:r1]))
    return out
