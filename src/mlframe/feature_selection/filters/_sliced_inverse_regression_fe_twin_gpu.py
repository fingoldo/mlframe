"""GPU twin of ``_sliced_inverse_regression_fe._sir_fit``: the top SIR eigendirections of ``X`` against the slice labels.

Two passes over the rows, each a grid of row chunks of ``_ROWS_PER_CHUNK`` rows (grid-stride over the whole matrix with one atomic add per entry at the end of a chunk): the first sums the columns
per slice (block ``(chunk, slice, column tile)``, one thread per column, the rows walked by a warp-uniform loop), which gives the mean, the slice means and, with the slice counts, the between-slice covariance
``M``; the second sums the centred cross-products ``(x_i - mean_i)(x_j - mean_j)`` (block ``(chunk, entry tile)``, one thread per ``(i, j)`` entry) into ``Sigma``, so the covariance is centred before it is
summed, as the host's is. The generalized eigenproblem ``M v = lambda Sigma v`` is then solved with the ridged ``Sigma`` by Cholesky whitening: ``A = L^-1 M L^-T``, ``eigh(A)``, ``v = L^-T u``. Those
factorizations are cuSOLVER calls through cupy, not compute composed from cupy operations.

The earlier kernels (one thread per ``(slice, column)`` entry and one per ``(i, j)`` entry, each looping over all the rows: 164 ms and 166 ms at 1M rows) stay in the source as ``sir_slice_mean`` and ``sir_mats`` and
run for ``passes="serial"``.

``{REAL}`` is the value type of ``X``; the statistics are ``{ACC}`` (float64, Intentional float64 below: the generalized eigenproblem of a covariance needs double precision). The slice labels are mapped to
``0..H-1`` on the host (a label vector, not a value column). ``X`` goes up in row blocks of at most ``_BLOCK_BYTES`` (the sums add over blocks; a single block is uploaded once and reused by the second pass).
Returns ``(x_mean, directions)`` as device arrays, or ``None`` for degenerate input or without CUDA. Eigenvector signs are not fixed by the solver, so parity is checked on the subspace.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._device_blocks import item_blocks
import threading
import logging
from ._cuda_probe import cupy_or_none as _cupy
from ._twin_launch import block_for as _block

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of X
_ROWS_PER_CHUNK = 512  # rows one block of the grouped sum kernels walks
_TILE = 128  # columns or (i, j) entries per block of those kernels

_SRC = r"""
extern "C" __global__ void sir_colmean_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, {ACC}* __restrict__ mean)
{
    extern __shared__ {ACC} sh[];
    const int j = blockIdx.x, T = blockDim.x, tid = threadIdx.x;
    {ACC} s = 0;
    for (long long r = tid; r < n; r += T) s += ({ACC})X[r * p + j];
    sh[tid] = s;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) { if (tid < st) sh[tid] += sh[tid + st]; __syncthreads(); }
    if (tid == 0) mean[j] = sh[0] / ({ACC})n;
}

extern "C" __global__ void sir_slice_mean_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, const int H,
        const int* __restrict__ lab, const {ACC}* __restrict__ cnt, {ACC}* __restrict__ smean)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= H * p) return;
    const int h = idx / p, i = idx % p;
    {ACC} s = 0;
    for (long long r = 0; r < n; ++r) if (lab[r] == h) s += ({ACC})X[r * p + i];
    smean[idx] = s / cnt[h];
}

extern "C" __global__ void sir_mats_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, const int H,
        const {ACC}* __restrict__ mean, const {ACC}* __restrict__ smean, const {ACC}* __restrict__ cnt,
        {ACC}* __restrict__ Sigma, {ACC}* __restrict__ M)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= p * p) return;
    const int i = idx / p, j = idx % p;
    {ACC} s = 0;
    for (long long r = 0; r < n; ++r) s += (({ACC})X[r * p + i] - mean[i]) * (({ACC})X[r * p + j] - mean[j]);
    Sigma[idx] = s / ({ACC})n;
    {ACC} m = 0;
    for (int h = 0; h < H; ++h) {
        const {ACC} di = smean[h * p + i] - mean[i], dj = smean[h * p + j] - mean[j];
        m += (cnt[h] / ({ACC})n) * di * dj;
    }
    M[idx] = m;
}

// block (chunk, slice h, tile): the column sums over the rows of the chunk that carry slice h; one thread per column
extern "C" __global__ void sir_slice_sums_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, const int* __restrict__ lab,
        const long long chunk, {ACC}* __restrict__ S)
{
    const int h = blockIdx.y;
    const int i = blockIdx.z * blockDim.x + threadIdx.x;
    if (i >= p) return;
    const long long r0 = (long long)blockIdx.x * chunk;
    const long long r1 = min(n, r0 + chunk);
    {ACC} acc = 0;
    for (long long r = r0; r < r1; ++r) {
        if (lab[r] == h) acc += ({ACC})X[r * p + i];
    }
    if (acc != 0) atomicAdd(&S[h * p + i], acc);
}

// block (chunk, tile): the centred cross-products over the rows of the chunk; one thread per (i, j) entry
extern "C" __global__ void sir_centred_cross_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, const {ACC}* __restrict__ mean,
        const long long chunk, {ACC}* __restrict__ Sigma)
{
    const int q = blockIdx.y * blockDim.x + threadIdx.x;
    if (q >= p * p) return;
    const int i = q / p, j = q - i * p;
    const long long r0 = (long long)blockIdx.x * chunk;
    const long long r1 = min(n, r0 + chunk);
    const {ACC} mi = mean[i], mj = mean[j];
    {ACC} acc = 0;
    for (long long r = r0; r < r1; ++r) acc += (({ACC})X[r * p + i] - mi) * (({ACC})X[r * p + j] - mj);
    atomicAdd(&Sigma[q], acc);
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _module(cp: Any, real: str) -> Any:
    """Compile the kernel source for the value type ``real`` once and return the cached RawModule."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",))
        return _MODULES[real]


def _kernel(cp: Any, real: str, name: str) -> Any:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """Return the function ``{name}_{real}`` from the compiled module for the value type ``real``."""
    return _module(cp, real).get_function(f"{name}_{real}")


def _mean_and_slice_means(cp: Any, real: str, blocks: list, block_of: Any, lab: Any, cnt: Any, n: int, p: int, H: int) -> tuple:
    """Column mean ``(p,)`` and slice means ``(H, p)`` from the per-slice column sums, over the row blocks."""
    ks = _kernel(cp, real, "sir_slice_sums")
    S = cp.zeros(H * p, dtype=cp.float64)  # Intentional float64: column sums per slice in double precision
    for r0, r1 in blocks:
        Xb = block_of(r0, r1)
        nb = r1 - r0
        ks(((nb + _ROWS_PER_CHUNK - 1) // _ROWS_PER_CHUNK, H, (p + _TILE - 1) // _TILE), (_TILE,), (Xb, cp.int64(nb), cp.int32(p), lab[r0:r1], cp.int64(_ROWS_PER_CHUNK), S))  # launch-ok: one thread per column of a tile; no per-block layout
    S = S.reshape(H, p)
    return S.sum(axis=0) / n, S / cnt[:, None]


def sir_fit_dev(X: Any, slice_ids: Any, n_directions: int, real: str = "double", passes: str = "chunked") -> Optional[tuple]:
    """Device twin of ``_sir_fit``'s eigen-solve: ``(x_mean, directions)`` device arrays in double, or ``None``. ``passes="serial"`` runs the earlier one-thread-per-entry kernels."""
    cp = _cupy()
    if cp is None:
        return None
    dtype = cp.float64 if real == "double" else cp.float32  # Intentional float64: the value type is float64 by default, matching the host covariance
    n, p = int(X.shape[0]), int(X.shape[1])
    uniq, inv = cp.unique(cp.asarray(slice_ids).ravel(), return_inverse=True)
    H = int(uniq.shape[0])
    if H < 2:
        return None
    # Intentional float64: statistics and the covariance pipeline are kept in double precision
    cnt = cp.bincount(inv.ravel(), minlength=H).astype(cp.float64)
    lab = cp.ascontiguousarray(inv.ravel().astype(cp.int32))
    blocks = item_blocks(cp, n, p * np.dtype(dtype).itemsize + 4, _BLOCK_BYTES)
    kept: dict = {}  # a single block stays on the device between the passes

    def block_of(r0: int, r1: int) -> Any:
        """Rows ``r0:r1`` of ``X`` on the device in the value type (the one resident block when there is just one)."""
        if kept:
            return kept[0]
        Xb = cp.ascontiguousarray(cp.asarray(X[r0:r1], dtype=dtype))
        if len(blocks) == 1:
            kept[0] = Xb
        return Xb

    if passes == "serial":
        Xd = block_of(0, n) if len(blocks) == 1 else cp.ascontiguousarray(cp.asarray(X, dtype=dtype))
        mean = cp.empty(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        mk = _kernel(cp, real, "sir_colmean")
        Tm = _block(mk, n)
        mk((p,), (Tm,), (Xd, cp.int64(n), cp.int32(p), mean), shared_mem=8 * Tm)
        smean = cp.empty(H * p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        sk = _kernel(cp, real, "sir_slice_mean")
        th = _block(sk, H * p)
        sk(((H * p + th - 1) // th,), (th,), (Xd, cp.int64(n), cp.int32(p), cp.int32(H), lab, cnt, smean))
        Sigma = cp.empty(p * p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        M = cp.empty(p * p, dtype=cp.float64)
        mt = _kernel(cp, real, "sir_mats")
        tm = _block(mt, p * p)
        mt(((p * p + tm - 1) // tm,), (tm,), (Xd, cp.int64(n), cp.int32(p), cp.int32(H), mean, smean, cnt, Sigma, M))
        Sigma = Sigma.reshape(p, p)
        M = M.reshape(p, p)
    else:
        mean, smean = _mean_and_slice_means(cp, real, blocks, block_of, lab, cnt, n, p, H)
        kc = _kernel(cp, real, "sir_centred_cross")
        Sigma = cp.zeros(p * p, dtype=cp.float64)  # Intentional float64: the covariance is summed in double precision
        for r0, r1 in blocks:
            Xb = block_of(r0, r1)
            nb = r1 - r0
            kc(((nb + _ROWS_PER_CHUNK - 1) // _ROWS_PER_CHUNK, (p * p + _TILE - 1) // _TILE), (_TILE,), (Xb, cp.int64(nb), cp.int32(p), mean, cp.int64(_ROWS_PER_CHUNK), Sigma))  # launch-ok: one thread per (i, j) entry of a tile; no per-block layout
        Sigma = Sigma.reshape(p, p) / n
        dev = smean - mean[None, :]
        M = (dev * (cnt / n)[:, None]).T @ dev
    trace = float(cp.trace(Sigma))
    if trace <= 1e-12:
        return None
    S = Sigma + (1e-8 * trace / p) * cp.eye(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    try:
        L = cp.linalg.cholesky(S)
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("sir_fit_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    Z = cp.linalg.solve(L, M)
    A = cp.linalg.solve(L, Z.T).T
    A = (A + A.T) * 0.5
    eigvals, U = cp.linalg.eigh(A)
    order = cp.argsort(eigvals)[::-1]
    k = min(int(n_directions), p)
    V = cp.linalg.solve(L.T, U[:, order[:k]])
    if not bool(cp.isfinite(V).all()):
        return None
    return mean, V


_CRIT_CHUNK_ROWS = 8192  # rows of one float32 product of the criterion-type route; the chunk results are summed in double


def lowrank_directions(xp: Any, Sigma: Any, D: Any, w: Any, k: int) -> "Any | None":
    """The top ``k`` directions of ``M v = lambda Sigma_r v`` for ``M = D' diag(w) D`` (``D`` the ``(H, p)`` centred slice means, ``w`` the slice shares), with ``Sigma_r`` the
    trace-ridged ``Sigma``, scaled as ``eigh(M, Sigma_r)`` scales them (``v' Sigma_r v = 1``); ``None`` when degenerate or when ``k`` exceeds the positive eigenvalues.

    ``M`` has rank at most ``H``, so with ``C = diag(sqrt(w)) D`` and ``Y = Sigma_r^-1 C'`` the positive eigenvalues are those of the ``(H, H)`` matrix ``B = C Y``
    and ``v = Y u / sqrt(lambda)``: one Cholesky factorization and ``H`` solves instead of the generalized ``(p, p)`` eigendecomposition. ``xp`` is numpy or cupy.
    """
    p = int(Sigma.shape[0])
    trace = float(xp.trace(Sigma))
    if trace <= 1e-12:
        return None
    S = Sigma + (1e-8 * trace / p) * xp.eye(p, dtype=Sigma.dtype)
    C = xp.sqrt(w)[:, None] * D
    try:
        L = xp.linalg.cholesky(S)
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a singular covariance hands the fit to the full generalized solve of the caller, logged at debug level
        logger.debug("lowrank_directions: %s: %s", type(exc).__name__, exc)
        return None
    Y = xp.linalg.solve(L.T, xp.linalg.solve(L, C.T))
    B = C @ Y
    vals, U = xp.linalg.eigh((B + B.T) * 0.5)
    order = xp.argsort(vals)[::-1][:k]
    top = vals[order]
    if int(k) > int(B.shape[0]) or not bool((top > 1e-12 * max(float(vals.max()), 1e-300)).all()):
        return None
    V = (Y @ U[:, order]) / xp.sqrt(top)[None, :]
    return V if bool(xp.isfinite(V).all()) else None


def sir_fit_dev_crit(X: Any, slice_ids: Any, n_directions: int) -> Optional[tuple]:
    """``sir_fit_dev`` with the passes over the rows in the criterion type (float32): ``(x_mean, directions)`` device arrays in double, or ``None`` (no device,
    degenerate input, more directions than slices give).

    The double kernels add one product per covariance entry and row in double precision (``n p^2`` of them, a 1/32-rate unit on a consumer card: 10 s at 100000 x 1000
    against 2.6 s on the host). Here the column means are summed in double, the rows are centred in float32, and the covariance and the slice sums are float32 matrix
    products over ``_CRIT_CHUNK_ROWS``-row chunks whose results are summed in double, so the float32 rounding stays that of one chunk. The solve is
    :func:`lowrank_directions` in double on the ``(p, p)`` covariance."""
    cp = _cupy()
    if cp is None:
        return None
    n, p = int(X.shape[0]), int(X.shape[1])
    uniq, inv = cp.unique(cp.asarray(slice_ids).ravel(), return_inverse=True)
    H = int(uniq.shape[0])
    if H < 2 or n < 2:
        return None
    lab = inv.ravel().astype(cp.int32)
    cnt = cp.bincount(lab, minlength=H).astype(cp.float64)  # Intentional float64: slice counts of the double statistics
    blocks = item_blocks(cp, n, 2 * p * 4 + 4, _BLOCK_BYTES)
    resident = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float32)) if len(blocks) == 1 else None

    def block_of(r0: int, r1: int) -> Any:
        """Rows ``r0:r1`` of ``X`` on the device in float32."""
        return resident if resident is not None else cp.ascontiguousarray(cp.asarray(X[r0:r1], dtype=cp.float32))

    total = cp.zeros(p, dtype=cp.float64)  # Intentional float64: column sums in double
    for r0, r1 in blocks:
        # Intentional float64: covariance sums accumulate in double
        total += block_of(r0, r1).sum(axis=0, dtype=cp.float64)
    mean = total / n
    mean32 = mean.astype(cp.float32)
    Sigma = cp.zeros((p, p), dtype=cp.float64)  # Intentional float64: the covariance is summed in double over the chunk products
    Ssum = cp.zeros((H, p), dtype=cp.float64)  # Intentional float64: centred slice sums in double
    hs = cp.arange(H, dtype=cp.int32)
    for r0, r1 in blocks:
        Xb = block_of(r0, r1)
        lb = lab[r0:r1]
        for c0 in range(0, r1 - r0, _CRIT_CHUNK_ROWS):
            c1 = min(r1 - r0, c0 + _CRIT_CHUNK_ROWS)
            Xc = Xb[c0:c1] - mean32[None, :]
            # Intentional float64: covariance sums accumulate in double
            Sigma += cp.matmul(Xc.T, Xc).astype(cp.float64)
            # Intentional float64: covariance sums accumulate in double
            Ssum += cp.matmul((lb[c0:c1][None, :] == hs[:, None]).astype(cp.float32), Xc).astype(cp.float64)
    # Intentional float64: covariance sums accumulate in double
    delta = mean - mean32.astype(cp.float64)  # the rows were centred at the float32 mean: the exact shift back to the double mean
    Sigma = (Sigma + Sigma.T) * (0.5 / n) - cp.outer(delta, delta)
    D = Ssum / cnt[:, None] - delta[None, :]  # slice means minus the double mean
    V = lowrank_directions(cp, Sigma, D, cnt / n, min(int(n_directions), p))
    if V is None:
        return None
    return mean, V


def sir_fit_dev_crit_v2(X: Any, slice_ids: Any, n_directions: int, chunk_rows: int = _CRIT_CHUNK_ROWS) -> Optional[tuple]:
    """``sir_fit_dev_crit`` in one pass over the rows, with the covariance products by SYRK and the upload of a host chunk overlapping the products of the previous one.

    Win axis (GTX 1050 Ti, 100000 rows): v1 makes a mean pass and a centred pass, each chunk product a full GEMM (``2 n p^2`` flops at about 1.6 TFLOP/s, 128 ms at
    p=1000, compute-bound), with the host upload of all of ``X`` before either. Here each chunk is centred at its own mean and only the upper triangle of its product is
    formed (``cublas syrk``: half the flops); the chunk moments are combined exactly (Chan: ``n Sigma = sum_c [Xc' Xc - n_c d_c d_c'] + sum_c n_c (m_c - m)(m_c - m)'``,
    ``d_c`` the float32 rounding of the chunk mean). A host chunk goes up on its own stream into one of two device buffers while the compute stream works on the other.
    A column-major host ``X`` (``to_numpy`` of a frame) is read as row-major chunks of ``X'``, whose copies are contiguous runs, and ``syrk`` takes them untransposed.
    """
    cp = _cupy()
    if cp is None:
        return None
    import cupy.cublas as cublas

    n, p = int(X.shape[0]), int(X.shape[1])
    uniq, inv = cp.unique(cp.asarray(slice_ids).ravel(), return_inverse=True)
    H = int(uniq.shape[0])
    if H < 2 or n < 2:
        return None
    lab = inv.ravel().astype(cp.int32)
    cnt = cp.bincount(lab, minlength=H).astype(cp.float64)  # Intentional float64: slice counts of the double statistics
    on_device = hasattr(X, "get")
    cols_major = (not on_device) and isinstance(X, np.ndarray) and X.flags.f_contiguous and not X.flags.c_contiguous
    R = int(max(1, min(chunk_rows, n)))
    starts = list(range(0, n, R))
    hs = cp.arange(H, dtype=cp.int32)
    Sigma32 = cp.zeros((p, p), dtype=cp.float32)  # one chunk's upper-triangle product
    Sigma = cp.zeros((p, p), dtype=cp.float64)  # Intentional float64: the chunk products are summed in double
    Ssum = cp.zeros((H, p), dtype=cp.float64)  # Intentional float64: raw slice sums in double
    means = cp.empty((len(starts), p), dtype=cp.float64)  # Intentional float64: chunk means for the exact combination
    rounding = cp.empty((len(starts), p), dtype=cp.float64)  # Intentional float64: float32 rounding of each chunk mean
    counts = np.array([min(n, r0 + R) - r0 for r0 in starts], dtype=np.float64)  # Intentional float64: chunk row counts
    compute = cp.cuda.Stream(non_blocking=True)
    upload = cp.cuda.Stream(non_blocking=True)
    shape = (p, R) if cols_major else (R, p)
    bufs = [] if on_device else [cp.empty(shape, dtype=cp.float32) for _ in range(2)]
    done = [None, None]
    Xd = cp.asarray(X, dtype=cp.float32) if on_device else None
    if Xd is not None and not Xd.flags.c_contiguous:
        Xd = cp.ascontiguousarray(Xd)
    for i, r0 in enumerate(starts):
        r1 = min(n, r0 + R)
        nb = r1 - r0
        if Xd is not None:
            chunk = Xd[r0:r1]
        else:
            buf = bufs[i % 2]
            with upload:
                if done[i % 2] is not None:
                    upload.wait_event(done[i % 2])  # the buffer's previous chunk has been consumed
                host = np.ascontiguousarray(X.T[:, r0:r1] if cols_major else X[r0:r1], dtype=np.float32)
                view = buf[:, :nb] if cols_major else buf[:nb]
                if cols_major and nb < R:
                    view = cp.empty((p, nb), dtype=cp.float32)
                view.set(host, stream=upload)
                ready = upload.record()
            compute.wait_event(ready)
            chunk = view
        with compute:
            axis = 1 if cols_major else 0
            # Intentional float64: covariance sums accumulate in double
            mc = chunk.sum(axis=axis, dtype=cp.float64) / nb
            mc32 = mc.astype(cp.float32)
            xc = chunk - (mc32[:, None] if cols_major else mc32[None, :])
            cublas.syrk("N" if cols_major else "T", xc, out=Sigma32, lower=False)
            Sigma += Sigma32
            onehot = (lab[r0:r1][None, :] == hs[:, None]).astype(cp.float32)  # (H, nb)
            part = cp.matmul(xc, onehot.T).T if cols_major else cp.matmul(onehot, xc)  # (H, p) centred slice sums
            # Intentional float64: covariance sums accumulate in double
            Ssum += part.astype(cp.float64) + cp.bincount(lab[r0:r1], minlength=H).astype(cp.float64)[:, None] * mc32.astype(cp.float64)[None, :]
            means[i] = mc
            # Intentional float64: covariance sums accumulate in double
            rounding[i] = mc - mc32.astype(cp.float64)
            if Xd is None:
                done[i % 2] = compute.record()
    compute.synchronize()
    w = cp.asarray(counts)
    m = (means * w[:, None]).sum(axis=0) / n
    up = cp.triu(Sigma)
    Sigma = up + cp.triu(up, 1).T
    dm = (means - m[None, :]) * cp.sqrt(w)[:, None]
    dr = rounding * cp.sqrt(w)[:, None]
    Sigma = (Sigma - dr.T @ dr + dm.T @ dm) / n
    D = Ssum / cnt[:, None] - m[None, :]
    V = lowrank_directions(cp, Sigma, D, cnt / n, min(int(n_directions), p))
    if V is None:
        return None
    return m, V


__all__ = ["lowrank_directions", "sir_fit_dev", "sir_fit_dev_crit", "sir_fit_dev_crit_v2"]
