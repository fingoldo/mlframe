"""Device twin of the dense |Pearson| matrix of ``_orth_scoring_memo.cached_dense_finite_corr_matrix`` (the column universe of the cluster-basis and diff-basis families).

The host build casts every column, fills its non-finite values with the mean of its finite ones, drops the columns without a finite value or without spread and
runs ``np.corrcoef`` in double over all of them: 1.6 s of host BLAS at 100000 x 1000 while the card waits. Here the columns come from the frame store's device copy, the
fill and the unit columns are made on the card (moments in double) and one single-precision GEMM gives every pair.

Exactness: the callers compare the matrix with a correlation threshold and with ``1 - 1e-12`` (the literal-duplicate guard) and rank cluster members by their mean
|corr|, all of which need double precision. Every column that has a single-precision |corr| within ``_MARGIN`` of the caller's threshold is collected, and the block
of those columns is recomputed with the host recipe itself (the same fill and ``np.corrcoef`` on those columns only). A pair outside that block is below the
threshold by at least ``_MARGIN`` in single precision, far beyond its rounding (about 1e-6 for 100000 rows), so it is below it in double as well. Every value a caller
reads is therefore the host's.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Sequence

import numpy as np

from mlframe.utils.numeric_floors import SD_FLOOR

logger = logging.getLogger(__name__)

_MARGIN = 1e-3  # single-precision |corr| this close to the threshold is recomputed in double
_MAX_EXACT_SHARE = 0.5  # past this share of the columns in the exact block the host build is cheaper than the device pass plus the block
_STREAM_CHUNK_BYTES = 128 << 20  # one row chunk of the host columns on the card (the streamed route, for a frame the store does not hold)
_STREAM_MIN_CHUNK_ROWS = 256  # the smallest row chunk the streamed route shrinks to before it cuts the Gram into bands
_STREAM_MAX_BANDS = 16  # the most column bands of the Gram (each one more pass over the rows) before the host build is left the work
_KERNELS: dict = {}
_STORE_FAILED = object()  # the store route raised: stream the rows
_KERNELS_LOCK = threading.Lock()


def host_filled(X: Any, c: Any, dtype: Any) -> "np.ndarray | None":
    """The host recipe for one column: cast to ``dtype``, non-finite values set to the mean of the finite ones; ``None`` for a column without a finite value or
    without spread (those are dropped)."""
    from ._fe_frame_ops import fe_column_values

    arr = np.asarray(fe_column_values(X, c), dtype=dtype)
    finite = np.isfinite(arr)
    if not finite.any():
        return None
    if not finite.all():
        arr = np.where(finite, arr, float(np.nanmean(arr[finite])))
    if float(arr.std()) <= SD_FLOOR:
        return None
    return arr


def _device_unit_corr(X: Any, cols: Sequence[Any]) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(single-precision |corr| of the kept columns, kept mask over cols)`` from the frame store's device copy, or from host row chunks (:func:`_streamed_unit_corr`)
    when the store does not hold the frame or the card has no room for the whole-matrix pass."""
    import cupy as cp

    from ._fe_frame_device_store import frame_matrix
    from ._mrmr_degenerate import _gram_of_finite_device_matrix

    n, p = len(X), len(cols)
    # the store route works on the whole matrix: its finite mask, the unit columns and the Gram with its |.| beside the store's copy (a 30000 x 10000 subsample:
    # 2.3 GB, past the pool limit of a 4 GB card); without that room the row chunks stream from the host instead
    if not _pool_has_room(cp, 5 * n * p + 8 * p * p, sizing=True):
        return _streamed_unit_corr(X, cols)
    M = frame_matrix(X, list(cols), np.float32)
    if M is None:
        return _streamed_unit_corr(X, cols)
    M = cp.ascontiguousarray(M)
    fin = cp.isfinite(M)
    cnt = fin.sum(axis=0)
    bad = cp.flatnonzero(cnt < n)
    if int(bad.size):
        sub, f = M[:, bad], fin[:, bad]
        # Intentional float64: the fill is the mean of the finite values, summed in double
        fill = cp.where(f, sub, 0.0).sum(axis=0, dtype=cp.float64) / cp.maximum(cnt[bad], 1)
        M[:, bad] = cp.where(f, sub, fill.astype(cp.float32)[None, :])
        del sub, f
    del fin
    from ._column_moments_fused_gpu import column_moments

    _mean, sd, _mn, _mx = column_moments(cp, M)
    keep = (cnt > 0) & (sd > SD_FLOOR)
    keep_h = cp.asnumpy(keep)
    if int(keep_h.sum()) < 2:
        return np.zeros((0, 0)), keep_h
    if not keep_h.all():
        M = cp.ascontiguousarray(M[:, cp.asarray(np.flatnonzero(keep_h))])
    corr, _good = _gram_of_finite_device_matrix(cp, M, n)
    del M
    return np.abs(corr), keep_h


def _pool_has_room(cp: Any, nbytes: int, *, sizing: bool) -> bool:
    """The device has ``nbytes`` free (the VRAM cushion) and the calling thread's memory pool can still hand them out under its limit (which the device's free
    memory does not show: a 1.2 GB frame and a 400 MB Gram fit a 4 GB card's free memory but not its pool's 60% limit)."""
    from ._device_budget import fit_bytes
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion, pool_room_bytes

    return bool(fe_gpu_has_vram_cushion(int(nbytes), sizing=sizing) and fit_bytes(pool_room_bytes(cp)) >= int(nbytes))


def _stream_kernels(cp: Any) -> tuple:
    """``(centre, mirror, scale)`` elementwise kernels of the streamed route, compiled once per process."""
    with _KERNELS_LOCK:
        got = _KERNELS.get("k")
        if got is None:
            centre = cp.ElementwiseKernel(
                # Intentional float64: each value is centred on its column's double mean, then written in single precision
                "float32 x, raw float64 mean, int32 w",
                "float32 u",
                "u = (float)((double)x - mean[i / w])",
                "mlframe_dense_corr_centre_rows",
            )
            mirror = cp.ElementwiseKernel(
                "int32 p",
                "raw float32 g",
                "int r = i / p; int c = i % p; if (r > c) g[i] = g[c * p + r];",
                "mlframe_dense_corr_mirror_upper",
            )
            scale = cp.ElementwiseKernel(
                # Intentional float64: the reciprocal column norms are taken in double from the Gram's diagonal
                "raw float64 inv, int32 p",
                "float32 g",
                "g = fabsf(g) * (float)(inv[i / p] * inv[i % p])",
                "mlframe_dense_corr_scale_abs",
            )
            got = _KERNELS["k"] = (centre, mirror, scale)
        return got


def _stream_plan(cp: Any, p: int, n: int) -> "tuple[int, int] | None":
    """``(column bands of the Gram, rows per chunk)`` of the streamed route that fit the room of the card, or ``None``.

    The whole Gram with full chunks first; then smaller chunks (down to ``_STREAM_MIN_CHUNK_ROWS``); then the Gram in 2, 4, ... ``_STREAM_MAX_BANDS`` column bands, each
    band one more pass over the rows. The 100000 x 10000 fit asked 765 MiB (a 400 MB Gram and three 128 MB chunks) with 845 MiB free under a smaller pool limit: the
    route declined and the host built the matrix in double for 34 s while the card idled."""
    chunk0 = max(1, min(n, _STREAM_CHUNK_BYTES // (4 * p)))
    chunks = sorted({max(1, min(chunk0, c)) for c in (chunk0, chunk0 // 4, chunk0 // 16, _STREAM_MIN_CHUNK_ROWS)}, reverse=True)
    bands = 1
    while bands <= min(p, _STREAM_MAX_BANDS):
        width = -(-p // bands)
        for chunk in chunks:
            if _pool_has_room(cp, 4 * p * width + 3 * 4 * p * chunk + 8 * p, sizing=False):
                return bands, chunk
        bands *= 2
    return None


def _centred_chunks(cp: Any, arrays: list, mean: Any, n: int, chunk: int, centre: Any) -> Any:
    """The ``(p, rows)`` row chunks of the host columns on the card, each value less its column's double mean, in single precision."""
    p = len(arrays)
    host = np.empty((p, chunk), dtype=np.float32)
    for r0 in range(0, n, chunk):
        w = min(chunk, n - r0)
        blk = host if w == chunk else np.empty((p, w), dtype=np.float32)
        for j, a in enumerate(arrays):
            blk[j] = a[r0 : r0 + w]
        yield centre(cp.asarray(blk), mean, np.int32(w))


def _banded_abs_corr(cp: Any, arrays: list, mean: Any, n: int, chunk: int, bands: int, centre: Any) -> np.ndarray:
    """The streamed |corr| with the Gram cut into ``bands`` column bands: band ``[b0, b1)`` accumulates the lower block ``G[b0:, b0:b1]`` over every row chunk on the card
    and goes to the host; the upper triangle is mirrored from the lower one and the scale is the whole route's (|g| times the double product of the reciprocal norms,
    in single precision)."""
    from cupy import cublas

    p = len(arrays)
    band_block = -(-p // bands)  # columns per band, sized by the plan to the card's room
    out = np.empty((p, p), dtype=np.float32)
    for b0 in range(0, p, band_block):
        b1 = min(p, b0 + band_block)
        g = cp.zeros((p - b0, b1 - b0), dtype=cp.float32)
        for u in _centred_chunks(cp, arrays, mean, n, chunk, centre):
            cublas.gemm("N", "T", u[b0:], u[b0:b1], out=g, alpha=1.0, beta=1.0)
            del u
        out[b0:, b0:b1] = cp.asnumpy(g)
        del g
    for b0 in range(0, p, band_block):
        b1 = min(p, b0 + band_block)
        out[b0:b1, b1:] = out[b1:, b0:b1].T
        blk = out[b0:b1, b0:b1]
        iu = np.triu_indices(b1 - b0, 1)
        blk[iu] = blk.T[iu]
    # Intentional float64: the column norms from the Gram's diagonal, in double
    norm = np.sqrt(np.diagonal(out).astype(np.float64))
    inv = np.where(norm > 0.0, 1.0 / np.where(norm > 0.0, norm, 1.0), 0.0)
    for b0 in range(0, p, band_block):
        b1 = min(p, b0 + band_block)
        np.abs(out[b0:b1], out=out[b0:b1])
        out[b0:b1] *= (inv[b0:b1, None] * inv[None, :]).astype(np.float32)
    return out


def _streamed_unit_corr(X: Any, cols: Sequence[Any]) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(single-precision |corr| of the kept columns, kept mask over cols)`` from the host recipe's filled columns uploaded in row chunks, for a frame the store
    does not hold (a wide subsample: 30000 x 10000 in the 100000 x 10000 fit, whose 1.2 GB matrix the store route would need on the card at once).

    The kept columns are the host recipe's own, their means are taken in double on the host, each chunk is centred on the card in double and written in single
    precision, and the chunks add into the upper triangle of one Gram (``syrk``); the |corr| is that Gram over the roots of its diagonal. Only the Gram and one
    chunk live on the card; a card without that room takes smaller chunks or the Gram in column bands (:func:`_stream_plan`). ``None`` when not even those fit."""
    import cupy as cp
    from cupy import cublas  # a submodule: ``cp.cublas`` exists only once something has imported it

    filled = [host_filled(X, c, np.float32) for c in cols]
    keep = np.array([a is not None for a in filled], dtype=bool)
    arrays = [a for a in filled if a is not None]
    del filled
    p = len(arrays)
    if p < 2:
        return np.zeros((0, 0)), keep
    n = int(arrays[0].shape[0])
    plan = _stream_plan(cp, p, n)
    if plan is None:
        return None
    bands, chunk = plan
    # Intentional float64: the column means the chunks are centred on (the host build centres in double)
    mean = cp.asarray(np.array([a.mean(dtype=np.float64) for a in arrays]))
    centre, mirror, scale = _stream_kernels(cp)
    if bands > 1:
        return _banded_abs_corr(cp, arrays, mean, n, chunk, bands, centre), keep
    gram = cp.zeros((p, p), dtype=cp.float32)
    for u in _centred_chunks(cp, arrays, mean, n, chunk, centre):
        cublas.syrk("N", u, out=gram, alpha=1.0, beta=1.0)
        del u
    del arrays
    mirror(np.int32(p), gram, size=p * p)
    # Intentional float64: the column norms from the Gram's diagonal, in double
    norm = cp.sqrt(cp.diagonal(gram).astype(cp.float64))
    inv = cp.where(norm > 0.0, 1.0 / cp.where(norm > 0.0, norm, 1.0), 0.0)
    scale(inv, np.int32(p), gram)
    return cp.asnumpy(gram), keep


def dense_abs_corr_device(X: Any, cols: Sequence[Any], dtype: Any, exact_above: float) -> "tuple[list, np.ndarray] | None":
    """``(dense names, |corr|)`` equal to the host build for every value at or above ``exact_above`` and in the block of the columns that have one, or ``None`` when
    the device does not apply (no card, a double-precision request, the kernel-tuning cache picking the host for the product, the frame store declining, or an
    exact block too large to pay off)."""
    if np.dtype(dtype) != np.float32 or len(cols) < 2:
        return None
    from ._gram_ktc import use_device_gram

    if not use_device_gram(len(cols), len(X), np.float32):
        return None
    got: Any
    try:
        got = _device_unit_corr(X, cols)
    except Exception as exc:  # cupy missing / driver error / OOM: the rows stream instead  # audit-exempt: broad_except_swallow -- a failed store pass hands the work to the streamed route, logged at warning level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "dense_abs_corr_device.store_failed", logging.WARNING, "dense |corr| from the frame store failed (%s: %s); streaming the rows", type(exc).__name__, exc)
        got = _STORE_FAILED
    if got is _STORE_FAILED:  # out of the except block: the failed pass's arrays, held by its traceback, are released before the streamed route asks for room
        try:
            got = _streamed_unit_corr(X, cols)
        except Exception as exc2:  # audit-exempt: broad_except_swallow -- the streamed route failing too hands the work to the host path (the documented contract of a twin), logged at debug level
            from ._oom_retry import reraise_oom

            reraise_oom(exc2)
            logger.debug("dense |corr| on the device not used (%s: %s)", type(exc2).__name__, exc2)
            return None
    if got is None:
        return None
    corr, keep = got
    if any(host_filled(X, c, dtype) is not None for c, k in zip(cols, keep) if not k):
        return None  # the host keeps a column the device drops (a float32 spread at the 1e-12 edge): the host decides the whole matrix
    names = [c for c, k in zip(cols, keep) if k]
    p = len(names)
    if p < 2:
        return names, np.zeros((0, 0), dtype=np.float64)  # Intentional float64: the host build's matrix dtype
    out = corr.astype(np.float64)  # Intentional float64: the host build's matrix dtype
    np.fill_diagonal(out, 0.0)
    near = np.flatnonzero((out >= float(exact_above) - _MARGIN).any(axis=0))
    if near.size > _MAX_EXACT_SHARE * p:
        return None
    if near.size:
        filled = [host_filled(X, names[i], dtype) for i in near]
        arrays = [a for a in filled if a is not None]
        if len(arrays) < len(filled):
            return None  # the device keeps a column the host drops: the host decides the whole matrix
        from ._orthogonal_univariate_fe._orth_scoring_memo import _blocked_abs_corrcoef, _corr_needs_blocks

        # the exact host values of the columns near the threshold; the same |corr| block by block when np.corrcoef's double copy of them would not fit
        exact = _blocked_abs_corrcoef(arrays) if _corr_needs_blocks(len(arrays), int(arrays[0].shape[0])) else np.abs(np.corrcoef(np.vstack(arrays)))
        out[np.ix_(near, near)] = exact
    np.fill_diagonal(out, 1.0)
    return names, out


__all__ = ["dense_abs_corr_device", "host_filled"]
