"""Between-bin dependence score of every scanned column (``_relevance_score``), for a block of columns on the device.

``_adaptive_cols_by_relevance`` ranks the columns by the between-bin variance of y over 64 quantile bins of the column on at most 50000 rows; the host sorts every column (stable argsort, rank
scatter, two bincounts) on the edge pool, 1.2 s a fit at 100000 x 500. Here the packed (value, row) keys of a column block are sorted on the device and the fused kernel ``bin_moments`` reads the
sorted keys once: the position gives the quantile bin (a stable sort, as the host), the row gives y, and the 64 per-bin sums and counts accumulate in shared memory; the score is
``sum(sum_b^2 / count_b)``. float32 columns only (the keys are float32 bits); non-finite columns are skipped by the caller as on the host.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

import numba
import numpy as np

from .._ktc_fallback import scaled_rows

from mlframe.feature_selection.filters._kernel_types import render
from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache
from .._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["relevance_scores", "relevance_score_njit", "use_device_relevance"]

_BLOCK_BYTES = 192 << 20
_THREADS = 256

_KERNEL_SRC = r"""
extern "C" __global__ void bin_moments(const unsigned long long* __restrict__ keys, const {ACC}* __restrict__ yy, {ACC}* __restrict__ score, const int n) {
    // one block per column: keys ascending (value bits << 32 | row); the quantile bin of sorted position i is min(i * 64 / n, 63)
    __shared__ {ACC} sm[64];
    __shared__ int cnt[64];
    const unsigned long long* k = keys + (long long)blockIdx.x * n;
    for (int b = threadIdx.x; b < 64; b += blockDim.x) { sm[b] = 0.0; cnt[b] = 0; }
    __syncthreads();
    // a thread takes one contiguous chunk of positions, so it sits in one or two bins: it sums in registers and adds to shared memory once per bin
    const int chunk = (n + (int)blockDim.x - 1) / (int)blockDim.x;
    const int lo = (int)threadIdx.x * chunk;
    const int hi = min(n, lo + chunk);
    int cur = -1, c = 0;
    {ACC} acc = 0.0;
    for (int i = lo; i < hi; ++i) {
        int bin = (int)(((long long)i * 64) / n);
        if (bin > 63) bin = 63;
        if (bin != cur) {
            if (cur >= 0) { atomicAdd(&sm[cur], acc); atomicAdd(&cnt[cur], c); }
            cur = bin; acc = 0.0; c = 0;
        }
        acc += yy[(int)((k[i] & 0xffffffffULL) >> 3)];
        ++c;
    }
    if (cur >= 0) { atomicAdd(&sm[cur], acc); atomicAdd(&cnt[cur], c); }
    __syncthreads();
    if (threadIdx.x == 0) {
        {ACC} s = 0.0;
        for (int b = 0; b < 64; ++b) if (cnt[b] > 0) s += sm[b] * sm[b] / (({ACC})cnt[b]);
        score[blockIdx.x] = s;
    }
}
"""

_MODULE = RawModuleCache(render(_KERNEL_SRC, acc=np.float64))  # Intentional float64: the score is a sum of squares of sums compared across columns


@numba.njit(cache=True, nogil=True)
def relevance_score_njit(x: np.ndarray, yy: np.ndarray) -> float:
    """Host twin of ``bin_moments`` for one finite column: the stable-sort rank, the 64 quantile bins and ``sum(sum_b^2 / count_b)``."""
    n = x.shape[0]
    order = np.argsort(x, kind="mergesort")
    sm = np.zeros(64)
    cnt = np.zeros(64, dtype=np.int64)
    for pos in range(n):
        b = min((pos * 64) // n, 63)
        sm[b] += yy[order[pos]]
        cnt[b] += 1
    s = 0.0
    for b in range(64):
        if cnt[b] > 0:
            s += sm[b] * sm[b] / cnt[b]
    return s


def _sorted_keys(cp: Any, xs: Any) -> Any:
    """Per-row ascending (value bits << 32 | row) keys of the ``(k, n)`` float32 block (``-0.0`` folded into ``0.0``, equal values in row order: a stable sort)."""
    from ._heldout_gate_gpu import _sorted_keys as keys

    return keys(cp, xs)


def relevance_scores(columns: "list[np.ndarray]", yy: np.ndarray) -> "np.ndarray | None":
    """Scores of the finite float32 ``columns`` (equal length, the rows of ``yy``), one per column; ``None`` when the device cannot score them."""
    if not columns:
        return np.empty(0)
    if any(c.dtype != np.float32 for c in columns):
        return None
    import cupy as cp

    return _score_blocks(len(columns), int(columns[0].shape[0]), lambda s, e: cp.asarray(np.stack(columns[s:e])), yy)


def relevance_scores_resident(columns: list, yy: np.ndarray) -> "list | None":
    """Scores of float32 device ``columns`` (one array each, equal length): a column with a non-finite value scores ``None`` (the host skips it), the rest are scored together; ``None`` for the whole set when
    the device cannot score them."""
    if not columns:
        return []
    import cupy as cp

    n = int(columns[0].shape[0])
    # one stack, one isfinite and one reduction per group of columns instead of two launches per column
    flags = [cp.isfinite(cp.stack(list(columns[j0 : j0 + 64]))).all(axis=1) for j0 in range(0, len(columns), 64)]
    finite = [bool(f) for f in cp.asnumpy(cp.concatenate(flags))]
    live = [i for i, f in enumerate(finite) if f]
    out: list = [None] * len(columns)
    if not live:
        return out
    got = _score_blocks(len(live), n, lambda s, e: cp.stack([columns[i] for i in live[s:e]]), yy)
    if got is None:
        return None
    for i, v in zip(live, got):
        out[i] = float(v)
    return out


@oom_resilient
def _score_blocks(count: int, n: int, block_of: Any, yy: np.ndarray) -> "np.ndarray | None":
    """Scores of ``count`` columns of ``n`` rows, ``block_of(s, e)`` giving the device block of columns ``s:e``; ``None`` when the device cannot score them."""
    try:
        import cupy as cp

        if n != yy.shape[0]:
            return None
        # Intentional float64: scores and the centred target are double precision as in the host score
        y_dev = cp.asarray(np.ascontiguousarray(yy, dtype=np.float64))
        # column block: the packed keys, their sort scratch and the rewritten keys (about ten 8-byte arrays of the block) stay under _BLOCK_BYTES
        per_block = max(1, _BLOCK_BYTES // max(1, n * 8 * 10))
        out = np.empty(count)
        kern = _MODULE.get(cp).get_function("bin_moments")
        s = 0
        while s < count:
            e = min(count, s + per_block)
            try:
                keys = _sorted_keys(cp, block_of(s, e))
                # Intentional float64: scores and the centred target are double precision as in the host score
                score = cp.empty(e - s, dtype=cp.float64)
                kern(
                    (e - s,), (_THREADS,), (keys, y_dev, score, np.int32(n))
                )  # launch-ok: the kernel keeps per-warp partials in fixed shared arrays sized for this block, so the block is exactly this many threads
                out[s:e] = cp.asnumpy(score)
            except cp.cuda.memory.OutOfMemoryError:
                if per_block == 1:
                    raise
                cp.get_default_memory_pool().free_all_blocks()
                per_block = max(1, per_block // 2)  # the card holds less than the budget assumed: the same columns again in smaller blocks
                continue
            s = e
        return out
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("relevance ranking: device scoring failed (%s: %s); the columns score on the host", type(exc).__name__, exc)
        return None


_SWEEP_COLS = 64
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 30_000, 50_000]
_SALT = 2
DEVICE_FALLBACK_ROWS = 10**12


# The row count of the ``_SWEEP_COLS``-wide sweep that holds as many cells as ``n x cols``.
work_equivalent_rows = functools.partial(scaled_rows, width=_SWEEP_COLS)


def _sweep_inputs(dims: dict) -> tuple:
    """Float32 ``(_SWEEP_COLS, n)`` columns (fixed seed)."""
    n = int(dims["n_samples"])
    return (np.random.default_rng(0).standard_normal((_SWEEP_COLS, n)).astype(np.float32),)


def _yy(n: int) -> np.ndarray:
    """The centred fixed target of the sweep."""
    y = np.random.default_rng(1).standard_normal(n)
    # Intentional float64: scores and the centred target are double precision as in the host score
    return np.asarray(y - y.mean(), dtype=np.float64)


def _sweep_host(x):
    """The per-column host score on the edge pool, as the ranking runs it."""
    from .._edge_pool import map_on_edge_pool

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    yy = _yy(x.shape[1])
    # Intentional float64: scores and the centred target are double precision as in the host score
    return np.array(map_on_edge_pool(lambda row: relevance_score_njit(row, yy), list(x)), dtype=np.float64)


def _sweep_device(x):
    """The device block scores."""
    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    got = relevance_scores(list(x), _yy(x.shape[1]))
    return np.zeros(x.shape[0]) if got is None else got


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="relevance_rank_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-6, atol=1e-9),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="relevance_rank_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for relevance_rank_backend failed: %s", _exc)
    _SPEC = None


def use_device_relevance(n: int, cols: int) -> bool:
    """Whether ``cols`` scores of ``n``-row columns run on the device: ``MLFRAME_RELEVANCE_RANK_DEVICE`` forces, else the swept per-host verdict (device against the pooled host), else the host."""
    forced = os.environ.get("MLFRAME_RELEVANCE_RANK_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_rows(n, cols), max(_SWEEP_ROWS))
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("relevance_rank_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
