"""Device twin of the counting-sort replicate MI of ``_bootstrap_rank_mi_njit._replicate_mis`` (the path of columns with repeated values).

Win axis: the host sorts each column once and then, per resample, counting-sorts the draws by the dense rank of their row (two passes over the 80000 draws of every
resample, random reads of the rank and level tables): about 3.3 ms per 100000-row column for 10 resamples, 2.9 s for the 800 columns of the numeric-decomposition
family. The dense ranks stay a host job (``dense_ranks_f32``, the same radix sort); the resample passes run here, one block per (column, resample).

What the host computes: the position of a draw in the stable counting sort is ``start[level] + (draws of that level before it)``, and its bin is ``binpos[b, position]``.
Every draw of a level takes the bin of the level's first position (``binpos[b, start[level]]``): the tie rule of the rank binners, under which a run of equal values is
never split across bins, so the draws are histogrammed in parallel whatever their order. (The straddling-level path that ordered the draws of a level crossing a bin end
is kept in the kernel but no level enters it.) The ``(bin, class)`` table is then the host's, and the MI is summed in the host's order in double precision.

Columns with more levels than the shared-memory table holds are counted on the device too (``_bootstrap_many_levels_gpu``: one fused kernel per (column, resample), the same tie rule,
only the count tables cross back); ``MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE=0`` leaves them to the host walk. The earlier cupy chain (``_many_level_hists``, kept as the reference) was off
by default: inside the 100000 x 1000 fit it grew the tied stage from 3.9 s to 6.1 s to replace a 1.1 s host walk. The fused kernel scores 936 such columns of 30000 rows and 10 resamples in
0.39 s standalone (chain 1.54 s, host walk 1.59 s); in the fit the 936-column call went from 2.42 s (ranks computed and discarded) plus 1.45 s of host walk to 2.37 s.
``MLFRAME_BOOTSTRAP_RANK_TIED_DEVICE=0|1`` forces a path; otherwise the kernel tuning
cache (``fe_bootstrap_rank_tied_device``) picks host or device per row count.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
from numba import njit

from ._numba_utils_cross_module import _mi_of_hist
from ._device_blocks import upload_codes_widened
from ._ktc_fallback import device_from_rows

from ._kernel_types import render
from ._raw_module_cache import RawModuleCache
from ._bootstrap_rank_mi_gpu import _SWEEP_ROWS
from typing import Any
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom
from ._fast_host_ops import take_columns

logger = logging.getLogger(__name__)

MAX_CLASSES = 16
MAX_BINS = 32
#: Levels per column the shared table holds (int32 start + one byte of straddle flag each); a column with more stays on the host.
MAX_LEVELS = 6144
_COLUMN_BLOCK = 128
#: Host bytes of one block's column bits and ranks.
_HOST_BLOCK_BYTES = 256 * 1024 * 1024
#: Bytes of the gathered draw ranks one launch may hold (columns x resamples x draws x 2); a launch takes fewer columns rather than more memory.
_GATHER_BYTES = 128 * 1024 * 1024
_MIN_SUB_BLOCK = 8

_SRC = r"""
#define KMAX 16
#define BMAX 32
#define PRIV_LEVELS 64
extern "C" __global__ void tied_replicate_mi(const short* __restrict__ rk, const int* __restrict__ idx, const short* __restrict__ binpos, const int* __restrict__ ycode, const short* __restrict__ lv, const int* __restrict__ yg,
                                             const int* __restrict__ lens, const int* __restrict__ nlev, const long long n, const int m_max, const int B,
                                             const int nbins, const int ncls, {ACC}* __restrict__ out) {
    extern __shared__ int sh[];
    const int j = blockIdx.x / B;
    const int b = blockIdx.x - j * B;
    const int nl = nlev[j];
    int* start = sh;                                          // nl + 1 counts, then exclusive starts
    unsigned char* sid = (unsigned char*)(sh + nl + 1);       // index of the level among the straddling ones, 255 when it lies inside one bin
    const int nw = (int)(blockDim.x >> 5);
    const int cells = nbins * ncls;
    int* whist = sh + nl + 1 + (nl + 3) / 4;                  // one (bin, class) table per warp: a digit column has 20 cells, one shared table serialised every atomic
    int* wcnt = whist + nw * cells;                           // per-warp level counts when the levels are few (priv_levels)
    const bool priv_levels = nl <= PRIV_LEVELS;
    __shared__ int warp_tot[32];
    __shared__ int n_strad;
    __shared__ int strad_level[BMAX];
    __shared__ int wstrad[32 * BMAX];                         // per warp and straddling level: the count, then the position of the warp's first draw
    const int tid = threadIdx.x;
    const int m = lens[b];
    const short* lj = lv + ((long long)j * B + b) * m_max;       // the rank of every draw of this (column, resample), gathered beforehand: the draw order is read coalesced
    const int* ygb = yg + (long long)b * m_max;                  // the class of every draw of this resample
    const short* bp = binpos + (long long)b * m_max;
    for (int u = tid; u <= nl; u += blockDim.x) start[u] = 0;
    for (int u = tid; u < nw * cells; u += blockDim.x) whist[u] = 0;
    if (priv_levels) for (int u = tid; u < nw * nl; u += blockDim.x) wcnt[u] = 0;
    __syncthreads();
    int* myhist = whist + (tid >> 5) * cells;
    if (priv_levels) {
        int* mycnt = wcnt + (tid >> 5) * nl;
        for (int t = tid; t < m; t += blockDim.x) atomicAdd(&mycnt[lj[t]], 1);
        __syncthreads();
        for (int u = tid; u < nl; u += blockDim.x) { int c = 0; for (int w = 0; w < nw; ++w) c += wcnt[w * nl + u]; start[u] = c; }
    } else {
        for (int t = tid; t < m; t += blockDim.x) atomicAdd(&start[lj[t]], 1);
    }
    __syncthreads();
    // exclusive scan of the nl counts: a contiguous chunk per thread, warp shuffles over the chunk sums, then the warp totals
    const int cw = (nl + blockDim.x - 1) / blockDim.x;
    const int u0 = min(nl, tid * cw), u1 = min(nl, u0 + cw);
    int s = 0;
    for (int u = u0; u < u1; ++u) s += start[u];
    int v = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, v, o); if ((tid & 31) >= o) v += x; }
    if ((tid & 31) == 31) warp_tot[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) { int run = 0; for (int w = 0; w < (int)(blockDim.x >> 5); ++w) { const int x = warp_tot[w]; warp_tot[w] = run; run += x; } }
    __syncthreads();
    if (tid == 0) n_strad = 0;
    __syncthreads();
    int run = warp_tot[tid >> 5] + v - s;
    for (int u = u0; u < u1; ++u) {
        const int c = start[u];
        start[u] = run;
        sid[u] = 255;  // tie rule of the rank binners: a level is never split, every draw of it takes the bin of its first position (bp[start[L]]), so no level straddles
        run += c;
    }
    __syncthreads();
    const int ns = n_strad;  // at most nbins - 1: every straddling level holds a distinct bin end
    // Each warp takes one contiguous range of draws and walks it 32 at a time (coalesced, lane order = draw order). A draw of a level inside one bin goes to that bin.
    // A draw of a straddling level needs its ordinal among that level's draws: the level's count over the earlier warps' ranges (a scan over the warps) plus the
    // count of earlier draws in the warp's range, from warp ballots.
    const int lane = tid & 31, w = tid >> 5;
    const unsigned int lt = (1u << lane) - 1u;
    const int seg = ((m + nw - 1) / nw + 31) & ~31;
    const int t0 = min(m, w * seg), t1 = min(m, t0 + seg);
    for (int u = tid; u < nw * BMAX; u += blockDim.x) wstrad[u] = 0;
    __syncthreads();
    for (int t = t0 + lane; t - lane < t1; t += 32) {
        int q = 255;
        if (t < t1) {
            const int L = lj[t];
            q = sid[L];
            if (q == 255) atomicAdd(&myhist[bp[start[L]] * ncls + ygb[t]], 1);
        }
        unsigned int mask = __ballot_sync(0xffffffffu, q != 255);
        while (mask) {
            const int ql = __shfl_sync(0xffffffffu, q, __ffs(mask) - 1);
            const unsigned int same = __ballot_sync(0xffffffffu, q == ql);
            if (lane == 0) wstrad[w * BMAX + ql] += __popc(same);
            mask &= ~same;
        }
    }
    __syncthreads();
    if (tid < ns) { int acc = start[strad_level[tid]]; for (int v2 = 0; v2 < nw; ++v2) { const int z = wstrad[v2 * BMAX + tid]; wstrad[v2 * BMAX + tid] = acc; acc += z; } }
    __syncthreads();
    if (ns > 0) {
        for (int t = t0 + lane; t - lane < t1; t += 32) {
            int q = 255, r = 0;
            if (t < t1) { r = t; q = sid[lj[t]]; }
            unsigned int mask = __ballot_sync(0xffffffffu, q != 255);
            while (mask) {
                const int ql = __shfl_sync(0xffffffffu, q, __ffs(mask) - 1);
                const unsigned int same = __ballot_sync(0xffffffffu, q == ql);
                const int base = wstrad[w * BMAX + ql];
                if (q == ql) atomicAdd(&myhist[bp[base + __popc(same & lt)] * ncls + ygb[r]], 1);
                __syncwarp();
                if (lane == 0) wstrad[w * BMAX + ql] = base + __popc(same);
                __syncwarp();
                mask &= ~same;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        long long hx[BMAX], hy[KMAX];
        for (int bb = 0; bb < nbins; ++bb) hx[bb] = 0;
        for (int c = 0; c < ncls; ++c) hy[c] = 0;
        for (int u = 0; u < cells; ++u) { int c = 0; for (int w = 0; w < nw; ++w) c += whist[w * cells + u]; whist[u] = c; }
        for (int bb = 0; bb < nbins; ++bb) for (int c = 0; c < ncls; ++c) { hx[bb] += whist[bb * ncls + c]; hy[c] += whist[bb * ncls + c]; }
        const {ACC} log_n = log(({ACC})m);
        {ACC} mi = 0.0;
        for (int bb = 0; bb < nbins; ++bb) {
            if (hx[bb] == 0) continue;
            const {ACC} log_hx = log(({ACC})hx[bb]);
            for (int c = 0; c < ncls; ++c) {
                const long long nxy = whist[bb * ncls + c];
                if (nxy == 0 || hy[c] == 0) continue;
                mi += (({ACC})nxy / ({ACC})m) * (log(({ACC})nxy) + log_n - log_hx - log(({ACC})hy[c]));
            }
        }
        out[(long long)b * gridDim.x / B + j] = mi < 0.0 ? 0.0 : mi;
    }
}
"""

_MODULE = RawModuleCache(render(_SRC))


def use_device_tied(n_rows: int, *, operands: object = None) -> bool:
    """Whether ``n_rows`` rows take the device counting sort: ``MLFRAME_BOOTSTRAP_RANK_TIED_DEVICE=0|1`` forces a path, else the per-host tuner (fallback: the device
    from ``DEVICE_TIED_MIN_ROWS`` rows)."""
    from ._gpu_policy import gpu_globally_disabled

    if gpu_globally_disabled():
        return False  # a run without a GPU (MLFRAME_DISABLE_GPU=1, CUDA_VISIBLE_DEVICES=-1 / "") never tries the device
    forced = os.environ.get("MLFRAME_BOOTSTRAP_RANK_TIED_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    if _SPEC is None:
        return _bootstrap_tied_fallback_choice(int(n_rows)) == "device"
    try:
        return str(_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n_rows))) == "device"
    except Exception as exc:
        logger.debug("fe_bootstrap_rank_tied_device: KTC choose() failed, using the fallback: %s", exc)
        return _bootstrap_tied_fallback_choice(int(n_rows)) == "device"


#: Rows from which the device counting sort is the fallback choice. Measured on the GTX 1050 Ti (856 rounding / digit / raw columns, 10 resamples of 80%):
#: 100000 rows host 2.98 s, device 1.75 s. Crossover re-measured (300 rounded columns, 10 resamples of 80%, min of 3, host / device seconds): 10000 rows 0.068 / 0.044,
#: 20000 0.168 / 0.081, 30000 0.238 / 0.124, 50000 0.486 / 0.213, 100000 1.209 / 0.496: the device wins from 10000 rows, so the pre-sweep floor sits there.
DEVICE_TIED_MIN_ROWS = 10_000
_SALT = 1


def _bootstrap_tied_fallback_choice(n_samples: int) -> str:
    """Pre-sweep fallback: the device from ``DEVICE_TIED_MIN_ROWS`` rows."""
    return device_from_rows(n_samples, DEVICE_TIED_MIN_ROWS)


def _make_inputs(dims: dict) -> tuple:
    """A 64-column frame of rounded and digit-like columns (repeated values) of ``dims["n_samples"]`` rows, a binary target and 10 resamples of 80% of the rows."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    base = rng.normal(size=(n, 16)) * 30
    arr = np.concatenate([np.round(base), np.round(base * 10) / 10, np.floor(np.abs(base)) % 10, np.round(base / 7)], axis=1).astype(np.float32)
    y = rng.integers(0, 2, n).astype(np.int64)
    m = max(2, round(0.8 * n))
    reps = [rng.integers(0, n, m).astype(np.int64) for _ in range(10)]
    return (np.ascontiguousarray(arr), y, reps)


def _run_sweep() -> list:
    """Time the host counting sort and the device one per row count; the fastest variant whose MI agrees with the host's wins each region."""
    from typing import cast

    from pyutilz.dev.benchmarking import sweep_backend_grid

    from . import _bootstrap_rank_mi_njit as host

    def _variant(flag: str):
        """``bootstrap_rank_mi`` with the device counting sort forced to ``flag``."""

        def run(arr, y, reps):
            """One scoring of the frame."""
            from ._bootstrap_rank_mi_gpu import _forced_env

            with _forced_env("MLFRAME_BOOTSTRAP_RANK_TIED_DEVICE", flag):
                return host.bootstrap_rank_mi(arr, y, reps, 10)[0]

        return run

    return cast(
        list,
        sweep_backend_grid({"host": _variant("0"), "device": _variant("1")}, {"n_samples": _SWEEP_ROWS}, _make_inputs, reference="host", repeats=3, equiv_rtol=1e-9, equiv_atol=1e-12),
    )


_PRIV_LEVELS = 64  # PRIV_LEVELS of the kernel


def _shared_bytes(n_levels: int, n_warps: int, n_bins: int, n_classes: int) -> int:
    """Dynamic shared bytes of one block: the level starts, the straddle ids, a (bin, class) table per warp and, for few levels, a level table per warp."""
    words = n_levels + 1 + (n_levels + 3) // 4 + n_warps * n_bins * n_classes + (n_warps * n_levels if n_levels <= _PRIV_LEVELS else 0)
    return 4 * words


def _launch_shared_bytes(n_levels: np.ndarray, n_warps: int, n_bins: int, n_classes: int) -> int:
    """Dynamic shared bytes a launch over columns with these level counts needs: the most any one column asks for. A column with at most ``PRIV_LEVELS`` levels adds a
    per-warp level table, so the largest of those can need more than the column with the most levels (sizing by the maximum alone overran the allocation)."""
    levels = np.asarray(n_levels)
    need = _shared_bytes(int(levels.max()), n_warps, n_bins, n_classes)
    small = levels[levels <= _PRIV_LEVELS]
    if small.size:
        need = max(need, _shared_bytes(int(small.max()), n_warps, n_bins, n_classes))
    return need


def _block_width(kernel, shared_bytes: int, m: int) -> int:
    """Threads per block from the device limits (``fixed_shared_block_size``: the level table is fixed per block), 256 without device information."""
    from pyutilz.performance.gpu_hw_launch import fixed_shared_block_size

    try:
        width = fixed_shared_block_size(shared_bytes, regs_per_thread=int(kernel.num_regs), static_smem=int(kernel.shared_size_bytes), min_width=64, max_width=256, work_items=m)  # the shared size is computed for 8 warps
    except Exception as exc:  # best-effort: only the launch width changes, never a result
        log_throttle(logger, "_bootstrap_rank_mi_tied_gpu.block_width", logging.INFO, "tied replicate MI block width: device limits unavailable (%s)", exc)
        width = 0
    return width if width > 0 else 256


_RANK_SUB_BLOCK = 32  # columns ranked per device pass: the argsort order and the sorted copy are a few MB each at this width


_VALUE_CHANGE: Any = None
_SCATTER_LEVEL: Any = None


def _value_change_kernel(cp: Any) -> Any:
    """Elementwise over the ``(m, n)`` argsort ``order`` of the rows of ``v``: 1 where the sorted value at position ``j > 0`` of its row differs from the one before (``!=``: -0.0 equals +0.0, a NaN differs)."""
    global _VALUE_CHANGE
    if _VALUE_CHANGE is None:
        _VALUE_CHANGE = cp.ElementwiseKernel(
            "raw T v, raw I order, int64 n",
            "int32 change",
            """
            const long long j = i % n, base = i - j;
            change = j > 0 && v[base + order[i]] != v[base + order[i - 1]];
            """,
            "mlframe_dense_rank_value_change",
        )
    return _VALUE_CHANGE


def _scatter_level_kernel(cp: Any) -> Any:
    """Elementwise ``rk[c, order[c, j]] = level[c, j]`` over the ``(m, n)`` sorted positions: the dense rank of every value written back to its row."""
    global _SCATTER_LEVEL
    if _SCATTER_LEVEL is None:
        _SCATTER_LEVEL = cp.ElementwiseKernel(
            "I order, int32 level, int64 n",
            "raw int32 rk",
            "rk[(i / n) * n + order] = level;",
            "mlframe_dense_rank_scatter",
        )
    return _SCATTER_LEVEL


def device_dense_ranks(cp: Any, dev: Any) -> "tuple[Any, np.ndarray, np.ndarray]":
    """``(rk (w, n) int32 device, n_levels (w,), ok (w,))`` of the float32 device matrix ``dev`` ``(n, w)``: what ``dense_ranks_f32`` gives the host (the dense rank of every row, -0.0 equal to +0.0, the number of
    distinct values, whether the column is finite), from a device argsort and a running count of the value changes along the sorted column."""
    from ._dense_rank_levels_gpu import dense_rank_levels, supports
    from ._device_finite import all_finite
    from ._device_sort_safe import device_argsort

    n, w = int(dev.shape[0]), int(dev.shape[1])
    rk = cp.empty((w, n), dtype=cp.int32)
    fused = cp.zeros(2 * w, dtype=cp.int64)  # the distinct-value counts, then the non-finite flags (zeroed): one read-back after the last sub-block
    for c0 in range(0, w, _RANK_SUB_BLOCK):
        c1 = min(w, c0 + _RANK_SUB_BLOCK)
        v = cp.ascontiguousarray(dev[:, c0:c1].T)
        order = device_argsort(v, axis=1)
        if not supports(v, order):
            fused = None
            break
        dense_rank_levels(cp, v, cp.ascontiguousarray(order), rk[c0:c1], fused[c0:c1], fused[w + c0 : w + c1])  # launch-ok: one fused launch per 32-column sub-block
    if fused is not None:
        host = cp.asnumpy(fused)
        return rk, host[:w].astype(np.int64), host[w:] == 0
    ok_dev = cp.empty(w, dtype=cp.bool_)  # every sub-block writes its own flags and top ranks: no zeroing
    top_dev = cp.empty(w, dtype=cp.int32)  # the highest dense rank of every column: the read-back is one transfer after the last sub-block, not two syncs per sub-block
    for c0 in range(0, w, _RANK_SUB_BLOCK):
        c1 = min(w, c0 + _RANK_SUB_BLOCK)
        v = cp.ascontiguousarray(dev[:, c0:c1].T)
        all_finite(cp, v, axis=1, out=ok_dev[c0:c1])  # one reduction launch writes the block's flags in place
        order = device_argsort(v, axis=1)
        change = cp.empty(v.shape, dtype=cp.int32)
        _value_change_kernel(cp)(v, order, np.int64(n), change)  # 1 where a sorted value differs from its predecessor in the column (read through the order: no sorted copy)
        level = cp.cumsum(change, axis=1, dtype=cp.int32)  # the dense rank of every sorted position (the first is 0)
        _scatter_level_kernel(cp)(order, level, np.int64(n), rk[c0:c1])  # rk[c, order[c, j]] = level[c, j]
        top_dev[c0:c1] = level[:, -1]
    both = cp.asnumpy(cp.concatenate([ok_dev.astype(cp.int32), top_dev]))  # one transfer for both vectors
    ok = both[:w].astype(bool)
    n_levels = both[w:].astype(np.int64) + 1
    return rk, n_levels, ok


def _block_ranks(cp: Any, source: "np.ndarray | None", bits: np.ndarray, c0: int, c1: int, rank_fn: Any) -> "tuple[Any, np.ndarray, np.ndarray, bool]":
    """``(ranks, n_levels, ok, on_device)`` of the columns ``c0:c1``: from the device copies of ``source`` (a float32 matrix the frame store or the cell registry serves: nothing is uploaded) or, when it does not
    serve them, ``rank_fn``'s host ranks of the bit block."""
    if source is not None:
        from ._fe_frame_device_store import device_block

        dev = device_block(source[:, c0:c1])
        if dev is not None:
            rk, n_levels, ok = device_dense_ranks(cp, dev)
            return rk, n_levels, ok, True
    rk_host, n_levels, ok = rank_fn(take_columns(bits, slice(c0, c1)))
    return rk_host, np.asarray(n_levels), np.asarray(ok), False


def _ranks_on_device(cp: Any, rk: Any, local: np.ndarray, on_device: bool) -> Any:
    """The int16 device ranks of the rows ``local`` of the block: gathered from the device ranks, or uploaded (bytes when the block has at most 256 levels) from the host ones."""
    if on_device:
        return rk[cp.asarray(local)].astype(cp.int16)
    return upload_codes_widened(cp, np.ascontiguousarray(rk[local]), np.int16)  # dense ranks cross the bus as uint8 when the block has at most 256 levels


def _many_levels_on_device() -> bool:
    """Whether the tied columns above ``MAX_LEVELS`` levels are counted on the device (the default) instead of left to the host walk (``MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE=0``)."""
    return os.environ.get("MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE", "").strip() != "0"


def _many_level_hists(cp: Any, rk: Any, local: np.ndarray, on_device: bool, n_levels: np.ndarray, idx: Any, binpos: Any, y_draws: Any, lens: Any, n_bins: int, n_classes: int) -> np.ndarray:
    """``(len(local), B, n_bins, n_classes)`` int64 host count tables of the tied columns ``local`` of the block whose level count is above what the kernel's shared table holds,
    built on the device by counting arrays in global memory under the same tie rule (``_replicate_mis``): every draw of a level takes the bin of that level's first position in
    the sorted resample, ``binpos[b, start[level]]``, with ``start`` the draws of the resample at lower levels. Only the small tables cross back."""
    n_rep, m_max = int(idx.shape[0]), int(idx.shape[1])
    valid = cp.arange(m_max, dtype=cp.int32)[None, None, :] < lens[None, :, None]  # the padded tail of a shorter resample is no draw
    binpos32 = binpos.astype(cp.int32)
    cells = n_rep * int(n_bins) * int(n_classes)
    out = cp.empty((local.size, cells), dtype=cp.int64)
    nl_max = int(n_levels.max())
    # the columns go through in groups (one launch per step for the whole group, not ten per column: one at a time was 9.3 s against the host walk's 1.1 s), sized by the room the calling
    # thread's pool has now (a fixed 768 MB group ran out of a 606 MB slot pool in the fit): per column the int64 draw levels and keys, the int32 bins, the level counts and starts
    from ._device_budget import fit_items, room_bytes

    g = fit_items(room_bytes(cp), 8 * n_rep * (4 * m_max + 3 * nl_max), n_items=int(local.size), slack=1.5)
    for j0 in range(0, local.size, g):
        cols = local[j0 : j0 + g]
        gw = int(cols.size)
        if on_device:
            sub = rk[cp.asarray(cols)]
        else:
            sub = cp.asarray(np.ascontiguousarray(rk[cols], dtype=np.int32))
        lv = cp.take(sub, idx, axis=1).astype(cp.int64)  # (g, B, m_max): the level of every draw
        gb = (cp.arange(gw, dtype=cp.int64)[:, None, None] * n_rep + cp.arange(n_rep, dtype=cp.int64)[None, :, None])  # the (column, resample) row
        cnt = cp.bincount(cp.where(valid, lv + gb * nl_max, gw * n_rep * nl_max).ravel(), minlength=gw * n_rep * nl_max + 1)[: gw * n_rep * nl_max].reshape(gw * n_rep, nl_max)
        start = cp.minimum(cp.cumsum(cnt, axis=1) - cnt, m_max - 1)  # draws at lower levels; a level absent from a resample is never read, so its clipped start is harmless
        del cnt
        first_bin = cp.take_along_axis(cp.tile(binpos32, (gw, 1)), start, axis=1)  # (g * B, nl_max): the bin of each level's first position
        del start
        dbin = cp.take_along_axis(first_bin, lv.reshape(gw * n_rep, m_max), axis=1).reshape(gw, n_rep, m_max)
        key = cp.where(valid, ((gb * int(n_bins) + dbin) * int(n_classes) + y_draws[None]), gw * cells)
        out[j0 : j0 + gw] = cp.bincount(key.ravel(), minlength=gw * cells + 1)[: gw * cells].reshape(gw, cells)
    return np.asarray(cp.asnumpy(out)).reshape(local.size, n_rep, int(n_bins), int(n_classes))


@njit(cache=True, nogil=True)
def _mi_of_hists(hists: np.ndarray, lens: np.ndarray, out: np.ndarray, cols: np.ndarray) -> None:
    """``out[b, cols[j]]`` = the host walk's MI (``_mi_of_hist``) of the table ``hists[j, b]`` of ``lens[b]`` draws."""
    for j in range(hists.shape[0]):
        for b in range(hists.shape[1]):
            out[b, cols[j]] = _mi_of_hist(hists[j, b], lens[b])


@oom_resilient
def tied_replicate_mi_stream(bits: np.ndarray, prep: dict, n_bins: int, rank_fn: Any, source: "np.ndarray | None" = None) -> "Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]":
    """``(mi (B, k), done (k,), ok (k,))`` for the float32 matrix given as raw bits ``(n, k)``: the columns with repeated values and at most ``MAX_LEVELS`` levels are
    scored by the device counting sort (``done``), ``ok`` marks the finite columns. ``rank_fn(bits_block) -> (rk, n_levels, ok)`` gives the host dense ranks of a block of
    columns; a block is ranked on the host while the device scores the previous one. ``None`` when the path does not apply or the device fails (the host scores all).
    """
    n_classes = int(prep["n_classes"])
    if n_classes > MAX_CLASSES or int(n_bins) > MAX_BINS:
        return None
    n, k = int(bits.shape[0]), int(bits.shape[1])
    mi = np.zeros((len(prep["lens"]), k), dtype=np.float64)  # Intentional float64: MI statistic matrix, the host's element type
    done = np.zeros(k, dtype=bool)
    ok = np.zeros(k, dtype=bool)
    try:
        import cupy as cp

        kernel = _MODULE.get(cp).get_function("tied_replicate_mi")
        idx = cp.asarray(np.ascontiguousarray(prep["idx"], dtype=np.int32))
        binpos = cp.asarray(np.ascontiguousarray(prep["binpos"], dtype=np.int16))
        ycode = cp.asarray(np.ascontiguousarray(prep["y_codes"], dtype=np.int32))
        lens = cp.asarray(np.ascontiguousarray(prep["lens"], dtype=np.int32))
        n_rep, m_max = int(idx.shape[0]), int(idx.shape[1])
        y_draws = ycode[idx]  # (n_rep, m_max): the class of every draw, the same for every column
        pending = None
        # the block holds a host copy of the column bits and their int32 ranks (8 bytes a row per column): 128 columns were 10 GB at 10 million rows, so the block is
        # also capped by bytes (128 columns up to 250000 rows, 3 at 10 million); the columns are independent, so the MI does not change
        block = max(1, min(_COLUMN_BLOCK, _HOST_BLOCK_BYTES // max(1, 8 * n)))
        for c0 in range(0, k, block):
            c1 = min(k, c0 + block)
            rk, n_levels, ok_b, on_device = _block_ranks(cp, source, bits, c0, c1, rank_fn)  # host ranks run beside the device's previous block
            ok[c0:c1] = ok_b
            if pending is not None:
                res, cols = pending
                mi[:, cols] = cp.asnumpy(res)
                done[cols] = True
                pending = None
            many = np.flatnonzero(ok_b & (n_levels < n) & (n_levels > MAX_LEVELS)) if _many_levels_on_device() else np.empty(0, dtype=np.int64)
            if many.size:
                # tied columns with more levels than the shared table holds: count tables built in global memory on the device instead of the host walk (see the module notes)
                from ._bootstrap_many_levels_gpu import many_level_hists_fused

                hists = many_level_hists_fused(cp, rk, many, on_device, n_levels[many], idx, binpos, y_draws, lens, int(n_bins), n_classes)
                _mi_of_hists(hists, np.asarray(prep["lens"], dtype=np.int64), mi, (c0 + many).astype(np.int64))
                done[c0 + many] = True
            local = np.flatnonzero(ok_b & (n_levels < n) & (n_levels <= MAX_LEVELS))
            if local.size == 0:
                continue
            nl = n_levels[local].astype(np.int32)
            width = _block_width(kernel, _launch_shared_bytes(nl, 8, int(n_bins), n_classes), m_max)
            shared = _launch_shared_bytes(nl, width // 32, int(n_bins), n_classes)
            rk_dev = _ranks_on_device(cp, rk, local, on_device)
            nl_dev = cp.asarray(nl)
            res = cp.zeros((n_rep, local.size), dtype=cp.float64)  # Intentional float64: MI statistic matrix
            sub = int(max(_MIN_SUB_BLOCK, min(local.size, _GATHER_BYTES // max(1, 2 * n_rep * m_max))))
            c_lo = 0
            lv_buf = part_buf = None  # one gather buffer and one result buffer per column block, sliced per sub-block (the first sub-block is the widest)
            while c_lo < local.size:
                c_hi = min(local.size, c_lo + sub)
                try:
                    # the rank of every draw, gathered once per (column, resample) by cheap parallel gathers: the kernel then reads its draws in order instead of
                    # chasing idx -> rank -> level table per draw (the load efficiency of the in-kernel gather was 15 percent)
                    if lv_buf is None or lv_buf.shape[0] < c_hi - c_lo:
                        lv_buf = None
                        lv_buf = cp.empty((c_hi - c_lo, n_rep, m_max), dtype=cp.int16)
                    lv = lv_buf[: c_hi - c_lo]  # a leading slice of a C-contiguous array stays contiguous
                    cp.take(rk_dev[c_lo:c_hi], idx, axis=1, out=lv)  # one launch for the whole sub-block of columns
                except cp.cuda.memory.OutOfMemoryError:
                    if sub <= _MIN_SUB_BLOCK:
                        raise
                    sub = max(_MIN_SUB_BLOCK, sub // 2)
                    continue
                if part_buf is None or part_buf.size < n_rep * (c_hi - c_lo):
                    part_buf = cp.empty(n_rep * (c_hi - c_lo), dtype=cp.float64)  # Intentional float64: MI statistic matrix
                part = part_buf[: n_rep * (c_hi - c_lo)].reshape(n_rep, c_hi - c_lo)
                part.fill(0.0)
                kernel(
                    ((c_hi - c_lo) * n_rep,), (width,),
                    (rk_dev[c_lo:c_hi], idx, binpos, ycode, lv, y_draws, lens, nl_dev[c_lo:c_hi], np.int64(n), np.int32(m_max), np.int32(n_rep), np.int32(n_bins), np.int32(n_classes), part),
                    shared_mem=shared,
                )
                res[:, c_lo:c_hi] = part
                c_lo = c_hi
            pending = (res, c0 + local)
        if pending is not None:
            res, cols = pending
            mi[:, cols] = cp.asnumpy(res)
            done[cols] = True
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("device tied replicate MI failed (%s: %s); using the host walk", type(exc).__name__, exc)
        return None
    if not done.any():
        return None
    return mi, done, ok


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_bootstrap_rank_tied_device",
        variant_fns=(),  # GPU-only cupy path; covered by salt
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=_bootstrap_tied_fallback_choice,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_bootstrap_rank_tied_device",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_bootstrap_rank_tied_device failed: %s", e)
    _SPEC = None

__all__ = ["tied_replicate_mi_stream", "use_device_tied"]
