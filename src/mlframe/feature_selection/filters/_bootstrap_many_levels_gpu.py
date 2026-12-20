"""Device count tables of the bootstrap rank MI for tied columns with more levels than the shared-memory table of ``tied_replicate_mi`` holds, in one fused kernel.

The tie rule is the host walk's (``_replicate_mis``): every draw of a level takes the bin of that level's first position in the sorted resample, ``binpos[b, start[level]]``, where
``start`` counts the draws of the resample at lower levels. One CUDA block per (column, resample): it counts the draws per level into its own int32 scratch row, turns the row into
starts with a block-wide exclusive scan (tiles of four times the block width, warp shuffles), then adds every draw into a shared ``(bin, class)`` table and writes the table out. The counts are integers, so the tables equal those of
the cupy chain ``_many_level_hists`` (kept as the reference), which materialised int64 levels, keys and bins for every draw of every column and ran about ten launches a group.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._raw_module_cache import RawModuleCache

_SRC = r"""
extern "C" __global__ void many_level_hist(const int* __restrict__ rk, const long long n, const int* __restrict__ rows, const int* __restrict__ idx,
                                           const short* __restrict__ binpos, const int* __restrict__ y_draws, const int* __restrict__ lens,
                                           const int m_max, const int n_rep, const int n_bins, const int n_classes, const int nl_pad,
                                           int* __restrict__ scratch, int* __restrict__ lv_buf, long long* __restrict__ out)
{
    extern __shared__ int sh[];
    const int cells = n_bins * n_classes;
    int* table = sh;
    int* warp_sums = sh + cells;  // one per warp, then the carry in warp_sums[32]
    const int jb = blockIdx.x;
    const int j = jb / n_rep;
    const int b = jb - j * n_rep;
    const int tid = threadIdx.x;
    const int T = blockDim.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = T >> 5;
    const int* col = rk + (long long)rows[j] * n;
    const int* draws = idx + (long long)b * m_max;
    const short* bp = binpos + (long long)b * m_max;
    const int* yd = y_draws + (long long)b * m_max;
    const int L = lens[b];
    int* cnt = scratch + (long long)jb * nl_pad;
    int* lv = lv_buf + (long long)jb * m_max;
    for (int t = tid; t < nl_pad; t += T) cnt[t] = 0;
    for (int t = tid; t < cells; t += T) table[t] = 0;
    if (tid == 0) warp_sums[32] = 0;
    __syncthreads();
    for (int i = tid; i < L; i += T) { const int v = col[draws[i]]; lv[i] = v; atomicAdd(&cnt[v], 1); }
    __syncthreads();
    // exclusive scan of cnt in tiles of 4 T: every thread takes 4 consecutive counts (one aligned int4, the row stride is a multiple of 4), warp shuffles inside a warp,
    // the warp totals in shared memory and the running carry across tiles
    for (int t0 = 0; t0 < nl_pad; t0 += 4 * T) {
        const int t = t0 + 4 * tid;
        int4 c = make_int4(0, 0, 0, 0);
        if (t < nl_pad) c = *reinterpret_cast<const int4*>(cnt + t);
        const int own = c.x + c.y + c.z + c.w;
        int x = own;
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) warp_sums[wid] = x;
        __syncthreads();
        if (wid == 0) {
            int w = lane < n_warps ? warp_sums[lane] : 0;
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, w, o); if (lane >= o) w += y; }
            if (lane < n_warps) warp_sums[lane] = w;  // inclusive warp prefix
        }
        __syncthreads();
        const int carry = warp_sums[32];
        if (t < nl_pad) {
            int4 e;
            e.x = carry + (wid > 0 ? warp_sums[wid - 1] : 0) + x - own;
            e.y = e.x + c.x;
            e.z = e.y + c.y;
            e.w = e.z + c.z;
            *reinterpret_cast<int4*>(cnt + t) = e;
        }
        __syncthreads();
        if (tid == T - 1) warp_sums[32] = carry + warp_sums[n_warps - 1];
        __syncthreads();
    }
    for (int i = tid; i < L; i += T) {
        int s = cnt[lv[i]];
        if (s > m_max - 1) s = m_max - 1;
        atomicAdd(&table[(int)bp[s] * n_classes + yd[i]], 1);
    }
    __syncthreads();
    long long* o = out + (long long)jb * cells;
    for (int t = tid; t < cells; t += T) o[t] = (long long)table[t];
}
"""

_MODULE = RawModuleCache(_SRC)
_THREADS = 1024  # the scan is the cost: at 30000 rows x 10 resamples x 936 columns 128/256/512/1024 threads took 1.07/0.84/0.61/0.39 s with a 1-wide scan


def many_level_hists_fused(cp: Any, rk: Any, local: np.ndarray, on_device: bool, n_levels: np.ndarray, idx: Any, binpos: Any, y_draws: Any, lens: Any, n_bins: int, n_classes: int) -> np.ndarray:
    """``(len(local), B, n_bins, n_classes)`` int64 host count tables of the rank rows ``local`` of ``rk`` (``(k, n)`` dense ranks, on the device when ``on_device``), equal to
    ``_many_level_hists``. Columns go through in groups sized by the calling thread's pool room: per column and resample one int32 scratch row of ``max(n_levels)`` and one of the draw levels.
    """
    from ._device_budget import fit_items, room_bytes

    n_rep, m_max = int(idx.shape[0]), int(idx.shape[1])
    cells = int(n_bins) * int(n_classes)
    nl_max = int(np.max(n_levels))
    nl_pad = (nl_max + 3) // 4 * 4  # the scan reads the counts as aligned int4
    kernel = _MODULE.get(cp).get_function("many_level_hist")
    idx32 = cp.ascontiguousarray(idx, dtype=cp.int32)
    bp16 = cp.ascontiguousarray(binpos, dtype=cp.int16)
    yd32 = cp.ascontiguousarray(y_draws, dtype=cp.int32)
    lens32 = cp.ascontiguousarray(lens, dtype=cp.int32)
    if on_device:
        src = cp.ascontiguousarray(rk, dtype=cp.int32)
        rows_all = np.asarray(local, dtype=np.int32)
    else:
        src = cp.asarray(np.ascontiguousarray(rk[local], dtype=np.int32))
        rows_all = np.arange(local.size, dtype=np.int32)
    n = int(src.shape[1])
    out = cp.empty((local.size, n_rep * cells), dtype=cp.int64)
    g = fit_items(room_bytes(cp), 4 * n_rep * (nl_pad + m_max) + 8 * n_rep * cells, n_items=int(local.size), slack=1.5)
    scratch = cp.empty(g * n_rep * nl_pad, dtype=cp.int32)
    lv_buf = cp.empty(g * n_rep * m_max, dtype=cp.int32)  # the level of every draw, written coalesced in the counting pass and read back coalesced in the table pass
    shared = 4 * (cells + 33)
    for j0 in range(0, local.size, g):
        gw = min(g, int(local.size) - j0)
        rows = cp.asarray(rows_all[j0 : j0 + gw])
        kernel(  # launch-ok: _THREADS is measured (1024 threads 0.39 s against 0.61 / 0.84 / 1.07 s at 512 / 256 / 128) and sizes the block-wide scan
            (gw * n_rep,),
            (_THREADS,),
            (
                src,
                np.int64(n),
                rows,
                idx32,
                bp16,
                yd32,
                lens32,
                np.int32(m_max),
                np.int32(n_rep),
                np.int32(n_bins),
                np.int32(n_classes),
                np.int32(nl_pad),
                scratch,
                lv_buf,
                out[j0 : j0 + gw],
            ),
            shared_mem=shared,
        )
    return np.asarray(cp.asnumpy(out)).reshape(local.size, n_rep, int(n_bins), int(n_classes))


__all__ = ["many_level_hists_fused"]
