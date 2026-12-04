"""Fused GPU twin of ``honest_validated_null_columns`` (``_mdlp_oos_honest_njit``): one kernel launch per chunk of permutations, one block per (permutation, column).

Each block does the whole per-(permutation, column) pipeline on the device:

1. the counter-hash holdout of ``oos_mdlp_cuts_dev`` (keys ``splitmix64(splitmix64(seed) + i * GOLDEN)`` with the row index in the low bits), sorted by a
   bitonic network in global memory with block barriers;
2. the train rows as packed ``(rank(x), y)`` keys, sorted the same way, and the holdout rows gathered in key order;
3. the MDLP recursion of ``oos_cuts_split_par`` on an explicit node stack in global memory, one scoring pass per node;
4. the supervised edges (``_supervised_edges``): bin counts over all rows, the refine merge with the target-free fallback cuts, a bitonic sort of the edges;
5. the codes of the evaluation rows (``_codes_from_cuts``, NaN rows take one more code) or the fixed codes of a non-continuous column, and the plug-in MI
   of the permuted target with the corrected MI, from a contingency table built with atomics.

Fixed (non-continuous) columns skip steps 1 to 4. The kernel name is ``honest_null_fused``; the launch count per call is the number of permutation chunks,
which the memory budget sets (one launch at test sizes). Returns ``None`` without a usable CUDA device, for non-finite values, or for labels outside
``[0, n_classes_total)``.

The numba host draws the holdout from its own generator, so its cuts differ from the counter-hash cuts on some pairs; ``honest_validated_null_columns_hashed_ref``
is the host reference with the counter-hash holdout (the same arithmetic as ``oos_mdlp_cuts_hashed_ref``) and is the parity target.

Type-generic source: ``{REAL}`` is the type of the values and cut points, ``{ACC}`` the type of the MI sums. Both are float64 (``Intentional float64``): the
cut search and the MI are compared with the host to round-off.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
from ._mdlp_oos_honest_twin_gpu import _MASK64, _mask_bits, _n_hold, oos_mdlp_cuts_hashed_ref
import threading

_BUDGET_BYTES = 256 * 1024 * 1024
_SHARED_LIMIT = 48 * 1024
LAST_LAUNCHES = 0

_SRC = r"""
__device__ unsigned long long splitmix64(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ {REAL} xlogx(long long k)
{
    return k > 0 ? ({REAL})k * log(({REAL})k) : ({REAL})0;
}

__device__ long long lower_rank(const {REAL}* __restrict__ xs, long long n, {REAL} v)
{
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (xs[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__device__ int pow2_at_least(int v)
{
    int p = 2;
    while (p < v) p <<= 1;
    return p;
}

__device__ void bitonic_u64(unsigned long long* a, int N)
{
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const bool up = (i & k) == 0;
                    const unsigned long long x = a[i], y = a[l];
                    if (((x > y) == up) && x != y) { a[i] = y; a[l] = x; }
                }
            }
            __syncthreads();
        }
}

__device__ void bitonic_f64(double* __restrict__ a, int N)
{
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const bool up = (i & k) == 0;
                    const {REAL} x = a[i], y = a[l];
                    if (((x > y) == up) && x != y) { a[i] = y; a[l] = x; }
                }
            }
            __syncthreads();
        }
}

extern "C" __global__ void honest_null_fused(
        const {REAL}* __restrict__ xT, const unsigned char* __restrict__ nanT, const long long* __restrict__ fcT,
        const long long* __restrict__ yraw_c, const long long* __restrict__ ycodes_c,
        const long long* __restrict__ eval_rows, const long long m,
        const long long n, const long long nt, const long long ntA, const long long n_hold, const long long nhA,
        const int C, const int Nm, const int Nx, const int k, const long long b0,
        const int min_split, const int max_depth, const {REAL} tol, const int val_min,
        const unsigned long long seed, const unsigned long long mask, const long long max_nodes,
        const int* __restrict__ col_cont, const int* __restrict__ col_slot, const int* __restrict__ col_nan, const int* __restrict__ col_nxf,
        const {REAL}* __restrict__ xs_sorted,
        const {REAL}* __restrict__ qfb, const int* __restrict__ qfb_len, const int Qf,
        const {REAL}* __restrict__ qrf, const int* __restrict__ qrf_len, const int Qr, const int phase, const {ACC}* __restrict__ Ttab,
        unsigned long long* __restrict__ keysA, unsigned long long* __restrict__ keysB, int* __restrict__ is_hold,
        {REAL}* __restrict__ xt, int* __restrict__ yt, {REAL}* __restrict__ xh, int* __restrict__ yh,
        {REAL}* __restrict__ Sl, {REAL}* __restrict__ Sr, long long* __restrict__ st,
        {REAL}* __restrict__ mbuf, int* __restrict__ cntb, int* __restrict__ T, int* __restrict__ seen_y, int* __restrict__ seen_x,
        {REAL}* __restrict__ cuts_res, int* __restrict__ nout, {ACC}* __restrict__ plain, {ACC}* __restrict__ corr)
{
    const int w = blockIdx.x;
    const int bl = w / k;
    const int j = w - bl * k;
    const int tid = threadIdx.x, bd = blockDim.x;
    const {REAL} INF = __longlong_as_double(0x7FF0000000000000LL);
    extern __shared__ unsigned char smem[];
    {REAL}* sg = ({REAL}*)smem;
    {REAL}* sd = sg + bd;
    int* si = (int*)(sd + 8);
    int* sv = si + bd;
    int* tot = sv + 8;
    int* cl = tot + C;
    int* cr = cl + C;
    const int cs = (C & 1) ? C : C + 1;  // an odd stride: the lanes of a warp hit distinct banks of the chunk histograms
    int* hcnt = cr + C;

    const bool cont = col_cont[j] != 0;
    const int slot = col_slot[j];
    const long long* yr = yraw_c + (long long)bl * n;
    const long long* yc = ycodes_c + (long long)bl * n;
    const {REAL}* xcol = xT + (long long)slot * n;
    unsigned long long* kA = keysA + (long long)w * Nm;
    unsigned long long* kB = keysB + (long long)w * Nm;
    int* hold = is_hold + (long long)w * n;
    {REAL}* xo = cuts_res + (long long)w * Nm;
    {REAL}* mb = mbuf + (long long)w * Nm;
    int* cb = cntb + (long long)w * (Nm + 1);
    int* Tw = T + (long long)w * Nx * C;
    int* sy = seen_y + (long long)w * C;
    int* sx = seen_x + (long long)w * Nx;

    for (int i = tid; i < Nm; i += bd) xo[i] = INF;
    if (tid == 0) { sv[4] = 0; sv[5] = 0; sv[6] = 0; sv[7] = 0; }
    __syncthreads();
    if (phase < 2 && !cont) return;

    if (cont) {
        const unsigned long long bseed = seed + (unsigned long long)(b0 + bl) * 1000003ULL + (unsigned long long)j;
        const unsigned long long key0 = splitmix64(bseed);
        // three launches (``phase``), the host sorting the keys between them with one segmented device sort: 0 draws the hash keys of the holdout, 1 reads the holdout off the sorted
        // keys and builds the train keys, 2 runs the cut search and everything after it
        if (phase == 0) {
            for (int i = tid; i < Nm; i += bd)
                kA[i] = i < n ? ((splitmix64(key0 + (unsigned long long)i * 0x9E3779B97F4A7C15ULL) & ~mask) | (unsigned long long)i) : ~0ULL;
            return;
        }
    if (phase == 1) {
        for (int i = tid; i < n; i += bd) hold[i] = 0;
        __syncthreads();
        for (int h = tid; h < n_hold; h += bd) hold[kA[h] & mask] = 1;
        __syncthreads();
        for (int h = tid; h < n_hold; h += bd) {
            const long long r = (long long)(kA[h] & mask);
            xh[(long long)w * nhA + h] = xcol[r];
            yh[(long long)w * nhA + h] = (int)yr[r];
        }
        for (int i = tid; i < Nm; i += bd) {
            unsigned long long v = ~0ULL;
            if (i < n && !hold[i]) {
                const long long r = lower_rank(xs_sorted + (long long)slot * n, n, xcol[i]);
                v = ((unsigned long long)r << 32) | (unsigned long long)(unsigned int)yr[i];
            }
            kB[i] = v;
        }
        return;
    }
        {REAL}* xt_w = xt + (long long)w * ntA;
        int* yt_w = yt + (long long)w * ntA;
        for (int i = tid; i < nt; i += bd) {
            const unsigned long long kk = kB[i];
            xt_w[i] = xs_sorted[(long long)slot * n + (long long)(kk >> 32)];
            yt_w[i] = (int)(kk & 0xffffffffULL);
        }
        {REAL}* xh_w = xh + (long long)w * nhA;
        int* yh_w = yh + (long long)w * nhA;
        {REAL}* Sl_w = Sl + (long long)w * ntA;
        {REAL}* Sr_w = Sr + (long long)w * ntA;
        long long* st_ts = st + (long long)w * 5 * max_nodes;
        long long* st_te = st_ts + max_nodes;
        long long* st_hs = st_ts + 2 * max_nodes;
        long long* st_he = st_ts + 3 * max_nodes;
        long long* st_d = st_ts + 4 * max_nodes;
        __syncthreads();
        if (tid == 0) {
            st_ts[0] = 0; st_te[0] = nt; st_hs[0] = 0; st_he[0] = n_hold; st_d[0] = 0;
            sv[4] = 0; sv[5] = 1;
        }
        __syncthreads();
        while (true) {
            const int top = sv[5];
            if (top <= 0) break;
            const long long ts = st_ts[top - 1], te = st_te[top - 1], hs = st_hs[top - 1], he = st_he[top - 1], depth = st_d[top - 1];
            __syncthreads();
            const long long nn = te - ts;
            const {REAL} n_f = ({REAL})nn;
            bool skip = (nn < 2LL * min_split || depth >= max_depth);
            for (int c = tid; c < C; c += bd) { tot[c] = 0; cl[c] = 0; cr[c] = 0; }
            __syncthreads();
            if (!skip) for (long long i = ts + tid; i < te; i += bd) atomicAdd(&tot[yt_w[i]], 1);
            __syncthreads();
            int nc = 0;
            {REAL} sum_t = 0;
            for (int c = 0; c < C; ++c) {
                if (tot[c] > 0) { ++nc; sum_t += xlogx(tot[c]); }
            }
            const {REAL} h_full = (xlogx(nn) - sum_t) / n_f;
            if (!skip && (nc <= 1 || h_full <= 0)) skip = true;
            {REAL} lg = -1e300;
            int li = -1;
            __syncthreads();
            if (!skip) {
                // candidate scan: the nn - 1 split points are one contiguous chunk per thread (a chunk histogram, an exclusive prefix over the chunks per class); each thread walks its
                // chunk updating the two k log k sums by the one class that moves, with the table Ttab[k] = k log k in place of a logarithm per candidate
                const long long m1 = nn - 1;
                const long long ch = (m1 + bd - 1) / bd;
                const long long lo = (long long)tid * ch;
                const long long hi = (lo + ch < m1) ? lo + ch : m1;
                int* cc = hcnt + (long long)tid * cs;
                for (int c = 0; c < C; ++c) cc[c] = 0;
                for (long long i = lo; i < hi; ++i) cc[yt_w[ts + i]] += 1;
                __syncthreads();
                for (int c = tid; c < C; c += bd) {
                    int run = 0;
                    for (int t = 0; t < bd; ++t) {
                        const int v = hcnt[(long long)t * cs + c];
                        hcnt[(long long)t * cs + c] = run;
                        run += v;
                    }
                }
                __syncthreads();
                {ACC} sl = 0, sr = 0;
                for (int c = 0; c < C; ++c) {
                    sl += Ttab[cc[c]];
                    sr += Ttab[tot[c] - cc[c]];
                }
                for (long long i = lo; i < hi; ++i) {
                    const int c = (int)yt_w[ts + i];
                    const int a = cc[c];
                    const int r = tot[c] - a - 1;
                    sl += Ttab[a + 1] - Ttab[a];
                    sr += Ttab[r] - Ttab[r + 1];
                    cc[c] = a + 1;
                    const long long nl = i + 1, nr = nn - nl;
                    if (nl < min_split || nr < min_split) continue;
                    if (c == yt_w[ts + i + 1]) continue;
                    if (xt_w[ts + i] == xt_w[ts + i + 1]) continue;
                    const {REAL} h_split = (Ttab[nl] - sl + Ttab[nr] - sr) / n_f;
                    const {REAL} g = h_full - h_split;
                    if (li < 0 || g > lg) { lg = g; li = (int)i; }
                }
            }
            sg[tid] = lg;
            si[tid] = li;
            __syncthreads();
            for (int s = bd / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    const int ia = si[tid], ib = si[tid + s];
                    const {REAL} ga = sg[tid], gb = sg[tid + s];
                    if (ib >= 0 && (ia < 0 || gb > ga || (gb == ga && ib < ia))) { sg[tid] = gb; si[tid] = ib; }
                }
                __syncthreads();
            }
            const int bi = si[0];
            const {REAL} bg = sg[0];
            if (!skip && (bi < 0 || bg <= 0)) skip = true;
            bool accept = false;
            if (!skip) {
                if (tid == 0) {
                    sd[2] = ({REAL})0.5 * (xt_w[ts + bi] + xt_w[ts + bi + 1]);
                    sd[1] = bg;
                }
                __syncthreads();
                const {REAL} bs = sd[2];
                for (long long h = hs + tid; h < he; h += bd) {
                    const int c = yh_w[h];
                    if (c < 0 || c >= C || tot[c] == 0) continue;
                    if (xh_w[h] <= bs) atomicAdd(&cl[c], 1); else atomicAdd(&cr[c], 1);
                }
                __syncthreads();
                if (tid == 0) {
                    long long n_l_h = 0, n_r_h = 0;
                    for (int c = 0; c < C; ++c) { n_l_h += cl[c]; n_r_h += cr[c]; }
                    {REAL} oos = -1;
                    if (n_l_h + n_r_h > 0 && n_l_h >= val_min && n_r_h >= val_min) {
                        const long long nall = n_l_h + n_r_h;
                        {REAL} hf = 0, hl = 0, hr = 0;
                        for (int c = 0; c < C; ++c) {
                            const long long ct = (long long)cl[c] + cr[c];
                            if (ct > 0) hf -= ({REAL})ct / ({REAL})nall * log(({REAL})ct / ({REAL})nall);
                            if (cl[c] > 0) hl -= ({REAL})cl[c] / ({REAL})n_l_h * log(({REAL})cl[c] / ({REAL})n_l_h);
                            if (cr[c] > 0) hr -= ({REAL})cr[c] / ({REAL})n_r_h * log(({REAL})cr[c] / ({REAL})n_r_h);
                        }
                        oos = hf - (({REAL})n_l_h * hl + ({REAL})n_r_h * hr) / ({REAL})nall;
                        const {REAL} df = (nc - 1);
                        const {REAL} null_mean = (df > 0 && nall > 0) ? df / (({REAL})2 * ({REAL})nall) : ({REAL})0;
                        sv[3] = (oos > 0 && !(oos <= null_mean || oos < tol * bg)) ? 1 : 0;
                    } else {
                        sv[3] = 0;
                    }
                    sd[3] = oos;
                }
                __syncthreads();
                accept = sv[3] != 0;
            }
            if (tid == 0) {
                if (accept) {
                    const {REAL} bs = sd[2];
                    xo[sv[4]] = bs;
                    sv[4] += 1;
                    const long long left_len = (long long)bi + 1;
                    long long a = hs, b = he - 1;
                    while (a <= b) {
                        if (xh_w[a] <= bs) {
                            ++a;
                        } else {
                            const {REAL} tx = xh_w[a]; xh_w[a] = xh_w[b]; xh_w[b] = tx;
                            const int ty = yh_w[a]; yh_w[a] = yh_w[b]; yh_w[b] = ty;
                            --b;
                        }
                    }
                    const long long hl_end = a;
                    st_ts[top - 1] = ts; st_te[top - 1] = ts + left_len; st_hs[top - 1] = hs; st_he[top - 1] = hl_end; st_d[top - 1] = depth + 1;
                    st_ts[top] = ts + left_len; st_te[top] = te; st_hs[top] = hl_end; st_he[top] = he; st_d[top] = depth + 1;
                    sv[5] = top + 1;
                } else {
                    sv[5] = top - 1;
                }
            }
            __syncthreads();
        }
        if (tid == 0) nout[w] = sv[4];
        __syncthreads();
        bitonic_f64(xo, pow2_at_least(sv[4]));  // the cuts are INF-padded: only the occupied power-of-two prefix needs the network
    } else {
        if (tid == 0) nout[w] = 0;
    }

    // edges: _supervised_edges. Bin counts of the continuous column against the cuts, then the merge with the fallback cuts
    const int nc = cont ? nout[w] : 0;
    for (int c = tid; c <= Nm; c += bd) cb[c] = 0;
    __syncthreads();
    if (cont && nc > 0) {
        for (long long r = tid; r < n; r += bd) {
            const {REAL} v = xcol[r];
            int lo = 0, hi = nc;
            while (lo < hi) { const int mid = (lo + hi) / 2; if (xo[mid] <= v) lo = mid + 1; else hi = mid; }
            atomicAdd(&cb[lo], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int elen = 0;
        if (cont) {
            if (nc == 0) {
                elen = qfb_len[j];
                for (int i = 0; i < elen; ++i) mb[i] = qfb[(long long)j * Qf + i];
            } else {
                int cmax = 0;
                for (int c = 0; c <= nc; ++c) if (cb[c] > cmax) cmax = cb[c];
                const bool merge = ((double)cmax > (1.0 - 1.0 / (2.0 * 5.0)) * (double)n) && qrf_len[j] > 0;
                for (int i = 0; i < nc; ++i) mb[i] = xo[i];
                elen = nc;
                if (merge) {
                    const int Lr = qrf_len[j];
                    for (int i = 0; i < Lr; ++i) mb[nc + i] = qrf[(long long)j * Qr + i];
                    elen = nc + Lr;
                }
            }
            sv[7] = elen;
        }
    }
    __syncthreads();
    if (cont) {
        const int sn = pow2_at_least(sv[7]);
        for (int i = tid + sv[7]; i < sn; i += bd) mb[i] = INF;
        __syncthreads();
        bitonic_f64(mb, sn);
    }

    // codes and the contingency table of the evaluation rows; the MI of the permuted target
    for (int i = tid; i < Nx * C; i += bd) Tw[i] = 0;
    for (int i = tid; i < Nx; i += bd) sx[i] = 0;
    for (int i = tid; i < C; i += bd) sy[i] = 0;
    __syncthreads();
    const int elen = sv[7];
    const int has_nan = col_nan[j];
    for (long long t = tid; t < m; t += bd) {
        const long long r = eval_rows[t];
        const int yv = (int)yc[r];
        int code;
        if (cont) {
            if (has_nan && nanT[(long long)slot * n + r]) {
                code = elen + 1;
            } else {
                const {REAL} v = xcol[r];
                int lo = 0, hi = elen;
                while (lo < hi) { const int mid = (lo + hi) / 2; if (mb[mid] <= v) lo = mid + 1; else hi = mid; }
                code = lo;
            }
        } else {
            code = (int)fcT[(long long)slot * n + r];
        }
        atomicAdd(&Tw[code * C + yv], 1);
        sy[yv] = 1;
        sx[code] = 1;
    }
    __syncthreads();
    if (tid == 0) {
        int ky = 0, kx = 0;
        for (int c = 0; c < C; ++c) { ky += sy[c] != 0; }
        for (int a = 0; a < Nx; ++a) { kx += sx[a] != 0; }
        for (int b = 0; b < C; ++b) {
            int s = 0;
            for (int a = 0; a < Nx; ++a) s += Tw[a * C + b];
            tot[b] = s;
        }
        const {ACC} mm = (double)m;
        {ACC} mi = 0;
        for (int a = 0; a < Nx; ++a) {
            long long px = 0;
            for (int b = 0; b < C; ++b) px += Tw[a * C + b];
            if (px == 0) continue;
            for (int b = 0; b < C; ++b) {
                const long long nab = Tw[a * C + b];
                if (nab == 0) continue;
                mi += ((double)nab / mm) * log(((double)nab * mm) / ((double)px * (double)tot[b]));
            }
        }
        plain[w] = mi;
        corr[w] = mi - ((double)kx - 1.0) * ((double)ky - 1.0) / (2.0 * mm);
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The fused kernel, compiled once. Values and MI sums are float64 (``Intentional float64``), as the host cut search and MI are."""
    with _CACHE_LOCK:
        if "k" not in _MODULES:
            src = _SRC.replace("{REAL}", "double").replace("{ACC}", "double")
            _MODULES["k"] = cp.RawModule(code=src, options=("--std=c++14",)).get_function("honest_null_fused")
        return _MODULES["k"]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads`` (the bitonic network and the tree argmax need one)."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def _pow2(v: int) -> int:
    """The smallest power of two not below ``v`` (at least 2)."""
    p = 2
    while p < v:
        p *= 2
    return p


def honest_validated_null_columns_fused_dev(
    raw_cont, is_cont, fixed_codes, fixed_nbins, y_raw, y_codes, n_classes_total, perms, min_split, max_depth, tol, val_min, holdout_frac, seed,
    q_fallback, q_fallback_len, q_refine, q_refine_len, eval_rows, col_slot, nan_cont,
):
    """Device twin of ``honest_validated_null_columns``: ``(plain, corrected, cuts)`` with ``cuts[b][j]`` the sorted cut points of the continuous column ``j``
    on permutation ``b`` (an empty array for a fixed column), or ``None`` without a usable device. ``LAST_LAUNCHES`` holds the launches of the last call."""
    global LAST_LAUNCHES
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: values and cut points are double precision, as the host cut search reads them
    raw = np.ascontiguousarray(np.asarray(raw_cont, dtype=np.float64))
    yr_all_h = np.asarray(y_raw, dtype=np.int64)
    yc_all_h = np.asarray(y_codes, dtype=np.int64)
    perms_h = np.asarray(perms, dtype=np.int64)
    C = int(n_classes_total)
    if not np.isfinite(raw).all() or (yr_all_h < 0).any() or (yr_all_h >= C).any() or (yc_all_h < 0).any() or (yc_all_h >= C).any():
        return None
    n = raw.shape[0]
    P, k = perms_h.shape[0], int(np.asarray(is_cont).shape[0])
    m = int(np.asarray(eval_rows).shape[0])
    is_cont_h = np.asarray(is_cont, dtype=bool)
    col_slot_h = np.asarray(col_slot, dtype=np.int32)
    nan_h = np.asarray(nan_cont, dtype=bool)
    S = raw.shape[1]
    has_nan_h = nan_h.any(axis=0).astype(np.int32) if S else np.zeros(0, dtype=np.int32)
    col_nan_h = np.where(is_cont_h, has_nan_h[np.minimum(col_slot_h, max(S - 1, 0))] if S else 0, 0).astype(np.int32)
    fc = np.asarray(fixed_codes, dtype=np.int64).reshape(n, -1)
    F = fc.shape[1]
    nbf = np.asarray(fixed_nbins, dtype=np.int32)
    plain_all = np.zeros((P, k), dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    corr_all = np.zeros((P, k), dtype=np.float64)
    cuts_all = [[np.empty(0, dtype=np.float64) for _ in range(k)] for _ in range(P)]  # Intentional float64: the twin's statistic is compared with the host at double precision
    if P == 0 or k == 0:
        return plain_all, corr_all, cuts_all
    if n == 0:
        return None

    n_hold = _n_hold(n, holdout_frac)
    nt = n - n_hold
    mask = (1 << _mask_bits(n)) - 1
    Qf = int(np.asarray(q_fallback).shape[1]) if np.asarray(q_fallback).ndim == 2 else 0
    Qr = int(np.asarray(q_refine).shape[1]) if np.asarray(q_refine).ndim == 2 else 0
    Nm = _pow2(n + Qf + Qr + 2)
    cut_fb_h = np.ascontiguousarray(np.asarray(q_fallback, dtype=np.float64).reshape(k, Qf))  # Intentional float64: the twin's statistic is compared with the host at double precision
    cut_rf_h = np.ascontiguousarray(np.asarray(q_refine, dtype=np.float64).reshape(k, Qr))
    Nx = max(Nm + 2, int(nbf.max()) + 1 if nbf.size else 1)
    max_nodes = 2 * n + 4
    ntA, nhA = max(nt, 1), max(n_hold, 1)

    # per block bytes: keys (2 * Nm * 8), cuts and edges (2 * Nm * 8), counts (4 * Nm), holdout and train (n * 12 + n * 16), stack (5 * max_nodes * 8),
    # table (4 * Nx * C) and the shared seen flags
    per_block = 8 * 4 * Nm + 4 * Nm + 12 * n + 16 * n + 40 * max_nodes + 4 * Nx * C + 4 * (Nx + C) + 64
    Pc = max(1, min(P, _BUDGET_BYTES // max(1, k * per_block)))

    K = _kernel(cp)
    xT = cp.asarray(np.ascontiguousarray(raw.T))
    nanT = cp.asarray(np.ascontiguousarray(nan_h.T.astype(np.uint8))) if S else cp.zeros((1, n), dtype=cp.uint8)
    fcT = cp.asarray(np.ascontiguousarray(fc.T)) if F else cp.zeros((1, n), dtype=cp.int64)
    xs_sorted = cp.asarray(np.ascontiguousarray(np.sort(raw, axis=0).T)) if S else cp.zeros((1, n), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    eval_d = cp.asarray(np.asarray(eval_rows, dtype=np.int64))
    col_cont_d = cp.asarray(is_cont_h.astype(np.int32))
    col_slot_d = cp.asarray(np.where(is_cont_h, col_slot_h, col_slot_h).astype(np.int32))
    col_nan_d = cp.asarray(col_nan_h)
    col_nxf_d = cp.asarray(nbf)
    qfb_d = cp.asarray(cut_fb_h if Qf else np.zeros((k, 1)))
    qfb_len_d = cp.asarray(np.asarray(q_fallback_len, dtype=np.int32))
    qrf_d = cp.asarray(cut_rf_h if Qr else np.zeros((k, 1)))
    qrf_len_d = cp.asarray(np.asarray(q_refine_len, dtype=np.int32))
    perms_d = cp.asarray(perms_h)
    ycodes_full = cp.asarray(yc_all_h)[perms_d]
    yraw_full = cp.asarray(yr_all_h)[perms_d]

    cs = C if C % 2 else C + 1
    bd = _block(threads_for(K, max(n, 1)))
    while bd > 32 and bd * 8 + 64 + bd * 4 + 32 + 12 * C + 4 * bd * cs + 8 > _SHARED_LIMIT:
        bd //= 2
    shared = bd * 8 + 64 + bd * 4 + 32 + 12 * C + 4 * bd * cs + 8
    if shared > _SHARED_LIMIT:
        return None
    kk = cp.arange(nt + n_hold + 2, dtype=cp.float64)  # Intentional float64: the k log k table the node scans are summed from
    Ttab = kk * cp.log(cp.maximum(kk, 1.0))

    LAST_LAUNCHES = 0
    seed_u = np.uint64(int(seed) & _MASK64)
    for b0 in range(0, P, Pc):
        b1 = min(P, b0 + Pc)
        blocks = (b1 - b0) * k
        keysA = cp.zeros((blocks, Nm), dtype=cp.uint64)
        keysB = cp.zeros((blocks, Nm), dtype=cp.uint64)
        is_hold = cp.zeros((blocks, n), dtype=cp.int32)
        xt = cp.zeros((blocks, ntA), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        yt = cp.zeros((blocks, ntA), dtype=cp.int32)
        xh = cp.zeros((blocks, nhA), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        yh = cp.zeros((blocks, nhA), dtype=cp.int32)
        Sl = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the node scans keep their sums in registers; the buffers stay in the signature of the kernel
        Sr = cp.zeros(1, dtype=cp.float64)
        st = cp.zeros((blocks, 5 * max_nodes), dtype=cp.int64)
        mbuf = cp.zeros((blocks, Nm), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        cntb = cp.zeros((blocks, Nm + 1), dtype=cp.int32)
        T = cp.zeros((blocks, Nx * C), dtype=cp.int32)
        seen_y = cp.zeros((blocks, C), dtype=cp.int32)
        seen_x = cp.zeros((blocks, Nx), dtype=cp.int32)
        cuts_res = cp.zeros((blocks, Nm), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        nout = cp.zeros(blocks, dtype=cp.int32)
        plain = cp.zeros(blocks, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        corr = cp.zeros(blocks, dtype=cp.float64)
        args = [
                xT, nanT, fcT, yraw_full[b0:b1].ravel(), ycodes_full[b0:b1].ravel(), eval_d, cp.int64(m),
                cp.int64(n), cp.int64(nt), cp.int64(ntA), cp.int64(n_hold), cp.int64(nhA),
                cp.int32(C), cp.int32(Nm), cp.int32(Nx), cp.int32(k), cp.int64(b0),
                cp.int32(int(min_split)), cp.int32(int(max_depth)), cp.float64(float(tol)), cp.int32(int(val_min)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                cp.uint64(seed_u), cp.uint64(mask), cp.int64(max_nodes),
                col_cont_d, col_slot_d, col_nan_d, col_nxf_d,
                xs_sorted,
                qfb_d, qfb_len_d, cp.int32(Qf), qrf_d, qrf_len_d, cp.int32(Qr), None, Ttab,
                keysA, keysB, is_hold, xt, yt, xh, yh, Sl, Sr, st, mbuf, cntb, T, seen_y, seen_x,
                cuts_res, nout, plain, corr,
        ]
        slot = next(q for q, v in enumerate(args) if v is None)  # the place of ``phase``
        for phase in (0, 1, 2):
            args[slot] = cp.int32(phase)
            K((blocks,), (bd,), tuple(args), shared_mem=shared)
            if phase == 0:
                keysA.sort(axis=1)  # one segmented device sort of the holdout hash keys
            elif phase == 1:
                keysB.sort(axis=1)  # and of the train keys
        LAST_LAUNCHES += 3
        plain_all[b0:b1] = plain.get().reshape(b1 - b0, k)
        corr_all[b0:b1] = corr.get().reshape(b1 - b0, k)
        nout_h = nout.get()
        cuts_h = cuts_res.get()
        for bb in range(b1 - b0):
            for j in range(k):
                w = bb * k + j
                if is_cont_h[j]:
                    cuts_all[b0 + bb][j] = cuts_h[w, : int(nout_h[w])].copy()
    return plain_all, corr_all, cuts_all


def honest_validated_null_columns_hashed_ref(
    raw_cont, is_cont, fixed_codes, fixed_nbins, y_raw, y_codes, n_classes_total, perms, min_split, max_depth, tol, val_min, holdout_frac, seed,
    q_fallback, q_fallback_len, q_refine, q_refine_len, eval_rows, col_slot, nan_cont,
):
    """Host reference of the fused twin: the counter-hash holdout (``oos_mdlp_cuts_hashed_ref``) with the host edge, code and MI steps of
    ``_oos_column_codes`` and ``honest_validated_null_columns``. Returns ``(plain, corrected, cuts)`` like the device call."""
    from ._numba_utils_cross_module import _codes_from_cuts, _mi_codes, _n_unique_codes, _supervised_edges

    raw = np.asarray(raw_cont, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    is_cont_h = np.asarray(is_cont, dtype=bool)
    perms_h = np.asarray(perms, dtype=np.int64)
    y_raw = np.asarray(y_raw, dtype=np.int64)
    y_codes = np.asarray(y_codes, dtype=np.int64)
    eval_rows = np.asarray(eval_rows, dtype=np.int64)
    nan_h = np.asarray(nan_cont, dtype=bool)
    fc = np.asarray(fixed_codes, dtype=np.int64)
    P, k = perms_h.shape[0], is_cont_h.shape[0]
    m = eval_rows.shape[0]
    slot_has_nan = nan_h.any(axis=0) if nan_h.shape[1] else np.zeros(0, dtype=bool)
    plain = np.zeros((P, k))
    corr = np.zeros((P, k))
    cuts_out = [[np.empty(0, dtype=np.float64) for _ in range(k)] for _ in range(P)]  # Intentional float64: the twin's statistic is compared with the host at double precision
    for b in range(P):
        rp = perms_h[b]
        yc_p = y_codes[rp]
        yr_p = y_raw[rp]
        ys = yc_p[eval_rows]
        ny = int(ys.max()) + 1 if m else 1
        ky_eff = float(len(np.unique(ys)))
        for j in range(k):
            if is_cont_h[j]:
                slot = int(col_slot[j])
                xj = np.ascontiguousarray(raw[:, slot])
                cuts = np.asarray(oos_mdlp_cuts_hashed_ref(xj, yr_p, n_classes_total, min_split, max_depth, tol, val_min, holdout_frac, int(seed) + b * 1000003 + j), dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
                cuts_out[b][j] = cuts
                qf = np.asarray(q_fallback)[j, : int(q_fallback_len[j])]
                qr = np.asarray(q_refine)[j, : int(q_refine_len[j])]
                final = _supervised_edges(xj, cuts, qf, qr)
                xc = _codes_from_cuts(xj, final)
                nb_reg = final.shape[0] + 1
                has = bool(slot_has_nan[slot]) if slot_has_nan.size else False
                codes = xc[eval_rows].copy()
                if has:
                    codes = np.where(nan_h[eval_rows, slot], nb_reg, codes)
                n_x = nb_reg + 1 if has else nb_reg
            else:
                codes = fc[eval_rows, int(col_slot[j])]
                n_x = int(fixed_nbins[j])
                kx_eff = float(_n_unique_codes(codes))
            if is_cont_h[j]:
                kx_eff = float(_n_unique_codes(codes))
            mi = _mi_codes(codes, n_x, ys, ny)
            plain[b, j] = mi
            corr[b, j] = mi - (kx_eff - 1.0) * (ky_eff - 1.0) / (2.0 * m)
    return plain, corr, cuts_out
