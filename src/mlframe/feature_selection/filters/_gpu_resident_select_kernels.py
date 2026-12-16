"""GPU-resident FE: radix-select CUDA kernels + dispatch helpers (carved sibling of ``_gpu_resident_select.py``).

Carved VERBATIM out of ``_gpu_resident_select.py`` (sibling re-export pattern) to bring that module under the 1k-LOC ceiling. Holds every RawKernel source
string, its lazy-compiled module-level-singleton getter, the coalesced-tiled-transpose kernels, and the per-host KTC dispatch helpers
(``_resolve_radix_threads``, ``_resolve_radix_f32_variant``, ``_get_radix_select_f32_dispatch``, ``fe_gpu_radix_edges_enabled``). The higher-level
order-statistic API (``_radix_select_interior_edges`` / ``_radix_quantiles``) stays in the parent and calls back into this module; the parent re-exports every
name here via ``from ._gpu_resident_select_kernels import *`` so every existing ``from ._gpu_resident_select import X`` / ``from .._gpu_resident_fe import X``
path still resolves byte-for-byte. No kernel-source, dispatch-threshold, residency, or selection behavior changed.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable

from mlframe.utils.log_throttle import log_throttle
import numpy as np

_RADIX_SELECT_F64_SRC = r"""
#define MAXR 64
// dtype-ok: Intentional float64, reviewed 2026-11-05: the float64 member of a dtype-specific family (the float32 kernels are the *_f32 ones); the dispatcher picks the family from the dtype of the launched buffer (test_kernel_type_follows_the_launched_buffer) and mlframe.feature_selection._benchmarks.kernel_arg_dtype_audit saw no launch with a mismatching dtype in a full fit at float32 and at double crit dtype.
extern "C" __global__
void radix_select_f64(const double* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R, double* __restrict__ out){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];          // W*256 histogram (counts <= n < 2^31 -> uint32 ok)
    __shared__ unsigned long long prefix[MAXR];   // per-rank running key prefix (high bytes fixed)
    __shared__ unsigned long long below[MAXR];    // count strictly below each rank's window
    __shared__ unsigned long long wpref[MAXR];    // distinct active window prefixes (masked)
    __shared__ int rank2w[MAXR];                  // rank -> window index
    __shared__ int W;
    if(tid<R){prefix[tid]=0ULL;below[tid]=0ULL;}
    __syncthreads();
    for(int byte=7;byte>=0;--byte){
        int shift=byte*8;
        unsigned long long hmask=(byte==7)?0ULL:(0xFFFFFFFFFFFFFFFFULL<<((byte+1)*8));
        if(tid==0){int w=0;for(int r=0;r<R;++r){unsigned long long p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w]=p;rank2w[r]=w;w++;}else rank2w[r]=f;} W=w;}
        __syncthreads();
        int Wl=W;
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        for(long long i=tid;i<n;i+=nt){
            double d=data[(long long)col*n+i];unsigned long long u;memcpy(&u,&d,8);  // COLUMN-MAJOR: coalesced
            u=((u&0x7FFFFFFFFFFFFFFFULL)>0x7FF0000000000000ULL)?0xFFFFFFFFFFFFFFFFULL:((u&0x8000000000000000ULL)?~u:(u|0x8000000000000000ULL));
            unsigned long long pm=u&hmask;int win=-1;
            for(int q=0;q<Wl;++q)if(wpref[q]==pm){win=q;break;}
            if(win>=0){int dig=(int)((u>>shift)&0xFFULL);atomicAdd(&sh[win*256+dig],1u);}
        }
        __syncthreads();
        if(tid==0){for(int r=0;r<R;++r){int w=rank2w[r];unsigned long long acc=below[r];int chosen=0;long long want=ranks[r];
            for(int b=0;b<256;++b){unsigned long long c=sh[w*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[r]=acc;prefix[r]=(prefix[r]&hmask)|((unsigned long long)chosen<<shift);}}
        __syncthreads();
    }
    if(tid<R){unsigned long long u=prefix[tid];u=(u&0x8000000000000000ULL)?(u&0x7FFFFFFFFFFFFFFFULL):~u;
        double d;memcpy(&d,&u,8);out[tid*K+col]=d;}
}
"""
_RADIX_SELECT_F32_SRC = r"""
#define MAXR 64
extern "C" __global__
void radix_select_f32(const float* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R, float* __restrict__ out){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];
    __shared__ unsigned int prefix[MAXR];
    __shared__ unsigned long long below[MAXR];
    __shared__ unsigned int wpref[MAXR];
    __shared__ int rank2w[MAXR];
    __shared__ int W;
    if(tid<R){prefix[tid]=0u;below[tid]=0ULL;}
    __syncthreads();
    for(int byte=3;byte>=0;--byte){
        int shift=byte*8;
        unsigned int hmask=(byte==3)?0u:(0xFFFFFFFFu<<((byte+1)*8));
        if(tid==0){int w=0;for(int r=0;r<R;++r){unsigned int p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w]=p;rank2w[r]=w;w++;}else rank2w[r]=f;} W=w;}
        __syncthreads();
        int Wl=W;
        // bench-attempt-rejected (2026-06-21, elevated nvprof): the per-window stride 256 is bank-aligned
        // (shared_store_transactions_per_request ~6.1), but padding to 257 to de-conflict was SLOWER
        // (264->324ms) - the kernel is WARP-DIVERGENCE-bound (warp_execution_efficiency ~42% from the
        // per-thread window search), not bank-conflict-bound, and the extra shared bytes cut occupancy.
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        for(long long i=tid;i<n;i+=nt){
            float d=data[(long long)col*n+i];unsigned int u;memcpy(&u,&d,4);  // COLUMN-MAJOR: coalesced
            u=((u&0x7FFFFFFFu)>0x7F800000u)?0xFFFFFFFFu:((u&0x80000000u)?~u:(u|0x80000000u));
            unsigned int pm=u&hmask;int win=-1;
            for(int q=0;q<Wl;++q)if(wpref[q]==pm){win=q;break;}
            if(win>=0){int dig=(int)((u>>shift)&0xFFu);atomicAdd(&sh[win*256+dig],1u);}
        }
        __syncthreads();
        if(tid==0){for(int r=0;r<R;++r){int w=rank2w[r];unsigned long long acc=below[r];int chosen=0;long long want=ranks[r];
            for(int b=0;b<256;++b){unsigned long long c=sh[w*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[r]=acc;prefix[r]=(prefix[r]&hmask)|((unsigned int)chosen<<shift);}}
        __syncthreads();
    }
    if(tid<R){unsigned int u=prefix[tid];u=(u&0x80000000u)?(u&0x7FFFFFFFu):~u;float d;memcpy(&d,&u,4);out[tid*K+col]=d;}
}
"""
# BINARY-SEARCH WINDOW-MATCH VARIANT (Lever C). The base ``radix_select_f32`` is WARP-DIVERGENCE bound (~42% warp_execution_efficiency, prior nvprof): the
# dominant per-row inner loop linearly scans up to Wl (<=R<=40) active window prefixes to find the ONE matching ``pm = u & hmask`` (lines 139-140). Each row does
# O(Wl) compares and threads in a warp diverge on WHICH q matches / WHEN they break -> low SIMD eff.
#
# This variant replaces that linear scan with a BRANCHLESS BINARY SEARCH (O(log Wl), uniform iteration count across the warp -> no early-break divergence). The
# ``tid==0`` discovery loop already builds ``wpref`` / ``rank2w`` in first-appearance order; we ADD a SORTED view (``wsort`` = ascending distinct prefixes, built
# once per byte-pass by tid==0 via insertion sort over W<=40 entries - trivially cheap, serial in tid==0 alongside the existing serial discovery) plus ``wsort2w``
# mapping sorted-position -> the ORIGINAL window index. Each data thread lower-bounds ``pm`` in ``wsort`` with a fixed-trip-count loop, then confirms an EXACT
# match (rows whose ``pm`` is not an active window prefix get win=-1 and are skipped, EXACTLY as the linear scan did) and maps to the original window index via
# ``wsort2w`` - so ``rank2w`` and the per-window histogram slot ``sh[win*256+..]`` are byte-for-byte the SAME layout as the base kernel. The order statistics are
# therefore BIT-IDENTICAL; only HOW each row finds its window changes (verified maxdiff 0). A direct prefix->window LUT was rejected: ``pm`` spans the full 32-bit
# transformed-key space (high bytes of an arbitrary IEEE key), so a dense LUT is infeasible; the prefixes are few (W<=40) but sparse -> binary search over the
# sorted small array is the correct + cheap structure. Kept as a SEPARATE kernel (the base stays the exact fallback / dispatch alternative); selected by the KTC
# variant sweep, default = whichever is measured faster per host (the base remains the fallback on any compile/launch failure).
_RADIX_SELECT_F32_BSEARCH_SRC = r"""
#define MAXR 64
extern "C" __global__
void radix_select_f32_bsearch(const float* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R, float* __restrict__ out){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];
    __shared__ unsigned int prefix[MAXR];
    __shared__ unsigned long long below[MAXR];
    __shared__ unsigned int wpref[MAXR];
    __shared__ int rank2w[MAXR];
    __shared__ unsigned int wsort[MAXR];   // wpref sorted ascending (distinct active window prefixes)
    __shared__ int wsort2w[MAXR];          // sorted position -> ORIGINAL window index (into wpref / sh)
    __shared__ int W;
    if(tid<R){prefix[tid]=0u;below[tid]=0ULL;}
    __syncthreads();
    for(int byte=3;byte>=0;--byte){
        int shift=byte*8;
        unsigned int hmask=(byte==3)?0u:(0xFFFFFFFFu<<((byte+1)*8));
        if(tid==0){int w=0;for(int r=0;r<R;++r){unsigned int p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w]=p;rank2w[r]=w;w++;}else rank2w[r]=f;} W=w;
            // insertion-sort the W<=40 distinct prefixes ascending, carrying the original window index.
            for(int q=0;q<w;++q){wsort[q]=wpref[q];wsort2w[q]=q;}
            for(int a=1;a<w;++a){unsigned int kv=wsort[a];int kw=wsort2w[a];int b=a-1;
                while(b>=0&&wsort[b]>kv){wsort[b+1]=wsort[b];wsort2w[b+1]=wsort2w[b];--b;}
                wsort[b+1]=kv;wsort2w[b+1]=kw;}}
        __syncthreads();
        int Wl=W;
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        for(long long i=tid;i<n;i+=nt){
            float d=data[(long long)col*n+i];unsigned int u;memcpy(&u,&d,4);  // COLUMN-MAJOR: coalesced
            u=((u&0x7FFFFFFFu)>0x7F800000u)?0xFFFFFFFFu:((u&0x80000000u)?~u:(u|0x80000000u));
            unsigned int pm=u&hmask;
            // branchless lower_bound over wsort[0..Wl): fixed-trip-count, no early break -> low warp divergence
            int lo=0,hi=Wl;
            while(lo<hi){int mid=(lo+hi)>>1;if(wsort[mid]<pm)lo=mid+1;else hi=mid;}
            if(lo<Wl&&wsort[lo]==pm){int win=wsort2w[lo];
                int dig=(int)((u>>shift)&0xFFu);atomicAdd(&sh[win*256+dig],1u);}
        }
        __syncthreads();
        if(tid==0){for(int r=0;r<R;++r){int w=rank2w[r];unsigned long long acc=below[r];int chosen=0;long long want=ranks[r];
            for(int b=0;b<256;++b){unsigned long long c=sh[w*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[r]=acc;prefix[r]=(prefix[r]&hmask)|((unsigned int)chosen<<shift);}}
        __syncthreads();
    }
    if(tid<R){unsigned int u=prefix[tid];u=(u&0x80000000u)?(u&0x7FFFFFFFu):~u;float d;memcpy(&d,&u,4);out[tid*K+col]=d;}
}
"""
# PARALLEL PER-RANK SCAN VARIANT (Lever 4 -> the real win). The per-byte-pass histogram is
# followed by a CUMULATIVE-SCAN + prefix-advance that the base/bsearch kernels run ENTIRELY in ``tid==0``:
# a serial loop over the R<=40 ranks, each doing its own up-to-256-bucket cumulative scan while the other 1023 threads idle at the barrier. CUDA-event A/B at the
# production shape (n=100k, K=583, R=38, f32, threads=1024, GTX 1050 Ti, interleaved-min, 2x-confirmed) measured this serial scan - NOT the n-read bandwidth - is
# the dominant cost: the kernel achieved only ~19-20 GB/s vs the card's ~96 GB/s effective read bandwidth (a single n-pass sum runs at 96.5 GB/s -> a 4-pass
# bandwidth floor is ~10ms, but the bsearch kernel takes ~46-49ms = ~4.7x above the floor). EARLY-TERMINATION (Lever 1) was probed and is
# DEAD: continuous f32 quantile edges need ~3-4 byte passes to resolve all R ranks (instrumented: all
# windows collapse to width<=1 only at pass 3/4 for uniform/normal/heavy), so no full n-read can be skipped.
#
# THIS variant parallelises that scan: thread ``r`` (r<R) owns rank ``r`` and runs its window's cumulative 256-scan + prefix advance IN PARALLEL with the other
# ranks (R parallel scans instead of one serial loop over R). Each rank reads its OWN window's histogram slice ``sh[w*256+..]`` and writes its OWN
# ``below[r]``/``prefix[r]`` - disjoint slots, no cross-rank dependency -> the result is IDENTICAL to the serial loop (verified maxdiff 0 across the full n x K x
# {uniform,normal,heavy,ties,all-equal} grid). The n-read + binary-search window-match (carried over from the bsearch variant) are UNCHANGED. MEASURED (CUDA-event
# A/B vs the bsearch kernel, interleaved-min >=9 reps, 2x-confirmed): uniform 48.6->22.1ms = 2.20x; normal 45.6->22.0ms = 2.07x; heavy 45.8->22.1ms = 2.07x;
# BIT-IDENTICAL (maxdiff 0). Kept as a SEPARATE kernel (bsearch/linear stay the exact fallbacks + dispatch alternatives); selected by the KTC variant sweep,
# default = whichever is measured faster per host (bsearch remains the fallback on any compile/launch failure of this variant).
#
# bench-attempt-rejected (2026-06-23): radix_select_f32 v4 - v3 IS AT ITS PRACTICAL FLOOR on the GTX 1050 Ti. Full CUDA-event decomposition at the production
# shape (n=100k, K=583, R=38, f32, threads=1024, interleaved-min >=11 reps, 2x-confirmed): pure 4-pass column read = 9.66ms @ 96.5 GB/s (== the card's
# read-bandwidth CEILING); + the per-row binary-search window-match (atomics stubbed out) = ~19ms (match adds ~9.3ms); + shared atomicAdd = the full v3 28.5ms
# (atomics add ~9.6ms). The atomic cost is INTRINSIC Pascal shared-atomic INSTRUCTION latency, NOT contention: single-pass A/B shows the worst-contention
# high-byte pass (Wl=1, all 1024 threads -> one 256-bucket histogram) = 10.8ms vs the well-spread byte=0 pass (Wl=31) = 9.4ms, i.e. contention is only ~1.4ms of
# the 9.6ms; the rest is paid even when atomics are fully spread.
# Levers tried, all BIT-IDENTICAL (maxdiff 0, uniform/normal/heavy/ties/all-equal) but NO production win:
#   L1 replicated/privatized sub-histograms (NREP=R/Wl copies, merge before scan): 0.97-1.00x - the per-
#      bucket merge + tid%rep dispatch eats the ~1.4ms contention saving; contention was never the bottleneck.
#   warp-aggregated atomics (emulated __match_any, Pascal has no HW match): 0.35-0.46x (O(32) shfl/row).
#   warp-aggregate FAST PATH (one add iff all active lanes agree on slot): real distros 0.88-0.92x (ballot/
#      shfl per row, agreement rare since digits spread); only all-equal wins (1.37x) - not a production shape.
#   Wl==1 special-case compare + [w0,wlast] range-cull: 0.99-1.10x (cull adds divergence; net flat).
#   per-thread 4/8-elem unroll + local same-slot combine: 0.65-0.69x (per-elem bsearch dominates, combine
#      rarely hits, register pressure). L2 occupancy is already MAXED (2 blocks/SM x 1024 = 2048 = the SM
#      thread cap; 38KB shared/block leaves 2 blocks/SM regardless). L3 (split n across blocks/column) only
#      helps K < ~SMs*blocks_per_SM (=12); production K>=50 already fills all 6 SMs -> N/A. EARLY-TERMINATION
#      was already proven DEAD (continuous edges need all 3-4 passes). VERDICT: the GPU radix-select branch is
#      optimized for this hardware; the three ~9.6ms components (read floor / match / shared-atomic latency)
#      are each architecturally irreducible on Pascal. Next real win would need a different card (faster shared
#      atomics / HW __match_any -> warp-aggregation flips positive) or a non-histogram select algorithm.
_RADIX_SELECT_F32_V3_SRC = r"""
#define MAXR 64
extern "C" __global__
void radix_select_f32_v3(const float* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R, float* __restrict__ out){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];
    __shared__ unsigned int prefix[MAXR];
    __shared__ unsigned long long below[MAXR];
    __shared__ unsigned int wpref[MAXR];
    __shared__ int rank2w[MAXR];
    __shared__ unsigned int wsort[MAXR];   // wpref sorted ascending (distinct active window prefixes)
    __shared__ int wsort2w[MAXR];          // sorted position -> ORIGINAL window index (into wpref / sh)
    __shared__ int W;
    if(tid<R){prefix[tid]=0u;below[tid]=0ULL;}
    __syncthreads();
    for(int byte=3;byte>=0;--byte){
        int shift=byte*8;
        unsigned int hmask=(byte==3)?0u:(0xFFFFFFFFu<<((byte+1)*8));
        if(tid==0){int w=0;for(int r=0;r<R;++r){unsigned int p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w]=p;rank2w[r]=w;w++;}else rank2w[r]=f;} W=w;
            for(int q=0;q<w;++q){wsort[q]=wpref[q];wsort2w[q]=q;}
            for(int a=1;a<w;++a){unsigned int kv=wsort[a];int kw=wsort2w[a];int b=a-1;
                while(b>=0&&wsort[b]>kv){wsort[b+1]=wsort[b];wsort2w[b+1]=wsort2w[b];--b;}
                wsort[b+1]=kv;wsort2w[b+1]=kw;}}
        __syncthreads();
        int Wl=W;
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        for(long long i=tid;i<n;i+=nt){
            float d=data[(long long)col*n+i];unsigned int u;memcpy(&u,&d,4);  // COLUMN-MAJOR: coalesced
            u=((u&0x7FFFFFFFu)>0x7F800000u)?0xFFFFFFFFu:((u&0x80000000u)?~u:(u|0x80000000u));
            unsigned int pm=u&hmask;
            int lo=0,hi=Wl;
            while(lo<hi){int mid=(lo+hi)>>1;if(wsort[mid]<pm)lo=mid+1;else hi=mid;}
            if(lo<Wl&&wsort[lo]==pm){int win=wsort2w[lo];
                int dig=(int)((u>>shift)&0xFFu);atomicAdd(&sh[win*256+dig],1u);}
        }
        __syncthreads();
        // PARALLEL per-rank cumulative scan + prefix advance: thread r owns rank r (disjoint below/prefix
        // slots, own window histogram slice) -> identical result to the serial tid==0 loop, R-way parallel.
        if(tid<R){int w=rank2w[tid];unsigned long long acc=below[tid];int chosen=0;long long want=ranks[tid];
            for(int b=0;b<256;++b){unsigned long long c=sh[w*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[tid]=acc;prefix[tid]=(prefix[tid]&hmask)|((unsigned int)chosen<<shift);}
        __syncthreads();
    }
    if(tid<R){unsigned int u=prefix[tid];u=(u&0x80000000u)?(u&0x7FFFFFFFu):~u;float d;memcpy(&d,&u,4);out[tid*K+col]=d;}
}
"""

_RADIX_SELECT_F32_V3_KERNEL = None  # module-level singleton (lazy-compiled; pickle-safe)
_RADIX_SELECT_F32_BSEARCH_KERNEL = None  # module-level singleton (lazy-compiled; pickle-safe)
_RADIX_SELECT_F64_KERNEL = None  # module-level singletons (lazy-compiled; never on an instance -> pickle-safe)
_RADIX_SELECT_F32_KERNEL = None
_RADIX_SELECT_THREADS = 512  # historical default + KTC fallback (see _gpu_resident_radix_ktc / Lever B)
_RADIX_SELECT_MAXR = 64  # must match MAXR in the kernel sources
# STATIC __shared__ footprint of the radix-select kernels, in bytes (the host shared-mem gate must subtract this from the device per-block limit before testing
# the DYNAMIC histogram ``shmem = R*256*4`` - otherwise dynamic+static can exceed the limit and cuLaunchKernel returns CUDA_ERROR_INVALID_VALUE). Worst case is
# the fused v2 kernel ``radix_select_interp_f64_v2``: prefix/below/wpref/wsort (4 x MAXR x 8B u64) + rank2w/wsort2w (2 x MAXR x 4B i32) + W (4B i32) + osv_sh
# (MAXR x 8B f64) = 2048+512+4+512 = 3076B at MAXR=64. Gating on this keeps every kernel the path may launch within budget in practice, at the current MAXR=64
# cap: v3 (candidate-compaction, tried first) declares 4 extra shared scalars (scount/cand_ok/have_cand/overflowed, 20B) v2 doesn't have (confirmed v3's real
# static-shared use is 3096B, not 3076B), but v3's own try/except falls back to v2 on any launch failure, so a future MAXR bump that made the 20B gap decisive
# would degrade to a slower kernel, never a wrong answer or crash. Bit-identical:
# gating only changes WHEN the radix path returns None (then the caller takes the cp.percentile fallback, same edges); a passing R still launches unchanged.
_RADIX_STATIC_SHARED_BYTES = 4 * _RADIX_SELECT_MAXR * 8 + 2 * _RADIX_SELECT_MAXR * 4 + 4 + _RADIX_SELECT_MAXR * 8 + 20
# Lever B: threads/block is now KTC-TUNED per host (radix_select_f32 was the biggest kernel, 512 under-utilised the card - 512->1024 = 1.20x at n=100k/K=583 on
# the GTX 1050 Ti). The sweep probe forces a specific count via this override (set/reset by _gpu_resident_radix_ktc._radix_edges_with_threads); the production
# launch reads it when set, else looks the tuned count up from the kernel_tuning_cache. Block size NEVER changes the order statistics (sum-reduction over the same
# values) -> edges/codes bit-identical.
_RADIX_THREADS_OVERRIDE: int | None = None  # int set by the KTC sweep probe; None -> use the per-host KTC lookup


def _select_factories():
    """The factory module of this file's kernels (imported on first use: it imports the sources from here)."""
    from . import _gpu_resident_select_factories

    return _gpu_resident_select_factories


def _resolve_radix_threads(n: int) -> int:
    """Threads/block for the radix-select launch: the sweep override when one is active (during the KTC
    timing probe), else the per-host tuned count from the kernel_tuning_cache (falls back to 512)."""
    if _RADIX_THREADS_OVERRIDE is not None:
        return int(_RADIX_THREADS_OVERRIDE)
    try:
        from ._gpu_resident_radix_ktc import radix_select_threads
        return int(radix_select_threads(int(n)))
    except Exception:
        log_throttle(logging.getLogger(__name__), "gpu_select.threads_ktc", logging.WARNING, "radix-select threads KTC lookup failed; using fixed default %d threads/block" % _RADIX_SELECT_THREADS, exc_info=True)
        return _RADIX_SELECT_THREADS


# COALESCED TILED TRANSPOSE (nsys-driven Lever A). The radix-select kernel reads its input COLUMN-MAJOR (data[col*n+i], coalesced over the dominant n-loop - see
# _radix_select_interior_edges), so the (n,K) row-major candidate buffer was transposed to (K,n) C-order via cp.ascontiguousarray(cand.T). nsys (isolated KTC, F2
# 100k, one fit): that transpose-copy = cupy_copy__float32_float32 28 calls / 1889ms = 99% of ALL f32->f32 copy time and ~18% of the whole fit's GPU kernel time -
# and it ran at only ~3.5GB/s because cupy's generic strided-copy for a transposed view is uncoalesced on BOTH read+write. This shared-memory TILED transpose
# (32x32 tiles, +1 pad column to kill the shared bank conflict on the transposed write) reads the (n,K) buffer coalesced and writes the (K,n) buffer coalesced.
# MEASURED at the production size (n=100k, K=583, 233MB): cp.ascontiguousarray(x.T) 42.6ms -> this kernel 6.2ms = 6.9x, BIT-IDENTICAL (maxdiff 0). It MOVES the
# same bytes into the same (K,n) C-order layout the radix kernel already consumes -> the order statistics, edges, and codes are byte-for-byte unchanged. Falls
# back to cp.ascontiguousarray(cand.T) on any kernel failure (compile/launch) - bit-identical either way.
_TRANSPOSE_F32_SRC = r"""
extern "C" __global__
void transpose_f32(const float* __restrict__ in, float* __restrict__ out,
                   const long long n, const int K) {
    __shared__ float tile[32][33];               // +1 pad column: no shared-bank conflict on the write
    const int tiles_k = (K + 31) / 32;
    const int bx = (int)(blockIdx.x % tiles_k);
    const long long by = blockIdx.x / tiles_k;
    // 32 x 8 threads per block, four rows of the 32 x 32 tile per thread (the NVIDIA transpose layout): more loads in flight per thread and a quarter of the thread bookkeeping
    // (GTX 1050 Ti, 100000 x 500 float32: 63.9 -> 91.2 GB/s, 1.34 to 1.46x on four shapes)
    for (int j = 0; j < 32; j += 8) {
        const long long row = by * 32 + threadIdx.y + j;
        const int col = bx * 32 + threadIdx.x;
        if (row < n && col < K) tile[threadIdx.y + j][threadIdx.x] = in[row * (long long)K + col];
    }
    __syncthreads();
    for (int j = 0; j < 32; j += 8) {
        const int orow = bx * 32 + threadIdx.y + j;
        const long long ocol = by * 32 + threadIdx.x;
        if (orow < K && ocol < n) out[(long long)orow * n + ocol] = tile[threadIdx.x][threadIdx.y + j];
    }
}
"""
_TRANSPOSE_F32_KERNEL = None  # module-level singleton (lazy-compiled; pickle-safe)

_MAX_GRID_X_BLOCKS = 2**31 - 1


def tiled_transpose_blocks(n: int, K: int) -> int:
    """1-D grid size for the tiled transpose kernels: one block per 32x32 tile, tiles linearised on gridDim.x.

    A 2-D grid put ``n / 32`` tiles on gridDim.y, which is capped at 65535 and so failed to launch above 2,097,120 rows.
    """
    blocks = ((int(n) + 31) // 32) * ((int(K) + 31) // 32)
    if blocks > _MAX_GRID_X_BLOCKS:
        raise ValueError(f"tiled transpose of {n}x{K} needs {blocks} blocks (> {_MAX_GRID_X_BLOCKS})")
    return blocks

# f64 twin (nsys-driven): the F2 1M trace's single LONGEST GPU op was a 1.69s cupy_copy__float64_float64 - the (200k, 527) float64 conditional-gate candidate
# matrix hitting the cp.ascontiguousarray(cand.T) fallback below at ~0.5 GB/s (uncoalesced on both sides). Same 32x33 padded tile as the f32 kernel; bit-identical
# bytes, ~2 orders of magnitude faster on that shape.
_TRANSPOSE_F64_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: the float64 member of a dtype-specific family (the float32 kernels are the *_f32 ones); the dispatcher picks the family from the dtype of the launched buffer (test_kernel_type_follows_the_launched_buffer) and mlframe.feature_selection._benchmarks.kernel_arg_dtype_audit saw no launch with a mismatching dtype in a full fit at float32 and at double crit dtype.
extern "C" __global__
void transpose_f64(const double* __restrict__ in, double* __restrict__ out,
                   const long long n, const int K) {
    __shared__ double tile[32][33];
    const int tiles_k = (K + 31) / 32;
    const int bx = (int)(blockIdx.x % tiles_k);
    const long long by = blockIdx.x / tiles_k;
    // 32 x 8 threads per block, four rows of the 32 x 32 tile per thread (the NVIDIA transpose layout): more loads in flight per thread and a quarter of the thread bookkeeping
    // (GTX 1050 Ti, 100000 x 500 float32: 63.9 -> 91.2 GB/s, 1.34 to 1.46x on four shapes)
    for (int j = 0; j < 32; j += 8) {
        const long long row = by * 32 + threadIdx.y + j;
        const int col = bx * 32 + threadIdx.x;
        if (row < n && col < K) tile[threadIdx.y + j][threadIdx.x] = in[row * (long long)K + col];
    }
    __syncthreads();
    for (int j = 0; j < 32; j += 8) {
        const int orow = bx * 32 + threadIdx.y + j;
        const long long ocol = by * 32 + threadIdx.x;
        if (orow < K && ocol < n) out[(long long)orow * n + ocol] = tile[threadIdx.x][threadIdx.y + j];
    }
}
"""
_TRANSPOSE_F64_KERNEL = None


def _get_transpose_f32_kernel():
    """Lazy-compiled (pickle-safe, module-level singleton) f32 tiled-transpose ``RawKernel``."""
    global _TRANSPOSE_F32_KERNEL
    if _TRANSPOSE_F32_KERNEL is None:
        import cupy as cp
        _TRANSPOSE_F32_KERNEL = _select_factories().kernel_transpose_f32(cp)
    return _TRANSPOSE_F32_KERNEL


def _get_transpose_f64_kernel():
    """Lazy-compiled (pickle-safe, module-level singleton) f64 tiled-transpose ``RawKernel``."""
    global _TRANSPOSE_F64_KERNEL
    if _TRANSPOSE_F64_KERNEL is None:
        import cupy as cp
        _TRANSPOSE_F64_KERNEL = _select_factories().kernel_transpose_f64(cp)
    return _TRANSPOSE_F64_KERNEL


def _raise_if_pool_too_small(cp, nbytes: int) -> None:
    """Raise cupy's ``OutOfMemoryError`` at once when the current pool's limit leaves less than ``nbytes`` above what is in use: the allocation cannot succeed even after the pool frees its cached blocks, and trying it
    costs two failed mallocs (the pool flushes its cache and retries) and a logged traceback. The callers already turn this error into their column-block path.
    """
    from ._device_sort_safe import _current_pool
    if getattr(cp, "cuda", None) is None:  # a numpy stand-in for cupy (tests)
        return

    pool = _current_pool(cp)
    if pool is None:
        return
    limit = int(pool.get_limit())
    if limit > 0 and limit - int(pool.used_bytes()) < nbytes:
        raise cp.cuda.memory.OutOfMemoryError(nbytes, int(pool.used_bytes()))


def _transpose_to_cm(cand_gpu):
    """Return a (K, n) C-contiguous (== column-major over the original (n,K)) copy of the row-major f32 ``cand_gpu`` via the coalesced tiled-transpose kernel (6.9x
    faster than cp.ascontiguousarray(cand.T) at the production size; bit-identical bytes). Used ONLY for f32 C-contiguous input; falls back to
    cp.ascontiguousarray(cand.T) for any other dtype/layout or on any kernel failure (bit-identical)."""
    import cupy as cp

    n, K = cand_gpu.shape
    if (K == 1 or n == 1) and cand_gpu.flags.c_contiguous:
        # one column (or one row): the (K, n) C-order buffer has exactly the bytes of the (n, K) one, so the transpose is a view, not a copy
        return cand_gpu.reshape(K, n)
    _raise_if_pool_too_small(cp, int(cand_gpu.nbytes))
    if cand_gpu.dtype == cp.float32 and cand_gpu.flags.c_contiguous:
        _ker, _dt = _get_transpose_f32_kernel(), cp.float32
    elif cand_gpu.dtype == cp.float64 and cand_gpu.flags.c_contiguous:  # Intentional float64: dtype dispatch selects the f64 kernel, no cast
        _ker, _dt = _get_transpose_f64_kernel(), cp.float64  # Intentional float64: f64 twin dispatched by input dtype (no forced cast); kills the 0.5 GB/s .T-copy fallback
    else:
        return cp.ascontiguousarray(cand_gpu.T)
    try:
        out = cp.empty((K, n), dtype=_dt)
        _ker((tiled_transpose_blocks(n, K),), (32, 8), (cand_gpu, out, np.int64(n), np.int32(K)))  # launch-ok: a 32x8 block over a 32x32 shared-memory transpose tile: the tile is the algorithm (32x33 padded shared array, one warp per tile row)
        return out
    except Exception:
        log_throttle(logging.getLogger(__name__), "gpu_select.transpose", logging.WARNING, "tiled transpose kernel failed for %dx%d %s; cp.ascontiguousarray(.T) fallback" % (n, K, cand_gpu.dtype), exc_info=True)
        return cp.ascontiguousarray(cand_gpu.T)


def upload_to_cm(cp: Any, host_block: np.ndarray, *, chunk_bytes: int = 64 << 20) -> Any:
    """The ``(K, n)`` C-order device copy of the host ``(n, K)`` block, uploaded in row chunks that are each transposed on the device (:func:`_transpose_to_cm`) into their slice of the output.

    Uploading the whole block and transposing it holds two full copies on the device; this holds the output and one chunk (with its transpose). A 240 MB resample block (100000 rows x 600 columns)
    did not fit a stage's 597 MB pool the two-copy way and its scorers fell back to the host. The bytes equal ``_transpose_to_cm(cp.asarray(host_block))``."""
    a = np.ascontiguousarray(host_block)
    n, k = a.shape
    rows = max(1, int(chunk_bytes) // max(1, k * a.itemsize))
    if rows >= n:
        return _transpose_to_cm(cp.asarray(a))
    out = cp.empty((k, n), dtype=a.dtype)
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        part = _transpose_to_cm(cp.asarray(a[r0:r1]))
        out[:, r0:r1] = part
        del part
    return out


def _transpose_cm_to_rm(cm_gpu):
    """Inverse of ``_transpose_to_cm``: return an (n, K) row-major C-contiguous copy of the (K, n) C-order ``cm_gpu`` via the coalesced tiled-transpose kernel (the
    kernel transposes any (R, C) C-order input to (C, R) C-order - here R=K, C=n). f32 only; falls back to ``cp.ascontiguousarray(cm_gpu.T)`` (bit-identical) for
    non-f32 / any kernel failure. Used to bring the column-major fe_materialise result back to the (n, K) layout the downstream binning + float D2H expect."""
    import cupy as cp

    Kr, nc = cm_gpu.shape  # (K, n)
    if (Kr == 1 or nc == 1) and cm_gpu.flags.c_contiguous:
        return cm_gpu.reshape(nc, Kr)  # a single row/column: same bytes, a view
    if cm_gpu.dtype != cp.float32 or not cm_gpu.flags.c_contiguous:
        return cp.ascontiguousarray(cm_gpu.T)
    try:
        out = cp.empty((nc, Kr), dtype=cp.float32)  # (n, K)
        _get_transpose_f32_kernel()((tiled_transpose_blocks(Kr, nc),), (32, 8), (cm_gpu, out, np.int64(Kr), np.int32(nc)))  # launch-ok: a 32x8 block over a 32x32 shared-memory transpose tile: the tile is the algorithm (32x33 padded shared array, one warp per tile row)
        return out
    except Exception:
        log_throttle(logging.getLogger(__name__), "gpu_select.transpose_cm_rm", logging.WARNING, "tiled cm->rm transpose kernel failed for %dx%d; cp.ascontiguousarray(.T) fallback" % (Kr, nc), exc_info=True)
        return cp.ascontiguousarray(cm_gpu.T)


# COALESCED TILED TRANSPOSE for the int8/int16 DISC CODES (nsys-driven int8-copy lever). The resident-codes noise gate's column-major hist kernel needs the (n,K)
# int codes as a (K,n) C-order buffer and built it with ``cp.ascontiguousarray(d_disc.T)`` - exactly the uncoalesced strided-copy pattern the f32 transpose above
# replaced. nsys (isolated KTC, F2 100k, one fit) charged that int8 transpose-copy as cupy_copy__int8_int8 = 46 calls / 1776ms = 29.5% of ALL GPU-kernel time, run
# at only ~3-4 GB/s (cupy's generic strided copy is uncoalesced on both read+write for a transposed view). This shared-memory TILED transpose (32x32 tiles, +1 pad
# column to kill the shared-bank conflict on the transposed write) reads the (n,K) buffer coalesced and writes the (K,n) buffer coalesced - BIT-IDENTICAL bytes
# (same values, same (K,n) C-order layout the hist kernel already consumes -> counts byte-for-byte unchanged). Falls back to cp.ascontiguousarray(disc.T) on any
# failure. The char body is dtype-agnostic for any 1-byte code (int8); a separate int16 kernel covers nbins>128 (the gate accepts itemsize<=2 narrow codes).
_TRANSPOSE_I8_SRC = r"""
extern "C" __global__
void transpose_i8(const signed char* __restrict__ in, signed char* __restrict__ out,
                  const long long n, const int K) {
    __shared__ signed char tile[32][33];           // +1 pad column: no shared-bank conflict on the write
    const int tiles_k = (K + 31) / 32;
    const int bx = (int)(blockIdx.x % tiles_k);
    const long long by = blockIdx.x / tiles_k;
    // 32 x 8 threads per block, four rows of the 32 x 32 tile per thread (the NVIDIA transpose layout): more loads in flight per thread and a quarter of the thread bookkeeping
    // (GTX 1050 Ti, 100000 x 500 float32: 63.9 -> 91.2 GB/s, 1.34 to 1.46x on four shapes)
    for (int j = 0; j < 32; j += 8) {
        const long long row = by * 32 + threadIdx.y + j;
        const int col = bx * 32 + threadIdx.x;
        if (row < n && col < K) tile[threadIdx.y + j][threadIdx.x] = in[row * (long long)K + col];
    }
    __syncthreads();
    for (int j = 0; j < 32; j += 8) {
        const int orow = bx * 32 + threadIdx.y + j;
        const long long ocol = by * 32 + threadIdx.x;
        if (orow < K && ocol < n) out[(long long)orow * n + ocol] = tile[threadIdx.x][threadIdx.y + j];
    }
}
"""
_TRANSPOSE_I16_SRC = _TRANSPOSE_I8_SRC.replace("signed char", "short").replace("transpose_i8", "transpose_i16")
_TRANSPOSE_I8_KERNEL = None  # module-level singletons (lazy-compiled; pickle-safe)
_TRANSPOSE_I16_KERNEL = None


def _get_transpose_int_kernel(itemsize: int):
    """Lazy-compiled (pickle-safe, module-level singleton) int-codes tiled-transpose ``RawKernel``: the int8 body
    for ``itemsize==1``, the int16 twin (same tile logic, ``short`` instead of ``signed char``) otherwise."""
    global _TRANSPOSE_I8_KERNEL, _TRANSPOSE_I16_KERNEL
    import cupy as cp
    if itemsize == 1:
        if _TRANSPOSE_I8_KERNEL is None:
            _TRANSPOSE_I8_KERNEL = _select_factories().kernel_transpose_i8(cp)
        return _TRANSPOSE_I8_KERNEL
    if _TRANSPOSE_I16_KERNEL is None:
        _TRANSPOSE_I16_KERNEL = _select_factories().kernel_transpose_i16(cp)
    return _TRANSPOSE_I16_KERNEL


def transpose_codes_to_cm(disc_gpu: Any) -> Any:
    """Return a (K, n) C-contiguous (== column-major over the original (n,K)) copy of the row-major narrow int ``disc_gpu`` (int8 / int16 bin codes) via the coalesced
    tiled-transpose kernel - the int analogue of ``_transpose_to_cm``, replacing ``cp.ascontiguousarray(disc.T)`` (uncoalesced) for the resident noise-gate's
    column-major hist load. BIT-IDENTICAL bytes. Falls back to ``cp.ascontiguousarray(disc.T)`` for any non-1/2-byte int / non-C-contiguous input or on any kernel
    failure (bit-identical either way)."""
    import cupy as cp

    n, K = disc_gpu.shape
    itemsize = disc_gpu.dtype.itemsize
    if itemsize not in (1, 2) or not disc_gpu.flags.c_contiguous:
        return cp.ascontiguousarray(disc_gpu.T)
    try:
        out = cp.empty((K, n), dtype=disc_gpu.dtype)
        _get_transpose_int_kernel(itemsize)((tiled_transpose_blocks(n, K),), (32, 8), (disc_gpu, out, np.int64(n), np.int32(K)))  # launch-ok: a 32x8 block over a 32x32 shared-memory transpose tile: the tile is the algorithm (32x33 padded shared array, one warp per tile row)
        return out
    except Exception:
        log_throttle(logging.getLogger(__name__), "gpu_select.transpose_codes", logging.WARNING, "tiled int-codes transpose kernel failed for %dx%d; cp.ascontiguousarray(.T) fallback" % (n, K), exc_info=True)
        return cp.ascontiguousarray(disc_gpu.T)


def _get_radix_select_kernel(is_f32: bool):
    """Lazy-compiled (pickle-safe, module-level singleton) base linear-scan radix-select ``RawKernel`` - f32 or
    f64 per ``is_f32`` - the ultimate fallback below the ``bsearch``/``v3`` f32 variants."""
    global _RADIX_SELECT_F64_KERNEL, _RADIX_SELECT_F32_KERNEL
    import cupy as cp
    if is_f32:
        if _RADIX_SELECT_F32_KERNEL is None:
            _RADIX_SELECT_F32_KERNEL = _select_factories().kernel_radix_f32(cp)
        return _RADIX_SELECT_F32_KERNEL
    if _RADIX_SELECT_F64_KERNEL is None:
        _RADIX_SELECT_F64_KERNEL = _select_factories().kernel_radix_f64(cp)
    return _RADIX_SELECT_F64_KERNEL


# FUSED select+interp for the f64 path (launch-reduction): the radix order-statistic select and the cupy-'linear' interpolation were two kernels (osv written to
# global, then radix_interp read it back). This combined kernel keeps the R order statistics in shared memory and emits the (ne, K) interior edges DIRECTLY - one
# launch, no osv global, no second launch. The radix body is byte-for-byte the f64 select; the tail reproduces _RADIX_INTERP_SRC exactly (same f64 formula) ->
# BIT-IDENTICAL edges. Used only by the f64 _radix_select_interior_edges path; the f32 variants + the cp.percentile fallback keep the two-kernel route.
_RADIX_SELECT_INTERP_F64_SRC = r"""
#define MAXR 64
// dtype-ok: Intentional float64, reviewed 2026-11-05: the float64 member of a dtype-specific family (the float32 kernels are the *_f32 ones); the dispatcher picks the family from the dtype of the launched buffer (test_kernel_type_follows_the_launched_buffer) and mlframe.feature_selection._benchmarks.kernel_arg_dtype_audit saw no launch with a mismatching dtype in a full fit at float32 and at double crit dtype.
extern "C" __global__
void radix_select_interp_f64(const double* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R,
                      const long long* __restrict__ bi, const long long* __restrict__ ai,
                      const double* __restrict__ w, const int ne, double* __restrict__ edges){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];
    __shared__ unsigned long long prefix[MAXR];
    __shared__ unsigned long long below[MAXR];
    __shared__ unsigned long long wpref[MAXR];
    __shared__ int rank2w[MAXR];
    __shared__ int W;
    __shared__ double osv_sh[MAXR];
    if(tid<R){prefix[tid]=0ULL;below[tid]=0ULL;}
    __syncthreads();
    for(int byte=7;byte>=0;--byte){
        int shift=byte*8;
        unsigned long long hmask=(byte==7)?0ULL:(0xFFFFFFFFFFFFFFFFULL<<((byte+1)*8));
        if(tid==0){int w_=0;for(int r=0;r<R;++r){unsigned long long p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w_;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w_]=p;rank2w[r]=w_;w_++;}else rank2w[r]=f;} W=w_;}
        __syncthreads();
        int Wl=W;
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        for(long long i=tid;i<n;i+=nt){
            double d=data[(long long)col*n+i];unsigned long long u;memcpy(&u,&d,8);
            u=((u&0x7FFFFFFFFFFFFFFFULL)>0x7FF0000000000000ULL)?0xFFFFFFFFFFFFFFFFULL:((u&0x8000000000000000ULL)?~u:(u|0x8000000000000000ULL));
            unsigned long long pm=u&hmask;int win=-1;
            for(int q=0;q<Wl;++q)if(wpref[q]==pm){win=q;break;}
            if(win>=0){int dig=(int)((u>>shift)&0xFFULL);atomicAdd(&sh[win*256+dig],1u);}
        }
        __syncthreads();
        if(tid==0){for(int r=0;r<R;++r){int w2=rank2w[r];unsigned long long acc=below[r];int chosen=0;long long want=ranks[r];
            for(int b=0;b<256;++b){unsigned long long c=sh[w2*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[r]=acc;prefix[r]=(prefix[r]&hmask)|((unsigned long long)chosen<<shift);}}
        __syncthreads();
    }
    if(tid<R){unsigned long long u=prefix[tid];u=(u&0x8000000000000000ULL)?(u&0x7FFFFFFFFFFFFFFFULL):~u;
        double d;memcpy(&d,&u,8);osv_sh[tid]=d;}
    __syncthreads();
    for(int e=tid;e<ne;e+=nt){
        double ab=osv_sh[bi[e]], aa=osv_sh[ai[e]], ww=w[e]; double diff=aa-ab;
        edges[(long long)e*K+col] = ww<0.5 ? (ab+diff*ww) : (aa-diff*(1.0-ww));
    }
}
"""
_RADIX_SELECT_INTERP_F64_KERNEL = None


# V2 FUSED select+interp f64 (nvprof-driven). The original radix_select_interp_f64 still runs the per-pass window dedup AND the per-rank cumulative scan SERIALLY
# in tid==0 while the other 1023 threads idle (8 byte-passes x R ranks x up-to-256 bins each in one thread). This v2 ports the two parallelisations the f32 ``v3``
# kernel already proved bit-identical: (a) the data-loop window match becomes a BINARY SEARCH over the sorted active-window prefixes (was a divergent linear
# scan), and (b) the per-rank cumulative-scan + prefix advance runs PARALLEL - thread r owns rank r (disjoint below/prefix slots, own histogram slice) - identical
# result to the serial tid==0 loop. radix_select_interp_f64 was the #1 GPU kernel (33% of GPU time); it is on the critical path (each resident twin syncs to read
# edges). The radix body is byte-for-byte the original select (same f64 bit-flip, same histogram, same chosen-digit rule) and the interp tail is identical ->
# BIT-IDENTICAL interior edges. Original kept as the automatic fallback on any compile/launch failure.
_RADIX_SELECT_INTERP_F64_V2_SRC = r"""
#define MAXR 64
// dtype-ok: Intentional float64, reviewed 2026-11-05: the float64 member of a dtype-specific family (the float32 kernels are the *_f32 ones); the dispatcher picks the family from the dtype of the launched buffer (test_kernel_type_follows_the_launched_buffer) and mlframe.feature_selection._benchmarks.kernel_arg_dtype_audit saw no launch with a mismatching dtype in a full fit at float32 and at double crit dtype.
extern "C" __global__
void radix_select_interp_f64_v2(const double* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R,
                      const long long* __restrict__ bi, const long long* __restrict__ ai,
                      const double* __restrict__ w, const int ne, double* __restrict__ edges){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];
    __shared__ unsigned long long prefix[MAXR];
    __shared__ unsigned long long below[MAXR];
    __shared__ unsigned long long wpref[MAXR];
    __shared__ int rank2w[MAXR];
    __shared__ unsigned long long wsort[MAXR];   // wpref sorted ascending (distinct active window prefixes)
    __shared__ int wsort2w[MAXR];                // sorted position -> ORIGINAL window index (into wpref / sh)
    __shared__ int W;
    __shared__ double osv_sh[MAXR];
    if(tid<R){prefix[tid]=0ULL;below[tid]=0ULL;}
    __syncthreads();
    for(int byte=7;byte>=0;--byte){
        int shift=byte*8;
        unsigned long long hmask=(byte==7)?0ULL:(0xFFFFFFFFFFFFFFFFULL<<((byte+1)*8));
        if(tid==0){int w_=0;for(int r=0;r<R;++r){unsigned long long p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w_;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w_]=p;rank2w[r]=w_;w_++;}else rank2w[r]=f;} W=w_;
            for(int q=0;q<w_;++q){wsort[q]=wpref[q];wsort2w[q]=q;}
            for(int a=1;a<w_;++a){unsigned long long kv=wsort[a];int kw=wsort2w[a];int b=a-1;
                while(b>=0&&wsort[b]>kv){wsort[b+1]=wsort[b];wsort2w[b+1]=wsort2w[b];--b;}
                wsort[b+1]=kv;wsort2w[b+1]=kw;}}
        __syncthreads();
        int Wl=W;
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        for(long long i=tid;i<n;i+=nt){
            double d=data[(long long)col*n+i];unsigned long long u;memcpy(&u,&d,8);
            u=((u&0x7FFFFFFFFFFFFFFFULL)>0x7FF0000000000000ULL)?0xFFFFFFFFFFFFFFFFULL:((u&0x8000000000000000ULL)?~u:(u|0x8000000000000000ULL));
            unsigned long long pm=u&hmask;
            int lo=0,hi=Wl;
            while(lo<hi){int mid=(lo+hi)>>1;if(wsort[mid]<pm)lo=mid+1;else hi=mid;}
            if(lo<Wl&&wsort[lo]==pm){int win=wsort2w[lo];
                int dig=(int)((u>>shift)&0xFFULL);atomicAdd(&sh[win*256+dig],1u);}
        }
        __syncthreads();
        // PARALLEL per-rank cumulative scan + prefix advance (identical result to the serial tid==0 loop).
        if(tid<R){int w2=rank2w[tid];unsigned long long acc=below[tid];int chosen=0;long long want=ranks[tid];
            for(int b=0;b<256;++b){unsigned long long c=sh[w2*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[tid]=acc;prefix[tid]=(prefix[tid]&hmask)|((unsigned long long)chosen<<shift);}
        __syncthreads();
    }
    if(tid<R){unsigned long long u=prefix[tid];u=(u&0x8000000000000000ULL)?(u&0x7FFFFFFFFFFFFFFFULL):~u;
        double d;memcpy(&d,&u,8);osv_sh[tid]=d;}
    __syncthreads();
    for(int e=tid;e<ne;e+=nt){
        double ab=osv_sh[bi[e]], aa=osv_sh[ai[e]], ww=w[e]; double diff=aa-ab;
        edges[(long long)e*K+col] = ww<0.5 ? (ab+diff*ww) : (aa-diff*(1.0-ww));
    }
}
"""
_RADIX_SELECT_INTERP_F64_V2_KERNEL = None


# V3 FUSED select+interp f64 with CANDIDATE COMPACTION (ncu-driven). ncu (--set full, cc 8.9, 99401x617/R=40) showed v2 DRAM-bound at 93.3% memory throughput: 8
# byte-passes each re-read the FULL column (8x traffic). But after bytes 7-6 resolve the top 16 bits, only elements matching an active 16-bit window prefix can
# still influence any rank - typically a few % of n. v3 fuses a compaction into the byte-5 full scan: every window-matching element's monotonic u64 key is
# appended to a per-column candidate buffer, and bytes 4..0 scan ONLY that buffer (candidate sets only shrink as prefixes refine).
# Traffic: 3 full passes + ~5 tiny ones vs 8 full. Histogram counts are order-independent sums over the
# same element sets -> BIT-IDENTICAL chosen digits, order statistics, and interp edges. Overflow guard:
# if a column's candidates exceed ``cap`` (heavy ties concentrating mass in one window), the shared flag drops to 0 and the remaining passes revert to full
# scans - still exact. v2 stays the automatic fallback on compile/launch/alloc failure and via MLFRAME_RADIX_F64_V3=0.
_RADIX_SELECT_INTERP_F64_V3_SRC = r"""
#define MAXR 64
// dtype-ok: Intentional float64, reviewed 2026-11-05: the float64 member of a dtype-specific family (the float32 kernels are the *_f32 ones); the dispatcher picks the family from the dtype of the launched buffer (test_kernel_type_follows_the_launched_buffer) and mlframe.feature_selection._benchmarks.kernel_arg_dtype_audit saw no launch with a mismatching dtype in a full fit at float32 and at double crit dtype.
extern "C" __global__
void radix_select_interp_f64_v3(const double* __restrict__ data, const long long n, const int K,
                      const long long* __restrict__ ranks, const int R,
                      const long long* __restrict__ bi, const long long* __restrict__ ai,
                      const double* __restrict__ w, const int ne,
                      unsigned long long* __restrict__ cand, const long long cap,
                      double* __restrict__ edges){
    int col=blockIdx.x, tid=threadIdx.x, nt=blockDim.x;
    extern __shared__ unsigned int sh[];
    __shared__ unsigned long long prefix[MAXR];
    __shared__ unsigned long long below[MAXR];
    __shared__ unsigned long long wpref[MAXR];
    __shared__ int rank2w[MAXR];
    __shared__ unsigned long long wsort[MAXR];
    __shared__ int wsort2w[MAXR];
    __shared__ int W;
    __shared__ double osv_sh[MAXR];
    __shared__ unsigned long long scount;
    __shared__ int cand_ok;      // compaction still allowed (no permanent overflow)
    __shared__ int have_cand;    // candidate buffer valid for the NEXT passes
    __shared__ int overflowed;   // this pass's compaction attempt overflowed
    if(tid<R){prefix[tid]=0ULL;below[tid]=0ULL;}
    if(tid==0){scount=0ULL;cand_ok=(cap>0)?1:0;have_cand=0;overflowed=0;}
    __syncthreads();
    for(int byte=7;byte>=0;--byte){
        int shift=byte*8;
        unsigned long long hmask=(byte==7)?0ULL:(0xFFFFFFFFFFFFFFFFULL<<((byte+1)*8));
        if(tid==0){int w_=0;for(int r=0;r<R;++r){unsigned long long p=prefix[r]&hmask;int f=-1;
            for(int q=0;q<w_;++q)if(wpref[q]==p){f=q;break;} if(f<0){wpref[w_]=p;rank2w[r]=w_;w_++;}else rank2w[r]=f;} W=w_;
            for(int q=0;q<w_;++q){wsort[q]=wpref[q];wsort2w[q]=q;}
            for(int a=1;a<w_;++a){unsigned long long kv=wsort[a];int kw=wsort2w[a];int b=a-1;
                while(b>=0&&wsort[b]>kv){wsort[b+1]=wsort[b];wsort2w[b+1]=wsort2w[b];--b;}
                wsort[b+1]=kv;wsort2w[b+1]=kw;}}
        __syncthreads();
        int Wl=W;
        int full=!have_cand;
        // bench-attempt-rejected: cascading byte-6-then-byte-5 compaction measured 23.0ms vs 19.7ms here -
        // 8-bit key prefixes of real-valued columns concentrate in 1-2 exponent buckets, so the byte-6
        // attempt overflows ``cap`` almost always and its atomics/writes are pure waste. Byte-5 (16-bit
        // prefix) is the first selective-enough level.
        int compact=full&&cand_ok&&(byte==5);
        if(tid==0&&compact){scount=0ULL;overflowed=0;}
        for(int s=tid;s<Wl*256;s+=nt)sh[s]=0u;
        __syncthreads();
        if(full){
            for(long long i=tid;i<n;i+=nt){
                double d=data[(long long)col*n+i];unsigned long long u;memcpy(&u,&d,8);
                u=((u&0x7FFFFFFFFFFFFFFFULL)>0x7FF0000000000000ULL)?0xFFFFFFFFFFFFFFFFULL:((u&0x8000000000000000ULL)?~u:(u|0x8000000000000000ULL));
                unsigned long long pm=u&hmask;
                int lo=0,hi=Wl;
                while(lo<hi){int mid=(lo+hi)>>1;if(wsort[mid]<pm)lo=mid+1;else hi=mid;}
                if(lo<Wl&&wsort[lo]==pm){int win=wsort2w[lo];
                    int dig=(int)((u>>shift)&0xFFULL);atomicAdd(&sh[win*256+dig],1u);
                    if(compact){unsigned long long slot=atomicAdd(&scount,1ULL);
                        if(slot<(unsigned long long)cap)cand[(long long)col*cap+(long long)slot]=u;
                        else overflowed=1;}}
            }
        } else {
            long long m=(long long)scount; if(m>cap)m=cap;
            for(long long i=tid;i<m;i+=nt){
                unsigned long long u=cand[(long long)col*cap+i];
                unsigned long long pm=u&hmask;
                int lo=0,hi=Wl;
                while(lo<hi){int mid=(lo+hi)>>1;if(wsort[mid]<pm)lo=mid+1;else hi=mid;}
                if(lo<Wl&&wsort[lo]==pm){int win=wsort2w[lo];
                    int dig=(int)((u>>shift)&0xFFULL);atomicAdd(&sh[win*256+dig],1u);}
            }
        }
        __syncthreads();
        if(tid==0&&compact){if(!overflowed)have_cand=1;if(byte==5)cand_ok=0;}
        if(tid<R){int w2=rank2w[tid];unsigned long long acc=below[tid];int chosen=0;long long want=ranks[tid];
            for(int b=0;b<256;++b){unsigned long long c=sh[w2*256+b];if(acc+c>(unsigned long long)want){chosen=b;break;}acc+=c;}
            below[tid]=acc;prefix[tid]=(prefix[tid]&hmask)|((unsigned long long)chosen<<shift);}
        __syncthreads();
    }
    if(tid<R){unsigned long long u=prefix[tid];u=(u&0x8000000000000000ULL)?(u&0x7FFFFFFFFFFFFFFFULL):~u;
        double d;memcpy(&d,&u,8);osv_sh[tid]=d;}
    __syncthreads();
    for(int e=tid;e<ne;e+=nt){
        double ab=osv_sh[bi[e]], aa=osv_sh[ai[e]], ww=w[e]; double diff=aa-ab;
        edges[(long long)e*K+col] = ww<0.5 ? (ab+diff*ww) : (aa-diff*(1.0-ww));
    }
}
"""
_RADIX_SELECT_INTERP_F64_V3_KERNEL = None


def _get_radix_select_interp_f64_v3_kernel():
    """The candidate-compaction v3 fused f64 select+interp kernel (or None when disabled / compile failure).
    Bit-identical edges to v2/v1; needs the extra (K, cap) u64 candidate scratch buffer at launch."""
    global _RADIX_SELECT_INTERP_F64_V3_KERNEL
    import cupy as cp
    if os.environ.get("MLFRAME_RADIX_F64_V3", "1").strip().lower() not in ("1", "true", "on", "yes"):
        return None
    if _RADIX_SELECT_INTERP_F64_V3_KERNEL is None:
        try:
            _RADIX_SELECT_INTERP_F64_V3_KERNEL = _select_factories().kernel_interp_f64_v3(cp)
        except Exception:
            import logging
            log_throttle(logging.getLogger(__name__), "gpu_select.f64_v3_compile", logging.WARNING,
                                "f64 v3 compaction kernel compile failed; v2", exc_info=True)
            _RADIX_SELECT_INTERP_F64_V3_KERNEL = False
    return _RADIX_SELECT_INTERP_F64_V3_KERNEL or None


def _get_radix_select_interp_f64_kernel():
    """The fused f64 select+interp kernel. Returns the parallel-per-rank-scan + binary-search v2 (the measured
    win) when it compiles, else the original serial-tid0 kernel. Both produce BIT-IDENTICAL interior edges."""
    global _RADIX_SELECT_INTERP_F64_KERNEL, _RADIX_SELECT_INTERP_F64_V2_KERNEL
    import cupy as cp
    if os.environ.get("MLFRAME_RADIX_F64_V2", "1").strip().lower() in ("1", "true", "on", "yes"):
        if _RADIX_SELECT_INTERP_F64_V2_KERNEL is None:
            try:
                _RADIX_SELECT_INTERP_F64_V2_KERNEL = _select_factories().kernel_interp_f64_v2(cp)
            except Exception:
                import logging
                log_throttle(logging.getLogger(__name__), "gpu_select.f64_v2_compile", logging.WARNING,
                                    "f64 v2 fused kernel compile failed; original", exc_info=True)
                _RADIX_SELECT_INTERP_F64_V2_KERNEL = False
        if _RADIX_SELECT_INTERP_F64_V2_KERNEL:
            return _RADIX_SELECT_INTERP_F64_V2_KERNEL
    if _RADIX_SELECT_INTERP_F64_KERNEL is None:
        _RADIX_SELECT_INTERP_F64_KERNEL = _select_factories().kernel_interp_f64(cp)
    return _RADIX_SELECT_INTERP_F64_KERNEL


def _get_radix_select_f32_v3_kernel():
    """Lazy-compiled (pickle-safe, module-level singleton) parallel-per-rank-scan f32 variant (the real Lever-4 win). Bit-identical order statistics to
    ``radix_select_f32`` / ``radix_select_f32_bsearch``; parallelises the per-pass cumulative scan across the R ranks (was serial in tid==0) -> ~2x at the
    production shape (n=100k, K=583, R=38). Carries the bsearch binary-search window-match."""
    global _RADIX_SELECT_F32_V3_KERNEL
    import cupy as cp
    if _RADIX_SELECT_F32_V3_KERNEL is None:
        _RADIX_SELECT_F32_V3_KERNEL = _select_factories().kernel_radix_f32_v3(cp)
    return _RADIX_SELECT_F32_V3_KERNEL


def _get_radix_select_f32_bsearch_kernel():
    """Lazy-compiled (pickle-safe, module-level singleton) binary-search window-match f32 variant (Lever C). Bit-identical order statistics to ``radix_select_f32``;
    replaces the divergent linear per-row window scan with a branchless binary search over the sorted active-window prefixes."""
    global _RADIX_SELECT_F32_BSEARCH_KERNEL
    import cupy as cp
    if _RADIX_SELECT_F32_BSEARCH_KERNEL is None:
        _RADIX_SELECT_F32_BSEARCH_KERNEL = _select_factories().kernel_radix_f32_bsearch(cp)
    return _RADIX_SELECT_F32_BSEARCH_KERNEL


# Lever C variant select: which f32 radix-select kernel to launch - the base linear-scan ``radix_select_f32`` or the binary-search ``radix_select_f32_bsearch``.
# KTC-tuned per host (the sweep probe forces a choice via this override; the production launch reads the per-host tuned variant). Both produce BIT-IDENTICAL order
# statistics (the binary search only changes HOW a row finds its window) -> the sweep ranks by WALL only and the base stays the fallback on any compile/launch
# failure. f64 is unaffected.
_RADIX_F32_VARIANT_OVERRIDE: str | None = None  # "linear" / "bsearch" / "v3" / "v5" set by the KTC sweep probe; None -> per-host KTC


def _resolve_radix_f32_variant(n: int) -> str:
    """Which f32 radix-select variant to launch: the sweep override when active, else the per-host KTC-tuned choice ("linear" / "bsearch" / "v3" / "v5"; falls back to
    "v5", the measured-fastest default, on lookup failure). All four are bit-identical in the produced order statistics."""
    if _RADIX_F32_VARIANT_OVERRIDE is not None:
        return str(_RADIX_F32_VARIANT_OVERRIDE)
    try:
        from ._gpu_resident_radix_ktc import radix_select_f32_variant
        return str(radix_select_f32_variant(int(n)))
    except Exception:
        logging.getLogger(__name__).warning("radix-select f32 variant KTC lookup failed; using fixed default 'v5'", exc_info=True)
        return "v5"


def _get_radix_select_f32_dispatch(n: int):
    """The f32 radix-select kernel for this size/host (Lever C/4 dispatch). Returns the parallel-per-rank-scan ``v3`` variant (the measured-fastest, ~2x) when selected
    and it compiles, else the binary-search variant, else the base linear-scan kernel; each falls back to the previous on a compile failure - all three produce
    bit-identical order statistics."""
    variant = _resolve_radix_f32_variant(n)
    if variant == "v5":
        variant = "v3"  # the compaction kernel takes a scratch buffer and is launched by ``launch_radix_f32_select``; a kernel object stands in with v3
    if variant == "v3":
        try:
            return _get_radix_select_f32_v3_kernel()
        except Exception:
            log_throttle(logging.getLogger(__name__), "gpu_select.f32_v3_compile", logging.WARNING,
                                "v3 radix kernel compile failed; bsearch fallback", exc_info=True)
            variant = "bsearch"
    if variant == "bsearch":
        try:
            return _get_radix_select_f32_bsearch_kernel()
        except Exception:
            log_throttle(logging.getLogger(__name__), "gpu_select.f32_bsearch_compile", logging.WARNING, "bsearch radix kernel compile failed; linear fallback", exc_info=True)
    return _get_radix_select_kernel(True)


def fe_gpu_radix_edges_enabled() -> bool:
    """Whether the rank-EXACT sort-free radix-select quantile edges replace cp.percentile's full sort. ON unless ``MLFRAME_FE_GPU_RADIX_EDGES`` is explicitly falsy (it
    is bit-identical to cp.percentile in the produced codes - verified maxdiff 0 - and faster, the win growing with n; cp.percentile stays the gated exact fallback
    one env flip away and the automatic fallback on any kernel failure)."""
    return os.environ.get("MLFRAME_FE_GPU_RADIX_EDGES", "1").strip().lower() in ("1", "true", "on", "yes")


# (n, nbins) fully determine the radix interp gather-indices (bi/ai) and weight (w) - they are derived only from np.linspace(0,100,nbins+1) and n, NOT from the
# candidate data - so they are identical for every chunk/pair of a fit. Cache the (tiny, (nbins-1,)) device vectors keyed on (n, nbins) to drop the per-chunk
# tiny-H2D allocs (the cupy._core.core.array hotspot). Module-level dict -> not part of the MRMR instance pickle (mirrors the other resident-kernel singletons in
# this module). (n, nbins) take <=2-3 values per fit.
_RADIX_INTERP_CACHE: dict = {}
_RADIX_INTERP_LOCK = threading.Lock()


def radix_interp_get_or_build(key: tuple, build: Callable[[], Any]) -> Any:
    """Cached radix interp entry for ``key`` (``None`` is a cached "radix inapplicable" verdict); ``build`` runs outside the lock on a miss.

    Two threads that miss together both build, and ``setdefault`` keeps the first result so every caller shares one set of device vectors."""
    with _RADIX_INTERP_LOCK:
        if key in _RADIX_INTERP_CACHE:
            return _RADIX_INTERP_CACHE[key]
    built = build()
    with _RADIX_INTERP_LOCK:
        return _RADIX_INTERP_CACHE.setdefault(key, built)


_RADIX_INTERP_SRC = r"""
// dtype-ok: Intentional float64: {ACC} is double, cupy's 'linear' interpolation formula; {REAL} is the type of the order statistics, read as they were selected and widened
// in the register (exact), so a float32 select needs no widening copy of its order statistics before this launch.
extern "C" __global__
void radix_interp(const {REAL}* __restrict__ osv, const long long* __restrict__ bi,
                  const long long* __restrict__ ai, const {ACC}* __restrict__ w,
                  const int K, const int ne, {ACC}* __restrict__ edges) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)ne * K;
    if (t >= total) return;
    int col = (int)(t % (long long)K);
    int e = (int)(t / (long long)K);
    {ACC} ab = ({ACC})osv[bi[e] * (long long)K + col];
    {ACC} aa = ({ACC})osv[ai[e] * (long long)K + col];
    {ACC} ww = w[e];
    {ACC} diff = aa - ab;
    edges[t] = ww < 0.5 ? (ab + diff * ww) : (aa - diff * (1.0 - ww));
}
"""
_RADIX_INTERP_KERNELS: dict = {}  # order-statistic dtype -> the compiled kernel


def _get_radix_interp_kernel(real: Any = np.float64):  # Intentional float64: the double order statistics of the f64 select are the default
    """Lazy-compiled (pickle-safe, one per order-statistic dtype) two-kernel-path interp ``RawKernel``: applies cupy's 'linear' interpolation formula in double between two
    order statistics (``osv`` of dtype ``real``, widened in the register) to produce the interior quantile edges, given the gather indices ``bi``/``ai`` and weight ``w``
    precomputed from ``(n, nbins)`` alone.
    """
    key = np.dtype(real)
    with _RADIX_INTERP_LOCK:  # the test and the build under one lock: concurrent stage threads build each dtype once
        got = _RADIX_INTERP_KERNELS.get(key)
        if got is None:
            import cupy as cp

            got = _RADIX_INTERP_KERNELS[key] = _select_factories().kernel_interp(cp, key)
    return got
