"""GPU-RESIDENT conditional/marginal permutation null for the CMI redundancy gate (carved 2026-06-28).

The within-stratum permutation null in ``_fe_cmi_redundancy_gate._conditional_perm_null`` is the dominant un-ported residency gap on the GPU-strict F2 path
(measured ~10.1s / 44 calls on F2 STRICT 300k): it runs the 25-shuffle argsort+gather and the per-perm plug-in CMI on CPU numpy whenever the analytic chi-square
null does NOT engage (sparse contingency cells / n below the analytic floor). The analytic fast-path already covers the dense-cell large-n case; this module
ports the EXACT PERMUTATION fallback to cupy so the codes stay resident on device and only the bounded scalar ``(floor, null_mean)`` returns to the host.

Design (mirrors the CPU path's vectorised within-stratum shuffle exactly):
  * Candidate / target / support CODE arrays are moved to the device ONCE and held resident.
  * The within-stratum uniform permutation is the SAME single-key argsort the CPU path uses: a dense stratum rank ``z_rank`` (integer, 0,1,2,... over the sorted
    support blocks) plus a uniform key in [0,1) keeps every row's sort key in the half-open band ``[rank, rank+1)``, so ``argsort`` orders strictly by stratum then
    by random key within each block - an independent uniform permutation inside every stratum. The keys are drawn on the DEVICE (``cupy.random.RandomState``) so
    there is no per-perm host->device key copy.
  * All ``nperm`` shuffled candidate columns are built into one ``(n, nperm)`` device matrix and scored in ONE ``batched_cmi_gpu`` workload (the existing GPU
    joint-entropy / CMI kernels), reusing the same Miller-Madow plug-in CMI the observed value uses.
  * The quantile (floor) and mean (bias estimate) of the permuted CMI distribution are reduced ON DEVICE; only
    the two resulting double precision scalars cross back to the host.

Correctness bar: SELECTION-EQUIVALENCE, not byte-identical. The permutation null is a RANDOM null; a device RNG seeded from the SAME ``(seed, salt)`` the CPU
path uses makes the draw reproducible across runs, and the floor / null-mean are statistical estimates whose gate decision (CMI vs floor admission, the
debiased-excess rel-bar) matches the CPU path on F2. The device RNG draw sequence is NOT bit-identical to numpy's, so individual null values differ at the noise
scale, but the 0.95 quantile and the mean over 25 draws agree to within the gate's razor tolerance and the F2 selection is unchanged.

NEVER call ``cp.get_default_memory_pool().free_all_blocks()`` here - it nukes the resident pool (+47s regression measured previously). The CPU path remains the
default and the rare-GPU-failure fallback (the caller wraps this in try/except -> CPU, debug-logged).

bench note (2026-06-28, CORRECTED): an earlier A/B reported this port +8s on F2 STRICT 300k and it was wrongly filed bench-rejected. That A/B ran on a GPU
SHARED with a concurrent job - the walls were contention-inflated (55-72s where the quiet-box fit is ~35s) and the cProfile cumtime delta (9.89->12.33s) was the
async-CUDA attribution artifact (the tottime actually DROPPED 0.424->0.240s). A synchronized micro-bench at the true perm-null shapes settles it: over 44 calls
the device path beats the CPU loop at every size EVEN with per-call H2D - n=3000 GPU-host-input 0.20s vs CPU 0.67s; n=8000 0.24s vs 0.92s; n=15000 0.35s vs
1.18s - and pre-resident is faster again (0.17/0.21/0.29s). A clean full-fit flag-on vs flag-off A/B is within run-to-run noise (no +8s). So the port is a WIN,
not a regression; it is now DEFAULT ON under STRICT (opt-out MLFRAME_FE_CMI_PERM_NULL_GPU=0). NEVER call free_all_blocks() here (it nukes the resident pool,
+47s measured previously). The CPU path remains the rare-GPU-failure fallback (the caller wraps this in try/except -> CPU, debug-logged).

Host twin and choice (2026-11-16): the host null is no longer the O(n) row-shuffle loop. ``_cmi_strata_tables_njit.StratifiedNull(debias=True)`` draws each stratum's (x, y) table directly (a multivariate
hypergeometric with the stratum's margins) and reads the same Miller-Madow CMI, so a permutation costs O(strata x levels): 200 permutations at 50000 rows 0.43 s -> 3 ms, 200000 rows 2.1 s -> 16 ms, the same
null distribution (means within sampling noise of both the loop and this device null). The per-host choice is the tuner entry ``cmi_perm_null_backend`` (``perm_null_on_device``, a sweep over the row count
of the table null against ``conditional_perm_null_gpu``; ``MLFRAME_CMI_PERM_NULL_DEVICE=0|1`` forces a side; STRICT-GPU still routes to the device and does not consult it).

Streaming: the permuted candidate matrix is scored in column blocks of permutations (``_batched_cmi_resident_chunked`` sizes the block by the free VRAM, and the sparse path sorts all permutations at once in O(n x nperm)),
so device memory is bounded by the VRAM cushion check before either build.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

import numpy as np
from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._strata_shuffle_gpu import MIN_STRATA, MIN_STRATA_NARROW, strata_shuffle
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # thrust aborts the process on a short pool

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


_FLOOR_MEAN_SRC = r"""
#define MAX_M 1024
// one block of 256 threads over the UNSORTED null vector v (m <= MAX_M values): out = (the value of rank lo, the value of rank hi, the mean), the rank of v[i] being the number of values
// before it in the order of a stable ascending sort (a NaN after every number, ties by position), so the two values are those of the sorted vector at lo and hi; the sum in the accumulator type in a fixed tree
__device__ __forceinline__ bool sorts_before(const {ACC} a, const long long ia, const {ACC} b, const long long ib) {
    const bool na = isnan(a), nb = isnan(b);
    if (na || nb) return (!na && nb) || (na && nb && ia < ib);
    return a < b || (a == b && ia < ib);
}
extern "C" __global__ void null_floor_mean(const {REAL}* __restrict__ v, const long long m, const long long lo, const long long hi, {ACC}* __restrict__ out) {
    __shared__ {ACC} sv[MAX_M];
    __shared__ {ACC} red[256];
    {ACC} s = 0.0;
    for (long long i = threadIdx.x; i < m; i += blockDim.x) { sv[i] = ({ACC})v[i]; s += sv[i]; }
    red[threadIdx.x] = s;
    __syncthreads();
    for (long long i = threadIdx.x; i < m; i += blockDim.x) {
        const {ACC} x = sv[i];
        long long rank = 0;
        for (long long j = 0; j < m; ++j) rank += sorts_before(sv[j], j, x, i);
        if (rank == lo) out[0] = x;
        if (rank == hi) out[1] = x;
    }
    for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[2] = red[0] / ({ACC})m;
}
"""
#: Largest null vector the one-block select takes; a longer one is sorted. The select ranks in O(m^2 / 256) per thread: 100 us against 565 for the sort at 25 values, 483 against 522 at 800,
#: 686 against 516 at 1024 (GTX 1050 Ti at 1746 MHz, 52 C, warm interleaved timings of the whole reduction and its read).
_FLOOR_MEAN_MAX_M = 800
_FLOOR_MEAN_MODULES: dict = {}
_FLOOR_MEAN_LOCK = threading.Lock()


def kernel_floor_mean(cp: Any, real: Any = np.float64) -> Any:  # Intentional float64: the null vector's default element type
    """``null_floor_mean`` (the two order statistics and the mean of an unsorted null vector of at most ``_FLOOR_MEAN_MAX_M`` values) for null vectors of ``real`` (float32 or double);
    registry factory.

    Profiled (nvprof, GTX 1050 Ti): 4.0 us at 25 values, one block (SM efficiency 10.7 percent by construction), warp execution efficiency 92 percent, 58 percent sync stalls in the 256-wide sum
    tree, no local memory."""
    from ._kernel_types import ctype_of, render
    from ._raw_module_cache import RawModuleCache

    key = ctype_of(real)
    with _FLOOR_MEAN_LOCK:
        mod = _FLOOR_MEAN_MODULES.get(key)
        if mod is None:
            mod = _FLOOR_MEAN_MODULES[key] = RawModuleCache(render(_FLOOR_MEAN_SRC, real=np.dtype(real).type))  # {ACC} double: the read-back floor and mean
    return mod.get(cp).get_function("null_floor_mean")


def _floor_mean_from_nulls_dev(cp, nulls_dev, quantile: float) -> tuple[float, float]:
    """Reduce a RESIDENT null-CMI vector to ``(floor, null_mean)`` fully on-device, one D2H for the pair.

    Implements the module's documented design (the quantile + mean are reduced ON DEVICE; only the two scalars cross back) which the earlier code violated by
    ``np.quantile`` on a host-copied array. Uses a manual sort + linear interpolation quantile (numpy's default method) rather than ``cp.quantile``, which - like
    ``cp.percentile`` - does an internal host index read that would resync. ``quantile`` is a host float, so the interpolation position/indices are host-computed;
    only ``nulls_dev[lo]/[hi]`` and the mean are device reads, stacked into a single D2H. The null vector itself never leaves the device."""
    m = int(nulls_dev.size)
    if m == 0:
        return 0.0, 0.0
    pos = float(quantile) * (m - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, m - 1)
    frac = pos - lo
    flat = nulls_dev.ravel()
    # Intentional float64: the null vectors the select takes are float32 or double
    if flat.dtype in (cp.float32, cp.float64) and flat.flags.c_contiguous and m <= _FLOOR_MEAN_MAX_M:
        # one launch ranks the unsorted values in shared memory for the two order statistics and sums them for the mean: the sort (a copy, a radix sort and two device copies), the mean and
        # the join of the three values were seven device operations before the read
        packed = cp.empty(3, dtype=cp.float64)  # Intentional float64: the floor and the mean are read back as double scalars
        kernel_floor_mean(cp, flat.dtype.type)((1,), (256,), (flat, np.int64(m), np.int64(lo), np.int64(hi), packed))  # launch-ok: red[256] and its sum tree are sized by the block
        packed = cp.asnumpy(packed)
        return float(packed[0]) + (float(packed[1]) - float(packed[0])) * frac, float(packed[2])
    vs = device_sort(flat)
    # the two order statistics are a view of the sorted vector (no launch) and travel with the mean in ONE concatenate and ONE D2H; numpy's interpolation form is applied on the host (exact when the two tie).
    # The device form of this line was a subtraction, a multiplication, an addition and a stack of two 0-dim arrays: four more launches per call, 431 calls in a 10000 x 5 fit.
    packed = cp.asnumpy(cp.concatenate([vs[lo : hi + 1], cp.mean(nulls_dev).reshape(1)]))  # the order statistics and the mean in the dtype of the null vector (the mean is the same device value as before)
    v_lo = float(packed[0])
    v_hi = float(packed[1 if hi > lo else 0])
    return v_lo + (v_hi - v_lo) * frac, float(packed[-1])


def perm_null_gpu_resident_enabled() -> bool:
    """Whether the GPU-RESIDENT permutation null engages. DEFAULT ON under the resident FE path.

    Requires the resident FE path (``fe_gpu_strict_resident_enabled`` -> MLFRAME_FE_GPU_STRICT +
    MLFRAME_FE_GPU_STRICT_RESIDENT); ``MLFRAME_FE_CMI_PERM_NULL_GPU=0`` is the explicit opt-out.

    DEFAULT ON under the resident path; ``MLFRAME_FE_CMI_PERM_NULL_GPU=0`` is the explicit opt-out. The original +8s regression that motivated a separate opt-in was
    a CONTENTION artifact (the wall A/B ran on a GPU shared with another job); a synchronized micro-bench at the real perm-null shapes (n=3-15k, nperm=25, 44 calls)
    shows the device path is 3-4x faster than the CPU loop EVEN with per-call H2D (GPU-host-input 0.20-0.35s vs CPU 0.67-1.18s) and faster still pre-resident, and a
    clean full-fit A/B shows it within noise of the host-key path (no +8s). See the corrected module bench note."""
    if os.environ.get("MLFRAME_FE_CMI_PERM_NULL_GPU", "1").strip().lower() not in ("1", "true", "on", "yes"):
        return False
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        return bool(fe_gpu_strict_resident_enabled())
    except Exception as e:
        # fallback: the GPU residency gate is an optional probe; any failure keeps the CPU permutation-null path.
        log_throttle(logger, "perm_null_gate_probe", logging.WARNING, "perm-null GPU gate: fe_gpu_strict_resident_enabled() check failed, defaulting to CPU path: %s", e)
        return False


def _sparse_perm_null(
    cp: Any, y_h: np.ndarray, dx: Any, n: int, nperm: int, _nrank: int, z_rank_d: Any, order_d: Any, x_sorted_d: Any, within: Any, quantile: float
) -> Optional[tuple[float, float]]:
    """Sparse sort/run-length CMI null over the z-sorted domain; ``None`` when the dense joint is small enough or the sparse path failed."""
    try:
        # `isinstance(y_h, cp.ndarray)` can never be True - y_h is unconditionally built via np.ascontiguousarray at this function's call site, always a host numpy array.
        # Removed the dead resident-y branch it guarded (misleading: implied a resident-y fast path that does not exist).
        from ._fe_resident_operands import resident_operand

        dyd = resident_operand(np.ascontiguousarray(y_h, dtype=np.int64).ravel(), "cmi_y", dtype=np.int64)
        Kx = int(dx.max()) + 1
        Ky = int(dyd.max()) + 1
        _Kz_est = _nrank  # occupied stratum count (dense rank max + 1)
        dense_joint_bytes = Kx * Ky * _Kz_est * 8  # span upper bound of the dense (Kx*Kyz) joint
        sparse_ws_bytes = 4 * n * nperm * 8  # sort + boundary/scan temporaries
        if dense_joint_bytes > max(sparse_ws_bytes, 64 << 20):
            inv_n = 1.0 / float(max(1, n))
            zr = z_rank_d[:, 0].astype(cp.int64)  # (n,) monotone stratum id (z-sorted domain)
            ys = dyd[order_d]  # fixed target in z-sorted order
            xs_p = x_sorted_d[within]  # (n, nperm) permuted candidate, z-sorted order
            key_xz = (zr * np.int64(Kx))[:, None] + xs_p
            h_xz, k_xz = _sparse_batched_entropy_k(cp, key_xz, inv_n)
            del key_xz
            key_xyz = (zr * np.int64(Kx * Ky))[:, None] + xs_p * np.int64(Ky) + ys[:, None]
            h_xyz, k_xyz = _sparse_batched_entropy_k(cp, key_xyz, inv_n)
            del key_xyz, xs_p
            # fixed y/z terms, ONCE per null: zr is already sorted (monotone) and (zr*Ky + ys) sorts cheap.
            h_z, k_z = _sparse_batched_entropy_k(cp, zr[:, None], inv_n)
            h_yz, k_yz = _sparse_batched_entropy_k(cp, (zr * np.int64(Ky) + ys)[:, None], inv_n)
            cmi = cp.maximum((h_xz + float(h_yz[0]) - float(h_z[0]) - h_xyz) - (k_xyz + float(k_z[0]) - k_xz - float(k_yz[0])) * (0.5 * inv_n), 0.0)
            return _floor_mean_from_nulls_dev(cp, cmi, quantile)  # cmi stays resident
    except Exception:
        log_throttle(logger, "sparse_perm_null_failed", logging.WARNING, "sparse perm-null CMI failed; dense chunked path", exc_info=True)
    return None


_LAYOUT_CACHE: list[tuple[Any, tuple[Any, ...]]] = []  # [(z array, layout)], newest last; the entry keeps ``z`` alive, so an identity match can never be a recycled buffer
_LAYOUT_CACHE_MAX = 2


def _stratum_layout(cp: Any, z_i: Any, order: Optional[np.ndarray], z_rank: Optional[np.ndarray], n: int) -> tuple:
    """Support codes, stratum order and dense stratum rank on the device (derived on-device for a device-born ``z_i``); returns ``(z_for_cmi, order_d, z_rank_d)``.

    A device-born support is the same array object for every candidate of a gate round, and its layout (the argsort and the stratum ranks) holds no randomness, so the layout of the
    last two supports is kept (an identity match; the entry holds the array, so a recycled buffer cannot match)."""
    if isinstance(z_i, cp.ndarray):
        for zk, lay in _LAYOUT_CACHE:
            if zk is z_i:
                return lay
        lay = _stratum_layout_uncached(cp, z_i, order, z_rank, n)
        _LAYOUT_CACHE.append((z_i, lay))
        del _LAYOUT_CACHE[:-_LAYOUT_CACHE_MAX]
        return lay
    return _stratum_layout_uncached(cp, z_i, order, z_rank, n)


def _stratum_layout_uncached(cp: Any, z_i: Any, order: Optional[np.ndarray], z_rank: Optional[np.ndarray], n: int) -> tuple:
    """``_stratum_layout`` without the cache."""
    if isinstance(z_i, cp.ndarray):
        z_for_cmi = z_i.astype(cp.int64, copy=False).ravel()
        order_d = device_argsort(z_for_cmi)  # stratum grouping on device (ties broken by sort)
        _sorted_z = z_for_cmi[order_d]
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        z_rank_1d = cp.zeros(n, dtype=cp.float64)
        if n > 1:
            # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
            z_rank_1d[1:] = cp.cumsum((_sorted_z[1:] != _sorted_z[:-1]).astype(cp.float64))  # dense block index
        z_rank_d = z_rank_1d[:, None]
        del _sorted_z, z_rank_1d
    else:
        z_for_cmi = np.ascontiguousarray(z_i, dtype=np.int64).ravel()
        order_d = cp.asarray(np.ascontiguousarray(order, dtype=np.int64).ravel())
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        z_rank_d = cp.asarray(np.ascontiguousarray(z_rank, dtype=np.float64).ravel())[:, None]  # (n, 1)
    return z_for_cmi, order_d, z_rank_d


# The column argsort of the int32 shuffle keys as ONE 1-D radix argsort of (column << 32 | key): same orders (cupy's axis-0 argsort is stable, the composite keys
# order ties by row too), from 300000 elements on (GTX 1050 Ti, min of 7: 50000 x 25 11.4 -> 7.0 ms, 100000 x 25 23.0 -> 13.2 ms; 16667 x 8 1.2 vs 1.35 ms).
_COMPOSITE_ARGSORT_MIN = 300_000


def _column_argsort(cp, keys):
    """``cp.argsort(keys, axis=0)`` of a C-order ``(n, p)`` int32 key matrix; ``MLFRAME_PERM_NULL_COMPOSITE_ARGSORT=0`` keeps the axis-0 sort."""
    n, p = int(keys.shape[0]), int(keys.shape[1])
    from ._device_sort_safe import _PER_VECTOR_SORT_MIN_LEN

    # From 80000 rows device_argsort runs one 1-D sort per column, which beats the composite key (300000 x 40: 37 against 64 ms, 100000 x 25: 13 against 13 ms; same orders)
    if (
        keys.dtype != cp.int32
        or n * p < _COMPOSITE_ARGSORT_MIN
        or n >= _PER_VECTOR_SORT_MIN_LEN
        or os.environ.get("MLFRAME_PERM_NULL_COMPOSITE_ARGSORT", "1").strip() == "0"
    ):
        return device_argsort(keys, axis=0)
    col = cp.arange(p, dtype=cp.int64)
    order = device_argsort(((col[:, None] << 32) | keys.T.astype(cp.int64)).ravel())
    return (order.reshape(p, n) - (col * n)[:, None]).T


# Random bits the flat-key shuffle must keep below the packed column / stratum / value fields: the same pair-tie bias argument as the int32 rank-pack, with room to spare.
_FLAT_SHUFFLE_MIN_RAND_BITS = 20


_KEY_PACK_KERNEL: Any = None


def _key_pack_kernel(cp: Any) -> Any:
    """The elementwise kernel that packs ``stratum rank | permutation column | random bits | value`` into one int64 key, built once per process."""
    global _KEY_PACK_KERNEL
    if _KEY_PACK_KERNEL is None:
        _KEY_PACK_KERNEL = cp.ElementwiseKernel(
            "int64 zr, int64 x, int64 r, int64 p, int32 a, int32 b, int32 l", "int64 key", "key = (zr << a) | (p << l) | (r << b) | x", "flat_strata_key_pack"
        )
    return _KEY_PACK_KERNEL


_KEY_PACK_KERNEL32: Any = None


def _key_pack_kernel32(cp: Any) -> Any:
    """The int32 form of :func:`_key_pack_kernel`: the packed key fits 31 bits, so the radix sort that follows runs half the passes over half the memory; built once per process."""
    global _KEY_PACK_KERNEL32
    if _KEY_PACK_KERNEL32 is None:
        _KEY_PACK_KERNEL32 = cp.ElementwiseKernel(
            "int32 zr, int32 x, int32 r, int32 p, int32 a, int32 b, int32 l", "int32 key", "key = (zr << a) | (p << l) | (r << b) | x", "flat_strata_key_pack32"
        )
    return _KEY_PACK_KERNEL32


def _device_seed(seed: int, salt: int) -> int:
    """Pack ``(seed, salt)`` into one 63-bit device seed, injectively on the 31-bit seed and 32-bit salt.

    An XOR fold collides distinct candidates (``(2, 0)`` and ``(0, 1)`` both map to 2), so two candidates would share one
    random stream. Packing keeps the components in disjoint bit ranges.
    """
    return ((int(seed) & 0x7FFFFFFF) << 32) | (int(salt) & 0xFFFFFFFF)


class _DeviceRng:
    """The device random source of one permutation-null call: a counter-based Philox generator seeded with the call's seed, exposing the two draws the null uses (``randint`` and ``random_sample``).

    ``cupy.random.RandomState`` initialises its XORWOW states with a ``generate_seed_pseudo`` kernel on the first draw (about 0.5 ms per call, 310 launches and 3.1 percent of the GPU time of a STRICT FE fit at
    20000 x 40, nvprof) and draws 4x slower; the Philox generator needs no state initialisation (init plus one (20000, 25) int32 draw: 0.18 ms against 1.11 ms). The stream differs from the XORWOW one, the same
    selection-equivalence bar as the difference to numpy's SeedSequence that the seed mixing already accepts."""

    def __init__(self, cp: Any, seed: int) -> None:
        self._cp = cp
        self._seed = int(seed)
        self._gen_obj: Any = None  # built on the first draw: a call served by the seeded shuffle kernels or a memoized permutation never initialises the generator (a memset and a curand launch)

    @property
    def _gen(self) -> Any:
        """The Philox generator, initialised on first use."""
        if self._gen_obj is None:
            self._gen_obj = self._cp.random.Generator(self._cp.random.Philox4x3210(self._seed))
        return self._gen_obj

    def randint(self, low: int, high: int, size: Any, dtype: Any) -> Any:
        """Uniform integers in ``[low, high)`` of ``size`` and ``dtype`` (the ``RandomState.randint`` signature the null uses)."""
        return self._gen.integers(low, high, size=size, dtype=dtype)

    def random_sample(self, size: Any) -> Any:
        """Uniform floats in ``[0, 1)`` of ``size`` (the ``RandomState.random_sample`` signature the null uses)."""
        return self._gen.random(size)

    def seed_vector(self) -> Any:
        """A one-element device uint64 seed for the seeded shuffle kernels, a splitmix64 mix of the call's seed formed on the host: one small upload where a draw from the generator was its
        initialisation, the draw, an offset add and a cast (five device operations a call)."""
        z = (self._seed + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return self._cp.asarray(np.array([z ^ (z >> 31)], dtype=np.uint64))


def _flat_within_stratum_shuffle(cp: Any, rs: Any, x_sorted_d: Any, z_rank_d: Any, nperm: int, kx: int, nrank: int) -> Optional[Any]:
    """``(nperm, n)`` int64 within-stratum shuffles of ``x_sorted_d`` (z-sorted order) from ONE flat 1-D radix sort, or ``None`` when the packed key does not fit.

    The key packs ``column | stratum rank | random bits | x value`` into an int64, so the sorted keys carry the permuted x in their low bits: no argsort, no gather, and cupy's 1-D
    sort is cub's radix sort (100000 x 25: 5.3 ms against 15.3 ms for the per-column argsort of the int32 rank-pack keys, which a 2-D ``cp.sort`` does not beat either).
    Blocks of one column never overlap (the column field dominates, then the stratum), the random bits give an independent uniform draw per row, and a tie
    of those bits orders by x: a microscopically non-uniform but valid permutation, the same selection-equivalence bar as the device RNG stream itself.
    """
    n = int(x_sorted_d.shape[0])
    _switch = os.environ.get("MLFRAME_STRATA_SHUFFLE_KERNEL", "").strip()
    if _switch != "0":
        if kx <= 255 and nrank >= MIN_STRATA_NARROW:
            # many short strata and byte value codes: the per-stratum kernel on a byte matrix (1.1 to 3.3 ms against the 7.3 ms flat sort at 1000 to 15000 strata; see MIN_STRATA_NARROW)
            return strata_shuffle(cp, rs, x_sorted_d, z_rank_d[:, 0], nperm, nrank, narrow=True)
        if _switch == "1" and nrank >= MIN_STRATA:
            return strata_shuffle(cp, rs, x_sorted_d, z_rank_d[:, 0], nperm, nrank)
    col_bits = max(1, int(np.ceil(np.log2(max(2, nperm)))))
    rank_bits = max(1, int(np.ceil(np.log2(max(2, nrank)))))
    x_bits = max(1, int(np.ceil(np.log2(max(2, kx)))))
    rand_bits = 62 - col_bits - rank_bits - x_bits
    if rand_bits < _FLAT_SHUFFLE_MIN_RAND_BITS:
        return None
    if col_bits + rank_bits + x_bits + _FLAT_SHUFFLE_MIN_RAND_BITS <= 31:
        # The key fits 31 bits with at least the minimum number of random bits: sort int32 keys (half the radix passes and half the memory traffic of the int64 key; 100000 rows x 40
        # permutations, 15 strata, two value codes: 7.4 ms -> the int32 sort, see the tracker). The random bits are what is left of the 31, the tie argument above is unchanged.
        r32 = 31 - col_bits - rank_bits - x_bits
        low32 = rank_bits + r32 + x_bits
        key32 = _key_pack_kernel32(cp)(
            z_rank_d[:, 0].astype(cp.int32)[None, :],
            x_sorted_d.astype(cp.int32, copy=False)[None, :],
            rs.randint(0, 1 << r32, size=(nperm, n), dtype=cp.int32),
            _permutation_index_column(cp, nperm, cp.int32),
            r32 + x_bits,
            x_bits,
            low32,
        )
        flat32 = cp.sort(key32.ravel())
        return (flat32 & np.int32((1 << x_bits) - 1)).reshape(nperm, n)
    low = rank_bits + rand_bits + x_bits
    # one elementwise pass writes the packed key (the stratum rank, the permutation column, the random bits and the value are OR-ed in registers) instead of seven separate passes over the
    # (nperm, n) matrix: 100000 rows x 25 permutations 9.7 -> 8.2 ms with the same keys (the sort of the keys is the rest)
    key = _key_pack_kernel(cp)(
        z_rank_d[:, 0].astype(cp.int64)[None, :],
        x_sorted_d.astype(cp.int64, copy=False)[None, :],
        rs.randint(0, 1 << rand_bits, size=(nperm, n), dtype=cp.int64),
        _permutation_index_column(cp, nperm, cp.int64),
        rand_bits + x_bits,
        x_bits,
        low,
    )
    flat = cp.sort(key.ravel())
    return (flat & np.int64((1 << x_bits) - 1)).reshape(nperm, n)


_PERM_INDEX_COLUMNS_LOCK = threading.Lock()
_PERM_INDEX_COLUMNS: dict = {}  # (device, nperm, dtype) -> the (nperm, 1) device column 0..nperm-1; read-only input of the key-pack kernel


def _permutation_index_column(cp, nperm: int, dtype):
    """The ``(nperm, 1)`` column ``0..nperm-1`` of ``dtype`` on the current device, built once per ``(device, nperm, dtype)`` (the flat shuffle asked for a fresh ``arange`` on every candidate of every round).

    The kernel only reads it. The table holds a handful of entries (one per permutation count in use), each a few hundred bytes."""
    key = (int(cp.cuda.Device().id), int(nperm), np.dtype(dtype).str)
    with _PERM_INDEX_COLUMNS_LOCK:
        col = _PERM_INDEX_COLUMNS.get(key)
        if col is None:
            if len(_PERM_INDEX_COLUMNS) >= 16:
                _PERM_INDEX_COLUMNS.clear()  # evict-ok: a miss rebuilds the column, a pure function of its key
            col = _PERM_INDEX_COLUMNS[key] = cp.arange(int(nperm), dtype=dtype)[:, None]
        return col


_MARGINAL_PERM_CACHE: list = []  # [(key, perm)], newest last; one entry: the permutations are a pure function of (seed, rows, draws)
_MARGINAL_PERM_CACHE_MAX_BYTES = 256 * 1024 * 1024
_MARGINAL_PERM_LOCK = threading.Lock()


def _marginal_permutations(cp, rs, dev_seed: int, n: int, nperm: int):
    """The ``(n, nperm)`` free-permutation matrix of the marginal null: int32 random keys from the seeded device generator, argsorted per column.

    The draw is a pure function of ``(dev_seed, n, nperm)`` (``rs`` is freshly seeded with ``dev_seed`` by the caller), and a gate that nulls many candidate columns over the same rows asks for the
    same matrix once per column; the argsort is the dominant cost of the call (305 ms at 1M rows x 25 draws), so the last matrix is kept and returned when the key matches (keyed by device too, guarded by a lock, bounded to
    ``_MARGINAL_PERM_CACHE_MAX_BYTES``: a larger matrix is recomputed). The values are the ones a fresh draw gives, bit for bit."""
    key = (int(cp.cuda.Device().id), int(dev_seed), int(n), int(nperm))
    with _MARGINAL_PERM_LOCK:
        for k, perm in _MARGINAL_PERM_CACHE:
            if k == key:
                return perm
    keys = rs.randint(0, np.iinfo(np.int32).max, size=(n, nperm), dtype=cp.int32)
    perm = device_argsort(keys, axis=0)
    if int(perm.nbytes) <= _MARGINAL_PERM_CACHE_MAX_BYTES:
        with _MARGINAL_PERM_LOCK:
            _MARGINAL_PERM_CACHE.append((key, perm))
            del _MARGINAL_PERM_CACHE[:-1]
    return perm


def _known_level_counts(cp, x, dx, y_h, z_i, codes_trusted: bool) -> tuple:
    """Level counts of x, y and z plus the host-validated flag, read once so no later step needs a blocking device ``.max()``."""
    # The level counts of x, y and z are read ONCE, on the host where the codes already are (a host candidate and support: no device read at all; a resident candidate: one read), instead of a blocking
    # ``.max()`` per use (the flat shuffle, the strata null, the chunked CMI and its range guard each read them again: about seven GPU-queue drains per null, 464 nulls in a 100000 x 100 fit). The permutation
    # keeps x's value set, so the width of the permuted matrix is the candidate's.
    x_nonneg = False
    if isinstance(x, cp.ndarray):
        # a resident candidate: its smallest and largest code from one launch and one read (``code_range``), so the minimum validates it like a host candidate's
        # and the device range guard of the chunked CMI is skipped too; a view the kernel does not take reads the maximum alone, as before
        from ._code_range_gpu import code_range

        got = code_range(cp, dx) if dx.size else None
        if got is not None:
            kx_known, x_nonneg = got[1] + 1, got[0] >= 0
        else:
            kx_known = int(dx.max()) + 1 if dx.size else 1
            x_nonneg = not dx.size
    else:
        kx_known = int(np.max(x)) + 1 if np.size(x) else 1
        x_nonneg = np.size(x) == 0 or int(np.min(x)) >= 0
    ky_known = (int(y_h.max()) + 1) if y_h.size else 1
    kz_known = 0 if (z_i is None or isinstance(z_i, cp.ndarray)) else (int(np.max(z_i)) + 1 if np.size(z_i) else 1)
    # Codes that were host arrays are range-checked on the host (a microsecond pass, no device wait), a resident x by its read minimum: every width above is then an upper
    # bound of its codes, and the device guard has nothing left to find.
    host_validated = bool(codes_trusted) or (
        x_nonneg and not isinstance(z_i, cp.ndarray) and (y_h.size == 0 or int(y_h.min()) >= 0) and (z_i is None or np.size(z_i) == 0 or int(np.min(z_i)) >= 0)
    )
    return kx_known, ky_known, kz_known, host_validated


def _marginal_null_floor_mean(cp, rs, dev_seed: int, dx, y_h: np.ndarray, n: int, nperm: int, quantile: float) -> tuple[float, float]:
    """MARGINAL (seed-step) null: free within-column shuffles of the device codes, returning the (floor, mean) pair."""
    from ._fe_batched_mi import batched_cmi_gpu

    # MARGINAL null (seed step): free within-column shuffle -> null MARGINAL MI(x_perm; y). Draw an (n, nperm)
    # key matrix on device and argsort each column -> nperm independent free permutations, all resident.
    # INT32 keys (nsys-driven): cub radix-sorts int32 in HALF the passes of f64 (the argsort was the dominant per-call cost, micro-bench 305ms at n=1M nperm=25). A
    # 32-bit random key ties within a column with probability ~C(n,2)/2^32; a tie sorts in stable index order - a microscopically non-uniform but valid permutation
    # (this is a NULL estimate; selection-equivalent, same bar as the device-RNG stream itself).
    perm = _marginal_permutations(cp, rs, dev_seed, n, nperm)  # (n, nperm) free permutations
    Xp_d = dx[perm]  # (n, nperm) shuffled candidate columns
    nulls_dev = batched_cmi_gpu(Xp_d, y_h, None, return_device=True)  # null CMI vector stays RESIDENT
    return _floor_mean_from_nulls_dev(cp, nulls_dev, quantile)


def _within_stratum_orders(cp, rs, z_rank_d, n: int, nperm: int, _nrank: int):
    """Within-stratum uniform shuffle keys (int32 rank-packed when enough random bits remain), argsorted per column."""
    _rb = max(1, int(np.ceil(np.log2(max(2, _nrank)))))
    _rand_bits = 31 - _rb
    if _rand_bits >= 12:
        _zr32 = (z_rank_d[:, 0].astype(cp.int32) << np.int32(_rand_bits))[:, None]
        keys = _zr32 | rs.randint(0, 1 << _rand_bits, size=(n, nperm), dtype=cp.int32)
    else:
        keys = z_rank_d + rs.random_sample(size=(n, nperm))  # exact f64 fallback (huge stratum counts)
    return _column_argsort(cp, keys)


def _conditional_perm_null_device(
    cp: Any, rs: Any, dx: Any, y_h: np.ndarray, z_i: Any, order: Any, z_rank: Any, n: int, nperm: int, quantile: float, kx_known: int, ky_known: int, kz_known: int, host_validated: bool
) -> tuple[float, float]:
    """The within-stratum (conditional) half of :func:`conditional_perm_null_gpu`: the candidate ``dx`` shuffled inside the strata of ``z_i`` on the device and the null CMI of every permutation, as ``(floor, null_mean)``."""
    # CONDITIONAL null: within-stratum uniform shuffle via the single-key argsort (z_rank + key), SAME as CPU. order / z_rank are per-support derivations (argsort +
    # stratum-rank). Measured DISTINCT across the gate's perm-null calls (the conditioning support grows as features are selected), so they are NOT resident-cached
    # (caching them would only pin per-call VRAM with no reuse); a fresh transient upload, freed below.
    # RESIDENT-SUPPORT: a device-born z_support (the CMI-redundancy gate's ``_renumber_joint_gpu`` of the resident candidate codes) is handed in AS a cupy array ->
    # derive the stratum grouping (``order``) and dense stratum rank ON device so the support codes / order / z_rank never cross H2D (the ``cmi_z`` upload + the
    # ``permnull_cand_x`` order/z_rank uploads). ``cp.argsort(z)`` groups rows by stratum with a DIFFERENT tie-order than the host ``np.argsort(kind='stable')``, but
    # this GPU-resident null is ALREADY selection-equivalent (its shuffle keys are device-RNG, not numpy's), and any valid stratum grouping yields the same
    # conditional null in distribution -> the floor/mean agree within the gate's razor tolerance. Host z_i keeps the passed-in host order/z_rank (byte path
    # unchanged).
    z_for_cmi, order_d, z_rank_d = _stratum_layout(cp, z_i, order, z_rank, n)
    x_sorted_d = dx[order_d]  # x reordered into contiguous stratum blocks

    # WITHIN-STRATUM shuffle keys. INT32 RANK-PACK fast path (nsys-driven): the argsort of the combined (z_rank + key) matrix was the dominant per-call cost
    # (micro-bench 305ms of ~880ms at n=1M, nperm=25) because cub radix-sorts f64 in 8 byte-passes. Pack the stratum rank into the HIGH bits of an int32 and the
    # random key into the remaining LOW bits - blocks still never overlap (rank dominates), the low bits give an independent uniform draw per row - and radix-sort
    # int32 in HALF the passes (~2x). Ties (two rows drawing the same low bits within one stratum, ~2^-rand_bits per pair) sort in stable index order: a
    # microscopically non-uniform but valid permutation - the same selection-equivalence bar as the device RNG stream itself. Falls back to the exact f64 (rank +
    # uniform) sum when the occupied stratum count leaves fewer than 12 random bits (never at the gate's shapes).
    _nrank = int(z_rank_d[-1, 0]) + 1  # dense ranks are monotone over the sorted rows
    if not _perm_null_sparse_enabled():
        flat_xp = _flat_within_stratum_shuffle(cp, rs, x_sorted_d, z_rank_d, nperm, kx_known, _nrank)
        if flat_xp is not None:
            from ._cmi_null_strata_gpu import strata_null_cmi
            from ._fe_resident_operands import resident_operand

            _dy_dev = resident_operand(np.ascontiguousarray(y_h, dtype=np.int64).ravel(), "cmi_y", dtype=np.int64)
            _dz_dev = z_for_cmi if isinstance(z_for_cmi, cp.ndarray) else cp.asarray(z_for_cmi)
            from ._cmi_null_strata_gpu import gather_u8

            _y_sorted = gather_u8(cp, _dy_dev, order_d) if ky_known <= 255 else _dy_dev[order_d]  # the target's codes in stratum order as the bytes the strata null reads: one launch
            _strata = strata_null_cmi(cp, flat_xp, _y_sorted, z_rank_d[:, 0], _dz_dev, _dy_dev, kx_known, order_d, x_sorted_d, nrank=_nrank)
            if _strata is not None:
                return _floor_mean_from_nulls_dev(cp, _strata, quantile)
            Xp_d = cp.empty((n, nperm), dtype=cp.int64)
            Xp_d[order_d, :] = flat_xp.T  # xp[order] = the shuffled z-sorted x, per perm
            del flat_xp, x_sorted_d, z_rank_d
            nulls_dev = _batched_cmi_resident_chunked(Xp_d, y_h, z_for_cmi, shared_xz=True, kx=kx_known, ky=ky_known, kz=kz_known, host_validated=host_validated)
            return _floor_mean_from_nulls_dev(cp, nulls_dev, quantile)
    within = _within_stratum_orders(cp, rs, z_rank_d, n, nperm, _nrank)

    # SPARSE sort/run-length CMI (design-agent + nsys): at the raw-redundancy gate the conditioning support is near-continuous (Kz ~ 1e5 -> Kx*Kyz multi-million), so
    # the dense (chunk, Kx*Kyz) joint of the chunked scorer is multi-GB - the chunk collapses to ~1 perm and the ~nperm dense passes serialize (the gate's 14.7s). The
    # plug-in CMI needs only OCCUPIED-cell counts, and in the z-SORTED domain (order_d / z_rank already built above) each permuted column's occupied (x,z) / (x,y,z)
    # cells are the RUNS of a composite int64 key - one batched cp.sort(axis=0) over ALL perms, O(n*nperm) memory, ZERO chunking. Same occupied-cell definition ->
    # same partition counts; fp order differs ~1e-15 (selection-equivalent). Engaged only when the dense joint would exceed the sparse working set (huge-joint
    # predicate); the dense atomic path (faster at small joints) is otherwise unchanged. Opt-out MLFRAME_FE_CMI_PERM_NULL_SPARSE=0.
    if _perm_null_sparse_enabled():
        _sparse = _sparse_perm_null(cp, y_h, dx, n, nperm, _nrank, z_rank_d, order_d, x_sorted_d, within, quantile)
        if _sparse is not None:
            return _sparse

    Xp_d = cp.empty((n, nperm), dtype=cp.int64)
    Xp_d[order_d, :] = x_sorted_d[within]  # xp[order] = x_sorted[within], per perm
    del within, x_sorted_d, z_rank_d, order_d  # free the (n,nperm) build + per-call order/zrank
    # (dx is resident-cached -> retained by the cache, not freed here)
    nulls_dev = _batched_cmi_resident_chunked(Xp_d, y_h, z_for_cmi, shared_xz=True, kx=kx_known, ky=ky_known, kz=kz_known, host_validated=host_validated)
    return _floor_mean_from_nulls_dev(cp, nulls_dev, quantile)


def conditional_perm_null_gpu(
    x: np.ndarray,
    y_i: np.ndarray,
    z_i: Optional[np.ndarray],
    *,
    order: Optional[np.ndarray],
    z_rank: Optional[np.ndarray],
    n_permutations: int,
    quantile: float,
    seed: int,
    salt: int,
    codes_trusted: bool = False,
) -> tuple[float, float]:
    """GPU-resident within-stratum (or marginal, when ``z_i is None``) permutation null for ``CMI(x; y | z)``.

    ``codes_trusted``: the caller's codes are the pipeline's own binner / renumber outputs (dense, non-negative by construction), so the device range guard (two reductions and a blocking read per null) is skipped.

    Parameters mirror the host loop already prepared in ``_conditional_perm_null``:

    * ``x``  - dense int candidate codes (n,), the column permuted within strata.
    * ``y_i``  - dense int target codes (n,), shuffle-invariant.
    * ``z_i``  - dense int support codes (n,) or ``None`` for the marginal (seed) null.
    * ``order``  - ``np.argsort(z, kind='stable')`` (the conditional path's stratum grouping); the device
                      shuffle scatters ``x_sorted[within]`` back through this order. Unused on the marginal path.
    * ``z_rank``  - dense float stratum rank over ``sorted_z`` (0,1,2,...); the single-key argsort base.
    * ``seed``/``salt`` - folded into the device ``RandomState`` so each candidate draws an INDEPENDENT,
                      REPRODUCIBLE stream (same ``(seed, salt)`` the CPU path mixes via ``SeedSequence``).

    Returns ``(floor, null_mean)`` (host double precision scalars). Raises on ANY cupy error so the caller falls back to the exact CPU permutation loop.
    """
    import cupy as cp

    nperm = int(n_permutations)
    if nperm < 1:
        return 0.0, 0.0

    # Device RNG seeded from the SAME (seed, salt) the CPU path mixes -> reproducible per-candidate stream; the exact
    # stream differs from numpy's SeedSequence (acceptable: selection-equivalence, not byte-identity).
    dev_seed = _device_seed(seed, salt)
    rs = _DeviceRng(cp, dev_seed)

    # x is held resident on device; y/z stay host (``batched_cmi_gpu`` consumes the (n,nperm) candidate matrix
    # on device but reads y/z as host ndarrays - it does its own H2D for them, once per call, not per perm).
    # RESIDENT-INPUT fast path (device-born candidate-code foundation): the CMI-redundancy gate device-bins each candidate ONCE (``_quantile_bin_gpu_resident``) and
    # hands the ALREADY-RESIDENT int64 codes here - use them as-is so the candidate never re-crosses H2D at the ``permnull_cand_x`` site (and ``np.asarray`` on a cupy
    # array would raise, so the host path below must NOT run for a device input). A host candidate takes the content-keyed cache path (uploaded once per fit; the
    # cache hits the copy the per-candidate CMI scorer made).
    dx = x.astype(cp.int64, copy=False).ravel() if isinstance(x, cp.ndarray) else None
    if dx is None:
        from ._fe_resident_operands import resident_code_operand

        dx = resident_code_operand(np.asarray(x).ravel(), "permnull_cand_x")
    y_h = np.ascontiguousarray(y_i, dtype=np.int64).ravel()
    n = int(dx.size)
    kx_known, ky_known, kz_known, host_validated = _known_level_counts(cp, x, dx, y_h, z_i, codes_trusted)

    # Admission before either O(n * nperm) build: a refusal raises, and the caller's handler runs the host path (a None return would not
    # be read as a fallback there, since the caller expects the (floor, mean) pair).
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    if not fe_gpu_has_vram_cushion(2 * int(n) * int(nperm) * 8):
        raise RuntimeError("the VRAM cushion refused the (n, nperm) permutation build; the caller runs the host path")
    if z_i is None:
        return _marginal_null_floor_mean(cp, rs, dev_seed, dx, y_h, n, nperm, quantile)

    return _conditional_perm_null_device(cp, rs, dx, y_h, z_i, order, z_rank, n, nperm, quantile, kx_known, ky_known, kz_known, host_validated)


def _sparse_batched_entropy_k(cp, keys2d, inv_n: float):
    """Plug-in entropy + occupied-cell count of EVERY column of the (n, nperm) int64 ``keys2d`` via sort/run-length - O(n) memory per column, NO dense (Kx*Kyz)
    histogram. The occupied cells of a column are the RUNS of equal keys after a per-column sort; a run's length is the cell count. Returns ``(h[nperm] f64,
    k[nperm] i64)`` device vectors. Same occupied-cell definition as the dense bincount path -> identical partition counts; only the fp summation order differs
    (~1e-15)."""
    n, m = int(keys2d.shape[0]), int(keys2d.shape[1])
    # One sort per column laid out as a row, the runs of equal keys found from a start flag per element (``flatnonzero`` and ``diff``): the running maximum this used (``maximum.accumulate``) is not
    # implemented by cupy 13.6.
    flat = device_sort(cp.ascontiguousarray(keys2d.T), axis=1).reshape(-1)
    starts = cp.empty(flat.shape[0], dtype=cp.bool_)
    starts[0] = True
    starts[1:] = flat[1:] != flat[:-1]
    starts[::n] = True  # a run never crosses a column
    pos = cp.flatnonzero(starts)
    runs = cp.diff(pos, append=cp.asarray([flat.shape[0]], dtype=pos.dtype))
    col = pos // n
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    p = runs.astype(cp.float64) * inv_n  # cell probability of each run
    h = -cp.bincount(col, weights=p * cp.log(p), minlength=m)
    k = cp.bincount(col, minlength=m).astype(cp.int64)
    return h, k


def _perm_null_sparse_enabled() -> bool:
    """bench-attempt-rejected as DEFAULT (2026-07-02, GTX 1050 Ti): the sparse sort/run-length null (below) measured F2 1M/30k wall 49.10s vs 45.82s for the dense
    chunked path WITH the precomp_yz hoist - the batched (n, nperm) int64 sorts move ~10 passes of 200 MB each, more traffic than the hoisted dense joint at this
    card's bandwidth. Selection-equivalent and OOM-free, so it stays available (opt-in MLFRAME_FE_CMI_PERM_NULL_SPARSE=1) for cards/joints where the dense path
    cannot fit at all."""
    return os.environ.get("MLFRAME_FE_CMI_PERM_NULL_SPARSE", "0").strip().lower() in ("1", "true", "on", "yes")


def _batched_cmi_resident_chunked(Xp_d, y_h: np.ndarray, z, shared_xz: bool = False, kx: int = 0, ky: int = 0, kz: int = 0, host_validated: bool = False):
    """CMI(perm_col; y | z) for every column of the RESIDENT (n, nperm) permutation matrix ``Xp_d``, chunking
    the perms so each ``batched_cmi_gpu`` call's dense joint fits free VRAM.

    ``batched_cmi_gpu``'s conditional path densifies a ``(nperm, Kx*Kyz)`` joint-count histogram (Kyz = the occupied (y,z) cells). At the FULL-n redundancy-gate
    calls the conditioning support is near-continuous (Kz ~ 1e5 -> Kyz multi-million), so the whole-batch joint is multi-GB (measured 7-11 GB at nperm=25) and OOMs
    a small card - which is exactly why the resident null used to raise OOM and the gate fell back to the 800 MB host-key path + the per-perm CPU loop (the
    residency leak). Each perm's CMI is INDEPENDENT of how many perms share a batched call, so splitting the perms into VRAM-sized chunks yields the SAME null
    values while keeping the null fully resident (device RNG, no per-perm candidate or key H2D). Adaptive: on OOM the chunk halves and retries, down to a single
    perm (only then re-raising, so the caller's CPU fallback still covers a genuinely-too-large single joint).

    ``kx`` / ``ky`` / ``kz`` (0 = unknown, read from the device) are the level counts the caller already knows from host codes; with all three the null reads nothing back from the device before its CMI.
    ``host_validated``: the caller range-checked the host codes (non-negative, below those counts), so the chunks run as trusted and the device range guard is skipped.
    """
    import cupy as cp

    from ._fe_batched_mi import batched_cmi_gpu

    nperm = int(Xp_d.shape[1])
    # dense joint width per perm = Kx * Kyz; size the chunk from free VRAM (host-cheap cardinalities). The permutation does not change x's value set, so Xp_d.max() ==
    # the unpermuted candidate's max. ``z`` is the conditioning support: a RESIDENT cupy array (device-born support -> no cmi_z H2D; cardinalities computed on device)
    # or a host ndarray (legacy path). ``batched_cmi_gpu`` accepts either z form directly.
    Kx = int(kx) if kx and kx > 0 else ((int(Xp_d.max()) + 1) if Xp_d.size else 1)
    # Build the column-invariant y/z terms ONCE for the WHOLE null and thread them into every chunk call via batched_cmi_gpu(precomp_yz=...) - the chunked driver used
    # to re-derive the identical z entropies + yz key (fused 1M-row entropy launches + .max() syncs) INSIDE batched_cmi_gpu on every perm chunk (down to 1 perm/chunk
    # at the gate's huge joints => up to ~nperm recomputes per null). Same values -> the CMI is bit-identical; only the redundant recomputation is gone.
    from ._fe_batched_mi import joint_entropy_gpu
    from ._fe_resident_operands import resident_operand

    # `isinstance(y_h, cp.ndarray)` can never be True - y_h is unconditionally a host numpy array at every production call site. Removed the dead resident-y branch.
    _dy = resident_operand(np.ascontiguousarray(y_h, dtype=np.int64).ravel(), "cmi_y", dtype=np.int64)
    if isinstance(z, cp.ndarray):
        _dz = z.astype(cp.int64, copy=False).ravel()
    else:
        _dz = resident_operand(np.ascontiguousarray(np.asarray(z), dtype=np.int64).ravel(), "cmi_z", dtype=np.int64)
    n_rows = int(Xp_d.shape[0])
    _inv_n = 1.0 / float(max(1, n_rows))
    Kz = int(kz) if kz and kz > 0 else ((int(_dz.max()) + 1) if _dz.size else 1)
    _yzk = _dy * Kz + _dz
    # known widths: the (y, z) code is below Ky * Kz and the empty tail adds no entropy and no occupied cell (the same bound ``batched_cmi_gpu`` takes when it is given ``ky`` and ``kz``)
    Kyz = int(ky) * Kz if (ky and ky > 0 and kz and kz > 0) else ((int(_yzk.max()) + 1) if _dz.size else 1)
    h_z, k_z = joint_entropy_gpu([_dz], [Kz], _inv_n)
    h_yz, k_yz = joint_entropy_gpu([_yzk], [Kyz], _inv_n)
    _precomp = (_dz, Kz, h_z, k_z, _yzk, Kyz, h_yz, k_yz)
    # ``shared_xz``: every column of Xp_d is a within-stratum shuffle of one candidate, so they share one (x, z) joint: count it once, on the first column, and hand it to every chunk.
    _precomp_xz = None
    if shared_xz:
        _h_xz, _k_xz = joint_entropy_gpu([Xp_d[:, 0] * Kz + _dz], [Kx * Kz], _inv_n)
        _precomp_xz = (float(_h_xz), int(_k_xz))
    # The range guard of batched_cmi_gpu reads the same x / y / z arrays (two blocking syncs each) for EVERY chunk of permutations. The codes are the pipeline's own binner output and a permutation does not
    # change the value set, so MLFRAME_PERM_NULL_TRUSTED_CHUNKS=1 checks them once for the whole null and calls the chunks as trusted.
    # bench-attempt-rejected (2026-11-08): off by default. _benchmarks/profiling/bench_perm_null_trusted_chunks.py, alternating A/B, medians of 5, near-continuous support, 25 permutations: 100000 rows x1.018,
    # 400000 rows x0.989, 1000000 rows x0.996 (spreads overlap). The permutations fit in ONE chunk (chunk = min(nperm, 30 % of free VRAM / joint bytes)), so there is one guard per null with or without the option;
    # it can only pay when the chunk halves on a small card. Re-run the bench on such a card before turning it on.
    trusted = bool(host_validated) or os.environ.get("MLFRAME_PERM_NULL_TRUSTED_CHUNKS", "0").strip() == "1"
    if trusted and not host_validated:
        from ._fe_batched_mi import _assert_codes_in_range

        _assert_codes_in_range(Xp_d, Kx, "conditional_perm_null permuted x codes")
        _assert_codes_in_range(_dy, int(_dy.max()) + 1 if _dy.size else 1, "conditional_perm_null y codes")
        _assert_codes_in_range(_dz, Kz, "conditional_perm_null z codes")
    joint_bytes = max(1, Kx * Kyz * 4)  # int32 counts -> the dense joint is half its old size
    try:
        free_b, _ = cp.cuda.runtime.memGetInfo()
    except Exception as e:
        logger.warning("cp.cuda.runtime.memGetInfo() failed, assuming 1GiB free: %s", e)
        free_b = 1 << 30
    # a permutation costs its dense joint twice: batched_cmi_gpu's sort / entropy temporaries come on top of it.
    from mlframe.feature_selection.filters._device_budget import fit_items

    chunk = fit_items(free_b, joint_bytes, nperm, slack=3.4)
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    nulls_dev = cp.empty(nperm, dtype=cp.float64)  # assembled RESIDENT -> reduced on-device by caller
    s = 0
    while s < nperm:
        c = min(chunk, nperm - s)
        try:
            cols = cp.ascontiguousarray(Xp_d[:, s : s + c])  # contiguous (n, c) for the joint-hist kernels
            nulls_dev[s : s + c] = batched_cmi_gpu(cols, _dy, z, precomp_yz=_precomp, precomp_xz=_precomp_xz, kx=Kx, return_device=True, codes_trusted=trusted)
            del cols
            s += c
        except cp.cuda.memory.OutOfMemoryError:
            if c == 1:
                raise  # one perm still won't fit -> caller -> CPU loop
            chunk = max(1, c // 2)  # halve and retry this slice
    return nulls_dev


__all__ = ["conditional_perm_null_gpu", "perm_null_gpu_resident_enabled"]


# ----------------------------------------------------------------------------------------------------------------------
# Host versus device choice of the conditional null (kernel-tuning entry ``cmi_perm_null_backend``)
# ----------------------------------------------------------------------------------------------------------------------
_SWEEP_ROWS = [5_000, 20_000, 100_000, 200_000]
_SWEEP_PERMS = 400
_SWEEP_STRATA = 8
_SALT = 1
#: Equivalence of the two nulls in the sweep. They draw different random streams of the same distribution, so the means of ``_SWEEP_PERMS`` draws differ by sampling noise. Measured: the mean of 200 draws
#: of the Miller-Madow null varies by 12 % between seeds (five seeds, 0.00103 to 0.00138 around the exact 0.0013), so 400 draws give 8.5 %, the difference of two means 12 %, and four of those is 48 %.
_SWEEP_RTOL = 0.5
_SWEEP_ATOL = 1e-6


def _sweep_inputs(dims: dict) -> tuple:
    """``(x, y, z)`` int64 codes of ``dims["n_samples"]`` rows: 10 x levels depending on 8 strata, 5 y levels depending on x."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    z = rng.integers(0, _SWEEP_STRATA, n).astype(np.int64)
    x = ((rng.integers(0, 10, n) + z) % 10).astype(np.int64)
    y = ((rng.integers(0, 5, n) + x // 4) % 5).astype(np.int64)
    return (x, y, z)


def _sweep_host(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Mean of the host contingency-table null (``StratifiedNull``, Miller-Madow) of the sweep inputs, as a 1-vector."""
    from ._cmi_strata_tables_njit import StratifiedNull

    return np.array([StratifiedNull(x, y, z, 1, debias=True).chunk(0, _SWEEP_PERMS, 1).mean()])


def _sweep_device(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Mean of the device null (``conditional_perm_null_gpu``) of the sweep inputs, as a 1-vector."""
    order = np.argsort(z, kind="stable")
    sorted_z = z[order]
    z_rank = np.concatenate([[0], np.cumsum(sorted_z[1:] != sorted_z[:-1])]).astype(np.float64)  # Intentional float64: the device shuffle's stratum rank contract
    _floor, mean = conditional_perm_null_gpu(x, y, z, order=order, z_rank=z_rank, n_permutations=_SWEEP_PERMS, quantile=0.95, seed=1, salt=0)
    return np.array([mean])


from ._ktc_fallback import host_device_sweep, rows_fallback

DEVICE_FALLBACK_ROWS = 10_000_000  # the table null on the host is faster at every swept size on the measured host: the device is chosen only where a sweep says so
_fallback_choice = rows_fallback(__name__)

try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="cmi_perm_null_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=_SWEEP_RTOL, atol=_SWEEP_ATOL),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=_fallback_choice,
        gpu_capable=True,
        salt=_SALT,
        cli_label="cmi_perm_null_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the host table null decides
    logger.warning("kernel_tuner spec build for cmi_perm_null_backend failed: %s", e)
    _SPEC = None


def perm_null_on_device(n_rows: int, *, operands: object = None) -> bool:
    """Whether the conditional permutation null of ``n_rows`` rows runs on the device: ``MLFRAME_CMI_PERM_NULL_DEVICE=0|1`` forces a side, else the per-host kernel-tuning cache, else the row mark."""
    forced = os.environ.get("MLFRAME_CMI_PERM_NULL_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    if _SPEC is None:
        return int(n_rows) >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n_rows))) == "device"
    except Exception as exc:
        logger.debug("cmi_perm_null_backend: KTC choose() failed, using the row-count fallback: %s", exc)
        return int(n_rows) >= DEVICE_FALLBACK_ROWS
