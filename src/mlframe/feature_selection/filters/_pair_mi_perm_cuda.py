"""Pair joint MI against K permuted targets in ONE launch: the inner loop of the order-2 maxT permutation-null floor.

The floor shuffles the target K times and records, per shuffle, the maximum plug-in joint MI ``I((x_a, x_b); y_perm)`` over the whole candidate pool. A pair's joint X-code ``x_a * nb_b + x_b`` and its
marginal counts do not depend on the shuffle, so one block builds them once and then replays the ``(joint, y_perm)`` contingency table for each of the K targets in shared memory.

The pool of a conjunction fit holds 31878 pairs; against 25 shuffles of 15000 rows that is 1.2e10 histogram updates. The CPU kernel with the hoisted encoding takes 8.5 s; the pair-MI CUDA kernels
that exist take 3.8 s PER SHUFFLE on this shape because they read the row-major matrix with a stride of one row per thread (no coalescing) and know one target at a time. Here the data is uploaded
column-major as bytes (consecutive threads read consecutive rows of a column), the K targets are a ``(K, n)`` byte matrix, and the result is the ``(K, n_pairs)`` MI matrix.

The MI is the same ``sum jf * log(jf / (px * py))`` over the occupied cells the CPU kernel (``info_theory.batch_pair_mi_perm_batched``, an ``@njit`` kernel) evaluates; the counts are exact integers and the final sums add in a fixed order, so a run is reproducible,
and it agrees with the CPU kernel to the last bits of a double (about 1e-17 absolute). A pair whose joint cardinality exceeds the cap gets zeros, as on the CPU.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for
from ._column_gather import gather_columns_cm
from ._kernel_types import render
from ._pair_operand_blocks import pair_chunks_by_operand_block
from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.array_shape import length_of

logger = logging.getLogger(__name__)

#: Dynamic shared memory the histogram may use (the 48 KB every device grants, less the static warp sums and the driver's reserve).
_SHARED_BUDGET_BYTES = 44 * 1024
_KERNEL_LOCK = threading.Lock()


class DeviceKernelDeclinedError(RuntimeError):
    """Raised by a floor that was asked for the device kernel only when the kernel does not apply (no CUDA, the shape does not fit, the host prefers the CPU kernel)."""


_SRC = render(r"""
extern "C" __global__
void pair_mi_perm(const unsigned char* __restrict__ cols, const long long* __restrict__ pair_a, const long long* __restrict__ pair_b,
                  const int* __restrict__ nbins, const unsigned char* __restrict__ yperm, const {ACC}* __restrict__ freqs_y,
                  const long long n, const long long stride, const int n_pairs, const int K, const int ky, const long long cap, const {ACC} inv_n,
                  {ACC}* __restrict__ mi_out) {
    extern __shared__ int sh[];
    __shared__ {ACC} warp_sums[32];
    const int p = blockIdx.x;
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long a = pair_a[p], b = pair_b[p];
    const long long nb_a = nbins[a], nb_b = nbins[b];
    const bool bad = (nb_a <= 0 || nb_b <= 0 || ky <= 0 || nb_b > cap / ky || nb_a > cap / (nb_b * ky));
    if (bad) {
        for (int k = tid; k < K; k += nt) mi_out[(long long)k * n_pairs + p] = 0.0;
        return;
    }
    const int joint = (int)(nb_a * nb_b);
    const int cells = joint * ky;
    int* fx = sh + KB * cells;
    int* hist = sh;
    const unsigned char* ca = cols + a * stride;    // rows of ``cols`` and ``yperm`` are padded to ``stride`` (a multiple of 4), so every row starts on a 4-byte boundary
    const unsigned char* cb = cols + b * stride;
    const int nbb = (int)nb_b;
    for (int i = tid; i < joint; i += nt) fx[i] = 0;
    __syncthreads();
    const unsigned int* ca4 = (const unsigned int*)ca;
    const unsigned int* cb4 = (const unsigned int*)cb;
    const long long n4 = n >> 2;
    for (long long g = tid; g < n4; g += nt) {
        const unsigned int ra = ca4[g], rb = cb4[g];
#pragma unroll
        for (int u = 0; u < 4; ++u) atomicAdd(&fx[(int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu)], 1);
    }
    for (long long i = (n & ~3LL) + tid; i < n; i += nt) atomicAdd(&fx[(int)ca[i] * nbb + (int)cb[i]], 1);
    __syncthreads();
    // KB targets share one pass over the rows: the joint code of a row is formed once and feeds KB shared histograms, so the byte loads and the index arithmetic are paid per KB targets
    for (int k0 = 0; k0 < K; k0 += KB) {
        const int kb = (K - k0 < KB) ? (K - k0) : KB;
        for (int i = tid; i < kb * cells; i += nt) hist[i] = 0;
        __syncthreads();
        // four rows per thread: one 4-byte load of the two code columns and of each of the KB targets, then four counting steps
        for (long long g = tid; g < n4; g += nt) {
            const unsigned int ra = ca4[g], rb = cb4[g];
            unsigned int yv[KB];
            #pragma unroll
            for (int q = 0; q < KB; ++q) yv[q] = (q < kb) ? ((const unsigned int*)(yperm + (long long)(k0 + q) * stride))[g] : 0u;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int jc = ((int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu)) * ky;
                #pragma unroll
                for (int q = 0; q < KB; ++q) {
                    if (q < kb) atomicAdd(&hist[q * cells + jc + (int)((yv[q] >> (8 * u)) & 0xffu)], 1);
                }
            }
        }
        for (long long i = (n & ~3LL) + tid; i < n; i += nt) {
            const int jc = ((int)ca[i] * nbb + (int)cb[i]) * ky;
            #pragma unroll
            for (int q = 0; q < KB; ++q) {
                if (q < kb) atomicAdd(&hist[q * cells + jc + (int)yperm[(long long)(k0 + q) * stride + i]], 1);
            }
        }
        __syncthreads();
        for (int q = 0; q < kb; ++q) {
            {ACC} loc = 0.0;
            const int* h = hist + q * cells;
            for (int idx = tid; idx < cells; idx += nt) {
                const int jcnt = h[idx];
                if (jcnt == 0) continue;
                const int ci = idx / ky;
                const int cj = idx - ci * ky;
                const int fxc = fx[ci];
                if (fxc == 0) continue;
                const {ACC} py = freqs_y[cj];
                if (!(py > 0.0)) continue;
                const {ACC} px = ({ACC})fxc * inv_n;
                const {ACC} jf = ({ACC})jcnt * inv_n;
                loc += jf * log(jf / (px * py));
            }
            for (int off = 16; off > 0; off >>= 1) loc += __shfl_down_sync(0xffffffffu, loc, off);
            if ((tid & 31) == 0) warp_sums[tid >> 5] = loc;
            __syncthreads();
            if (tid == 0) {
                {ACC} total = 0.0;
                for (int w = 0; w < (nt >> 5); ++w) total += warp_sums[w];
                mi_out[(long long)(k0 + q) * n_pairs + p] = total;
            }
            __syncthreads();
        }
    }
}
""")


#: Targets that share one pass over the rows, largest first; the shared histograms of ``KB`` targets must fit the budget. Measured at 15000 rows x 2000 pairs x 25 targets (GTX 1050 Ti, 100 joint
#: cells x 10 classes): 1 target 151 ms, 2 targets 142, 4 targets 137, 8 targets 132 ms, MI values equal to 1e-17.
_TARGETS_PER_PASS = (8, 4, 2, 1)
_KERNELS: dict = {}


def _targets_per_pass(max_joint: int, ky: int, k: int) -> int:
    """The largest ``KB`` of ``_TARGETS_PER_PASS`` (not above the number of targets) whose shared histograms and joint counts fit the shared budget."""
    for kb in _TARGETS_PER_PASS:
        if kb <= max(1, k) and (kb * max_joint * ky + max_joint) * 4 <= _SHARED_BUDGET_BYTES:
            return kb
    return 1


def _kernel(cp: Any, kb: int = 1) -> Any:
    """The kernel compiled for ``kb`` targets per pass, built once per process."""
    with _KERNEL_LOCK:
        kern = _KERNELS.get(kb)
        if kern is None:
            kern = _KERNELS[kb] = cp.RawModule(code="#define KB %d\n" % kb + _SRC).get_function("pair_mi_perm")
        return kern


def binary_kernel_enabled() -> bool:
    """Whether a binary target is counted by the outcome-code kernel (``_pair_mi_perm_cuda_bin``), read on every call: ``MLFRAME_PAIR_PERM_BIN=0`` runs the general kernel."""
    return os.environ.get("MLFRAME_PAIR_PERM_BIN", "1").strip() != "0"


def _launch_pairs(
    cp: Any,
    factors_data: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    nb: np.ndarray,
    y_perms: np.ndarray,
    freqs_y: np.ndarray,
    cap: int,
    n_pairs: int,
    max_joint: int,
    columns: "np.ndarray | None" = None,
    maxima_only: bool = False,
    pair_bias: "np.ndarray | None" = None,
) -> np.ndarray:
    """Upload the byte columns, the pair index vectors and the targets of one set of pairs and run the kernel once: the ``(K, n_pairs)`` MI matrix.

    ``columns``: the columns of ``factors_data`` that ``a`` and ``b`` index into (positions in ``columns``); ``None`` is every column. They are gathered and transposed on the host on every core, already padded.
    ``maxima_only``: the ``(K,)`` maximum over the pairs of ``MI - pair_bias`` (one bias per pair, ``None`` is zero), taken on the device."""
    n = int(factors_data.shape[0])
    K, ky = int(y_perms.shape[0]), int(freqs_y.shape[0])
    if ky == 2 and binary_kernel_enabled():
        from ._pair_mi_perm_cuda_bin import launch_pairs_binary

        return launch_pairs_binary(cp, factors_data, a, b, nb, y_perms, freqs_y, cap, columns, maxima_only=maxima_only, pair_bias=pair_bias)
    stride = (n + 3) & ~3  # rows padded to 4 bytes for the 4-byte loads of the kernel; the pad is never read as a row
    cols = cp.asarray(gather_columns_cm(factors_data, np.arange(factors_data.shape[1]) if columns is None else columns, pad_to=4))
    d_a, d_b = cp.asarray(a), cp.asarray(b)
    d_nb = cp.asarray(nb.astype(np.int32))
    d_y = cp.zeros((K, stride), dtype=cp.uint8)
    d_y[:, :n] = cp.asarray(np.ascontiguousarray(y_perms, dtype=np.uint8))
    d_fy = cp.asarray(np.ascontiguousarray(freqs_y, dtype=np.float64))  # Intentional float64: frequency vector of the MI formula (kernel contract double*)
    out = cp.empty((K, n_pairs), dtype=cp.float64)  # Intentional float64: MI output buffer (kernel contract double*)
    kb = _targets_per_pass(max_joint, ky, K)
    shared = (kb * max_joint * ky + max_joint) * 4
    pair_kernel = _kernel(cp, kb)
    # one partial per warp in a shared array of 32 rows: any warp multiple up to 1024 threads
    threads = block_size_for(pair_kernel, dyn_smem=shared, work_items=n, max_width=1024)
    pair_kernel(
        (n_pairs,),
        (threads,),
        (
            cols,
            d_a,
            d_b,
            d_nb,
            d_y,
            d_fy,
            np.int64(n),
            np.int64(stride),
            np.int32(n_pairs),
            np.int32(K),
            np.int32(ky),
            np.int64(cap),
            np.float64(1.0 / n),  # Intentional float64: scalar argument of a double-typed kernel parameter or accumulator
            out,
        ),  # Intentional float64: MI scalar handed to the kernel (kernel contract double)
        shared_mem=shared,
    )
    if maxima_only:
        if pair_bias is not None:
            out -= cp.asarray(np.ascontiguousarray(pair_bias, dtype=np.float64))[None, :]  # Intentional float64: the statistic is the host's float64 difference
        return np.asarray(cp.asnumpy(out.max(axis=1)), dtype=np.float64)  # Intentional float64: statistic vector
    host: np.ndarray = cp.asnumpy(out)
    return host


def _stream_pair_blocks(
    cp: Any, factors_data: np.ndarray, a: np.ndarray, b: np.ndarray, nb: np.ndarray, y_perms: np.ndarray, freqs_y: np.ndarray, cap: int, n_pairs: int, max_joint: int, free: int, maxima_only: bool, bias: "np.ndarray | None"
) -> Optional[np.ndarray]:
    """The pool does not fit the card: stream it in column blocks. A chunk of pairs touches a bounded set of byte columns; only those are gathered and uploaded, so the card holds
    ``chunk_columns * n + K * n`` bytes of data and ``chunk_pairs * K * 8`` of output at a time (one pair block per launch, each launch the full kernel). ``None`` when no block fits.
    """
    n, K = int(factors_data.shape[0]), int(y_perms.shape[0])
    budget = free // 4 - K * n
    max_columns = budget // max(1, n + 16)
    if max_columns < 2:
        return None
    max_pairs = max(1, int((free // 4) // (K * 8 + 16)))
    out = np.zeros((K, n_pairs), dtype=np.float64)  # Intentional float64: MI output matrix returned to the host (kernel contract double*)
    best = None  # the running (K,) maximum of ``maxima_only``
    for chunk in pair_chunks_by_operand_block(a, b, int(max_columns), max_pairs):
        cols_used, inverse = np.unique(np.concatenate([a[chunk], b[chunk]]), return_inverse=True)
        k = chunk.shape[0]
        sub = _launch_pairs(
            cp, factors_data, inverse[:k].astype(np.int64), inverse[k:].astype(np.int64), nb[cols_used], y_perms, freqs_y, cap, k, max_joint, columns=cols_used,
            maxima_only=maxima_only, pair_bias=None if bias is None else bias[chunk],
        )
        if sub is None:
            return None
        if maxima_only:
            best = sub if best is None else np.maximum(best, sub)
        else:
            out[:, chunk] = sub
    return best if maxima_only else out


def pair_mi_perm_matrix_cuda(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    y_perms: np.ndarray,
    freqs_y: np.ndarray,
    cap: int,
    *,
    maxima_only: bool = False,
    pair_bias: "np.ndarray | None" = None,
) -> Optional[np.ndarray]:
    """``(K, n_pairs)`` plug-in joint MI of every pair against each row of ``y_perms``, or ``None`` when the device path does not apply.

    With ``maxima_only`` the result is the ``(K,)`` maximum over the pairs of ``MI - pair_bias`` (``pair_bias`` has one value per pair, ``None`` is zero), reduced on the device so that K numbers cross the bus, not the matrix.

    ``None`` means "use the CPU kernel": no CUDA, codes that do not fit a byte, a histogram that does not fit shared memory, or a pool that does not fit free VRAM. Pairs the CPU kernel zeroes (joint
    cardinality above ``cap``) are zeroed here too; every other pair must have codes below its ``nbins``.
    """
    n_indexable = min(int(factors_data.shape[1]), int(length_of(nbins)))
    if pair_a.shape != pair_b.shape:
        raise ValueError("pair_a and pair_b must have the same length")
    if pair_a.size and (int(min(pair_a.min(), pair_b.min())) < 0 or int(max(pair_a.max(), pair_b.max())) >= n_indexable):
        raise ValueError(f"a pair index lies outside the {n_indexable} factor columns that have both data and a bin count")
    try:
        import cupy as cp
    except ImportError as e:
        logger.debug("cupy unavailable (%s: %s); the pair-MI permutation floor uses the CPU kernel", type(e).__name__, e)
        return None
    from ._gpu_policy import gpu_globally_disabled

    if gpu_globally_disabled():
        return None
    n, n_features = int(factors_data.shape[0]), int(factors_data.shape[1])
    n_pairs, K, ky = int(pair_a.shape[0]), int(y_perms.shape[0]), int(freqs_y.shape[0])
    if n == 0 or n_pairs == 0 or K == 0 or ky < 1 or ky > 255 or int(y_perms.shape[1]) != n:
        return None
    nb = np.asarray(nbins).astype(np.int64)
    a = np.ascontiguousarray(pair_a, dtype=np.int64)
    b = np.ascontiguousarray(pair_b, dtype=np.int64)
    valid = (nb[a] > 0) & (nb[b] > 0) & (nb[b] <= cap // ky) & (nb[a] <= cap // np.maximum(nb[b] * ky, 1))
    if not bool(valid.any()):
        zeros = np.zeros((K, n_pairs), dtype=np.float64)  # Intentional float64: MI accumulator returned to the host (kernel contract double*)
        return (zeros - (0.0 if pair_bias is None else pair_bias)).max(axis=1) if maxima_only else zeros
    max_joint = int((nb[a][valid] * nb[b][valid]).max())
    if (max_joint * ky + max_joint) * 4 > _SHARED_BUDGET_BYTES:
        return None
    if int(y_perms.min()) < 0 or int(y_perms.max()) >= ky:
        return None
    from ._permutation_null import column_code_bounds

    used = np.unique(np.concatenate([a[valid], b[valid]]))
    lowest, highest = column_code_bounds(factors_data, used)  # one parallel pass over the columns the valid pairs read
    if int(lowest.min()) < 0 or int(highest.max()) > 255 or bool((highest >= nb[used]).any()):
        return None
    need = n_features * n + K * n + K * n_pairs * 8 + n_pairs * 16 + n_features * 4 + ky * 8
    bias = None if pair_bias is None else np.ascontiguousarray(pair_bias, dtype=np.float64)  # Intentional float64: the statistic is the host's float64 difference
    try:
        free = int(cp.cuda.runtime.memGetInfo()[0])
        if need * 2 <= free:
            every, slot = np.unique(np.concatenate([a, b]), return_inverse=True)  # only the columns some pair reads go up
            return _launch_pairs(
                cp, factors_data, slot[:n_pairs].astype(np.int64), slot[n_pairs:].astype(np.int64), nb[every], y_perms, freqs_y, cap, n_pairs, max_joint, columns=every,
                maxima_only=maxima_only, pair_bias=bias,
            )
        return _stream_pair_blocks(cp, factors_data, a, b, nb, y_perms, freqs_y, cap, n_pairs, max_joint, free, maxima_only, bias)
    except Exception as exc:  # nosec B110 - a device fault or an allocation failure falls back to the exact CPU kernel
        logger.warning("pair_mi_perm_matrix_cuda failed (%s: %s); using the CPU kernel", type(exc).__name__, exc)
        return None


# ---- backend choice through the kernel tuning cache --------------------------------------------------------------------------------------------------------------------------------------------
# The floor's CPU kernel and this one cross over where the CPU work (about n * n_pairs * K / 1.4e9 s on this host) stops hiding the upload and the launch. The per-host crossover is measured by
# the sweep below and stored in the cache; the fallback applies verbatim while the host has no entry. Measured here (GTX 1050 Ti, K=25, 10 bins): GPU already ahead at n=4000 x 1770 pairs
# (0.06 s vs 0.18 s) and at 15000 x 780 (0.05 s vs 0.23 s); the CPU kernel wins only for pools whose whole CPU time is a few tens of milliseconds.
_FLOOR_SWEEP_N_SAMPLES = [4000, 15000]
_FLOOR_SWEEP_N_PAIRS = [300, 2000, 8000, 32000]
_FLOOR_SWEEP_PERMUTATIONS = 25
_FLOOR_FALLBACK_MIN_WORK = 2_000_000  # n_samples * n_pairs from which the device kernel is the fallback choice
_FLOOR_SALT = 2  # 2: the kernel takes several targets per pass, so the device times the sweep stored are measured again


def _floor_fallback_choice(n_samples: int, n_pairs: int) -> str:
    """The backend while the host has no tuning-cache entry: the device kernel from ``_FLOOR_FALLBACK_MIN_WORK`` rows x pairs, the CPU kernel below it."""
    return "cuda" if int(n_samples) * int(n_pairs) >= _FLOOR_FALLBACK_MIN_WORK else "cpu"


def _floor_sweep_inputs(dims: dict) -> tuple:
    """Synthetic ``(factors_data, pair_a, pair_b, nbins, y_perms, freqs_y, cap)`` of ``dims['n_samples']`` rows and ``dims['n_pairs']`` pairs for the backend sweep."""
    from .info_theory.shared import joint_cardinality_cap

    rng = np.random.default_rng(0)
    n, n_pairs, n_cols, n_bins, ky = int(dims["n_samples"]), int(dims["n_pairs"]), 96, 10, 10
    data = rng.integers(0, n_bins, (n, n_cols)).astype(np.int8)
    pair_a = rng.integers(0, n_cols, n_pairs).astype(np.int64)
    pair_b = ((pair_a + 1 + rng.integers(0, n_cols - 1, n_pairs)) % n_cols).astype(np.int64)
    y = rng.integers(0, ky, n).astype(np.int64)
    freqs = np.bincount(y, minlength=ky).astype(np.float64) / n  # Intentional float64: class frequencies of the MI formula
    y_perms = np.stack([rng.permutation(y) for _ in range(_FLOOR_SWEEP_PERMUTATIONS)])
    return data, pair_a, pair_b, np.full(n_cols, n_bins, dtype=np.int64), y_perms, freqs, joint_cardinality_cap()


def _run_floor_sweep() -> list:
    """Sweep ``cpu`` (the permutation-batched njit kernel) against ``cuda`` (this kernel) over rows x pairs; fastest equivalent backend per cell."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    from .info_theory import batch_pair_mi_perm_batched

    def _cuda(*args: Any) -> np.ndarray:
        """The device kernel, raising when it declines so the sweep leaves that cell to the CPU."""
        out = pair_mi_perm_matrix_cuda(*args)
        if out is None:
            raise RuntimeError("the device kernel declined this shape")
        return out

    return sweep_backend_grid(
        {"cpu": lambda *a: batch_pair_mi_perm_batched(*a), "cuda": _cuda},
        {"n_samples": _FLOOR_SWEEP_N_SAMPLES, "n_pairs": _FLOOR_SWEEP_N_PAIRS},
        _floor_sweep_inputs,
        reference="cpu",
        repeats=3,
        equiv_rtol=1e-9,
        equiv_atol=1e-13,
    )


def _register_floor_spec() -> Any:
    """Register the backend choice with the kernel tuning registry (discovered by ``mlframe-tune-kernels``)."""
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .info_theory import batch_pair_mi_perm_batched

    return kernel_tuner(
        kernel_name="pair_mi_perm_floor",
        variant_fns=(batch_pair_mi_perm_batched,),
        tuner=_run_floor_sweep,
        axes={"n_samples": list(_FLOOR_SWEEP_N_SAMPLES), "n_pairs": list(_FLOOR_SWEEP_N_PAIRS)},
        fallback=_floor_fallback_choice,
        gpu_capable=True,
        salt=_FLOOR_SALT,
        cli_label="pair_mi_perm_floor",
    )


_FLOOR_SPEC = _register_floor_spec()


def floor_backend_choice(n_samples: int, n_pairs: int, *, operands: object = None) -> str:
    """``"cuda"`` or ``"cpu"`` for a floor over ``n_samples`` rows and ``n_pairs`` pairs, from the host's tuning-cache entry (or the fallback)."""
    try:
        return str(_FLOOR_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n_samples), n_pairs=int(n_pairs)))
    except Exception as exc:  # nosec B110 - a cache that cannot be read leaves the fallback in charge
        log_throttle(logger, "pair_mi_perm.ktc_choose_failed", logging.WARNING, "pair_mi_perm_floor choose() failed (%s: %s); using the fallback", type(exc).__name__, exc)
        return _floor_fallback_choice(n_samples, n_pairs)
