"""GPU variants of :func:`batch_pair_mi_prange` + a size-aware dispatcher.

Three backends are exposed:

* ``batch_pair_mi_njit_prange`` - re-export of the CPU njit kernel from ``info_theory``. The reference implementation; numerical baseline.
* ``batch_pair_mi_cuda`` - ``numba.cuda`` JIT kernel. One CUDA block per pair, threads inside the block share a joint-class histogram via shared memory before a
  single thread runs the MI reduction.
* ``batch_pair_mi_cupy`` - pure CuPy implementation. One vectorised sweep per pair using ``cupy.bincount`` for the joint histogram + a manual MI reduction.
  Trades GPU-occupancy for code simplicity; benefits more on high-bin combinations where CuPy's elementwise kernels saturate the SMs.

The dispatcher (:func:`dispatch_batch_pair_mi`) picks the fastest backend given the input shape and the available hardware. Crossover thresholds were measured
on a single benchmark machine (CPU: 4 physical cores, GPU:
GTX 1050 Ti compute_capability=6.1, 4GB VRAM); callers can override via the ``force_backend`` knob to lock a specific implementation.

The device memory of a call is bounded by blocks: a call whose full upload does not fit the free VRAM takes the row-chunked backend (``factors_data`` in VRAM-sized row blocks, the joint
histogram accumulated across them) and a large pair list is split into pair chunks (``_fallback_pair_chunk_size``), the column blocks of this family. The numba.cuda kernels live in
``_batch_pair_mi_cuda_kernels``; the per-host choice is the ``kernel_tuner`` entry below.

Numerical equivalence vs the ``merge_vars + compute_mi_from_classes`` legacy path is verified by ``tests/feature_selection/test_batch_pair_mi_prange.py`` (CPU)
and ``test_batch_pair_mi_gpu.py`` (GPU variants when CUDA is available; auto-skip otherwise).
"""
from __future__ import annotations

from mlframe.system import host_memory
import logging

from mlframe.utils.log_throttle import log_throttle

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._fe_gpu_batch._devices import crit_float_dtype

# Re-export CPU baseline for callers who want a single import point.
from .info_theory import batch_pair_mi_prange as batch_pair_mi_njit_prange
from .info_theory import batch_pair_mi_prange_cols as _batch_pair_mi_cols
from ._content_memo import ContentMemo

logger = logging.getLogger(__name__)

# Optional GPU deps. The dispatcher gracefully falls back to the CPU kernel when either is missing.
#
# The numba.cuda kernel machinery (shared-memory-budget derivation, kernel factories, ``batch_pair_mi_cuda``/``batch_pair_mi_cuda_row_chunked``) lives in the
# sibling ``_batch_pair_mi_cuda_kernels`` module (carved out to keep this file under the repo's 1000-LOC gate). ``_CUDA_AVAIL`` is re-exported from there as the
# single source of truth.
from ._batch_pair_mi_cuda_kernels import (
    MAX_JOINT_BINS_CUDA,
    MAX_Y_BINS_CUDA,
    _CUDA_AVAIL,
    _choose_pair_subchunk_rows,  # noqa: F401 - re-exported facade name, imported directly by tests/benchmarks
    _choose_row_chunk_rows,  # noqa: F401 - re-exported facade name, imported directly by tests/benchmarks
    _hist_kernel_shared_fits_budget,  # noqa: F401 - re-exported facade name, imported directly by tests/benchmarks
    _new_zeroed_device_array,  # noqa: F401 - re-exported facade name, imported directly by tests/benchmarks
    batch_pair_mi_cuda,
    batch_pair_mi_cuda_row_chunked,
)
from ._batch_pair_mi_cuda_shared_fused import (
    batch_pair_mi_cuda_shared_fused,
    shared_fused_kernel_fits_budget,
    check_codes_on_device,
)
from mlframe.utils.array_shape import length_of

try:
    import cupy as _cp
    _CUPY_AVAIL = True
except ImportError:
    _cp = None
    _CUPY_AVAIL = False


# ---------------------------------------------------------------------------
# cupy variant
# ---------------------------------------------------------------------------


def batch_pair_mi_cupy(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
) -> np.ndarray:
    """CuPy batch pair-MI kernel. Mirrors :func:`batch_pair_mi_njit_prange`.

    Implementation note: CuPy doesn't expose a 2D-histogram primitive, so the pair joint code (``cls_x * n_classes_y + cls_y``) is collapsed to a 1D bincount per
    pair. The pair loop runs in Python; each iteration is one CuPy kernel launch + one ``bincount`` + a small MI reduction. For low pair counts (n_pairs <~ 50) this
    is dispatch-dominated; the CUDA kernel is generally faster. For large pair counts the per-pair work amortises.
    """
    if not _CUPY_AVAIL:
        raise RuntimeError("cupy is not available on this host")
    cp = _cp  # local alias

    if pair_a.shape[0] == 0:
        return np.empty(0, dtype=_crit_np_dtype())

    # RESIDENT UPLOAD: factors_data/classes_y/freqs_y are fit-constant across the whole greedy FE round (this kernel is reached once per pair-chunk of the SAME
    # candidate pool, per dispatch_batch_pair_mi_chunked), yet were re-uploaded via a raw cp.asarray on EVERY call - batch_pair_mi_cuda got the equivalent fix (see
    # _batch_pair_mi_cuda_kernels.py's batch_pair_mi_cuda docstring) but this CuPy sibling was missed. resident_operand (this package's proven fit-constant GPU cache)
    # content-hashes each array and returns a cached cupy device array on a repeat upload. Bit-identical: same values, only the transfer is deduplicated.
    from ._fe_resident_operands import resident_operand
    d_data = resident_operand(factors_data, "bpmi_cupy_factors_data", dtype=np.int32)
    d_classes_y = resident_operand(classes_y, "bpmi_cupy_classes_y", dtype=np.int32)
    check_codes_on_device(d_data, d_classes_y, factors_data, classes_y, pair_a, pair_b, nbins, int(length_of(freqs_y)))
    # Intentional float64: the float64 resident buffer is the one the CUDA twin binds to ``const double *`` (content-keyed, so both backends share one upload); the cast to the working dtype is a device-side copy of a
    # vector with one entry per class
    # Intentional float64: the CUDA kernel binds this buffer as const double *, so its signature fixes the element type.
    d_freqs_y = resident_operand(freqs_y, "bpmi_cupy_freqs_y", dtype=np.float64).astype(crit_float_dtype(), copy=False)
    nb_arr = np.asarray(nbins, dtype=np.int32)
    pa_arr = np.asarray(pair_a, dtype=np.int64)
    pb_arr = np.asarray(pair_b, dtype=np.int64)

    n_samples = int(factors_data.shape[0])
    n_pairs = int(pa_arr.shape[0])
    n_classes_y = int(d_freqs_y.shape[0])
    # Empty factors_data divides by zero in inv_n; return zeros.
    if n_samples == 0:
        return np.zeros(n_pairs, dtype=_crit_np_dtype())
    inv_n = 1.0 / n_samples
    # Stage each pair's scalar MI into a RESIDENT (n_pairs,) device buffer and D2H it ONCE at the end, instead
    # of a blocking ``float(mi.get())`` per pair (n_pairs serialising syncs that drain the queue between pairs).
    # Bit-identical: same per-pair scalar written to out_dev[p]; only the transfer is batched into one .get().
    out_dev = cp.empty(n_pairs, dtype=crit_float_dtype())

    # A block of pairs per step: the joint codes of the block are gathered as one (n, block) matrix, one bincount over offset flat indices builds every pair's table, and the MI is one
    # reduction over the (block, joint, classes) cube (cells beyond a pair's own cardinality are empty and add zero), instead of a gather, a bincount and a reduction per pair.
    joint_cards = nb_arr[pa_arr].astype(np.int64) * nb_arr[pb_arr].astype(np.int64)
    max_joint = int(joint_cards.max())
    cells = max_joint * n_classes_y
    block = max(1, min(n_pairs, (1 << 24) // max(1, cells), (1 << 24) // n_samples))
    pa_d = cp.asarray(pa_arr)
    pb_d = cp.asarray(pb_arr)
    nbb_d = cp.asarray(nb_arr.astype(np.int64))[pb_d]
    y_col = d_classes_y.astype(cp.int64)[:, None]
    for p0 in range(0, n_pairs, block):
        p1 = min(n_pairs, p0 + block)
        cls_x = d_data[:, pa_d[p0:p1]].astype(cp.int64) * nbb_d[p0:p1][None, :] + d_data[:, pb_d[p0:p1]]  # (n, blk) joint codes
        joint_idx = cls_x * n_classes_y + y_col + (cp.arange(p1 - p0, dtype=cp.int64) * cells)[None, :]
        counts = cp.bincount(joint_idx.ravel(), minlength=(p1 - p0) * cells).reshape(p1 - p0, max_joint, n_classes_y).astype(crit_float_dtype())
        joint_freqs = counts * inv_n
        fx = joint_freqs.sum(axis=2)
        denom = fx[:, :, None] * d_freqs_y[None, None, :]
        mask = (joint_freqs > 0) & (denom > 0)
        ratio = cp.where(mask, joint_freqs / cp.where(denom > 0, denom, 1.0), 1.0)
        log_term = cp.where(mask, cp.log(ratio), 0.0)
        out_dev[p0:p1] = (joint_freqs * log_term).sum(axis=(1, 2))

    return np.asarray(cp.asnumpy(out_dev))


# ---------------------------------------------------------------------------
# Size-aware dispatcher
# ---------------------------------------------------------------------------


# Crossover thresholds derived from bench_batch_pair_mi_prange.py on a GTX 1050 Ti
# (cc 6.1, 768 CUDA cores, 4 GB VRAM) vs an i7 4-physical-core CPU. Measured points:
#
#   | n_rows  x  n_pairs | layer2_prange | cuda    | cuda/cpu_njit |
#   |--------------------|---------------|---------|----------------|
#   |  200 000  x   28   |   8.56 x      |  8.00x  |  0.93x (CPU)   |
#   |  500 000  x  120   |  13.94 x      | 29.88x  |  2.14x (CUDA)  |
#   | 1 000 000  x   66   |  11.47 x      | 20.19x  |  1.76x (CUDA)  |
#
# CUDA pulls ahead of the CPU njit kernel around n_rows ~= 400k (with enough pairs to amortise the per-block fixed cost). Below that, the CPU prange kernel keeps
# the GTX-1050-Ti grid under-occupied (28 pairs => 28 blocks of 128 threads = 3584 active threads on a card that wants 6-10x more for full occupancy), and the H2D
# / D2H transfer overhead dominates.
#
# CuPy never beat numba.cuda in any of the measured points (always 2-5x SLOWER) because each pair dispatches one Python-side bincount kernel; the per-launch
# overhead defeats the per-pair work. It only becomes competitive on very large pair counts (>200) where the launch cost amortises - those thresholds stay
# defensive.
#
# Callers can override the heuristic via ``dispatch_batch_pair_mi(..., force_backend=)``. the 4 hardcoded thresholds below are "measured on GTX 1050 Ti cc 6.1"
# defaults; per `feedback_use_kernel_tuning_cache_for_gpu` they should be lookup-driven via ``pyutilz.performance.kernel_tuning.cache`` so that consumer Ampere
# GPUs (~5-10x lower cuda crossover) and high-VRAM cards don't leave 2-4x on the table.
#
# These remain as the source-code fallback; the live dispatch path below now consults the cache first and uses these only when the cache has no entry for the live
# HW yet (first-run / no-sweep state).
CUDA_MIN_ROWS = 400_000
CUDA_MIN_PAIRS = 16
CUPY_MIN_ROWS = 5_000_000
CUPY_MIN_PAIRS = 200

# Kernel-tuning-cache integration (get_or_tune + @kernel_tuner) ---------------
#
# An audit flagged the four hardcoded crossover thresholds above as HW-overfit (GTX 1050 Ti cc 6.1). Per ``feedback_use_kernel_tuning_cache_for_gpu`` the live
# dispatch now consults the per-host cache via the shared ``get_or_tune`` orchestrator and a measured backend-crossover sweep. The thresholds above remain the
# source-code fallback, applied verbatim when the cache has no entry for the live HW yet (mirrors ``signal/dtw.py``).
#
# 2-D axes: ``n_samples`` (dominant; primary sweep axis) and ``n_pairs`` (held at a representative value for the sweep - 64, above CUDA_MIN_PAIRS=16 and below
# CUPY_MIN_PAIRS=200, matching the measured 28-120-pair bench band - and threaded through as an extra region key so the cached regions stay keyed on both axes).
_BPMI_SWEEP_N_PAIRS_GRID = [16, 64, 256]  # full n_pairs axis (was a single fixed 64)
# Grid floor reaches below the GPU crossover (measured ~85-100k rows on a laptop RTX 500 Ada) so the cache learns the CPU-favorable
# low-n region instead of extrapolating the lowest measured cell down to n=0 (which mis-routed 50-75k-row calls to a slower GPU launch).
# Capped at 2M rows, as the other row sweeps (a 5M cell repeats per variant for minutes of pair work).
_BPMI_SWEEP_N_SAMPLES = [50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000]
_BPMI_SWEEP_N_CLASSES_Y = 4
_BPMI_SWEEP_N_BINS = 8  # joint card = 8*8 = 64 <= MAX_JOINT_BINS_CUDA fallback (128)
_BPMI_SALT = 5  # 5: the tolerance follows the crit dtype (the cupy MI is float32 by default and every cupy cell failed the double bound); 4: tightened from 1e-3/1e-3 to 2e-13

# Serial CPU variant: recompile the SAME prange body WITHOUT ``parallel`` -> numba treats prange as range. The tuner now picks njit_serial (small n: no
# thread-spawn overhead) vs njit_parallel per region, not just CPU-vs-GPU.
from numba import njit as _njit

# getattr fallback: under NUMBA_DISABLE_JIT=1 the kernel is a plain function (no .py_func) and njit is a pass-through, so serial == the same callable.
batch_pair_mi_njit_serial = _njit(nogil=True, cache=True)(getattr(batch_pair_mi_njit_prange, "py_func", batch_pair_mi_njit_prange))


def _make_batch_pair_mi_inputs(dims: dict):
    """Synthetic (factors_data, pair_a, pair_b, nbins, classes_y, freqs_y) at ``dims['n_samples']`` rows x ``dims['n_pairs']`` pairs. Bins are capped so the per-pair
    joint cardinality stays inside the CUDA shared-mem budget (so the cuda variant is exercised, not guard-rejected)."""
    rng = np.random.default_rng(0)
    n_samples = int(dims["n_samples"])
    n_pairs = int(dims["n_pairs"])
    nbins_val = _BPMI_SWEEP_N_BINS
    n_features = 32  # enough columns for up to 256 distinct (a, b) pairs
    factors_data = rng.integers(0, nbins_val, size=(n_samples, n_features)).astype(np.int32)
    nbins = np.full(n_features, nbins_val, dtype=np.int32)
    pair_a = rng.integers(0, n_features, size=n_pairs).astype(np.int64)
    pair_b = (pair_a + 1 + rng.integers(0, n_features - 1, size=n_pairs)) % n_features
    pair_b = pair_b.astype(np.int64)
    classes_y = rng.integers(0, _BPMI_SWEEP_N_CLASSES_Y, size=n_samples).astype(np.int32)
    freqs_y = np.bincount(classes_y, minlength=_BPMI_SWEEP_N_CLASSES_Y).astype(_crit_np_dtype()) / max(1, n_samples)
    return (factors_data, pair_a, pair_b, nbins, classes_y, freqs_y)


def _run_batch_pair_mi_sweep() -> list:
    """Full (n_samples x n_pairs) grid sweep -> backend_choice regions: njit_serial / njit_parallel / cuda / cupy, fastest EQUIVALENT per cell. Both n_samples and
    n_pairs are swept (not a fixed-n_pairs 1-D crossover). Inputs are host-resident (the FS pipeline feeds the host dataframe) so there is no residency axis. GPU
    variants only when available; cupy/cuda fp reductions agree with njit to <=2e-13 relative (<=4e-17 absolute, last-bit log() reassociation), so the tolerance is
    1e-9 / 1e-13 under a double crit dtype; under float32 (the default) the cupy MI carries float32 rounding (2.5e-8 absolute at 500000 rows x 64 pairs) and the bound is 1e-5 / 1e-6."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    from ._ktc_fallback import crit_dtype_tolerance

    tol = crit_dtype_tolerance(1e-9, 1e-13, f32_rtol=1e-5, f32_atol=1e-6)
    variants = {
        "njit_serial": lambda *a: batch_pair_mi_njit_serial(*a),
        "njit_parallel": lambda *a: batch_pair_mi_njit_prange(*a),
    }
    if _CUDA_AVAIL:
        variants["cuda"] = lambda *a: batch_pair_mi_cuda(*a)
    if _CUPY_AVAIL:
        variants["cupy"] = lambda *a: batch_pair_mi_cupy(*a)
    return cast(list, sweep_backend_grid(
        variants,
        {"n_samples": _BPMI_SWEEP_N_SAMPLES, "n_pairs": _BPMI_SWEEP_N_PAIRS_GRID},
        _make_batch_pair_mi_inputs,
        reference="njit_serial",
        repeats=5, equiv_rtol=tol[0], equiv_atol=tol[1],
    ))


def _batch_pair_mi_fallback_choice(n_samples: int, n_pairs: int) -> str:
    """Pre-sweep heuristic (the spec's dynamic fallback callable): the old CUDA_/CUPY_MIN_* GPU thresholds + availability; on CPU, parallel njit above a modest row
    count (below it the thread-spawn overhead loses to serial)."""
    if _CUPY_AVAIL and n_samples >= CUPY_MIN_ROWS and n_pairs >= CUPY_MIN_PAIRS:
        return "cupy"
    if _CUDA_AVAIL and n_samples >= CUDA_MIN_ROWS and n_pairs >= CUDA_MIN_PAIRS:
        return "cuda"
    return "njit_parallel" if n_samples >= 100_000 else "njit_serial"


def _batch_pair_mi_backend_choice(n_samples: int, n_pairs: int, *, operands: object = None) -> str:
    """Per-host backend (njit_serial/njit_parallel/cuda/cupy) for this (n_samples, n_pairs) via the spec's choose(); maps a legacy 'njit' region (pre serial/parallel
    split) to njit_parallel."""
    bc = _BPMI_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n_samples), n_pairs=int(n_pairs))
    return "njit_parallel" if bc == "njit" else bc


def _required_gpu_bytes(factors_data: np.ndarray, pair_a: np.ndarray, nbins: np.ndarray, classes_y: np.ndarray, freqs_y: np.ndarray) -> int:
    """Estimated device-resident bytes for one ``batch_pair_mi_cuda``/``batch_pair_mi_cupy`` call.

    ``factors_data`` is uploaded WHOLESALE (every column, not just the ones referenced by this pair chunk) and always as int32 regardless of its host dtype - that
    upload dominates the footprint at production scale (n=2.4M rows already needs ~4GB as int32, i.e. the entire VRAM budget of a 4GB card) and is invariant across
    chunks, so this must be checked BEFORE every cuda/cupy attempt, not just once.
    """
    n_pairs = int(pair_a.shape[0])
    return int(factors_data.size * 4 + n_pairs * (8 + 8 + 8) + nbins.size * 4 + classes_y.size * 4 + freqs_y.size * 8)


def _gpu_upload_fits(required_bytes: int, *, n_samples: int = 0, n_cols: int = 0, n_pairs: int = 0, context: str = "batch_pair_mi") -> bool:
    """Pre-flight VRAM check before launching a cuda/cupy pair-MI kernel - mirrors the ``_should_use_cuda`` guard pattern already used by ``_cmi_cuda.py`` / ``gpu.py``
    / ``hermite_fe`` / ``friend_graph_gpu.py`` / ``batch_mi_noise_gate_gpu.py`` / ``_permutation_null_pair_resident.py`` (this module was the one remaining GPU
    dispatch site without the guard). Two layers: the bytes the upload needs, with their margin (a tenth and 5 MB), against the VRAM free now as a cheap first pass,
    then the shared ABSOLUTE cushion floor from ``_fe_gpu_vram.fe_gpu_has_vram_cushion`` (>=1 GB free after the allocation, env-overridable via
    ``MLFRAME_FE_GPU_MIN_FREE_MB``) so every GPU dispatch site in this package agrees on one definition of "safe to launch".

    Why this matters (2026-07-10 wellbore 3M-row production crash): on a small-VRAM WDDM host, uploading an oversized array does NOT reliably raise a catchable CUDA
    OOM - WDDM can transparently over-subscribe device memory via host-paging, so the upload "succeeds" and the kernel launch then grinds through PCIe-paged memory
    for minutes before the OS kills the process with NO Python exception, no traceback, and no Windows Event Log trace (silent ``EXIT_CODE=1``, confirmed via a real
    2.4M-row/423-column production run). A pre-flight check is the only way to avoid entering that state at all; catching an exception afterward is too late because
    there may be none to catch.

    A REJECTION is always logged at WARNING with the full sizing context (rows/cols/pairs/dtype, requested
    GB, free/total VRAM) so a production run is diagnosable from the log alone - never a silent fallback.

    Permissive (``True``) whenever cupy/memGetInfo is unavailable, matching every sibling guard's fail-open contract for non-GPU / probe-failure hosts.
    """
    from mlframe.feature_selection.filters._device_budget import with_margin

    try:
        import cupy as cp

        free_b, total_b = cp.cuda.runtime.memGetInfo()
    except ImportError as _exc:
        logger.debug("_gpu_upload_fits fell back to its default after %s", type(_exc).__name__)
        return True  # no cupy: no GPU dispatch can happen, so there is nothing to guard
    except Exception as e:
        # A guard that cannot read free VRAM cannot say the upload fits; on a near-full card that is exactly the launch fault it prevents.
        logger.warning("%s._gpu_upload_fits: memGetInfo failed (%s: %s); refusing a %.2fGB GPU upload", context, type(e).__name__, e, required_bytes / 1024**3)
        return False
    if with_margin(required_bytes) > free_b:
        try:
            pool = cp.get_default_memory_pool()
            if int(pool.free_bytes()) > 0:
                pool.free_all_blocks()
                free_b, total_b = cp.cuda.runtime.memGetInfo()
        except Exception as e:
            logger.debug("%s._gpu_upload_fits: pool flush/re-probe failed (%s); keeping the prior free figure", context, e)
    if with_margin(required_bytes) > free_b:
        logger.warning(
            "%s: GPU upload REJECTED -- requested %.2fGB (n_samples=%d, n_cols=%d, n_pairs=%d, dtype=int32) "
            "does not fit the VRAM free now with its margin (%.2fGB free / %.2fGB total VRAM) -- routing to a "
            "row-chunked GPU path or CPU njit instead of risking a silent VRAM-oversubscription crash",
            context, required_bytes / 1024**3, n_samples, n_cols, n_pairs, free_b / 1024**3, total_b / 1024**3,
        )
        return False
    try:
        from mlframe.feature_selection.filters._fe_gpu_vram import fe_gpu_has_vram_cushion

        if not fe_gpu_has_vram_cushion(required_bytes):
            logger.warning(
                "%s: GPU upload REJECTED -- requested %.2fGB (n_samples=%d, n_cols=%d, n_pairs=%d, dtype=int32) "
                "would breach the absolute VRAM cushion floor (free=%.2fGB, total=%.2fGB) -- routing to a "
                "row-chunked GPU path or CPU njit instead of risking a silent VRAM-oversubscription crash",
                context, required_bytes / 1024**3, n_samples, n_cols, n_pairs, free_b / 1024**3, total_b / 1024**3,
            )
            return False
    except Exception as e:
        logger.warning("%s._gpu_upload_fits: VRAM cushion probe failed (%s: %s); refusing a %.2fGB GPU upload", context, type(e).__name__, e, required_bytes / 1024**3)
        return False
    return True


class _PairMiDispatch:
    """One ``dispatch_batch_pair_mi`` call: the inputs, the VRAM verdict and the backends it can try, in the order the dispatcher prefers them."""

    def __init__(self, factors_data: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray, classes_y: np.ndarray, freqs_y: np.ndarray) -> None:
        self.args = (factors_data, pair_a, pair_b, nbins, classes_y, freqs_y)
        self.n_samples = int(factors_data.shape[0])
        n_cols = int(factors_data.shape[1]) if factors_data.ndim == 2 else 0
        self.n_pairs = int(pair_a.shape[0])
        req_bytes = _required_gpu_bytes(factors_data, pair_a, nbins, classes_y, freqs_y)
        self.vram_ok = _gpu_upload_fits(req_bytes, n_samples=self.n_samples, n_cols=n_cols, n_pairs=self.n_pairs)
        self._try_shared_fused = _dispatch_batch_pair__step1_def_try_cuda(nbins, self.n_pairs, pair_a, pair_b, freqs_y, factors_data, classes_y)

    def try_feature_major(self) -> tuple[np.ndarray, str] | None:
        """The feature-major byte-code kernel (coalesced reads: about 5 microseconds per pair of 100000 rows against about 100 for the row-major kernels); ``None`` when the codes do
        not fit bytes or the histogram not the shared-memory budget, so the row-major kernels run."""
        if not _CUPY_AVAIL:
            return None
        try:
            from ._batch_pair_mi_cuda_fm import batch_pair_mi_cuda_feature_major

            return batch_pair_mi_cuda_feature_major(*self.args), "cuda"  # same backend family as the row-major CUDA kernels; callers log the tag only
        except (ValueError, RuntimeError) as e:
            if type(e).__module__.split(".")[0] in ("cupy", "numba"):
                log_throttle(logger, "batch_pair_mi_cuda_fm_failure", logging.WARNING, "batch_pair_mi feature-major kernel failed (%s: %s); using the row-major kernels", type(e).__name__, e)
            else:
                logger.debug("batch_pair_mi: feature-major kernel declined this shape (%s); using the row-major kernels", e)
        except Exception as e:  # a driver or kernel fault: the row-major kernels give the same answer
            log_throttle(logger, "batch_pair_mi_cuda_fm_failure", logging.WARNING, "batch_pair_mi feature-major kernel failed (%s: %s); using the row-major kernels", type(e).__name__, e)
        return None

    def static_kernel_accepts(self) -> bool:
        """Whether the STATIC shared-memory kernel (``batch_pair_mi_cuda``) accepts this shape: it caps the target at ``MAX_Y_BINS_CUDA`` classes and the largest pair
        joint at ``MAX_JOINT_BINS_CUDA`` cells. A wider shape is served by the dynamic-shared-memory / row-chunked kernels, so the caller goes there directly instead
        of provoking the kernel's ``ValueError`` and logging it as a failure."""
        _fd, pair_a, pair_b, nbins, _cy, freqs_y = self.args
        if int(freqs_y.shape[0]) > MAX_Y_BINS_CUDA:
            return False
        if int(pair_a.shape[0]) == 0:
            return True
        return int(np.max(nbins[pair_a].astype(np.int64) * nbins[pair_b].astype(np.int64))) <= MAX_JOINT_BINS_CUDA

    def njit_prange(self) -> tuple[np.ndarray, str]:
        """The parallel CPU kernel (tag ``"njit"``)."""
        return _batch_pair_mi_cols(*self.args), "njit"

    def njit_serial(self) -> tuple[np.ndarray, str]:
        """The serial CPU kernel (tag stays ``"njit"``)."""
        return batch_pair_mi_njit_serial(*self.args), "njit"

    def try_row_chunked(self, reason: str) -> tuple[np.ndarray, str] | None:
        """Attempt the row-chunked CUDA kernel; returns None (falls through to CPU) on any failure."""
        if not _CUDA_AVAIL:
            return None
        try:
            mi = batch_pair_mi_cuda_row_chunked(*self.args)
            logger.info("batch_pair_mi: %s -- completed via row-chunked CUDA (GPU speed preserved, VRAM-safe)", reason)
            return mi, "cuda_row_chunked"
        except Exception as e:
            log_throttle(logger, "batch_pair_mi_row_chunked_failed", logging.WARNING, "batch_pair_mi: row-chunked CUDA also failed (%s: %s) -- falling back to CPU njit", type(e).__name__, e)
            return None

    def cuda_fallbacks(self, shared_reason: str, chunked_reason: str) -> tuple[np.ndarray, str] | None:
        """The single-launch shared-fused kernel, then the row-chunked one; ``None`` when neither produced a result."""
        result = self._try_shared_fused(shared_reason)
        if result is not None:
            return cast("tuple[np.ndarray, str]", result)
        return self.try_row_chunked(chunked_reason)

    def forced(self, force_backend: str) -> tuple[np.ndarray, str]:
        """Honour an explicit ``force_backend`` (``'cuda'`` / ``'cupy'``) as far as possible, warning on every downgrade, and end on the CPU kernel."""
        result: tuple[np.ndarray, str] | None = None
        if force_backend == "cuda" and _CUDA_AVAIL:
            result = self._forced_cuda()
        elif force_backend == "cupy":
            result = self._forced_cupy()
        elif force_backend == "cuda":
            # The forced-CUDA branch above is entered only when _CUDA_AVAIL; without it the request disappeared just as quietly.
            log_throttle(logger, "batch_pair_mi_forced_cuda_unavailable", logging.WARNING, "batch_pair_mi: forced cuda backend requested but numba.cuda is unavailable -- falling back to CPU njit")
        else:
            log_throttle(
                logger, "batch_pair_mi_unknown_force_backend", logging.WARNING,
                "batch_pair_mi: force_backend=%r is not one of 'cuda'/'cupy' -- falling back to CPU njit",
                force_backend,
            )
        return result if result is not None else self.njit_prange()

    def _forced_cuda(self) -> tuple[np.ndarray, str] | None:
        """A forced CUDA request: the full-upload kernel when it fits VRAM, with the shared-fused / row-chunked fallbacks."""
        if not self.vram_ok:
            # the int32 row-major upload is what does not fit; the feature-major kernel moves bytes and streams column blocks itself (about 20x the row-chunked kernel per pair)
            fm = self.try_feature_major()
            if fm is not None:
                return fm
            return self.try_row_chunked("forced CUDA backend requested but full upload does not fit VRAM")
        fm = self.try_feature_major()
        if fm is not None:
            return fm
        if not self.static_kernel_accepts():
            return self.cuda_fallbacks(
                "shape exceeds the static shared-memory caps (served by the dynamic-shared-memory kernel)",
                "shape exceeds the static shared-memory caps and the shared-fused kernel declined it",
            )
        try:
            return batch_pair_mi_cuda(*self.args), "cuda"
        except Exception as e:
            log_throttle(logger, "batch_pair_mi_forced_cuda_failed", logging.WARNING, "batch_pair_mi: forced CUDA backend failed (%s: %s) -- trying single-launch shared-fused CUDA", type(e).__name__, e)
            return self.cuda_fallbacks(
                "forced CUDA backend failed on the full-upload path",
                "forced CUDA backend and shared-fused CUDA both failed on the full-upload path",
            )

    def _forced_cupy(self) -> tuple[np.ndarray, str] | None:
        """A forced cupy request.

        Split from the availability/VRAM conditions on purpose. As one `elif ... and _CUPY_AVAIL and _vram_ok`, a forced-cupy request that could not be honoured matched
        no branch and fell straight through to the njit return with NO log at all -- a caller benchmarking or pinning a backend got the CPU kernel, and only the
        returned backend_name said so, which many call sites discard. The forced-CUDA branch already warns on every downgrade; this one matches it.
        """
        if _CUPY_AVAIL and self.vram_ok:
            try:
                return batch_pair_mi_cupy(*self.args), "cupy"
            except Exception as e:
                log_throttle(logger, "batch_pair_mi_forced_cupy_failed", logging.WARNING, "batch_pair_mi: forced cupy backend failed (%s: %s) -- falling back to CPU njit", type(e).__name__, e)
            return None
        log_throttle(
            logger, "batch_pair_mi_forced_cupy_not_honoured", logging.WARNING,
            "batch_pair_mi: forced cupy backend requested but not honoured (%s) -- falling back to CPU njit",
            "cupy is unavailable" if not _CUPY_AVAIL else "the estimate says the upload does not fit VRAM",
        )
        return None

    def tuned(self) -> tuple[np.ndarray, str]:
        """Per-host backend (njit/cuda/cupy) from the kernel_tuning_cache via the shared get_or_tune orchestrator; measurement-backed fallback = the old
        CUDA_/CUPY_MIN_* thresholds. Guarded by live availability (the tuning host had the backend; a reader may not) - preserves the original
        cupy-then-cuda-then-njit preference order."""
        choice = _batch_pair_mi_backend_choice(self.n_samples, self.n_pairs)
        if choice == "cupy" and _CUPY_AVAIL and self.vram_ok:
            try:
                return batch_pair_mi_cupy(*self.args), "cupy"
            except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
                log_throttle(logger, "batch_pair_mi_cupy_failed", logging.WARNING, "batch_pair_mi: cupy backend failed (%s: %s) -- falling through to CUDA/njit", type(e).__name__, e)
        if choice == "cuda" and _CUDA_AVAIL:
            result = self._tuned_cuda()
            if result is not None:
                return result
        # CPU: serial vs parallel njit per the tuned choice (tag stays "njit").
        if choice == "njit_serial":
            return self.njit_serial()
        return self.njit_prange()

    def _tuned_cuda(self) -> tuple[np.ndarray, str] | None:
        """The size-heuristic CUDA pick: the full-upload kernel when it fits VRAM, with the shared-fused / row-chunked fallbacks."""
        if not self.vram_ok:
            # the int32 row-major upload is what does not fit; the feature-major kernel moves bytes and streams column blocks itself (about 20x the row-chunked kernel per pair)
            fm = self.try_feature_major()
            if fm is not None:
                return fm
            return self.try_row_chunked("size-heuristic picked CUDA but full upload does not fit VRAM")
        fm = self.try_feature_major()
        if fm is not None:
            return fm
        if not self.static_kernel_accepts():
            return self.cuda_fallbacks(
                "shape exceeds the static shared-memory caps (served by the dynamic-shared-memory kernel)",
                "shape exceeds the static shared-memory caps and the shared-fused kernel declined it",
            )
        try:
            return batch_pair_mi_cuda(*self.args), "cuda"
        except Exception as e:
            # The comment below names three causes and this handler treated them identically. A shape-guard trip is expected, cheap and PERMANENT for that shape, so it stays
            # at debug; a driver fault or a kernel bug is neither, and the fallback keeps the answer correct, which is exactly why a genuine regression would otherwise never
            # be noticed. `_is_shape_guard` separates them.
            _is_shape_guard = isinstance(e, ValueError) and ("shared" in str(e).lower() or "exceed" in str(e).lower())
            if _is_shape_guard:
                logger.debug("batch_pair_mi_cuda shape guard tripped for this shape, falling back to the next backend: %s", e)
            else:
                log_throttle(
                    logger,
                    "batch_pair_mi_cuda_runtime_failure",
                    logging.WARNING,
                    "batch_pair_mi_cuda failed with %s (%s) -- NOT a shape-guard trip; falling back to the "
                    "next backend. The result stays correct, so this would otherwise be invisible.",
                    type(e).__name__,
                    e,
                )
            # Shape guard tripped (most commonly max_joint/n_classes_y exceeding the STATIC shared-memory kernel's compile-time caps) or a runtime/driver fault -> try the
            # single-launch shared-fused kernel (sidesteps the static caps via opt-in dynamic shared memory, still one launch regardless of VRAM pressure), then row-chunked
            # CUDA, then CPU. Broadened from ``(ValueError, RuntimeError)``: numba's ``CudaAPIError``/``CudaDriverError`` derive directly from ``Exception``, not
            # ``RuntimeError``, so a genuine CUDA driver fault used to skip this handler and propagate to the caller uncaught.
            return self.cuda_fallbacks(
                "full-upload CUDA kernel raised (shape exceeds static shared-memory caps)",
                "full-upload CUDA kernel and shared-fused CUDA both raised",
            )


def _shared_fit_mask(pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray, n_classes_y: int) -> "np.ndarray | None":
    """``True`` for the pairs whose joint histogram (``nbins[a] * nbins[b]`` cells times the target classes) fits the dynamic shared memory of the feature-major / shared-fused kernels, when the set MIXES
    pairs that fit with pairs that do not; ``None`` when every pair fits, none does, or the set is empty.

    The kernels size one shared histogram for the LARGEST pair of the launch, so a single wide pair (two columns of 48 bins against 10 classes) used to send the whole chunk of tens of thousands of
    pairs to the row-chunked kernel that reads the row-major matrix with a stride (25.0 s for 79800 pairs of 100000 rows against 0.6 s when the 66 wide pairs are set apart; the counts are exact
    integers, so the MI of every pair is the same double either way)."""
    if pair_a.shape[0] < 2:
        return None
    joint = np.asarray(nbins)[pair_a].astype(np.int64) * np.asarray(nbins)[pair_b].astype(np.int64)
    widest = int(joint.max())
    if shared_fused_kernel_fits_budget(widest, n_classes_y) > 0 or shared_fused_kernel_fits_budget(1, n_classes_y) == 0:
        return None
    low, high = 1, widest
    while low < high:  # the largest joint cardinality that fits: the budget is monotone in it
        mid = (low + high + 1) // 2
        if shared_fused_kernel_fits_budget(mid, n_classes_y) > 0:
            low = mid
        else:
            high = mid - 1
    fits = joint <= low
    return fits if bool(fits.any()) and not bool(fits.all()) else None


#: The pairs' columns are gathered when they are at most this share of the matrix's columns (a gather of most of them would copy the matrix for nothing).
_COMPACT_MAX_SHARE = 0.25


def _referenced_columns(
    factors_data: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray
) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None":
    """``(codes, pair_a, pair_b, nbins)`` over only the columns the pairs read (gathered, the pairs renumbered, the bin counts taken), or ``None`` when they are more than
    ``_COMPACT_MAX_SHARE`` of the columns or no device kernel is available.

    A pair's MI reads its two columns only, so the result is the same. The device kernels upload the whole matrix as int32: the 100000 x 10000 fit asked for 3.74 GB to score 10 pairs
    (refused, scored on the host); the 20 columns they read are 8 MB."""
    if not (_CUDA_AVAIL or _CUPY_AVAIL) or np.ndim(factors_data) != 2 or int(np.size(pair_a)) == 0:
        return None
    used = np.unique(np.concatenate([np.asarray(pair_a, dtype=np.int64), np.asarray(pair_b, dtype=np.int64)]))
    if used.size > _COMPACT_MAX_SHARE * int(factors_data.shape[1]):
        return None
    from ._fe_frame_device_store import select_columns

    codes = select_columns(factors_data, used)
    new_a = np.searchsorted(used, np.asarray(pair_a, dtype=np.int64)).astype(np.asarray(pair_a).dtype, copy=False)
    new_b = np.searchsorted(used, np.asarray(pair_b, dtype=np.int64)).astype(np.asarray(pair_b).dtype, copy=False)
    return codes, new_a, new_b, np.ascontiguousarray(np.asarray(nbins)[used])


def dispatch_batch_pair_mi(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    force_backend: str | None = None,
) -> tuple[np.ndarray, str]:
    """Pick the fastest backend by (n_samples, n_pairs) heuristic and run it.

    Returns ``(mi_array, backend_name)`` so callers can log which path fired. ``force_backend in {"njit", "cuda", "cupy"}`` overrides the heuristic.

    When the FULL upload would not safely fit in free VRAM (see :func:`_gpu_upload_fits`) but CUDA IS available, routes to :func:`batch_pair_mi_cuda_row_chunked` -
    a row-chunked GPU path that still gets the GPU speed win by uploading ``factors_data`` in VRAM-sized row-blocks and accumulating the joint histogram across them
    (bit-identical result; see that function's docstring). Only fully drops to the CPU njit kernel when even that fails (no CUDA, or a genuine runtime/driver
    fault) - a slower CORRECT result is still preferred over ever risking the silent-crash upload, but "slower" no longer means "no GPU at all" whenever CUDA is
    present.
    """
    from ._gpu_policy import gpu_globally_disabled

    if gpu_globally_disabled():
        # MLFRAME_DISABLE_GPU=1 / CUDA_VISIBLE_DEVICES="" is the project-wide "no GPU on this run" override (see _gpu_policy.py's module docstring); it must win even over
        # an explicit force_backend="cuda"/"cupy" caller request - that is the whole point of the switch.
        return _batch_pair_mi_cols(factors_data, pair_a, pair_b, nbins, classes_y, freqs_y), "njit"
    compact = _referenced_columns(factors_data, pair_a, pair_b, nbins)
    if compact is not None:
        factors_data, pair_a, pair_b, nbins = compact

    if (force_backend is None or force_backend.lower() == "cuda") and _CUDA_AVAIL and _CUPY_AVAIL:
        # the all-pairs table of the FE step asks for the CUDA backend by name: the split applies to that request as well (both parts are asked for the same backend)
        fits = _shared_fit_mask(pair_a, pair_b, nbins, int(freqs_y.shape[0]))
        if fits is not None:
            # Intentional float64: pair MI statistic returned at full precision (the kernels' double output)
            mi = np.empty(pair_a.shape[0], dtype=np.float64)
            mi[fits], tag_fit = dispatch_batch_pair_mi(factors_data, pair_a[fits], pair_b[fits], nbins, classes_y, freqs_y, force_backend)
            mi[~fits], tag_wide = dispatch_batch_pair_mi(factors_data, pair_a[~fits], pair_b[~fits], nbins, classes_y, freqs_y, force_backend)
            return mi, (tag_fit if int(fits.sum()) >= int((~fits).sum()) else tag_wide)
    if force_backend is None and _CUDA_AVAIL and _CUPY_AVAIL:
        fits = _shared_fit_mask(pair_a, pair_b, nbins, int(freqs_y.shape[0]))
        if fits is not None:
            # Intentional float64: pair MI statistic returned at full precision (the kernels' double output)
            mi = np.empty(pair_a.shape[0], dtype=np.float64)
            mi[fits], tag_fit = dispatch_batch_pair_mi(factors_data, pair_a[fits], pair_b[fits], nbins, classes_y, freqs_y)
            mi[~fits], tag_wide = dispatch_batch_pair_mi(factors_data, pair_a[~fits], pair_b[~fits], nbins, classes_y, freqs_y)
            return mi, (tag_fit if int(fits.sum()) >= int((~fits).sum()) else tag_wide)
    run = _PairMiDispatch(factors_data, pair_a, pair_b, nbins, classes_y, freqs_y)
    # Explicit override
    if force_backend is not None:
        return run.forced(force_backend.lower())
    return run.tuned()


def _dispatch_batch_pair__step1_def_try_cuda(nbins, n_pairs, pair_a, pair_b, freqs_y, factors_data, classes_y):
    """Step 1 of dispatch_batch_pair_mi: lines starting at ``def _try_cuda_shared_fused(reason: str) -> tuple[np.ndarray, str] / No``."""
    def _try_cuda_shared_fused(reason: str) -> tuple[np.ndarray, str] | None:
        """Attempt the single-launch dynamic-shared-memory CUDA kernel; returns None (falls through to
        row-chunked CUDA) on any failure or when the shape exceeds the opt-in shared-memory budget.

        Requires the FULL ``factors_data`` to already fit VRAM (same precondition as
        :func:`batch_pair_mi_cuda`, checked by the caller's ``_vram_ok``) - unlike the row-chunked
        kernel this one does not chunk rows, only sidesteps the static-shared-memory kernel's ``MAX_JOINT_BINS_CUDA``/``MAX_Y_BINS_CUDA`` compile-time caps via opt-in
        dynamic shared memory. Preferred over row-chunked whenever it fits: ONE launch regardless of free VRAM (the row-chunked path's launch count grows with VRAM
        pressure - 151+ launches measured at 200MB free for a production-shape 85k-pair call, vs this kernel's constant 1), see
        ``_batch_pair_mi_cuda_shared_fused.py``'s module docstring for the full writeup and ``bench_batch_pair_mi_shared_fused.py`` for the A/B numbers.
        """
        if not _CUDA_AVAIL or not _CUPY_AVAIL:
            return None
        try:
            nbins_i = np.asarray(nbins)
            max_joint = int((nbins_i[pair_a].astype(np.int64) * nbins_i[pair_b].astype(np.int64)).max()) if n_pairs else 0
        except Exception as e:
            # best-effort: the shared-fused CUDA path is optional; a failed cardinality probe skips it and the row-chunked path runs.
            logger.debug("batch_pair_mi: max-joint-cardinality probe failed (%s: %s) -- skipping shared-fused CUDA", type(e).__name__, e)
            return None
        if shared_fused_kernel_fits_budget(max_joint, int(freqs_y.shape[0])) == 0:
            return None
        try:
            mi = batch_pair_mi_cuda_shared_fused(factors_data, pair_a, pair_b, nbins, classes_y, freqs_y)
            logger.info("batch_pair_mi: %s -- completed via single-launch shared-fused CUDA (max_joint=%d)", reason, max_joint)
            return mi, "cuda_shared_fused"
        except Exception as e:
            log_throttle(logger, "batch_pair_mi_shared_fused_failed", logging.WARNING, "batch_pair_mi: shared-fused CUDA failed (%s: %s) -- trying row-chunked CUDA", type(e).__name__, e)
            return None
    return _try_cuda_shared_fused


def _free_ram_bytes_for_chunking() -> int:
    """Best-effort free physical RAM in bytes; conservative fallback if psutil is missing. Mirrors ``_mrmr_sis_screen._free_ram_bytes`` - duplicated (not imported) to
    avoid a cross-package import cycle (``_mrmr_sis_screen`` itself lazily imports sibling FE modules that can reach this file)."""
    try:
        return host_memory()[0]
    except Exception as e:
        logger.debug("psutil unavailable for free-RAM probe (%s: %s) -- using 2 GB conservative fallback", type(e).__name__, e)
        return 2 * 1024**3  # 2 GB conservative fallback


def _fallback_pair_chunk_size(free_bytes: int) -> int:
    """Measurement-backed default pairs-per-chunk from free RAM alone.

    Per chunk we hold, at most simultaneously: two int64 id arrays (``pair_a``/``pair_b``) and one double precision output array, i.e. ``chunk_pairs * (8 + 8 + 8)``
    bytes, plus per-backend transient overhead (the CUDA/CuPy paths additionally stage a same-sized device-resident buffer). Budget conservatively at ~1/16 of free
    RAM for the transient so this never competes meaningfully with the caller's own ``data``/``cached_MIs`` state. Clamped to a sane [50_000, 20_000_000] pairs.
    """
    budget = max(1, free_bytes // 16)
    chunk = int(budget // 48)  # 3 arrays * 8 bytes * ~2x safety headroom
    return int(np.clip(chunk, 50_000, 20_000_000))


def _choose_pair_chunk_size(free_bytes: int) -> int:
    """Look the pairs-per-chunk up in the kernel_tuning_cache keyed on a free-RAM bucket; fall back to the measured analytic default. Mirrors
    ``_mrmr_sis_screen._choose_chunk_width``'s pattern - this is a MEMORY-SAFETY bound (never hardcoded), not a throughput choice; the throughput-critical decision
    (which backend: njit/cuda/cupy) remains fully delegated to :func:`dispatch_batch_pair_mi` per chunk, which is already kernel_tuning_cache-driven via
    ``_batch_pair_mi_backend_choice``."""
    gb = max(1, int(free_bytes // (1024**3)))
    ram_bucket = int(gb.bit_length())
    fb = _fallback_pair_chunk_size(free_bytes)
    try:
        from pyutilz.performance.kernel_tuning.cache import KernelTuningCache

        ktc = KernelTuningCache.load_or_create()
        hit = ktc.lookup("mrmr_batch_pair_mi_chunk_size", ram_bucket=ram_bucket)
        if hit and "chunk_pairs" in hit:
            return int(np.clip(int(hit["chunk_pairs"]), 50_000, 20_000_000))
        try:
            ktc.update(
                "mrmr_batch_pair_mi_chunk_size",
                axes=["ram_bucket"],
                regions=[{"ram_bucket": ram_bucket, "chunk_pairs": fb}],
            )
        except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
            import logging

            logging.getLogger(__name__).debug("suppressed in batch_pair_mi_gpu.py (chunk-size cache update): %s", e)
    except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
        import logging

        logging.getLogger(__name__).debug("suppressed in batch_pair_mi_gpu.py (chunk-size cache lookup): %s", e)
    return fb


def _iter_upper_triangle_pair_chunks(k: int, chunk_pairs: int):
    """Yield ``(a_pos, b_pos)`` int64 POSITION arrays (0-based positions into a length-``k`` id list) for successive row-blocks of the upper-triangle pair space
    (``a_pos < b_pos``), each containing at most ``chunk_pairs`` pairs.

    Never materialises the full ``C(k, 2)`` pair list: each row ``i`` contributes ``k - 1 - i`` pairs via a plain ``np.arange``, so the per-chunk cost is
    ``O(chunk_pairs)`` and the total cost across the whole generator is ``O(k + total_pairs)`` - the same asymptotic work an exhaustive pairwise scan requires
    regardless of implementation, with peak memory bounded by ``chunk_pairs`` instead of ``C(k, 2)``.
    """
    if k < 2 or chunk_pairs < 1:
        return
    i = 0
    while i < k - 1:
        rows: list[int] = []
        cum = 0
        while i < k - 1 and cum < chunk_pairs:
            rows.append(i)
            cum += k - 1 - i
            i += 1
        row_ids = np.asarray(rows, dtype=np.int64)
        counts = (k - 1 - row_ids).astype(np.int64)
        a_pos = np.repeat(row_ids, counts)
        b_pos = np.concatenate([np.arange(r + 1, k, dtype=np.int64) for r in rows])
        yield a_pos, b_pos


def _dispatch_batch_pair_mi_chunked_uncached(
    factors_data: np.ndarray,
    ids: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    force_backend: str | None = None,
    max_pairs_per_chunk: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Full-upper-triangle batch pair-MI over ``ids`` (all-pairs among ``ids``), processed in RAM-bounded
    row-block chunks so peak memory never scales with ``C(len(ids), 2)``.

    Replaces the previous pattern of building the full ``pair_a``/``pair_b``/output arrays via ``np.triu_indices`` up front (``O(k^2)`` memory - infeasible past a
    few thousand columns; at k=100_000, ``C(k,2)`` ~= 5e9 pairs would need ~120 GB just for the index/output arrays). Each chunk is still dispatched through the
    existing :func:`dispatch_batch_pair_mi` (so backend selection stays fully kernel_tuning_cache-driven, per-chunk); only the ENUMERATION of which pairs to compute
    is chunked.

    Returns ``(pair_a_ids, pair_b_ids, mi_values, backend_counts)`` where ``pair_a_ids``/``pair_b_ids`` are the actual column ids (not positions) and
    ``backend_counts`` maps backend name -> number of chunks that ran on it (for logging; a mixed-backend run is possible if a GPU chunk fails mid-sweep and the
    per-chunk call falls through to CPU).
    """
    ids_arr = np.asarray(ids, dtype=np.int64)
    k = int(ids_arr.shape[0])
    if k < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=_crit_np_dtype()), {}

    chunk_pairs = int(max_pairs_per_chunk) if max_pairs_per_chunk is not None and max_pairs_per_chunk > 0 else _choose_pair_chunk_size(_free_ram_bytes_for_chunking())
    chunk_pairs = max(1, chunk_pairs)

    a_out: list[np.ndarray] = []
    b_out: list[np.ndarray] = []
    mi_out: list[np.ndarray] = []
    backend_counts: dict[str, int] = {}

    for a_pos, b_pos in _iter_upper_triangle_pair_chunks(k, chunk_pairs):
        pair_a = ids_arr[a_pos]
        pair_b = ids_arr[b_pos]
        mi_chunk, backend_used = dispatch_batch_pair_mi(
            factors_data=factors_data,
            pair_a=pair_a,
            pair_b=pair_b,
            nbins=nbins,
            classes_y=classes_y,
            freqs_y=freqs_y,
            force_backend=force_backend,
        )
        a_out.append(pair_a)
        b_out.append(pair_b)
        mi_out.append(mi_chunk)
        backend_counts[backend_used] = backend_counts.get(backend_used, 0) + 1

    if not a_out:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=_crit_np_dtype()), {}

    return (
        np.concatenate(a_out),
        np.concatenate(b_out),
        np.concatenate(mi_out),
        backend_counts,
    )


_CHUNKED_MI_MEMO = ContentMemo(max_entries=4)  # (pair_a, pair_b, mi, backend_counts) of the newest large requests, by input content
_CHUNKED_MI_MEMO_MIN_WORK = 50_000_000  # pairs x rows from which hashing the inputs to catch a repeat is worth it


def dispatch_batch_pair_mi_chunked(
    factors_data: np.ndarray,
    ids: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    force_backend: str | None = None,
    max_pairs_per_chunk: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """:func:`_dispatch_batch_pair_mi_chunked_uncached` with the result of a large request remembered by the content of its inputs.

    The adaptive retry of an FE step scores the same all-pairs table again over the same columns; the table is a pure function of the codes, the column ids, the bin counts and the target, so the
    second request is answered from the first (a copy: a caller cannot change the stored table). Requests below ``_CHUNKED_MI_MEMO_MIN_WORK`` pair-rows are not hashed. See the uncached
    function for the contract.
    """
    k = int(shape_of(ids)[0])
    if k * (k - 1) // 2 * int(factors_data.shape[0]) < _CHUNKED_MI_MEMO_MIN_WORK:
        return _dispatch_batch_pair_mi_chunked_uncached(factors_data, ids, nbins, classes_y, freqs_y, force_backend, max_pairs_per_chunk)
    from ._gpu_policy import gpu_globally_disabled

    key = _CHUNKED_MI_MEMO.key([factors_data, ids, nbins, classes_y, freqs_y], force_backend, max_pairs_per_chunk, bool(gpu_globally_disabled()))
    hit = _CHUNKED_MI_MEMO.get(key)
    if hit is not None:
        remembered: tuple[np.ndarray, np.ndarray, np.ndarray, dict] = hit
        return remembered
    result = _dispatch_batch_pair_mi_chunked_uncached(factors_data, ids, nbins, classes_y, freqs_y, force_backend, max_pairs_per_chunk)
    _CHUNKED_MI_MEMO.put(key, result)
    return result


# Register with the @kernel_tuner registry so retune_all / mlframe-tune-kernels discover + batch-tune batch_pair_mi. GPU-capable (cuda/cupy backends).
from pyutilz.performance.kernel_tuning.registry import kernel_tuner
from typing import cast
from mlframe.feature_selection.filters._lazy_host_codes import shape_of

_BPMI_SPEC = kernel_tuner(
    kernel_name="batch_pair_mi",
    variant_fns=(batch_pair_mi_njit_serial, batch_pair_mi_njit_prange),  # CPU bodies; GPU covered by salt
    tuner=_run_batch_pair_mi_sweep,
    axes={"n_samples": list(_BPMI_SWEEP_N_SAMPLES), "n_pairs": list(_BPMI_SWEEP_N_PAIRS_GRID)},
    fallback=_batch_pair_mi_fallback_choice,  # callable (n_samples, n_pairs) -> str
    gpu_capable=True,
    salt=_BPMI_SALT,
    cli_label="batch_pair_mi",
)


__all__ = [
    "batch_pair_mi_njit_prange",
    "batch_pair_mi_cuda",
    "batch_pair_mi_cupy",
    "dispatch_batch_pair_mi",
    "dispatch_batch_pair_mi_chunked",
    "_CUDA_AVAIL",
    "_CUPY_AVAIL",
]
