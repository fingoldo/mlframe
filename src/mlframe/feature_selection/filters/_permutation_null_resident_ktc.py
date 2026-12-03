"""KTC crossover for the resident-GPU maxT permutation-null pooled gain floor (iter16, 2026-06-23).

Gates ``_permutation_null_resident.pooled_gain_floor_perms_cupy`` (resident GPU histogram+MI+max) against
the host ``_permutation_null._pooled_gain_floor_perms_njit`` it replaces. Per
``feedback_use_kernel_tuning_cache_for_gpu`` the engage/skip decision is NOT a hardcoded threshold: a
``kernel_tuner`` sweeps both paths over an (n, ncand, nperm) grid and records, per region, which is faster.
The resident path engages only where MEASURED faster; otherwise the caller stays on the exact njit kernel.

HONEST EXPECTATION (GTX 1050 Ti, 6 SMs): the floor's work is (nperm * ncand * n) histogram cells. The
resident path amortises its single H2D + launch only at LARGE total work (wide pools p>=64 and/or n>=300k);
the production tabular F2 floor (ncand<=9, nperm=200, n=100k) is likely sub-crossover -> the sweep keeps it
on CPU, which is correct (the njit kernel is already sub-second there). The two paths differ only in FP
reduction order of the per-cell entropy (~1e-15) and the host owns the final ``np.quantile``, so they are
selection-equivalent; the sweep's equivalence tol is loosened accordingly and it ranks by WALL.

CPU/no-cupy host: the sweep never runs, ``.choose()`` returns "njit", and the caller takes the exact host path.
"""
from __future__ import annotations

import importlib
import logging

import numpy as np
from typing import cast
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# (n, ncand, nperm) grid. ncand spans the narrow tabular floor (ncand~8) up to wide embedding/TF-IDF pools
# (ncand>=128) where the resident histogram amortises its launch; nperm spans the legacy 25 and the default
# 200. Default fallback keeps the un-tuned host path (njit) - the resident path is OPT-IN-BY-MEASUREMENT.
_PERMNULL_SWEEP_N = [50_000, 100_000, 300_000]
_PERMNULL_SWEEP_NCAND = [8, 64, 256]
_PERMNULL_SWEEP_NPERM = [25, 200]
_PERMNULL_SALT = 2  # bumped to invalidate any region tuned under the old (far too loose) 5e-2 equivalence tol


def permnull_use_resident(n: int, ncand: int, nperm: int, *, operands: object = None) -> bool:
    """Per-host engage decision for the resident-GPU permutation-null floor, from the kernel_tuning_cache.

    Returns ``True`` (use the resident GPU path) only on a measured-faster cache hit; ``False`` on a miss /
    no-cupy / lookup failure (caller stays on the exact host njit kernel). Each axis snaps to the nearest
    swept bucket. STRICT GPU mode (``MLFRAME_FE_GPU_STRICT=1``, diagnostic, default OFF) forces the resident
    path: the two paths differ only in FP reduction order (~1e-15) -> selection-equivalent."""
    # The global GPU opt-out outranks both the tuning cache and STRICT mode: a measured "resident is faster"
    # verdict says nothing about a run that asked for no GPU at all. Checked live rather than through the
    # memoised _cuda_usable() probe, which freezes whatever the environment said at its first call.
    from ._gpu_policy import gpu_globally_disabled

    if gpu_globally_disabled():
        return False
    try:
        from ._fe_gpu_strict import fe_gpu_strict_enabled
        if fe_gpu_strict_enabled(n=int(n), p=int(ncand)):
            return True
    except Exception as e:  # nosec B110 - optional dependency import guard
        logger.debug("fe_gpu_strict_enabled() check failed, continuing to the crossover-based decision: %s", e)
    if _PERMNULL_SPEC is None:
        return False
    nb = min(_PERMNULL_SWEEP_NCAND, key=lambda b: abs(b - int(ncand)))
    pb = min(_PERMNULL_SWEEP_NPERM, key=lambda b: abs(b - int(nperm)))
    try:
        choice = _PERMNULL_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n), ncand=int(nb), nperm=int(pb))
    except Exception as e:
        log_throttle(logger, "_permutation_null_resident_ktc.permnull_use_resident", logging.WARNING, "permnull_use_resident: KTC choose() failed, caller stays on the exact host njit kernel: %s", e)
        return False
    return bool(choice == "resident")


def _make_permnull_inputs(dims: dict):
    """An (n, ncand, nperm) host workload shaped like a maxT floor call: per-candidate scaled X-codes, the
    K target shuffles, and the invariant marginal terms - the SAME arguments both kernels receive, so the
    crossover measured is the histogram+MI+max work the floor routes (gen-agnostic)."""
    n = int(dims["n_samples"])
    ncand = int(dims["ncand"])
    nperm = int(dims["nperm"])
    nbins_x = 16
    nbins_y = 10
    rng = np.random.default_rng(0)
    x = rng.integers(0, nbins_x, size=(ncand, n)).astype(np.int64)
    y = rng.integers(0, nbins_y, size=n).astype(np.int32)
    scaled_codes = [(x[j] * nbins_y).astype(np.int32) for j in range(ncand)]
    scaled_flat = np.concatenate(scaled_codes)
    offsets = np.arange(ncand + 1, dtype=np.int64) * n
    joint_card = np.full(ncand, nbins_x * nbins_y, dtype=np.int64)
    inv_n = 1.0 / n
    # Intentional float64: plug-in entropy count accumulator (sums of log-probabilities) shared with the MI null.
    y_counts = np.bincount(y, minlength=nbins_y).astype(np.float64)
    py = y_counts[y_counts > 0] * inv_n
    h_y = float(-(py * np.log(py)).sum())
    # Intentional float64: per-candidate entropy accumulator, same plug-in scale as h_y.
    h_x = np.empty(ncand, dtype=np.float64)
    for j in range(ncand):
        # Intentional float64: plug-in count accumulator for the candidate marginal.
        xc = np.bincount(x[j], minlength=nbins_x).astype(np.float64)
        px = xc[xc > 0] * inv_n
        h_x[j] = float(-(px * np.log(px)).sum())
    # Intentional float64: Miller-Madow bias term subtracted from f64 MI sums; same scale as the accumulators above.
    mm_bias = np.full(ncand, (nbins_x - 1) * (nbins_y - 1) / (2.0 * n), dtype=np.float64)
    y_perm = y.copy()
    y_perms = np.empty((nperm, n), dtype=np.int32)
    for k in range(nperm):
        rng.shuffle(y_perm)
        y_perms[k] = y_perm
    return (scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n)


def _permnull_variant(module: str, attr: str, doc: str):
    """Build a sweep variant that lazily imports ``module.attr`` (a pooled-gain floor kernel) and forwards the sweep inputs to it."""

    def _variant(scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n):
        """Forward the sweep inputs to the lazily imported kernel."""
        kernel = getattr(importlib.import_module(module, package=__package__), attr)
        return kernel(scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n)

    _variant.__doc__ = doc
    return _variant


_permnull_njit = _permnull_variant(
    "._permutation_null", "_pooled_gain_floor_perms_njit", "Sweep variant: the exact host njit floor kernel (the sweep's timing reference)."
)
_permnull_resident = _permnull_variant(
    "._permutation_null_resident", "pooled_gain_floor_perms_cupy", "Sweep variant: the resident-GPU cupy floor kernel benchmarked against the njit one."
)


def _run_permnull_sweep() -> list:
    """Time host njit vs the resident GPU floor across the (n, ncand, nperm) grid; faster EQUIVALENT wins per
    region. The two paths differ only in FP reduction order of the per-cell entropy -> selection-equivalent,
    so the equivalence tol is loosened and the sweep ranks by WALL."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {"njit": _permnull_njit, "resident": _permnull_resident}
    return cast(list, sweep_backend_grid(
        variants,
        {"n_samples": _PERMNULL_SWEEP_N, "ncand": _PERMNULL_SWEEP_NCAND, "nperm": _PERMNULL_SWEEP_NPERM},
        _make_permnull_inputs,
        reference="njit",
        # The resident and njit floors are plug-in entropies of the SAME integer contingency table differing
        # only in float64 summation order (~1e-12 worst case), so 5e-2 was ~13 orders too loose and could crown
        # a genuinely-divergent resident kernel as equivalent. Match the sibling noise-gate KTC sweep.
        repeats=3, equiv_rtol=1e-9, equiv_atol=1e-12,
    ))


def _permnull_fallback_choice(n_samples: int, ncand: int = 8, nperm: int = 200) -> str:
    """Pre-sweep fallback: the host njit path (the resident path engages only when MEASURED faster)."""
    return "njit"


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _PERMNULL_SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_maxt_permnull_floor_resident_crossover",
        variant_fns=(),  # GPU resident path covered by salt; njit is the reference
        tuner=_run_permnull_sweep,
        axes={"n_samples": list(_PERMNULL_SWEEP_N), "ncand": list(_PERMNULL_SWEEP_NCAND), "nperm": list(_PERMNULL_SWEEP_NPERM)},
        fallback=_permnull_fallback_choice,
        gpu_capable=True,
        salt=_PERMNULL_SALT,
        cli_label="fe_maxt_permnull_floor_resident_crossover",
    )
except Exception as e:
    logger.warning("fe_maxt_permnull_floor_resident_crossover kernel_tuner registration failed: %s", e)
    _PERMNULL_SPEC = None
