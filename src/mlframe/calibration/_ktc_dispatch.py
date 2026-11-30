"""Measurement-backed backend selection for ``odds_ratio_combine`` via ``kernel_tuning_cache``.

Per the project's "integrate with kernel_tuning_cache, do NOT hardcode" rule: the choice between
njit-single-thread / njit-parallel / cupy-GPU for ``odds_ratio_combine`` genuinely depends on both input
shape AND host hardware (measured on this dev box, 2026-07-03):

    n=1,000    k=10: njit_single wins  (0.02ms  vs njit_par 0.09ms vs gpu_resident 0.39ms)
    n=100,000  k=20: gpu wins          (5.23ms  vs njit_par 8.38ms vs njit_single 48.3ms)
    n=1,000,000 k=5: njit_par wins     (25.9ms  vs gpu 28.2ms      vs njit_single ~166ms)

The cupy figures above were taken with the input already on the device and are kept only as a record of what
the kernel itself costs. They are NOT the numbers the tuner now produces: production calls this with a host
array, so the tuner times the upload and the download too, and the cupy column is correspondingly slower.

None of the three backends dominates uniformly, and the crossovers depend on the host's CPU core count / GPU
model — exactly the scenario ``pyutilz.performance.kernel_tuning.cache.KernelTuningCache`` exists for. This
module routes the choice through that cache, with a real (not placeholder) tuner that measures all
available backends at the ACTUAL call shape on first use. The sweep runs via ``async_sweep=True`` so it
NEVER blocks the caller's hot path: the first call at a new shape gets the size-threshold fallback
immediately while the sweep measures in a background thread and persists the winner for subsequent calls
(this process and every future process on this host).

Env override: ``MLFRAME_ODDS_COMBINE_BACKEND=njit_single|njit_parallel|cupy``.

This module does NOT also check ``MLFRAME_DISABLE_GPU`` - that convention (``feature_selection.filters.
_gpu_policy.gpu_globally_disabled``) is used exclusively via relative imports from within
``feature_selection/filters/**`` (verified by grep: every call site lives there), so it is a
package-internal convention for that subsystem, not a repo-wide contract. A caller who wants CPU-only
odds-ratio combination uses this module's own ``MLFRAME_ODDS_COMBINE_BACKEND`` override, or the CUDA
runtime's own ``CUDA_VISIBLE_DEVICES=""`` (already respected implicitly, since a cupy call simply fails
and falls back to CPU when no device is visible).
"""
from __future__ import annotations

from mlframe._ktc_dispatch_shared import forced_backend, measure_backend

import logging
from typing import Any, Callable

import numpy as np

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_ENV_KEY = "MLFRAME_ODDS_COMBINE_BACKEND"
_VALID_BACKENDS = ("njit_single", "njit_parallel", "cupy")
# Bumped when the tuner's measured workload changed: entries persisted before the cupy timing included its
# H2D/D2H transfers are not comparable with the ones after, so they must not be reused. v3: measured regions also carry a lower bound on the row count.
_KERNEL_NAME = "calibration_odds_ratio_combine_v3"


_REGION_MIN_FRACTION_DENOM = 4


def _get_cache() -> Any:
    """Return the shared ``KernelTuningCache`` singleton, or ``None`` if pyutilz/FS is unavailable."""
    try:
        from mlframe.feature_selection.filters import get_kernel_tuning_cache
    except ImportError as exc:  # the one genuine package-absent case.
        logger.debug("odds_ratio_combine: kernel_tuning_cache unavailable (%s); using hardcoded fallback.", exc)
        return None
    except Exception as exc:
        # Narrowed to ImportError above and WARNED here, mirroring the `_select_mi_backend` fix. That module
        # imports the FS package, which probes CUDA at import time, so a transient device fault surfaces here as
        # something other than an ImportError -- and a bare `except Exception` at debug level then downgraded the
        # backend choice from the measured per-host winner to a hardcoded size threshold for the rest of the
        # process, invisibly. The measured spread between backends on this host is up to 9x.
        log_throttle(
            logger,
            "odds_combine_ktc_import_failed",
            logging.WARNING,
            "odds_ratio_combine: importing the kernel-tuning cache raised %s (%s), which is not the package-absent "
            "case; falling back to the hardcoded size threshold for the rest of this process.",
            type(exc).__name__,
            exc,
        )
        return None
    try:
        return get_kernel_tuning_cache()
    except Exception as exc:  # pragma: no cover - defensive; singleton already guards.
        log_throttle(
            logger,
            "odds_combine_ktc_singleton_failed",
            logging.WARNING,
            "odds_ratio_combine: get_kernel_tuning_cache() failed (%s: %s); using the hardcoded fallback.",
            type(exc).__name__,
            exc,
        )
        return None


def _make_tuner(n: int, k: int) -> Callable[[], list[dict]]:
    """Build a zero-arg tuner that measures every available backend at shape ``(n, k)`` and returns the
    region dict for the winner. Closes over ``n, k`` so ``get_or_tune`` can call it with no arguments."""

    def _tuner() -> list[dict]:
        """Measure every available backend at shape ``(n, k)`` and return the region dict for the fastest one."""
        from mlframe.calibration.ensembling import _NUMBA_AVAILABLE, _odds_combine_njit, _odds_combine_njit_parallel

        rng = np.random.default_rng(0)
        p = rng.uniform(0.01, 0.99, size=(n, k))
        timings: dict[str, float] = {}
        if _NUMBA_AVAILABLE:
            timings["njit_single"] = measure_backend(lambda: _odds_combine_njit(p, 1e-7))

            def _par_call() -> object:
                """Run the parallel kernel inside the process-wide entry guard (the tuner runs on a background thread)."""
                with parallel_kernel_entry():
                    return _odds_combine_njit_parallel(p, 1e-7)

            timings["njit_parallel"] = measure_backend(_par_call)
        try:
            import cupy as cp

            def _gpu_call() -> object:
                """Run one end-to-end odds-ratio-combine pass, host array in and host array out."""
                # The upload and the download are INSIDE the timed region because production's
                # ``_odds_combine_cupy`` is a host-array-in, host-array-out call: it pays cp.asarray on entry and
                # cp.asnumpy on exit every time. Hoisting the transfer out measures a GPU-resident workload the
                # production path never runs, and the persisted crossover then over-selects cupy. The sibling
                # votenrank/_confidence_gated_blend_ktc_dispatch.py already times it this way. cp.asnumpy is a
                # blocking copy, so it synchronises the stream on its own -- no explicit synchronize needed.
                p_gpu = cp.asarray(p)
                p_c = cp.clip(p_gpu, 1e-7, 1.0 - 1e-7)
                logits = cp.log(p_c / (1.0 - p_c))
                combined_logit = logits.sum(axis=1)
                r = 1.0 / (1.0 + cp.exp(-combined_logit))
                return cp.asnumpy(r)

            timings["cupy"] = measure_backend(_gpu_call)
        except ImportError as exc:
            logger.debug("odds_ratio_combine tuner: cupy not installed (%s)", exc)
        except Exception as exc:
            # cupy is installed but the measurement failed: the backend choice is then made without it, so say so (22-F42).
            logger.warning("odds_ratio_combine tuner: cupy measurement failed (%s); the backend choice excludes cupy", exc)

        if not timings:
            return [{"backend_choice": "njit_single", "n_samples_max": n, "n_members_max": k}]
        winner = min(timings, key=lambda k_: timings[k_])
        # Region bounded to the measured shape from both sides: at most (n, k), and at least a quarter of the measured rows. The winner at 100k rows says nothing about a
        # 100-row call (a GPU win there would send tiny calls through a launch that costs more than the whole njit pass); such a query misses and triggers its own tune.
        return [
            {
                "backend_choice": winner,
                "n_samples_max": n,
                "n_samples_min": max(1, n // _REGION_MIN_FRACTION_DENOM),
                "n_members_max": k,
                **{f"wall_ms_{k_}": v for k_, v in timings.items()},
            }
        ]

    return _tuner


def choose_odds_combine_backend(n: int, k: int, *, fallback: str) -> str:
    """Pick ``"njit_single"`` / ``"njit_parallel"`` / ``"cupy"`` for ``odds_ratio_combine`` at shape ``(n, k)``.

    Order: env-var force-override -> KTC measured region -> caller-supplied size-threshold fallback (used
    immediately on cache miss; the async sweep measures in the background and persists for next time).
    """
    forced = forced_backend(_ENV_KEY, _VALID_BACKENDS)
    if forced is not None:
        return forced

    cache = _get_cache()
    if cache is None or cache is False:
        return fallback
    try:
        result = cache.get_or_tune(
            _KERNEL_NAME,
            dims={"n_samples": n, "n_members": k},
            tuner=_make_tuner(n, k),
            axes=["n_samples", "n_members"],
            fallback={"backend_choice": fallback},
            async_sweep=True,
        )
        bc = result if isinstance(result, str) else str((result or {}).get("backend_choice", ""))
        if bc in _VALID_BACKENDS:
            return bc
    except Exception as exc:  # any cache hiccup -> hardcoded fallback, never raise.
        # Throttled to one line per process, so a REPEATED hiccup is surfaced once rather than never.
        log_throttle(
            logger,
            "odds_combine_ktc_lookup_failed",
            logging.WARNING,
            "odds_ratio_combine: KTC lookup failed (%s: %s); using the hardcoded size threshold instead of the measured winner.",
            type(exc).__name__,
            exc,
        )
    return fallback


__all__ = ["choose_odds_combine_backend"]
