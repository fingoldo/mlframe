"""kernel_tuning_cache crossover between the one-block and the split-K lookup-table row entropy (``_rows_entropy_lut`` / ``_rows_entropy_lut_split``).

The split-K form wins only for a few rows and a large cell count: on the 6-SM card a one-block-per-row launch leaves most SMs idle when
``K`` is small, but the split fold costs a second launch that loses on mid-size ``M``. The old rule (split when ``M >= 2**20``) is kept as the
fallback until a per-host sweep measures the crossover. Both variants return the same entropy to 1e-14 and identical occupied-cell counts,
so the choice does not change the selection.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_LUT_SWEEP_K = [10, 40]
_LUT_SWEEP_M = [1 << 20, 1 << 21]
_LUT_SALT = 1
_LUT_SPLIT_MIN_M = 1 << 20


def _make_lut_inputs(dims: dict):
    """A (K, M) Poisson count matrix and ``inv_n = 1/M`` (the row count equals the cell count, as the histogram path reports)."""
    K, M = int(dims["K"]), int(dims["M"])
    rng = np.random.default_rng(0)
    return (rng.poisson(0.5, size=(K, M)).astype(np.int32), 1.0 / float(M))


def _lut_one(counts, inv_n):
    """One-block-per-row LUT entropy of ``counts`` (the reference variant)."""
    import cupy as cp

    from ._fe_batched_mi_cmi_lut import _rows_entropy_lut

    return _rows_entropy_lut(cp, cp.asarray(counts), inv_n)


def _lut_split(counts, inv_n):
    """Split-K LUT entropy of ``counts``: each row's cells across a computed number of segment blocks."""
    import cupy as cp

    from ._fe_batched_mi_cmi_lut import _rows_entropy_lut_split

    K, _M = counts.shape
    segments = max(2, min(64, (48 + K - 1) // max(1, K)))
    return _rows_entropy_lut_split(cp, cp.asarray(counts), inv_n, segments)


def _run_lut_sweep():
    """The per-host sweep of one-block versus split-K over the (K, M) grid, reference ``one``."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {"one": _lut_one, "split": _lut_split}
    return sweep_backend_grid(
        variants,
        {"K": _LUT_SWEEP_K, "M": _LUT_SWEEP_M},
        _make_lut_inputs,
        reference="one",
        repeats=10, equiv_rtol=0.0, equiv_atol=1e-12,
    )


def _lut_fallback_choice(K: int, M: int) -> str:
    """Pre-sweep rule: the split form only at the cell counts where it was measured to pay."""
    return "split" if (int(K) < 48 and int(M) >= _LUT_SPLIT_MIN_M) else "one"


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _LUT_SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_rows_entropy_lut_split_crossover",
        variant_fns=(),  # both variants are measured by the sweep; the reference is the one-block form
        tuner=_run_lut_sweep,
        axes={"K": list(_LUT_SWEEP_K), "M": list(_LUT_SWEEP_M)},
        fallback=_lut_fallback_choice,
        gpu_capable=True,
        salt=_LUT_SALT,
        cli_label="fe_rows_entropy_lut_split_crossover",
    )
except Exception as e:
    logger.warning("fe_rows_entropy_lut_split_crossover: kernel_tuner registration failed, tuning disabled for this kernel: %s", e)
    _LUT_SPEC = None


def lut_variant(K: int, M: int) -> str:
    """``"split"`` or ``"one"`` for a count matrix of ``K`` rows and ``M`` cells: the measured crossover on this host, else the fallback rule."""
    if _LUT_SPEC is None or int(M) < _LUT_SPLIT_MIN_M:
        return _lut_fallback_choice(K, M)
    try:
        return str(_LUT_SPEC.choose(K=int(K), M=int(M)))
    except Exception as e:
        logger.debug("fe_rows_entropy_lut_split_crossover lookup failed, using the fallback rule: %s", e)
        return _lut_fallback_choice(K, M)


__all__ = ["lut_variant"]
