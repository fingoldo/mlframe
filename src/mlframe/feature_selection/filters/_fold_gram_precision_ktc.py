"""kernel_tuning_cache choice of the Gram precision (float32 or double partials) of the device fold fits.

The float32 partials are selection equivalent to the double ones on the continuous-target gate (2026-12-03), so float32 is the untuned
choice. A per-host sweep measures both precisions on the shapes of the fit and keeps float32 only where it is faster and its fold errors
stay within the tolerance of the double reference. ``MLFRAME_CREDIT_GRAM_F32`` (``1`` or ``0``) forces a side and bypasses the sweep.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_SWEEP_N = [2000, 10000]
_SWEEP_F = [10, 20]
_SALT = 1
_FALLBACK = "float"
_EQUIV_RTOL = 1e-4


def _make_gram_inputs(dims: dict):
    """A target, a shared base of 4 columns and ``F`` blocks of 6 columns over ``n`` rows, the shape of the credit fits."""
    n, designs = int(dims["n"]), int(dims["F"])
    rng = np.random.default_rng(0)
    return (rng.standard_normal(n), rng.standard_normal((n, 4)), rng.standard_normal((designs, n, 6)))


def _run_variant(precision: str):
    """The device fold errors (mae) of ``precision`` Gram partials, as a host array."""

    def run(y, base, blocks):
        """Fold errors of the device fold fits at the given precision."""
        import cupy as cp

        from ._unary_credit_folds_gpu import fold_fits_dev

        mae, _sq, _ok = fold_fits_dev(cp.asarray(y), cp.asarray(base), cp.asarray(blocks), gram_float32=(precision == "float"))
        return cp.asnumpy(mae)

    return run


def _run_gram_sweep():
    """The per-host sweep of float32 against double Gram partials over ``(n, F)``, reference ``double``."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {"double": _run_variant("double"), "float": _run_variant("float")}
    return sweep_backend_grid(
        variants,
        {"n": _SWEEP_N, "F": _SWEEP_F},
        _make_gram_inputs,
        reference="double",
        repeats=10,
        equiv_rtol=_EQUIV_RTOL,
        equiv_atol=1e-12,
    )


def _gram_fallback_choice(n: int, F: int) -> str:
    """Untuned rule: float32 partials (the selection gate passed with them on the continuous-target fits)."""
    return _FALLBACK


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _GRAM_SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_fold_gram_precision",
        variant_fns=(),  # both precisions are measured by the sweep; the reference is double
        tuner=_run_gram_sweep,
        axes={"n": list(_SWEEP_N), "F": list(_SWEEP_F)},
        fallback=_gram_fallback_choice,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_fold_gram_precision",
    )
except Exception as e:
    logger.warning("fe_fold_gram_precision: kernel_tuner registration failed, tuning disabled for this kernel: %s", e)
    _GRAM_SPEC = None


def gram_variant(n: int, F: int) -> str:
    """``"float"`` or ``"double"`` for the Gram partials of ``F`` designs over ``n`` rows: the measured choice on this host, else the untuned rule."""
    if _GRAM_SPEC is None:
        return _gram_fallback_choice(n, F)
    try:
        return str(_GRAM_SPEC.choose(n=int(n), F=int(F)))
    except Exception as e:
        logger.debug("fe_fold_gram_precision lookup failed, using the untuned rule: %s", e)
        return _gram_fallback_choice(n, F)


__all__ = ["gram_variant"]
