"""Kernel-tuning-cache dispatch of the RFF Gram energies of the gradient-interaction seeder: BLAS on the host or the float32 device twin (``rff_gram_energies_device``).

The host pays ``D x D`` per row (the Gram of the cosine features) and per pair (the products with the coefficients), the device the same products after one upload and a few launches, so the verdict
is a surface over the row count and the pair count. The sweep runs a surrogate of ``_SWEEP_COLUMNS`` columns and ``_SWEEP_FEATURES`` random features over ``_SWEEP_ROWS`` x ``_SWEEP_PAIRS``. The device
energies are float32, so the sweep compares what the seeder reads from them, which pairs rank at the top (``selection_view``), at the strict tolerance. ``MLFRAME_RFF_GRAM_DEVICE=0|1`` forces a side.

GPU-only: without cupy the sweep never runs and ``use_device_rff_gram`` returns False.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from ._ktc_fallback import device_from_rows, selection_view

logger = logging.getLogger(__name__)

#: Pre-sweep fallback: pairs x features from which the device is chosen (the host BLAS is as fast below it).
RFF_GRAM_DEVICE_FALLBACK_WORK = 10_000
_SWEEP_COLUMNS = 100
_SWEEP_FEATURES = 400
_SWEEP_ROWS = [200, 1_000, 2_000, 5_000]
_SWEEP_PAIRS = [5, 100, 2_000]
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """``(rbf, ridge, Xs, pairs)``: a random-feature surrogate, ``dims["n_samples"]`` rows and the first ``dims["n_pairs"]`` pairs of the columns."""
    rng = np.random.default_rng(0)
    rbf = SimpleNamespace(random_weights_=rng.standard_normal((_SWEEP_COLUMNS, _SWEEP_FEATURES)), random_offset_=rng.uniform(0, 2 * np.pi, _SWEEP_FEATURES))
    ridge = SimpleNamespace(coef_=rng.standard_normal(_SWEEP_FEATURES))
    Xs = rng.standard_normal((int(dims["n_samples"]), _SWEEP_COLUMNS))
    pairs = [(a, b) for a in range(_SWEEP_COLUMNS) for b in range(a + 1, _SWEEP_COLUMNS)][: int(dims["n_pairs"])]
    return (rbf, ridge, Xs, pairs)


def _energies(out: dict, pairs) -> np.ndarray:
    """The energies in pair order."""
    return np.fromiter((out[p] for p in pairs), dtype=np.float64, count=len(pairs))  # Intentional float64: comparison vector


def _host_variant(rbf, ridge, Xs, pairs):
    """The BLAS Gram energies; what a seeder reads from them."""
    from ._gradient_interaction_seeder import _rff_gram_energies_host

    return selection_view(_energies(_rff_gram_energies_host(rbf, ridge, Xs, pairs), pairs))


def _device_variant(rbf, ridge, Xs, pairs):
    """The device twin on the same surrogate (forced past the cache)."""
    from ._rff_gram_energy_gpu import rff_gram_energies_device

    got = rff_gram_energies_device(rbf, ridge, Xs, pairs, force=True)
    if got is None:
        raise RuntimeError("device RFF Gram energies unavailable")
    return selection_view(_energies(got, pairs))


def _run_sweep() -> list:  # audit-exempt: near_duplicate_function_body -- per-module sweep hook of the kernel-tuning pattern: each times its own variants on its own grid; the shared timing loop is sweep_backend_grid
    """Time the host and the device energies over the rows x pairs grid; the device must rank the same pairs on top."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return list(
        sweep_backend_grid(
            {"host": _host_variant, "device": _device_variant},
            {"n_samples": list(_SWEEP_ROWS), "n_pairs": list(_SWEEP_PAIRS)},
            _sweep_inputs,
            reference="host",
            repeats=3,
            equiv_rtol=1e-9,
            equiv_atol=1e-12,
        )
    )


def rff_gram_fallback(n_samples: int, n_pairs: int) -> str:
    """Pre-sweep fallback: the host BLAS below ``RFF_GRAM_DEVICE_FALLBACK_WORK`` of ``rows + pairs`` (times the feature count), else the device."""
    return device_from_rows((int(n_samples) + int(n_pairs)) * _SWEEP_FEATURES, RFF_GRAM_DEVICE_FALLBACK_WORK)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_rff_gram_device",
        variant_fns=(),  # GPU-only cupy path; covered by salt
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS), "n_pairs": list(_SWEEP_PAIRS)},
        fallback=rff_gram_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_rff_gram_device",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_rff_gram_device failed: %s", e)
    _SPEC = None


def use_device_rff_gram(n_rows: int, n_pairs: int) -> bool:
    """Whether Gram energies of ``n_pairs`` pairs over ``n_rows`` rows run on the device: the per-host cache, else the measured fallback (the env override is read by the caller)."""
    rows, pairs = min(int(n_rows), max(_SWEEP_ROWS)), min(int(n_pairs), max(_SWEEP_PAIRS))  # past the swept grid the verdict of its last cell holds
    if _SPEC is None:
        return rff_gram_fallback(rows, pairs) == "device"
    try:
        return str(_SPEC.choose(n_samples=rows, n_pairs=pairs)) == "device"
    except Exception as exc:
        logger.debug("fe_rff_gram_device: KTC choose() failed, using the fallback: %s", exc)
        return rff_gram_fallback(rows, pairs) == "device"
