"""Kernel-tuning entries of ``entropy`` and ``entropy_miller_madow`` (Shannon entropy of a frequency vector, plain and bias-corrected): host njit kernels against the device
twins, swept in every placement. The key is the number of bins of the vector (the work of one call)."""

from __future__ import annotations


from typing import Any
import numpy as np

from .._ktc_entry import column_entry
from ._entropy_kernels import entropy as _host_entropy
from ._entropy_kernels import entropy_miller_madow as _host_mm
from ._entropy_kernels_twin_gpu import entropy_dev as _dev_entropy
from ._entropy_kernels_twin_gpu import entropy_miller_madow_dev as _dev_mm

_SWEEP_BINS = [10_000, 200_000, 4_000_000]
_N_SAMPLES = 10**7


def _sweep_inputs(dims: dict) -> tuple:
    """A normalised random frequency vector with some empty bins (fixed seed)."""
    rng = np.random.default_rng(0)
    f = rng.random(int(dims["n_samples"]))
    f[::13] = 0.0
    return (f / f.sum(),)


def _h_host(f, min_occupancy=0.0):
    """The host entropy as a one-element vector."""
    return np.asarray([_host_entropy(np.asarray(f), min_occupancy)])


def _h_dev(f, min_occupancy=0.0):
    """The device entropy as a one-element vector (None without a device)."""
    out = _dev_entropy(f, min_occupancy)
    return None if out is None else np.asarray([out])


def _mm_host(f, n_samples=_N_SAMPLES, min_occupancy=0.0):
    """The host Miller-Madow entropy as a one-element vector."""
    return np.asarray([_host_mm(np.asarray(f), n_samples, min_occupancy)])


def _mm_dev(f, n_samples=_N_SAMPLES, min_occupancy=0.0):
    """The device Miller-Madow entropy as a one-element vector (None without a device)."""
    out = _dev_mm(f, n_samples, min_occupancy)
    return None if out is None else np.asarray([out])


_SPEC, _h_auto = column_entry(__name__, "entropy_backend", _h_host, _h_dev, _sweep_inputs, _SWEEP_BINS, rtol=1e-9, atol=1e-12)
_MM_SPEC, _mm_auto = column_entry(__name__, "entropy_miller_madow_backend", _mm_host, _mm_dev, _sweep_inputs, _SWEEP_BINS, rtol=1e-9, atol=1e-12)


def entropy_auto(freqs: Any, min_occupancy: float = 0) -> float:
    """``entropy(freqs, min_occupancy)`` on the side the cache picks for the number of bins."""
    f = np.asarray(freqs)
    if f.ndim != 1 or f.dtype.kind != "f" or not f.size:
        return float(_host_entropy(f, min_occupancy))
    return float(_h_auto(f, float(min_occupancy))[0])


def entropy_miller_madow_auto(freqs: Any, n_samples: int, min_occupancy: float = 0) -> float:
    """``entropy_miller_madow(freqs, n_samples, min_occupancy)`` on the side the cache picks for the number of bins."""
    f = np.asarray(freqs)
    if f.ndim != 1 or f.dtype.kind != "f" or not f.size:
        return float(_host_mm(f, n_samples, min_occupancy))
    return float(_mm_auto(f, int(n_samples), float(min_occupancy))[0])


__all__ = ["_MM_SPEC", "_SPEC", "_SWEEP_BINS", "entropy_auto", "entropy_miller_madow_auto"]
