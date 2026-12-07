"""Kernel-tuning entry of ``relative_uplift_array`` (``engineered_mi / baseline_mi`` elementwise, NaN where the baseline is not a positive finite number): the numpy ``where`` against the
device twin, swept in every placement. The key is the length of the replicate."""

from __future__ import annotations

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._relative_uplift import relative_uplift_array as _host
from ._relative_uplift_twin_gpu import relative_uplift_array_gpu as _dev
from ._ktc_entry import column_entry

_SWEEP_ROWS = [10_000, 1_000_000, 10_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """Engineered and baseline values in the criterion dtype, the baseline with zeros, negatives and non-finite entries (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    dtype = _crit_np_dtype()
    e = rng.random(n).astype(dtype)
    b = rng.random(n).astype(dtype)
    b[::97] = 0.0
    b[1::89] = -1.0
    b[2::83] = np.nan
    return e, b


_SPEC, _auto = column_entry(__name__, "relative_uplift_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-6, atol=1e-12, salt=2)


def relative_uplift_auto(engineered_mi: np.ndarray, baseline_mi: np.ndarray) -> np.ndarray:
    """``relative_uplift_array`` on the side the cache picks for the replicate length."""
    return np.asarray(_auto(engineered_mi, baseline_mi))


__all__ = ["_SPEC", "_SWEEP_ROWS", "relative_uplift_auto"]
