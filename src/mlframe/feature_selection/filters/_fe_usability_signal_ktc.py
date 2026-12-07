"""Kernel-tuning entry of ``abs_pearson`` (|Pearson corr| over jointly finite rows): host njit kernel against the device twin, swept in every placement.
``abs_pearson_auto`` takes the already subsampled arrays (the host caps rows at ``_ABS_PEARSON_MAX_ROWS``) and asks the cache per row count."""

from __future__ import annotations

import numpy as np

from ._fe_usability_signal import abs_pearson as _host_abs_pearson
from ._fe_usability_signal_twin_gpu import abs_pearson_dev as _dev_abs_pearson
from ._ktc_entry import column_entry

_SWEEP_ROWS = [2_000, 8_000, 30_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A target and a correlated heavy-tailed column with a few NaNs (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.standard_normal(n)
    v = 0.5 * y + rng.standard_t(3, n)
    v[::97] = np.nan
    return y, v


def _host(y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The host value as a one-element vector."""
    return np.asarray([_host_abs_pearson(y, v)])


def _dev(y, v):
    """The device value as a one-element vector (None without a device)."""
    out = _dev_abs_pearson(y, v)
    return None if out is None else np.asarray([out])


_SPEC, _auto = column_entry(__name__, "abs_pearson_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def abs_pearson_auto(y: np.ndarray, v: np.ndarray) -> float:
    """``abs_pearson(y, v)`` on the side the cache picks for the row count."""
    from ._fe_usability_signal import _ABS_PEARSON_MAX_ROWS

    y, v = np.asarray(y), np.asarray(v)
    if _ABS_PEARSON_MAX_ROWS > 0 and y.shape[0] > _ABS_PEARSON_MAX_ROWS:  # the host's deterministic strided subsample, applied before the side is chosen
        stride = int(y.shape[0] // _ABS_PEARSON_MAX_ROWS)
        if stride > 1:
            y, v = y[::stride], v[::stride]
    return float(_auto(y, v)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "abs_pearson_auto"]
