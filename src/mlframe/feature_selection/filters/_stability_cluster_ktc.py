"""Kernel-tuning entry of the marginal ``|corr(x_j, y)|`` screen of ``_stability_cluster`` (the top-K cut before clustering): host numpy against the device twin, swept in
every placement. The key is the row count; the working type follows the screen's dtype (flag 1 is single precision)."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._stability_cluster import _marginal_abs_corr_host
from ._stability_cluster_twin_gpu import marginal_abs_corr_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 500_000]
_SWEEP_COLS = 32


def _host(x_sub, y, single) -> np.ndarray:
    """The host marginal ``|corr|`` of every column of ``x_sub`` against ``y``."""
    dtype = np.float32 if int(single) == 1 else np.float64  # Intentional float64: the "double" working type of the screen
    return np.asarray(_marginal_abs_corr_host(np.asarray(x_sub, dtype=dtype), np.asarray(y), dtype))


def _dev(x_sub, y, single):
    """The device marginal ``|corr|`` of every column (None without a usable device)."""
    return _dev_fn(x_sub, y, "float" if int(single) == 1 else "double")


def _sweep_inputs(dims: dict) -> tuple:
    """``(n, 32)`` columns of mixed strength against a target, one constant column, and the single-precision flag 0 (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = rng.standard_normal((n, _SWEEP_COLS))
    y = X[:, :4] @ np.asarray([1.0, -0.5, 0.25, 0.1]) + rng.standard_normal(n)
    X[:, -1] = 3.0
    return X, y, 0


_SPEC, _auto = column_entry(__name__, "stability_marginal_corr_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-7, atol=1e-9, salt=2)


def marginal_abs_corr_auto(x_sub: np.ndarray, y: np.ndarray, dtype: type) -> np.ndarray:
    """Marginal ``|corr|`` of the columns of ``x_sub`` against ``y`` on the side the cache picks for the row count."""
    return _auto(x_sub, y, int(np.dtype(dtype).itemsize == 4))  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "marginal_abs_corr_auto"]
