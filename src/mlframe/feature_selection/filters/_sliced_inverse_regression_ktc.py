"""Kernel-tuning entry of the SIR fit of ``_sliced_inverse_regression_fe`` (``_sir_fit``: top eigendirections of the between-slice covariance against the covariance): host scipy against the device
twin, swept in every placement. Both sides return one ``(1 + k, p)`` array, the centring row first and the directions as rows, each direction with its largest component positive (the solver leaves the
sign open); an empty array stands for degenerate input. The key is the row count."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._ktc_entry import column_entry
from ._mi_greedy_cmi_fe import _quantile_bin
from ._sliced_inverse_regression_fe import _sir_fit as _host_fn
from ._sliced_inverse_regression_fe_twin_gpu import sir_fit_dev as _dev_fn
from ._sliced_inverse_regression_fe_twin_gpu import sir_fit_dev_crit as _dev_crit_fn
from ._sliced_inverse_regression_fe_twin_gpu import sir_fit_dev_crit_v2 as _dev_crit_v2_fn

_V2_MIN_COLS = 256  # column count from which sir_fit_dev_crit_v2 beats v1 (measured crossover between 64 and 500)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLS = 64  # the fit's SIR calls take hundreds of columns: at 8 the device route lost on latency alone and the cache kept the host for every width


def _stack(x_mean: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The centring and the directions as rows of one array, each direction flipped so that its largest component is positive."""
    top = np.argmax(np.abs(directions), axis=0)
    sign = np.where(directions[top, np.arange(directions.shape[1])] < 0, -1.0, 1.0)
    return np.vstack([np.asarray(x_mean).reshape(1, -1), (directions * sign).T])


def _host(X, y, n_slices=10, n_directions=1, caller="sir_fit_ktc") -> np.ndarray:
    """The host SIR fit as one array (empty when degenerate)."""
    fitted = _host_fn(np.asarray(X), np.asarray(y), int(n_slices), int(n_directions), str(caller))
    return np.empty((0, 0)) if fitted is None else _stack(*fitted)


def _dev(X, y, n_slices=10, n_directions=1, caller="sir_fit_ktc"):
    """The device SIR fit as one array, binning ``y`` on the host as the host fit does (None when the device cannot take it).

    With the float32 criterion type the passes over the rows are float32 chunk products summed in double and the solve is the low-rank one
    (``sir_fit_dev_crit``: 0.37 s against 2.7 s on the host and 10 s for the double kernels at 100000 x 1000); a covariance too ill-conditioned for that
    (its Cholesky factorization fails) returns None, so the host double fit answers."""
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    labels = _quantile_bin(np.asarray(y), nbins=int(n_slices))
    if np.dtype(_crit_np_dtype()) == np.float32:
        # v2 (one pass, SYRK, upload overlapped) wins from a few hundred columns (p=500: 0.11 s against 0.15 s, p=1000: 0.24 against 0.34 s; column-major input 0.40 against
        # 0.77 s); below that its per-chunk launches cost more than the products (p=64: 0.043 against 0.020 s)
        fitted = (_dev_crit_v2_fn if int(np.shape(X)[1]) >= _V2_MIN_COLS else _dev_crit_fn)(X, labels, int(n_directions))
    else:
        fitted = _dev_fn(X, labels, int(n_directions))
    if fitted is None:
        return None
    mean, dirs = (v.get() if hasattr(v, "get") else np.asarray(v) for v in fitted)
    return _stack(mean, dirs)


def _sweep_inputs(dims: dict) -> tuple:
    """Correlated columns and a single-index target, one direction asked (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = rng.standard_normal((n, _SWEEP_COLS)) @ (np.eye(_SWEEP_COLS) + (0.3 / np.sqrt(_SWEEP_COLS)) * rng.standard_normal((_SWEEP_COLS, _SWEEP_COLS)))  # correlated, well conditioned
    y = np.tanh(X @ np.linspace(1.0, 0.2, _SWEEP_COLS)) + 0.3 * rng.standard_normal(n)
    return X, y, 10, 1, "sir_fit_ktc"


_SPEC, _auto = column_entry(__name__, "sir_fit_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-3, atol=1e-4, salt=3)  # float32 passes: directions agree to about 1e-4


def sir_fit_auto(X: np.ndarray, y: np.ndarray, n_slices: int, n_directions: int, caller: str) -> Optional[tuple]:
    """``(x_mean, directions)`` of the SIR fit on the side the cache picks for the row count, in the criterion dtype; None for degenerate input."""
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    out = np.asarray(_auto(X, y, n_slices, n_directions, caller))
    if out.shape[0] == 0:
        return None
    out = out.astype(_crit_np_dtype())
    return out[0], np.ascontiguousarray(out[1:].T)


__all__ = ["_SPEC", "_SWEEP_ROWS", "sir_fit_auto"]
