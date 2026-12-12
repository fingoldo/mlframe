"""Finite column standard deviations of the pure-form retention, a compiled pass with a numpy twin, and its GPU-usability switch (carved out of _fe_pure_form_retention for its size; re-exported there)."""

from __future__ import annotations

import logging
import numpy as np
from mlframe.utils.log_throttle import log_throttle
from numba import njit

logger = logging.getLogger(__name__)


def _gpu_usability_on() -> bool:
    """Whether the gated cupy usability-scoring path is active (``MLFRAME_FE_GPU_USABILITY`` + live
    cupy + global GPU not disabled). Default OFF; the CPU sklearn path is the proven, selection-exact
    default. Lazy import so a no-cupy host never touches the GPU module."""
    try:
        from ._usability_gpu import fe_gpu_usability_enabled

        return fe_gpu_usability_enabled()
    except Exception as e:
        # fallback: usability_gpu is an optional GPU module; when it cannot load the CPU sklearn path is used.
        log_throttle(
            logger,
            "fe_pure_form_retention.gpu_usability_check",
            logging.WARNING,
            "_gpu_usability_on: usability_gpu check failed, staying on the CPU sklearn path: %s",
            e,
        )
        return False


@njit(cache=True, nogil=True)
def _finite_std_kernel(v: np.ndarray) -> float:
    """Population standard deviation of the finite entries of the 1-D float array ``v`` in two passes (double accumulators, no copy of the column); 0.0 when none is finite."""
    count = 0
    total = 0.0
    for i in range(v.shape[0]):
        x = float(v[i])  # double even for a float32 column: the interpreter would keep a float32 sum
        if np.isfinite(x):
            count += 1
            total += x
    if count == 0:
        return 0.0
    mean = total / count
    sq = 0.0
    for i in range(v.shape[0]):
        x = float(v[i])  # double even for a float32 column: the interpreter would keep a float32 sum
        if np.isfinite(x):
            d = x - mean
            sq += d * d
    return float(np.sqrt(sq / count))


def _finite_std(values: np.ndarray) -> float:
    """Standard deviation over the finite entries of ``values``; 0.0 for a column with none, so it never poisons a sort key with NaN.

    One compiled pass over the native float column without the interpreter lock (the numpy form, ``_finite_std_numpy``, copies the column to double, builds the finite mask and a masked copy:
    about 1 ms a column, 100 columns on the serial tail)."""
    arr = np.asarray(values)
    if arr.ndim == 1 and arr.dtype in (np.float32, np.float64):  # Intentional float64: the kernel's native dtype set, not a narrowing choice
        return float(_finite_std_kernel(np.ascontiguousarray(arr)))
    return _finite_std_numpy(values)


def _finite_std_numpy(values: np.ndarray) -> float:
    """The numpy form of :func:`_finite_std` (its reference, and the route of a non-float column)."""
    v = np.asarray(values, dtype=np.float64)  # Intentional float64: ranking statistic
    v = v[np.isfinite(v)]
    return float(v.std()) if v.size else 0.0


def _column_stds(X, names) -> dict:
    """``{name: standard deviation over the finite entries}`` of the columns ``names`` of ``X``. The columns of a frame built from a 2-D array are strided views of one matrix and a column-at-a-time pass
    over them costs a cache line an element (10.6 s for 1000 columns of 500000 rows on the serial tail): their variances come from one row-major pass over the matrix (``column_variances``), and a column
    with a non-finite value, or any column that pass cannot take, keeps the per-column :func:`_finite_std`."""
    names = list(names)
    from ._fe_frame_ops import fe_column_values
    arrays = [fe_column_values(X, nm) for nm in names]
    out: dict = {}
    try:
        from ._column_scan import column_variances

        floats = [i for i, a in enumerate(arrays) if a.ndim == 1 and a.dtype.kind == "f" and a.shape[0] > 0]
        from ._fe_frame_device_store import frame_tags

        tags = frame_tags(X, [names[i] for i in floats]) if hasattr(X, "attrs") else None
        var = column_variances([arrays[i] for i in floats], tags=tags) if len(floats) >= 16 else None  # the frame store's device columns when it holds them
        if var is not None:
            for i, v in zip(floats, var.tolist()):
                if v == v and v >= 0.0:
                    out[names[i]] = float(np.sqrt(v))
    except Exception as exc:  # the per-column pass below answers for every column left
        logger.debug("_column_stds: matrix pass unavailable (%s: %s)", type(exc).__name__, exc)
    for nm, a in zip(names, arrays):
        if nm not in out:
            out[nm] = _finite_std(a)
    return out
