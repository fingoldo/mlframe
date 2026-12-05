"""The relative-uplift ratio every orthogonal FE family ranks its candidates by.

``engineered_mi / baseline_mi`` answers "how much more does the engineered column tell us about the target than its source did". The ratio
is only defined when the source told us something: a baseline of zero means the question has no answer, not that the answer is huge. Padding
the denominator (``mi / (baseline + 1e-12)``) answers it anyway, with a number around ``mi * 1e12`` that clears every ``min_uplift`` gate in
the codebase and sorts first, so a column built on a noise source outranks one built on a genuinely improved signal. An undefined uplift is
reported as NaN instead, which every consumer already handles the way this finding wants: ``sort_values(ascending=False)`` puts NaN last, and
``uplift >= min_uplift`` is False for NaN.
"""

from __future__ import annotations

from typing import Any, Optional
import math

import numpy as np
from numba import njit, prange
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

_UNDEFINED = float("nan")


def relative_uplift(engineered_mi: float, baseline_mi: Optional[float]) -> float:
    """``engineered_mi / baseline_mi``, or NaN when the baseline is missing, non-finite or not positive."""
    if baseline_mi is None:
        return _UNDEFINED
    baseline = float(baseline_mi)
    if not math.isfinite(baseline) or baseline <= 0.0:
        return _UNDEFINED
    return float(engineered_mi) / baseline


@njit(cache=True, nogil=True, parallel=True)
def _uplift_njit(e, b, out):
    """``e / b`` where ``b`` is finite and positive, NaN elsewhere, in one parallel pass."""
    for i in prange(e.shape[0]):
        out[i] = e[i] / b[i] if (np.isfinite(b[i]) and b[i] > 0.0) else np.nan


def relative_uplift_array(engineered_mi: Any, baseline_mi: Any) -> np.ndarray:
    """The elementwise form of :func:`relative_uplift`, for a whole replicate of engineered columns at once."""
    dt = _crit_np_dtype()
    e, b = np.broadcast_arrays(np.asarray(engineered_mi, dtype=dt), np.asarray(baseline_mi, dtype=dt))
    e, b = np.ascontiguousarray(e), np.ascontiguousarray(b)
    out = np.empty(b.shape, dtype=dt)
    _uplift_njit(e.ravel(), b.ravel(), out.reshape(-1))
    return out
