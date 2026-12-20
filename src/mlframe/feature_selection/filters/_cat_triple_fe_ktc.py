"""Kernel-tuning entry of the three-way interaction information ``II3(a, b, c; y)`` of ``_cat_triple_fe`` from dense codes: host numpy against the device twin, swept in every
placement. Both sides return a one-element array; the key is the row count. ``ii3_codes_auto`` replaces the seven-term host sum; ``ii3_device_or_none`` serves the memoised beam scorer.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._adaptive_nbins import _bin_y_for_mi, _plug_in_mi
from ._cat_triple_fe import _join_codes
from ._cat_triple_fe_twin_gpu import ii3_dev as _dev_fn
from ._ktc_entry import column_entry
import logging

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_NY = 4


def _host_value(ca, cb, cc, y) -> float:
    """The host II3: joint MI minus the pair MIs plus the single MIs, each a plug-in MI against ``y``."""
    mi = lambda x: float(_plug_in_mi(x, y))  # noqa: E731
    return mi(_join_codes(ca, cb, cc)) - (mi(_join_codes(ca, cb)) + mi(_join_codes(ca, cc)) + mi(_join_codes(cb, cc))) + (mi(ca) + mi(cb) + mi(cc))


def _host(ca, cb, cc, y, n_y) -> np.ndarray:
    """The host II3 as a one-element array."""
    return np.asarray([_host_value(np.asarray(ca), np.asarray(cb), np.asarray(cc), np.asarray(y))])


def _dev(ca, cb, cc, y, n_y):
    """The device II3 as a one-element array (None without a usable device or when the joint tables exceed the device budget)."""
    try:
        return np.asarray([_dev_fn(ca, cb, cc, y, int(n_y))])
    except (ImportError, ValueError) as exc:
        logger.debug("_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _sweep_inputs(dims: dict) -> tuple:
    """Three dependent categorical code columns and a target depending on their parity (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    ca, cb, cc = (rng.integers(0, k, n).astype(np.int64) for k in (6, 5, 4))
    y = ((ca + cb + cc + (rng.random(n) < 0.2)) % _SWEEP_NY).astype(np.int64)
    return ca, cb, cc, y, _SWEEP_NY


_SPEC, _auto = column_entry(__name__, "ii3_codes_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-10, salt=1)


def ii3_codes_auto(ca: np.ndarray, cb: np.ndarray, cc: np.ndarray, y: np.ndarray) -> float:
    """The II3 of three dense code columns against ``y`` on the side the cache picks for the row count."""
    y_b, k_y = _bin_y_for_mi(np.asarray(y))
    if k_y == 0:
        return _host_value(ca, cb, cc, y)
    return float(_auto(ca, cb, cc, y_b, k_y)[0])


def ii3_device_or_none(ca: np.ndarray, cb: np.ndarray, cc: np.ndarray, y: np.ndarray) -> Optional[float]:
    """The device II3 when the cache picks the device for the row count and the device answers, else None (the caller keeps its memoised host sum)."""
    try:
        if _SPEC is None or str(_SPEC.choose(n_samples=int(ca.shape[0]))) != "device":
            return None
        y_b, k_y = _bin_y_for_mi(np.asarray(y))
        r = None if k_y == 0 else _dev(ca, cb, cc, y_b, k_y)
    except Exception as exc:  # the cache is optional  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("ii3_device_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    return None if r is None else float(r[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "ii3_codes_auto", "ii3_device_or_none"]
