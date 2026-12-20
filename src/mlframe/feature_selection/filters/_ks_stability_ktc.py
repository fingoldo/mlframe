"""Kernel-tuning entry of the two-sample KS test of ``_ks_stability`` (``scipy.stats.ks_2samp``: statistic and p-value): scipy against the device twin, which sorts on the device and takes the
p-value from the statistic by the scipy rule (exact below 10000 samples, Smirnov asymptotics above). Swept in every placement; the key is the row count of the first sample.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from ._ks_stability_twin_gpu import ks_statistic_dev as _dev_fn
from ._ktc_entry import column_entry
import logging

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 100_000, 1_000_000]
_MAX_EXACT_N = 10_000


def _host(a, b):
    """The scipy ``(statistic, p-value)`` of the two samples as a 2-element array."""
    from scipy.stats import ks_2samp

    r = ks_2samp(np.asarray(a), np.asarray(b))
    return np.asarray([float(r.statistic), float(r.pvalue)])


def _pvalue_from_statistic(d: float, n1: int, n2: int) -> float:
    """Two-sided p-value of the statistic ``d`` for samples of ``n1`` and ``n2`` values, by the rule ``scipy.stats.ks_2samp`` applies in its automatic mode."""
    from scipy.stats import _stats_py, kstwo

    g = math.gcd(n1, n2)
    prob = float("nan")
    if max(n1, n2) <= _MAX_EXACT_N and (n1 // g) < np.iinfo(np.int32).max / (n2 // g):
        ok, d, prob = _stats_py._attempt_exact_2kssamp(n1, n2, g, d, "two-sided")
        if ok:
            return float(np.clip(prob, 0, 1))
    m, n = sorted([float(n1), float(n2)], reverse=True)
    return float(np.clip(kstwo.sf(d, np.round(m * n / (m + n))), 0, 1))


def _dev(a, b):
    """The device ``(statistic, p-value)`` as a 2-element array, None without a device, for an empty sample, or when the p-value rule is unavailable."""
    d = _dev_fn(a, b)
    if d is None:
        return None
    try:
        n1 = int(np.isfinite(np.asarray(a)).sum())
        n2 = int(np.isfinite(np.asarray(b)).sum())
        return np.asarray([d, _pvalue_from_statistic(d, n1, n2)])
    except Exception as exc:  # scipy private helper moved: the host answers  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _sweep_inputs(dims: dict) -> tuple:
    """Two Gaussian samples of ``n_samples`` values, the second shifted (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.standard_normal(n), rng.standard_normal(n) + 0.05


_SPEC, _auto = column_entry(__name__, "ks_2samp_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def ks_2samp_auto(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """``(statistic, p-value)`` of the two-sample KS test on the side the cache picks for the size of ``a``."""
    if np.ndim(a) != 1 or not np.size(a):
        return tuple(float(v) for v in _host(a, b))  # type: ignore[return-value]
    stat, p = _auto(a, b)
    return float(stat), float(p)


__all__ = ["_SPEC", "_SWEEP_ROWS", "ks_2samp_auto"]
