"""Kernel-tuning entry of the pair-synergy correlations of ``_pairs_setup`` (``|corr(wa*wb, y)|`` and the two single-factor ``|corr|`` for a batch of pairs): host numpy loop against the device twin,
swept in every placement. The operands travel as ``(n, P)`` columns (one column per pair), so the key is the row count."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._ktc_entry import column_entry
from ._pairs_setup_corr_twin_gpu import pair_synergy_corr_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_PAIRS = 16


def _abs_corr(u: np.ndarray, y: np.ndarray) -> float:
    """Absolute Pearson correlation of ``u`` with ``y``, or 0.0 when either side is constant (the host ``_ac`` helper)."""
    if float(np.std(u)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return abs(float(np.corrcoef(u, y)[0, 1]))


def _host_numpy(wa: np.ndarray, wb: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The numpy reference loop (``np.corrcoef`` per series): the oracle of the tests."""
    wa, wb, y = np.asarray(wa), np.asarray(wb), np.asarray(y)
    return np.asarray([[_abs_corr(wa[:, k] * wb[:, k], y), _abs_corr(wa[:, k], y), _abs_corr(wb[:, k], y)] for k in range(wa.shape[1])], dtype=np.float64)  # Intentional float64: statistic output


@njit(cache=True, nogil=True)
def _abs_corr_nb(u, y, ymean, yvar):
    """``|corr(u, y)|`` with the host ``_ac`` rule: 0.0 when either side has a population std below 1e-12."""
    n = u.shape[0]
    mu = 0.0
    for i in range(n):
        mu += u[i]
    mu /= n
    suu = 0.0
    suy = 0.0
    for i in range(n):
        d = u[i] - mu
        suu += d * d
        suy += d * (y[i] - ymean)
    if np.sqrt(suu / n) < 1e-12 or np.sqrt(yvar / n) < 1e-12:
        return 0.0
    return abs(suy / np.sqrt(suu * yvar))


@njit(cache=True, nogil=True, parallel=True)
def _pairs_njit(wa, wb, y):
    """``(P, 3)`` ``[|corr(wa*wb, y)|, |corr(wa, y)|, |corr(wb, y)|]`` of the ``(n, P)`` columns, parallel over pairs."""
    n, P = wa.shape
    out = np.empty((P, 3))
    ym = 0.0
    for i in range(n):
        ym += y[i]
    ym /= n
    yv = 0.0
    for i in range(n):
        yv += (y[i] - ym) ** 2
    for k in prange(P):
        a = np.ascontiguousarray(wa[:, k])
        b = np.ascontiguousarray(wb[:, k])
        out[k, 0] = _abs_corr_nb(a * b, y, ym, yv)
        out[k, 1] = _abs_corr_nb(a, y, ym, yv)
        out[k, 2] = _abs_corr_nb(b, y, ym, yv)
    return out


def _host(wa: np.ndarray, wb: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``(P, 3)`` host correlations of the ``(n, P)`` operand columns by the parallel njit loop."""
    f = np.float64  # Intentional float64: correlation sums run in double precision
    return _pairs_njit(np.ascontiguousarray(wa, dtype=f), np.ascontiguousarray(wb, dtype=f), np.ascontiguousarray(y, dtype=f).ravel())  # type: ignore[no-any-return]


def _dev(wa, wb, y):
    """The device correlations of the ``(n, P)`` columns (the twin takes ``(P, n)`` rows)."""
    import cupy as cp

    return _dev_fn(cp.asarray(wa).T, cp.asarray(wb).T, y)


def _sweep_inputs(dims: dict) -> tuple:
    """``_SWEEP_PAIRS`` pairs of correlated operand columns and a target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.standard_normal(n)
    wa = 0.5 * y[:, None] + rng.standard_normal((n, _SWEEP_PAIRS))
    wb = rng.standard_normal((n, _SWEEP_PAIRS)) + 0.2 * y[:, None]
    return wa, wb, y


_SPEC, _auto = column_entry(__name__, "pair_synergy_corr_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=2)


def pair_synergy_corr_auto(wa: np.ndarray, wb: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``(P, 3)`` pair correlations of ``(n, P)`` operand columns on the side the cache picks for ``n``."""
    return np.asarray(_auto(wa, wb, y), dtype=np.float64)  # Intentional float64: statistic output


__all__ = ["_SPEC", "_SWEEP_ROWS", "pair_synergy_corr_auto"]
