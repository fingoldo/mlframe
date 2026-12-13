"""Numpy twin of the batch plug-in MI kernel (``_plugin_mi_classif_batch_njit``), used when numba JIT is disabled.

The rank binning is the stable-argsort reference ``_quantile_bin_sorted_njit``: equal values form one group that takes the bin of
its first sorted position, NaN sorts last. The scan over the sorted values is vectorised here, so the bin codes are the reference's.
The MI is the same histogram estimator as ``_plugin_mi_classif_njit``. ``tests/training/feature_selection/test_plugin_mi_numpy_twin_equivalence.py``
checks the twin against the reference on tied, NaN and continuous columns.
"""

from __future__ import annotations

import hashlib
import threading

import numpy as np

_BIN_CACHE: dict = {}
_BIN_CACHE_MAX = 4096
_BIN_CACHE_LOCK = threading.Lock()


def quantile_bin_numpy(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Equi-frequency rank bins of a 1-D array, identical to ``_quantile_bin_sorted_njit`` (stable sort, tie group -> first position's bin).

    Results are cached by the content of ``x`` and ``n_bins`` (a BLAKE2 digest of the bytes): the batch MI path bins the same column again across families (about a
    third of the binnings of the grouped_delta fuzz fit repeat an earlier column). A cache hit returns a copy, so the stored array is never shared with a caller.
    """
    n = x.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)
    xc = np.ascontiguousarray(x)
    key = (hashlib.blake2b(xc.view(np.uint8).data, digest_size=16).digest(), int(n_bins), str(xc.dtype), int(n))
    with _BIN_CACHE_LOCK:
        hit = _BIN_CACHE.get(key)
    if hit is not None:
        return np.array(hit, copy=True)
    out = _quantile_bin_numpy_uncached(xc, n_bins)  # outside the lock: threads binning other columns do not queue behind this sort
    with _BIN_CACHE_LOCK:
        if len(_BIN_CACHE) >= _BIN_CACHE_MAX:
            _BIN_CACHE.clear()
        _BIN_CACHE[key] = out.copy()
    return out


def _quantile_bin_numpy_uncached(x: np.ndarray, n_bins: int) -> np.ndarray:
    """The rank binner itself (no cache)."""
    n = x.shape[0]
    keys = np.where(np.isnan(x), np.inf, x)
    sort_idx = np.argsort(keys, kind="mergesort")
    base, rem = divmod(n, n_bins)
    sizes = base + (np.arange(n_bins) < rem).astype(np.int64)
    bin_of_pos = np.repeat(np.arange(n_bins, dtype=np.int32), sizes)
    sv = x[sort_idx]
    new_group = np.ones(n, dtype=bool)
    if n > 1:
        same = (sv[1:] == sv[:-1]) | (np.isnan(sv[1:]) & np.isnan(sv[:-1]))
        new_group[1:] = ~same
    group_start = np.maximum.accumulate(np.where(new_group, np.arange(n), 0))
    out = np.empty(n, dtype=np.int32)
    out[sort_idx] = bin_of_pos[group_start]
    return out


def plugin_mi_numpy(x: np.ndarray, y_c: np.ndarray, n_classes: int, n_bins: int) -> float:
    """Plug-in MI (nats) of one column against shifted labels ``y_c`` in ``0..n_classes-1``; mirrors ``_plugin_mi_classif_njit``."""
    n = x.shape[0]
    if n == 0:
        return 0.0
    b = quantile_bin_numpy(x, n_bins).astype(np.int64)
    # Intentional float64: the twin reproduces the double precision histogram estimator
    hist_xy = np.bincount(b * n_classes + y_c, minlength=n_bins * n_classes).reshape(n_bins, n_classes).astype(np.float64)
    hist_x = hist_xy.sum(axis=1)
    hist_y = hist_xy.sum(axis=0)
    mask = (hist_xy > 0) & (hist_x[:, None] > 0) & (hist_y[None, :] > 0)
    if not mask.any():
        return 0.0
    hx = np.where(hist_x > 0, hist_x, 1.0)
    hy = np.where(hist_y > 0, hist_y, 1.0)
    hxy = np.where(mask, hist_xy, 1.0)
    terms = (hxy / n) * (np.log(hxy) + np.log(float(n)) - np.log(hx)[:, None] - np.log(hy)[None, :])
    mi = float(np.where(mask, terms, 0.0).sum())
    return mi if mi > 0.0 else 0.0


def plugin_mi_classif_batch_numpy(X_cols: np.ndarray, y: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """Per-column plug-in MI of ``X_cols`` (n, k) against discrete ``y``; the numpy twin of ``_plugin_mi_classif_batch_njit``."""
    # Intentional float64: the twin reproduces the double precision histogram estimator
    X = np.asarray(X_cols, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    n, k = X.shape
    # Intentional float64: the twin reproduces the double precision histogram estimator
    out = np.zeros(k, dtype=np.float64)
    if n == 0 or k == 0:
        return out
    y_min = int(y_arr.min())
    y_c = y_arr - y_min
    n_classes = int(y_arr.max()) - y_min + 1
    for j in range(k):
        out[j] = plugin_mi_numpy(X[:, j], y_c, n_classes, int(n_bins))
    return out
