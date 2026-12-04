"""Kernel-tuning entry of ``pointwise_mi`` (per-row pointwise mutual information of integer codes and target codes): host njit kernel against the device twin, swept in every
placement. ``paired_gain_se`` and ``plugin_mi_of_codes`` of ``_fe_gain_stats`` reduce on the side of their own entries below (key: the row count), which keep the per-row vector
off the host."""

from __future__ import annotations

import numpy as np

from ._fe_gain_stats import pointwise_mi as _host_fn
from ._fe_gain_stats_twin_gpu import paired_gain_se_dev as _se_dev_fn
from ._fe_gain_stats_twin_gpu import plugin_mi_of_codes_dev as _mi_dev_fn
from ._fe_gain_stats_twin_gpu import pointwise_mi_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [50_000, 500_000, 4_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """Ten-level codes and a two-level target correlated with them (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    codes = rng.integers(0, 10, n).astype(np.int64)
    return codes, ((codes + rng.integers(0, 12, n)) % 2).astype(np.int64)


def _host(codes, y, n_codes=10, ky=2):
    """The host pointwise MI vector."""
    return _host_fn(codes, n_codes, y, ky)


def _dev(codes, y, n_codes=10, ky=2):
    """The device pointwise MI vector (None without a device)."""
    return _dev_fn(codes, n_codes, y, ky)


_SPEC, _auto = column_entry(__name__, "pointwise_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def pointwise_mi_auto(codes: np.ndarray, n_codes: int, y_codes: np.ndarray, ky: int) -> np.ndarray:
    """``pointwise_mi`` on the side the cache picks for the row count; the host function's argument order."""
    c = np.asarray(codes)
    if c.ndim != 1 or c.dtype.kind not in "iu" or not c.size:
        return _host_fn(codes, n_codes, y_codes, ky)
    return _auto(c, y_codes, int(n_codes), int(ky))  # type: ignore[no-any-return]


def _mi_host(codes, y, n_codes=10, ky=2):
    """The host plug-in MI (nats) of the codes."""
    return float(_host_fn(codes, int(n_codes), y, int(ky)).mean())


def _mi_dev(codes, y, n_codes=10, ky=2):
    """The device plug-in MI (nats) of the codes (None without a device)."""
    return _mi_dev_fn(codes, int(n_codes), y, int(ky))


_MI_SPEC, _mi_auto = column_entry(__name__, "plugin_mi_of_codes_backend", _mi_host, _mi_dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-12)


def plugin_mi_of_codes_auto(codes: np.ndarray, n_codes: int, y_codes: np.ndarray, ky: int) -> float:
    """The plug-in MI (nats) of integer codes on the side the cache picks for the row count; the host function's argument order."""
    c = np.asarray(codes)
    if c.ndim != 1 or c.dtype.kind not in "iu" or not c.size:
        return float(_host_fn(codes, n_codes, y_codes, ky).mean())
    return float(_mi_auto(c, y_codes, int(n_codes), int(ky)))


def _se_sweep_inputs(dims: dict) -> tuple:
    """A candidate and a baseline code set with a two-level target (fixed seed), the target level count and the code count."""
    rng = np.random.default_rng(1)
    n = int(dims["n_samples"])
    cand = rng.integers(0, 10, n).astype(np.int64)
    base = rng.integers(0, 10, n).astype(np.int64)
    return cand, base, ((cand + rng.integers(0, 12, n)) % 2).astype(np.int64), 2, 10


def _se_host(cand, base, y, ky=2, n_codes=10):
    """The host standard error of the per-row difference of the two pointwise MIs."""
    d = _host_fn(cand, int(n_codes), y, int(ky)) - _host_fn(base, int(n_codes), y, int(ky))
    return float(d.std() / np.sqrt(len(d)))


def _se_dev(cand, base, y, ky=2, n_codes=10):
    """The device standard error of the per-row difference (None without a device)."""
    return _se_dev_fn(cand, base, y, int(ky), int(n_codes))


_SE_SPEC, _se_auto = column_entry(__name__, "paired_gain_se_backend", _se_host, _se_dev, _se_sweep_inputs, _SWEEP_ROWS, rtol=1e-7, atol=1e-12)


def paired_gain_se_auto(cand_codes: np.ndarray, base_codes: np.ndarray, y_codes: np.ndarray, ky: int, n_codes: int) -> float:
    """The paired standard error of the gain on the side the cache picks for the row count; the host function's argument order."""
    c = np.asarray(cand_codes)
    b = np.asarray(base_codes)
    if c.ndim != 1 or c.dtype.kind not in "iu" or b.dtype.kind not in "iu" or b.shape != c.shape or not c.size:
        d = _host_fn(cand_codes, n_codes, y_codes, ky) - _host_fn(base_codes, n_codes, y_codes, ky)
        return float(d.std() / np.sqrt(len(d)))
    return float(_se_auto(c, b, y_codes, int(ky), int(n_codes)))


__all__ = ["_SPEC", "_MI_SPEC", "_SE_SPEC", "_SWEEP_ROWS", "pointwise_mi_auto", "plugin_mi_of_codes_auto", "paired_gain_se_auto"]
