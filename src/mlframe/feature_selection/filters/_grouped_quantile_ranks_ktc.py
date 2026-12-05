"""Kernel-tuning entry of ``_grouped_quantile_ranks._pct_rank_in_sorted`` (the CDF position of each query in a sorted reference): host numpy against the device twin, swept in every
placement. The key is the number of queries, so the queries come first in the entry's arguments."""

from __future__ import annotations

import numpy as np

from ._grouped_quantile_ranks import _pct_rank_in_sorted as _host_fn
from ._grouped_quantile_ranks_twin_gpu import pct_rank_in_sorted_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_REFERENCE = 50_000


def _host(x, sorted_vals) -> np.ndarray:
    """The host CDF positions of the queries ``x``."""
    return np.asarray(_host_fn(np.asarray(sorted_vals), np.asarray(x)))


def _dev(x, sorted_vals):
    """The device CDF positions of the queries ``x`` (None without a usable device)."""
    return _dev_fn(sorted_vals, x)


def _sweep_inputs(dims: dict) -> tuple:
    """Queries with ties and a few NaN, and a sorted reference with ties (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    x = np.round(rng.standard_normal(n), 2)
    x[:: max(n // 50, 1)] = np.nan
    return x, np.sort(np.round(rng.standard_normal(_SWEEP_REFERENCE), 2))


_SPEC, _auto = column_entry(__name__, "pct_rank_in_sorted_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-6, atol=1e-6, salt=2)


def pct_rank_in_sorted_auto(sorted_vals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The CDF position of each ``x`` in ``sorted_vals`` on the side the cache picks for the query count."""
    return _auto(x, sorted_vals)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "pct_rank_in_sorted_auto"]
