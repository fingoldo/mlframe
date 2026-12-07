"""Kernel-tuning entry of the expanding per-entity statistic over the strict past (``_expanding_stat_past_only``): the njit walk against the device twin, swept in every placement. The
key is the row count; the statistic travels as its integer code."""

from __future__ import annotations

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._ktc_entry import column_entry
from ._temporal_agg_fe import _EXPANDING_STAT_CODE, _STAT_DTYPE, _expanding_stat_past_only_njit
from ._temporal_agg_fe_twin_gpu import expanding_stat_past_only_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_ENTITIES = 200
_STAT_NAME = {code: name for name, code in _EXPANDING_STAT_CODE.items()}


def _host(sorted_vals, group_codes, stat_code) -> np.ndarray:
    """The host expanding statistic of the rows in (entity, time) order by the njit walk."""
    gc = np.ascontiguousarray(group_codes, dtype=np.int64)
    n_groups = int(gc.max()) + 1 if gc.size else 1
    return np.asarray(_expanding_stat_past_only_njit(np.ascontiguousarray(sorted_vals, dtype=_STAT_DTYPE), gc, int(stat_code), n_groups))


def _dev(sorted_vals, group_codes, stat_code):
    """The device expanding statistic (None without a device)."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    return _dev_fn(sorted_vals, group_codes, _STAT_NAME[int(stat_code)])


def _sweep_inputs(dims: dict) -> tuple:
    """Values with some NaN, ascending entity codes (the rows are already in entity order) and the standard-deviation statistic (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    vals = rng.standard_normal(n)
    vals[rng.random(n) < 0.01] = np.nan
    return vals, np.sort(rng.integers(0, _SWEEP_ENTITIES, n)).astype(np.int64), _EXPANDING_STAT_CODE["std"]


_SPEC, _auto = column_entry(__name__, "expanding_stat_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def expanding_stat_auto(sorted_vals: np.ndarray, group_codes: np.ndarray, stat: str) -> np.ndarray:
    """The expanding ``stat`` over each entity's strict past on the side the cache picks for the row count."""
    return np.asarray(_auto(sorted_vals, group_codes, _EXPANDING_STAT_CODE[stat]))


__all__ = ["_SPEC", "_SWEEP_ROWS", "expanding_stat_auto"]
