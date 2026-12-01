"""Shared recipe-replay coercion helper for the grouped-aggregate FE family
(_grouped_agg_fe, _grouped_quantile_fe, _ratio_delta_fe): independently duplicated across those
modules under different names, consolidated here so a fix can't silently drift out of sync
across copies.
"""
from __future__ import annotations

import threading
import weakref
from typing import Any, cast

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
import pandas as pd

_KEY_PREP_LOCK = threading.Lock()
_KEY_PREP: "dict[int, tuple]" = {}  # id(key array) -> (weak reference to the array, missing mask, present mask, codes, distinct keys); a dead reference never matches a reused id
_KEY_PREP_MAX = 8


def _prepare_keys(g_keys: np.ndarray) -> tuple:
    """``(missing, present, codes, uniq)`` of a key array, computed without the cache."""
    missing = np.asarray(pd.isna(g_keys), dtype=bool)
    present = ~missing
    codes: np.ndarray = np.empty(0, dtype=np.intp)
    uniq: Any = np.empty(0, dtype=object)
    if present.any():
        codes, uniq = pd.factorize(g_keys[present])
    return missing, present, codes, uniq


def _prepared_keys(g_keys: np.ndarray) -> tuple:
    """``(missing, present, codes, uniq)`` of a key array; the families call ``broadcast_lookup`` with the SAME array for every (column, statistic) of a group, so the mask and the hash pass are done once per array.

    The cache is keyed by array identity, so the key array must not be mutated in place between a fit's calls (``clear_key_prep_cache`` drops it when a fit ends)."""
    with _KEY_PREP_LOCK:
        hit = _KEY_PREP.get(id(g_keys))
        if hit is not None and hit[0]() is g_keys:
            return hit[1:]
    missing, present, codes, uniq = _prepare_keys(g_keys)
    with _KEY_PREP_LOCK:
        hit = _KEY_PREP.get(id(g_keys))  # another thread may have prepared this array while this one did
        if hit is not None and hit[0]() is g_keys:
            return hit[1:]
        for dead in [k for k, v in _KEY_PREP.items() if v[0]() is None]:
            _KEY_PREP.pop(dead, None)
        while len(_KEY_PREP) >= _KEY_PREP_MAX:
            _KEY_PREP.pop(next(iter(_KEY_PREP)), None)  # evict-ok: a miss only re-factorizes the key array
        _KEY_PREP.setdefault(id(g_keys), (weakref.ref(g_keys), missing, present, codes, uniq))
    return missing, present, codes, uniq


def clear_key_prep_cache() -> None:
    """Drop every prepared key array; called when a fit ends."""
    with _KEY_PREP_LOCK:
        _KEY_PREP.clear()


def broadcast_lookup(g_keys: np.ndarray, lookup: dict, glob: float, dtype: Any = None) -> np.ndarray:
    """Map each row's group key through ``lookup`` (str-keyed), unseen -> ``glob``; the result is NaN-scrubbed to ``glob``.

    Group columns are low-cardinality, so the ``str(key)`` + ``dict.get`` is resolved once per DISTINCT key and broadcast back by code, not once per row (the per-row listcomp
    form was a Layer-88 hotspot); output element for element equal to the per-row mapping. The distinct keys come from a hash-based ``pd.factorize``: the sort-based ``np.unique``
    sorted all n string keys on every one of the (group, column, stat) calls (7.6 ms each at n=20000) and refuses unorderable mixed-type keys. NaN and None factorize into one
    category but ``str()`` tells them apart ('nan' vs 'None'), so missing rows are mapped one by one; there are few. Shared by grouped_agg_fe, grouped_quantile_fe and group_distance_fe."""
    cacheable = isinstance(g_keys, np.ndarray)  # a list / Series is converted to a fresh array per call, which the identity-keyed cache can never hit
    g_keys = np.asarray(g_keys)
    dtype = _crit_np_dtype() if dtype is None else dtype  # a caller subtracting the broadcast from a double-precision column asks for double precision (a float32 group mean of a large-offset column is off by an ulp of the offset)
    missing, present, codes, uniq = _prepared_keys(g_keys) if cacheable else _prepare_keys(g_keys)
    # the non-finite replacement is elementwise, so it is applied to the few distinct values and the gather carries it to every row (no full-length pass)
    uniq_vals = np.nan_to_num(np.array([lookup.get(str(_k), glob) for _k in uniq], dtype=dtype), nan=glob, posinf=glob, neginf=glob) if present.any() else None
    if not missing.any() and uniq_vals is not None:
        return cast("np.ndarray", uniq_vals[codes])
    out = np.empty(g_keys.shape[0], dtype=dtype)
    if uniq_vals is not None:
        out[present] = uniq_vals[codes]
    for i in np.flatnonzero(missing):
        out[i] = np.nan_to_num(np.array([lookup.get(str(g_keys[i]), glob)], dtype=dtype), nan=glob, posinf=glob, neginf=glob)[0]
    return out


def auto_detect_num_cols_plain(X: pd.DataFrame, group_cols: "list | tuple | set", max_cols: int = 32) -> list:
    """Pick up to ``max_cols`` numeric candidate columns excluding ``group_cols``: all float columns
    qualify, integer columns only if high-cardinality (>500 uniques, i.e. not really categorical). No
    ``grp``-prefix exclusion -- shared by the group_distance_fe / composite_group_agg_fe pair."""
    group_set = set(group_cols)
    out: list = []
    for c in X.columns:
        if c in group_set:
            continue
        col = X[c]
        if not pd.api.types.is_numeric_dtype(col):
            continue
        if pd.api.types.is_float_dtype(col):
            out.append(str(c))
            continue
        if int(col.nunique(dropna=True)) > 500:
            out.append(str(c))
    return out[:max_cols]


def auto_detect_num_cols_skip_grp(X: pd.DataFrame, group_cols: "list | tuple | set", max_cols: int = 32) -> list:
    """Pick up to ``max_cols`` numeric candidate columns excluding ``group_cols`` AND already-``grp``-prefixed
    engineered columns (a per-group stat of one of those would build a nested recipe that can't replay from
    raw X at transform time, and the aggregate is constant within group anyway): shared by the
    grouped_quantile_fe / grouped_agg_fe pair."""
    group_set = set(group_cols)
    out: list = []
    for c in X.columns:
        if c in group_set:
            continue
        if str(c).startswith("grp"):
            continue
        col = X[c]
        if not pd.api.types.is_numeric_dtype(col):
            continue
        if pd.api.types.is_float_dtype(col):
            out.append(str(c))
            continue
        if int(col.nunique(dropna=True)) > 500:
            out.append(str(c))
    return out[:max_cols]


def coerce_X_for_grouped(X: "pd.DataFrame | Any", group_col: str, num_col: str, recipe_name: str) -> pd.DataFrame:
    """Extract only ``group_col``/``num_col`` into a narrow pandas frame for recipe replay, accepting
    pandas/polars/structured-ndarray input without a full-frame copy."""
    if isinstance(X, pd.DataFrame):
        return X
    try:
        import polars as _pl

        if isinstance(X, _pl.DataFrame):
            return pd.DataFrame(
                {
                    group_col: X[group_col].to_numpy(),
                    num_col: X[num_col].to_numpy(),
                }
            , copy=False)
    except ImportError:
        pass
    if isinstance(X, np.ndarray) and X.dtype.names is not None:
        return pd.DataFrame({group_col: X[group_col], num_col: X[num_col]}, copy=False)
    raise TypeError(f"recipe '{recipe_name}': cannot extract {group_col!r}/{num_col!r} from X of type {type(X).__name__}")

def auto_detect_group_cols(X: pd.DataFrame, max_cols: int = 4, caller: str = 'grouped FE') -> list:
    """Pick up to ``max_cols`` candidate grouping columns, preferring the shared detector.

    Falls back to a plain low/medium-cardinality non-float scan when ``detect_group_column_candidates``
    cannot be imported. ``caller`` only labels the debug line -- it was the sole difference between the
    three module-local copies this replaces, which is exactly the shape that drifts on the next fix.
    """
    import logging

    logger = logging.getLogger(__name__)
    try:
        from ...training.composite import detect_group_column_candidates

        cands = detect_group_column_candidates(X)
        return [name for name, _info in cands[:max_cols]]
    except Exception as _e:
        logger.warning("%s auto-detect: detector import failed (%s); result degraded to the fallback cardinality scan.", caller, _e)
        out: list = []
        n = len(X)
        for c in X.columns:
            col = X[c]
            if pd.api.types.is_float_dtype(col):
                continue
            nun = int(col.nunique(dropna=True))
            if 3 <= nun <= min(500, max(3, n // 2)):
                out.append(str(c))
        return out[:max_cols]
