"""Target-aware per-group supervised bins (Layer 88 IT enhancement), carved out of `_grouped_quantile_fe.py`.

:func:`generate_target_aware_group_bins` fits MDLP edges per group on K-fold OOF splits and
:func:`apply_target_aware_group_bin` replays them. The parent module re-exports every public name, so
`from ._grouped_quantile_fe import generate_target_aware_group_bins` keeps working.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from ._internals import group_key_strings
from ._y_encoding import encode_y_for_classif_mi

logger = logging.getLogger(__name__)

# Minimum per-group sample size to fit a trustworthy within-group quantile /
# supervised bin; smaller groups fall back to the pooled global edges.
_MIN_GROUP_SIZE = 8


def engineered_name_target_aware_bin(num_col: str, group_col: str) -> str:
    """Column name for the target-aware (MDLP-supervised) per-group bin index of ``num_col`` grouped by ``group_col``."""
    return f"grptabin({num_col}|{group_col})"

# ---------------------------------------------------------------------------
# Target-aware per-group supervised bins (IT enhancement, OOF leak-safe)
# ---------------------------------------------------------------------------

def _fit_group_edges(vals: np.ndarray, yv: np.ndarray, n_bins: int) -> np.ndarray:
    """Supervised MDLP edges for one group's ``(vals, yv)``; falls back to
    fixed quantile edges when MDLP returns no split (degenerate / weak signal).
    Returns INNER edges (no -inf / +inf sentinels).
    """
    from ._adaptive_nbins import edges_fayyad_irani

    fin = np.isfinite(vals)
    vals = vals[fin]
    yv = yv[fin]
    if vals.size < _MIN_GROUP_SIZE or np.unique(vals).size < 2:
        return np.array([], dtype=_crit_np_dtype())
    try:
        edges = edges_fayyad_irani(vals, yv.astype(np.int64))
    except Exception as e:
        logger.warning("edges_fayyad_irani failed: %s", e)
        edges = np.array([], dtype=_crit_np_dtype())
    if edges.size == 0:
        # Fallback: fixed quantile edges capped at n_bins.
        nb = max(2, int(n_bins))
        qs = np.linspace(0.0, 1.0, nb + 1)[1:-1]
        edges = np.unique(np.quantile(vals, qs))
    return np.asarray(edges, dtype=_crit_np_dtype())

@fe_timed("target_aware_group_bins")
def generate_target_aware_group_bins(
    X: pd.DataFrame,
    y: np.ndarray,
    group_cols: Sequence[str],
    num_cols: Sequence[str],
    n_bins: int = 5,
    n_folds: int = 5,
    random_state: int = 0,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Per-group supervised bin index that maximises ``I(bin; y)`` within each
    group, assigned OOF (K-fold) to be leak-safe.

    For each (group, num) pair:

    1. Round-robin K-fold assignment over a shuffled index (Layer 33 pattern).
    2. For each fold ``f``: fit per-group MDLP edges on rows in folds ``!= f``;
       assign the bin index for fold-``f`` rows via ``searchsorted`` on their
       group's edges. The bin a row lands in never saw its own ``y``.
    3. Refit per-group edges on ALL rows for the persisted recipe (test-time
       replay), storing one inner-edge array per group + a pooled global
       fallback for unseen groups.

    Returns ``(enc_df, raw_recipes)``. The OOF bin index is the engineered
    column (leak-safe for in-fold MI scoring); the recipe carries the all-rows
    refit edges so test replay is a pure function of X.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_target_aware_group_bins: X must be a pandas DataFrame; " f"got {type(X).__name__}")
    group_cols = [c for c in group_cols if c in X.columns]
    y_arr = np.asarray(y)
    y_arr = encode_y_for_classif_mi(y_arr)

    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    if not group_cols:
        return pd.DataFrame(index=X.index), raw_recipes

    n = len(X)
    n_folds = max(2, int(n_folds))
    rng = np.random.default_rng(int(random_state))
    perm = rng.permutation(n)
    fold_ids = np.empty(n, dtype=np.int64)
    fold_ids[perm] = np.arange(n) % n_folds
    # train_mask/test_mask depend only on (f, fold_ids), not on group_col/num_col; precompute once
    # instead of recomputing inside the group_col x num_col x fold triple loop below.
    _fold_masks = [(fold_ids != f) for f in range(n_folds)]
    _fold_test_masks = [~m for m in _fold_masks]

    for group_col in group_cols:
        g_keys = group_key_strings(X[group_col])
        cur_num_cols = [c for c in num_cols if c in X.columns and c != group_col and pd.api.types.is_numeric_dtype(X[c])]
        # Precompute the row indices per group key once.
        group_rows: dict[str, np.ndarray] = {str(gv): idx.to_numpy() for gv, idx in pd.Series(np.arange(n)).groupby(g_keys, sort=False)}
        for num_col in cur_num_cols:
            x = np.asarray(X[num_col].to_numpy(), dtype=_crit_np_dtype())
            finite_all = x[np.isfinite(x)]
            global_edges = _fit_group_edges(finite_all, y_arr[np.isfinite(x)], n_bins) if finite_all.size else np.array([], dtype=_crit_np_dtype())

            # ---- OOF bin assignment for leak-safe MI scoring ----
            # bench-attempt-FUTURE: capping the n_folds x n_groups MDLP refits below
            # (e.g. refit only groups above a higher min-count, route the rest to global_edges)
            # changes OOF bin edges => NOT identity-safe and NOT selection-equivalent. _benchmarks/
            # bench_grouped_quantile_fe.py measured 100% of qualifying groups (n=100k, n_groups
            # 50/100/200) having per-group MDLP edges that DIFFER from the pooled global edges, so
            # any group rerouted to the global fallback gets a different searchsorted bin index for
            # every one of its rows => different oof_bin values => different MI(bin;y) => possibly
            # different downstream feature selection. Per-group divergence from global IS the whole
            # point of target-aware bins (within-group signal global edges miss), so the cap cannot
            # be made identity-preserving. Uncapped cost is bounded (0.36-0.48s @ n=100k here); revisit
            # only for pathologically high group counts, and then with a SIZE/COUNT gate, never a blanket cap.
            oof_bin = np.zeros(n, dtype=_crit_np_dtype())
            for f in range(n_folds):
                train_mask = _fold_masks[f]
                test_mask = _fold_test_masks[f]
                if not train_mask.any() or not test_mask.any():
                    continue
                # Small-group fallback edges must be fit on this fold's TRAIN rows only. Using the all-rows
                # ``global_edges`` (fit on every row INCLUDING the scored fold) let the fold's own y shape the cut
                # points that then bin it - a y-leak into the OOF MI score that can float a pure-noise tiny-group bin
                # above the gate. The persisted recipe below still uses all-rows edges (serving is out-of-sample).
                _tr_finite = train_mask & np.isfinite(x)
                fold_global_edges = _fit_group_edges(x[_tr_finite], y_arr[_tr_finite], n_bins) if _tr_finite.any() else global_edges
                for rows in group_rows.values():
                    tr = rows[train_mask[rows]]
                    te = rows[test_mask[rows]]
                    if te.size == 0:
                        continue
                    if tr.size >= _MIN_GROUP_SIZE:
                        edges = _fit_group_edges(x[tr], y_arr[tr], n_bins)
                    else:
                        edges = fold_global_edges
                    # Position inside the group's own cells (0..1), not the raw cell index: MDLP cuts a different number of times in different groups (extra cuts inside a mode
                    # on noisy labels), so index k means "high mode" in a one-cut group and "middle of the low mode" in a four-cut one.
                    # A missing x gets position 0.0 explicitly (searchsorted would place NaN above every cut, i.e. in the top cell).
                    oof_bin[te] = np.where(np.isnan(x[te]), 0.0, np.searchsorted(edges, x[te], side="right") / max(1, int(edges.size)))

            # ---- All-rows refit edges for the persisted recipe ----
            group_edges: dict[str, list] = {}
            for key, rows in group_rows.items():
                if rows.size >= _MIN_GROUP_SIZE:
                    edges = _fit_group_edges(x[rows], y_arr[rows], n_bins)
                else:
                    edges = global_edges
                group_edges[key] = np.asarray(edges, dtype=_crit_np_dtype()).tolist()

            name = engineered_name_target_aware_bin(num_col, group_col)
            encoded[name] = np.nan_to_num(oof_bin, nan=0.0)
            raw_recipes[name] = {
                "group_col": group_col,
                "num_col": num_col,
                "op": "target_aware_bin",
                "group_edges": group_edges,
                "global_edges": np.asarray(global_edges, dtype=_crit_np_dtype()).tolist(),
                "n_bins": int(n_bins),
            }

    enc_df = pd.DataFrame(encoded, index=X.index, copy=False)
    return enc_df, raw_recipes

def apply_target_aware_group_bin(X_test: pd.DataFrame, recipe: dict) -> np.ndarray:
    """Replay a target-aware group bin position from the stored per-group edges,
    reading only ``X_test``. Each row maps its value through ``searchsorted`` on
    its group's stored edges, divided by the number of edges (position 0..1 inside the
    group's own cells); unseen groups use the pooled global edges.
    """
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_target_aware_group_bin: X_test must be a DataFrame; got " f"{type(X_test).__name__}")
    group_col = recipe["group_col"]
    num_col = recipe["num_col"]
    if group_col not in X_test.columns or num_col not in X_test.columns:
        raise KeyError(f"apply_target_aware_group_bin: missing column(s) {group_col!r}/" f"{num_col!r} from X_test")
    g_keys = group_key_strings(X_test[group_col])
    x = np.asarray(X_test[num_col].to_numpy(), dtype=_crit_np_dtype())
    group_edges = recipe["group_edges"]
    global_edges = np.asarray(recipe["global_edges"], dtype=_crit_np_dtype())
    out = np.zeros(x.shape, dtype=_crit_np_dtype())
    cache: dict[str, np.ndarray] = {}
    for gv, idx in pd.Series(np.arange(len(x))).groupby(g_keys, sort=False):
        rows = idx.to_numpy()
        key = str(gv)
        edges = cache.get(key)
        if edges is None:
            if key in group_edges:
                edges = np.asarray(group_edges[key], dtype=_crit_np_dtype())
            else:
                edges = global_edges
            cache[key] = edges
        out[rows] = np.where(np.isnan(x[rows]), 0.0, np.searchsorted(edges, x[rows], side="right") / max(1, int(edges.size)))
    return np.nan_to_num(out, nan=0.0)
