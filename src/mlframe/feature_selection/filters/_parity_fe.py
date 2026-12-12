"""Floor-parity features with a data-driven period: ``floor(x / period) mod 2`` on a single numeric column.

A target of the form ``floor(k * x) mod 2`` (a square wave in one continuous column) carries no linear signal in the raw
column and is not fitted by the smooth or sinusoidal bases. The period is not known in advance, so it is found by scanning a
geometric grid for the period whose parity feature has the highest mutual information with the target. Each candidate column
is kept only when that MI beats the raw column's MI by a clear margin, and the features are replayed from recipes that hold
the column name, the period and the op, so ``transform`` reproduces them exactly without the target.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numba import njit, prange

from ._periodic_fe import build_modular_recipe, engineered_name_modular
from ._periodic_fe_ktc import apply_modular_auto

logger = logging.getLogger(__name__)

__all__ = ["scan_parity_period", "hybrid_parity_fe_with_recipes"]

_GRID_POINTS = 120
_BINS = 10


# bench-attempt-rejected (2026-10-14): cupy grid scan (per-period bincount, MI on device, data resident) vs this njit kernel on GTX 1050 Ti,
# n=1e5: 0.030 s vs 0.026 s; n=1e6: 0.257 s vs 0.227 s. The 8-core prange kernel stays the only backend for this scan.
@njit(cache=True, parallel=True, nogil=True)
def _parity_mi_grid_njit(v: np.ndarray, y_codes: np.ndarray, n_classes: int, periods: np.ndarray) -> np.ndarray:
    """MI (nats) of ``floor(v / p) mod 2`` with the discrete target for every candidate period ``p``, periods scanned in parallel.

    Counts the 2 x n_classes contingency table per period straight from the codes, so the scan costs O(n) per period with no
    per-call allocation; the class totals do not depend on the period and are counted once. The period is applied as a multiply
    by its reciprocal, which can move a value that sits exactly on a bin edge into the neighbouring bin; the selected feature is
    unchanged because the grid is geometric and the MI is flat across that edge.
    """
    n = v.shape[0]
    out = np.zeros(periods.shape[0], dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    cls_tot = np.zeros(n_classes, dtype=np.int64)
    for i in range(n):
        cls_tot[y_codes[i]] += 1
    for g in prange(periods.shape[0]):
        inv = 1.0 / periods[g]
        counts = np.zeros((2, n_classes), dtype=np.int64)
        for i in range(n):
            c = int(np.floor(v[i] * inv)) & 1
            counts[c, y_codes[i]] += 1
        mi = 0.0
        for c in range(2):
            row = counts[c, :].sum()
            if row == 0:
                continue
            for k in range(n_classes):
                nij = counts[c, k]
                if nij == 0:
                    continue
                mi += (nij / n) * np.log((nij * n) / (row * cls_tot[k]))
        out[g] = mi
    return out


from ._numba_utils import (
    _mi_codes_njit,
)
from mlframe.feature_selection.filters._fe_family_timing import fe_timed


def _parity_grid(v: np.ndarray) -> np.ndarray:
    """Geometric grid of candidate periods spanning the column's central range, from a small fraction to twice its span."""
    lo, hi = np.nanquantile(
        # Intentional float64: column quantiles in double
        np.asarray(v, dtype=np.float64),
        [0.01, 0.99],
    )  # Intentional float64: the quantiles of a float32 column are taken in double, as before
    span = float(hi - lo)
    if not np.isfinite(span) or span <= 0.0:
        return np.empty(0)
    return np.geomspace(span / 200.0, span * 2.0, _GRID_POINTS)


def _dense_codes(y: np.ndarray) -> np.ndarray:
    """The dense rank of every label among the sorted distinct labels (``np.unique(y, return_inverse=True)[1]``) as int64; an integer or boolean label with a small range is ranked through a count table instead of a sort."""
    y = np.asarray(y).ravel()
    if y.dtype.kind in "iub" and y.size:
        lo = int(y.min())
        span = int(y.max()) - lo + 1
        if span <= (1 << 20):
            shifted = y.astype(np.int64) - lo
            rank = np.cumsum(np.bincount(shifted, minlength=span) > 0) - 1
            codes: np.ndarray = np.asarray(rank[shifted], dtype=np.int64)
            return codes
    ranks: np.ndarray = np.unique(y, return_inverse=True)[1].astype(np.int64).ravel()
    return ranks


def _raw_mi(v: np.ndarray, y: np.ndarray) -> float:
    """MI of the raw column with the target: exact codes for a column with at most ``_BINS`` distinct values, else quantile binning into ``_BINS`` bins."""
    # a head sample with more than ``_BINS`` distinct values already decides "many levels": the sort of the whole column is only needed for a column that may have few
    v = np.asarray(
        # Intentional float64: column quantiles in double
        v,
        # Intentional float64: column quantiles in double
        dtype=np.float64,
    )  # Intentional float64: transient per-column widening (exact for a float32 column); the stored column keeps its own dtype
    head = v[:4096]
    levels = np.unique(v) if (head.shape[0] == v.shape[0] or np.unique(head).size <= _BINS) else None
    if levels is not None and levels.size <= _BINS:
        # The quantile edges of a two-valued column are [lo, hi] and the upper bin is clipped away, which put both values in code 0 and gave a binary
        # column an MI of 0: a parity feature that is an exact copy of it then showed the column's whole MI as uplift and was appended.
        codes = np.searchsorted(levels, v).astype(np.int64)
        n_codes = max(int(levels.size), 1)
    else:
        edges = np.unique(np.nanquantile(v, np.linspace(0.0, 1.0, _BINS + 1)))
        codes = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, max(len(edges) - 2, 0)).astype(np.int64)
        n_codes = max(len(edges) - 1, 1)
    y_codes = _dense_codes(y)
    return float(_mi_codes_njit(codes, n_codes, y_codes, int(y_codes.max()) + 1))


def scan_parity_period(v: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """``(best_period, best_mi)`` of the parity feature ``floor(v / period) mod 2`` against the discrete target ``y``.

    Returns ``(nan, 0.0)`` when the column has no usable span, so the caller can skip it.
    """
    # a float column keeps its own dtype: the kernel multiplies each element by the double reciprocal of the period, which widens a float32 value exactly, so a stored double copy bought nothing
    v = np.asarray(v).ravel()
    if v.dtype.kind != "f":
        v = v.astype(np.float64)  # Intentional float64: integer columns are widened for floor(v / period) mod 2
    y = np.asarray(y).ravel()
    finite = np.isfinite(v)
    if not finite.all():
        v, y = v[finite], y[finite]
    grid = _parity_grid(v)
    if grid.size == 0:
        return float("nan"), 0.0
    y_codes = _dense_codes(y)
    # Intentional float64: input of floor(v / period) mod 2; float32 cannot resolve the period on large values
    mis = _parity_mi_grid_njit(np.ascontiguousarray(v), y_codes, int(y_codes.max()) + 1, grid)
    g = int(np.argmax(mis))
    return float(grid[g]), max(float(mis[g]), 0.0)


def _scan_parity_columns(usable: list, y_arr: np.ndarray, frame: Any = None, pre_grids: "list | None" = None) -> "list[tuple[float, float]]":
    """``scan_parity_period`` of every ``(name, values, labels, all_finite)`` entry: the all-finite columns go to the device grid scan in one batch (when it applies), the others to the host scan one by one."""
    out: "list[Any]" = [None] * len(usable)
    batch = [i for i, (_c, v, _y, fin) in enumerate(usable) if fin]
    if batch and len(usable[batch[0]][1]) and len(np.unique(y_arr)) <= 4:
        from ._parity_gpu import parity_mi_grids_gpu, use_device_parity

        n_rows = len(usable[batch[0]][1])
        if use_device_parity(n_rows, operands=(usable[batch[0]][1],)):
            grids = [pre_grids[i] if pre_grids is not None and pre_grids[i] is not None else _parity_grid(usable[i][1]) for i in batch]
            ok_idx = [j for j, g in enumerate(grids) if g.size]
            y_codes = _dense_codes(y_arr)
            mis = (
                parity_mi_grids_gpu(
                    [usable[batch[j]][1] for j in ok_idx],
                    y_codes,
                    int(y_codes.max()) + 1,
                    [grids[j] for j in ok_idx],
                    frame,
                    [usable[batch[j]][0] for j in ok_idx],
                )
                if ok_idx
                else None
            )
            if mis is not None:
                for j, mi in zip(ok_idx, mis):
                    best = int(np.argmax(mi))
                    out[batch[j]] = (float(grids[j][best]), max(float(mi[best]), 0.0))
                for j, grid in enumerate(grids):
                    if not grid.size:
                        out[batch[j]] = (float("nan"), 0.0)
    return [out[i] if out[i] is not None else scan_parity_period(usable[i][1], usable[i][2]) for i in range(len(usable))]


def _device_prep(X: Any, cols: "Sequence[str]", y_arr: np.ndarray) -> dict:
    """``{column: (period grid, raw MI)}`` of the all-finite float32 columns of ``cols``, prepared together on the device when the swept verdict says so (``{}`` otherwise: each column prepares on the host)."""
    n = len(y_arr)
    if n < 20 or len(cols) < 2:
        return {}
    f32 = [c for c in cols if pd.api.types.is_numeric_dtype(X[c]) and X[c].dtype == np.float32]
    if len(f32) < 2:
        return {}
    from ._parity_prep_gpu import parity_prep_block, use_device_parity_prep

    if not use_device_parity_prep(n, len(f32)):
        return {}
    got = parity_prep_block([np.asarray(X[c].to_numpy()) for c in f32], _dense_codes(y_arr))
    if got is None:
        return {}
    lo, hi, mi, fin = got
    out: dict = {}
    for j, c in enumerate(f32):
        if not fin[j]:
            continue
        span = float(hi[j] - lo[j])
        grid = np.geomspace(span / 200.0, span * 2.0, _GRID_POINTS) if np.isfinite(span) and span > 0.0 else np.empty(0)  # as ``_parity_grid``
        out[c] = (grid, float(mi[j]))
    return out


@fe_timed("parity")
def hybrid_parity_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    top_k: int = 4,
    min_uplift: float = 0.05,
) -> tuple[pd.DataFrame, list[str], list, pd.DataFrame]:
    """Append the best parity feature of each numeric column whose MI beats the raw column by ``min_uplift``, at most ``top_k``.

    Returns ``(X_augmented, appended_names, recipes, scores)``. ``scores`` lists every scanned column with its raw MI, the
    best period and the parity MI, so the decision is inspectable.
    """
    y_arr = np.asarray(y).ravel()
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    rows = []
    # the columns are widened to double (the period needs it) and scanned a block at a time: all of them at once were 800 MB at 1000000 rows x 100 columns
    block = max(1, (256 << 20) // (4 * max(len(y_arr), 1)))
    from ._edge_pool import map_on_edge_pool

    for start in range(0, len(cols), block):
        usable = []
        prepared = _device_prep(
            X, cols[start : start + block], y_arr
        )  # {column: (grid, raw MI)} of the all-finite float32 columns, prepared together on the device
        for c in cols[start : start + block]:
            if c in prepared:
                usable.append((c, np.asarray(X[c].to_numpy()), y_arr, True))
                continue
            v = np.asarray(X[c].to_numpy())  # a float column stays in its own dtype (widening a float32 value is exact and happens inside the kernels)
            if v.dtype.kind != "f":
                v = v.astype(np.float64)  # Intentional float64: integer columns are widened for floor(v / period) mod 2
            ok = np.isfinite(v)
            if ok.sum() < 20:
                continue
            usable.append((c, v[ok], y_arr[ok], bool(ok.all())))
        scans = _scan_parity_columns(usable, y_arr, X, [prepared[u[0]][0] if u[0] in prepared else None for u in usable])
        # the raw MI of a column (a sort and a quantile pass) reads that column only: the columns go to the edge-jobs pool (one thread was 40 percent CPU at 1000000 rows)
        rest = [u for u in usable if u[0] not in prepared]
        pooled = iter(map_on_edge_pool(lambda item: _raw_mi(item[1], item[2]), rest))
        raws = [prepared[u[0]][1] if u[0] in prepared else next(pooled) for u in usable]
        for (c, _v_ok, _y_ok, _all_finite), (period, pmi), raw in zip(usable, scans, raws):
            if not np.isfinite(period):
                continue
            rows.append({"col": c, "raw_mi": raw, "period": period, "parity_mi": pmi, "uplift": pmi - raw})
    scores = pd.DataFrame(rows, columns=["col", "raw_mi", "period", "parity_mi", "uplift"])
    keep = scores[scores["uplift"] >= float(min_uplift)].sort_values("parity_mi", ascending=False).head(int(top_k))

    X_aug = X.copy(deep=False)  # only new engineered names are written
    appended, recipes = [], []
    for _, r in keep.iterrows():
        name = engineered_name_modular(str(r["col"]), float(r["period"]), "parity")
        if name in X_aug.columns:
            continue
        # Intentional float64: input of floor(v / period) mod 2; float32 cannot resolve the period on large values
        X_aug[name] = apply_modular_auto(np.asarray(X[r["col"]].to_numpy(), dtype=np.float64), float(r["period"]), "parity")
        appended.append(name)
        recipes.append(build_modular_recipe(name=name, src_name=str(r["col"]), period=float(r["period"]), op="parity"))
    return X_aug, appended, recipes, scores
