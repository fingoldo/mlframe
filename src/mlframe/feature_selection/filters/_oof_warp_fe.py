"""Out-of-fold warp operator: replace a numeric column by the calibrated ``E[rank(y) | x]`` when that exposes structure the raw column hides from a 10-bin MI and from a linear model.

A column that matters through a non-monotone effect (a sine, a bump, a U shape) has a low plug-in MI when the oscillation is finer than the bins, and a linear model cannot use it at all. The
warp (``_oof_warp_service``) maps the column onto the target's own scale with cross-fitted bin means, so the effect becomes monotone in the target.

Acceptance has no hand-set margin: the warp's held-out MI must exceed the raw column's by more than ``SIGNIFICANCE_Z`` standard errors of the paired difference
(``_fe_gain_stats.paired_gain_se``), and by at least the practical effect ``min_relative_gain`` of the raw MI (a constructor knob). A monotone relation gives a warp that bins like the raw
column and is rejected here (the linear-downstream pool is offered the warps separately, see ``_usability_warp_pool``). Columns with at most ``FEW_CLASSES_MAX`` distinct values are skipped: a
warp of a nominal-like column is a target encoding, which other families already cover.

A warp that wins only through the extreme 5% of the column's range is a tail artefact: a few outliers make ``E[rank(y) | x]`` informative there while the bulk stays flat, and the warped column then
out-ranks the true form of the pair it joins. The gain is therefore also required to be significant on the rows within the central ``1 - 2 * BULK_TRIM`` of the column (``bulk_gain`` / ``bulk_se``).

Replay (kind ``oof_warp1d``) stores the full table, the fill and the output range; it is a pure function of the source column.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Sequence

import numpy as np
from ._fe_frame_ops import fe_frame_from_columns
import pandas as pd

from ._fe_gain_stats import held_out_codes, paired_gain_se, plugin_mi_of_codes
from ._fe_usability_signal import _crit_np_dtype
from ._fe_scan_common import rank_scaled as _rank_scaled
from ._fe_scan_common import scan_index as _scan_index
from ._multiclass_ovr import ovr_indicators, validate_multiclass_mode
from ._oof_warp_service import apply_warp1d, fit_oof_warp1d
from ._y_encoding import FEW_CLASSES_MAX
if TYPE_CHECKING:
    import polars as pl

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

__all__ = ["hybrid_oof_warp_fe", "apply_oof_warp1d_recipe", "build_oof_warp1d_recipe", "warp_candidates", "candidate_fit"]

SIGNIFICANCE_Z = 2.0  # one-sided normal critical value applied to the standard error of the MI gain
DEFAULT_MIN_RELATIVE_GAIN = 0.05  # default of the practical-effect knob
DEFAULT_SCAN_ROWS = 100_000  # the warp is fitted and scored on at most this many evenly spaced rows; rows beyond them get the full table
N_MI_BINS = 10
_MIN_ROWS = 400
BULK_TRIM = 0.025  # each tail of the column's range left out when the warp's gain is re-checked on the bulk

def build_oof_warp1d_recipe(*, name: str, src: str, cx: np.ndarray, cy: np.ndarray, fill: float, lo: float, hi: float) -> "EngineeredRecipe":
    """Frozen recipe of one warp column: the full table, the fill for a non-finite value and the output range."""
    from .engineered_recipes import EngineeredRecipe

    return EngineeredRecipe(
        name=name,
        kind="oof_warp1d",
        src_names=(str(src),),
        # Intentional float64: stored recipe edges keep their f64 contract (persisted payload).
        extra={"cx": np.asarray(cx, dtype=np.float64).copy(), "cy": np.asarray(cy, dtype=np.float64).copy(), "fill": float(fill), "lo": float(lo), "hi": float(hi)},
    )

def apply_oof_warp1d_recipe(recipe: EngineeredRecipe, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
    """Replay one warp column from the stored table; a pure function of the source column."""
    from .engineered_recipes.shared import extract_column

    ex = recipe.extra
    x = np.asarray(extract_column(X, recipe.src_names[0]), dtype=_crit_np_dtype())
    return np.asarray(np.clip(apply_warp1d(x, ex["cx"], ex["cy"], ex["fill"]), ex["lo"], ex["hi"]))

def _has_few_values(v: np.ndarray, cap: int) -> bool:
    """``np.unique(v).size <= cap``; a prefix that already holds more than ``cap`` distinct values settles it without sorting the whole column."""
    head = v[:4096]
    if head.size < v.size and np.unique(head).size > cap:
        return False
    return bool(np.unique(v).size <= cap)


def warp_candidates(
    X: "pd.DataFrame", y: np.ndarray, cols: Sequence[str], *, scan_rows: int = DEFAULT_SCAN_ROWS, seed: int = 0, multiclass: str = "rank", device: Optional[bool] = None
) -> "list[dict]":
    """Fit the warp of each numeric column of ``cols`` and score it against the raw column on the odd rows of the scan sample.

    Returns one dict per usable column: ``col``, ``x`` (the full column), ``fit`` (the service result on the scan rows; ``None`` until :func:`candidate_fit` is asked for it when the device scored
    the column), ``rows`` (the scan index), ``mi_raw``, ``mi_warp``, ``gain``, ``se``, ``bulk_gain``, ``bulk_se`` (the same gain and its standard error on the central rows only), ``cls`` (``None``
    for the rank-scaled warp; the class of the 0/1 indicator with ``multiclass="ovr"``), ``scored_on`` (``"host"`` or ``"device"``).
    Columns that are constant, nominal-like (at most ``FEW_CLASSES_MAX`` distinct values) or too short are skipped.

    ``device``: ``True`` / ``False`` forces the device scan (``_oof_warp_gpu``) or the host pool; ``None`` leaves it to the kernel-tuning entry. A device fault falls back to the host pool.
    """
    from ._y_encoding import encode_y_for_classif_mi

    validate_multiclass_mode(multiclass)
    n = len(X)
    if n < _MIN_ROWS:
        return []
    y_arr = np.asarray(y).ravel()
    rows = _scan_index(n, scan_rows)
    codes = np.asarray(encode_y_for_classif_mi(y_arr[rows]), dtype=np.int64)
    ky = int(codes.max()) + 1
    even = np.arange(len(rows)) % 2 == 0
    y_odd = codes[~even]
    targets: list[tuple[Optional[int], np.ndarray]] = list(ovr_indicators(codes, ky) if multiclass == "ovr" else [])
    if not targets:
        targets = [(None, _rank_scaled(y_arr[rows]))]
    scored = _device_candidates(X, cols, rows, targets, codes, ky, seed, device)
    if scored is not None:
        return scored

    def _one_column(c):
        """The scored warp candidates of one column (one per target), empty when the column is skipped."""
        found: list = []
        x = np.asarray(X[c].to_numpy(), dtype=_crit_np_dtype())
        xr = x[rows]
        finite = np.isfinite(xr)
        if finite.sum() < _MIN_ROWS or _has_few_values(xr[finite], FEW_CLASSES_MAX):
            return []
        cr = held_out_codes(np.where(finite, xr, np.min(xr[finite])), even, ~even, N_MI_BINS)
        mi_r = plugin_mi_of_codes(cr, N_MI_BINS, y_odd, ky)
        x_odd = xr[~even]
        # plain floats: the range is then compared in the column's own type under every numpy promotion rule (a float64 numpy scalar is cast down by numpy 1 and kept by numpy 2)
        lo, hi = (float(v) for v in np.quantile(xr[finite], [BULK_TRIM, 1.0 - BULK_TRIM]))
        bulk = np.isfinite(x_odd) & (x_odd >= lo) & (x_odd <= hi)
        for cls, target in targets:
            fit = fit_oof_warp1d(xr, target, seed=seed)
            cw = held_out_codes(fit["oof"], even, ~even, N_MI_BINS)
            mi_w = plugin_mi_of_codes(cw, N_MI_BINS, y_odd, ky)
            if bulk.sum() >= _MIN_ROWS // 2:
                bulk_gain = plugin_mi_of_codes(cw[bulk], N_MI_BINS, y_odd[bulk], ky) - plugin_mi_of_codes(cr[bulk], N_MI_BINS, y_odd[bulk], ky)
                bulk_se = paired_gain_se(cw[bulk], cr[bulk], y_odd[bulk], ky, N_MI_BINS)
            else:
                bulk_gain, bulk_se = mi_w - mi_r, paired_gain_se(cw, cr, y_odd, ky, N_MI_BINS)
            found.append(
                {
                    "col": c, "cls": cls, "x": x, "fit": fit, "rows": rows, "mi_raw": mi_r, "mi_warp": mi_w, "gain": mi_w - mi_r, "se": paired_gain_se(cw, cr, y_odd, ky, N_MI_BINS),
                    "bulk_gain": bulk_gain, "bulk_se": bulk_se, "target": target, "seed": seed, "scored_on": "host",
                }
            )
        return found

    from ._edge_pool import map_on_edge_pool

    # The columns are independent (own fit, own scores, one seed for all): scanned on the edge-jobs pool and folded in column order, so the result is the serial one.
    per_column = map_on_edge_pool(_one_column, list(cols), min_items=4)
    out = [cand for found in per_column for cand in found]
    return out

#: Bytes of host columns stacked for one device pass of the warp scan (one chunk of the scanned columns at a time).
_STACK_CHUNK_BYTES = 256 << 20


def _device_candidates(X: "pd.DataFrame", cols: Sequence[str], rows: np.ndarray, targets: list, codes: np.ndarray, ky: int, seed: int, device: Optional[bool]) -> "Optional[list[dict]]":
    """The candidates of :func:`warp_candidates` scored by the device scan, in the host's order; ``None`` when the host pool should scan (not chosen, no usable block, a device fault)."""
    from ._oof_warp_gpu import use_device, warp_scores_device
    from ._oof_warp_service import N_BINS, N_FOLDS, SHRINK, _fold_ids

    if not cols or not (use_device(len(rows)) if device is None else device):
        return None
    from ._fe_frame_ops import fe_column_values, fe_stack_rows

    # The scan takes full-length host columns (the device operand cache is keyed by column, shared with the other families) and picks its rows on the device, so the host never needs more
    # than the columns of one device pass at a time: stacking all of them at once was k x n (4 GB at 1000000 x 1000). The columns go in chunks of at most ``_STACK_CHUNK_BYTES``; every
    # column is scored on its own, so the chunks give the numbers of one call over all columns.
    dtype = _crit_np_dtype()
    n_total = len(X)
    chunk = max(1, min(len(cols), _STACK_CHUNK_BYTES // max(1, n_total * int(np.dtype(dtype).itemsize))))
    fold = _fold_ids(len(rows), N_FOLDS, int(seed))
    target_arrays = [t for _cls, t in targets]
    usable_parts, stats_parts = [], []
    for start in range(0, len(cols), chunk):
        names = list(cols[start : start + chunk])
        views = [fe_column_values(X, c) for c in names]
        # the device scan reads the frame store's copies when the columns are the frame's own values (a probe of their rows), and its fallback uploads a contiguous copy of each column: the views
        # serve both as they are when they already hold the scan's dtype; stacking them first was a copy of every column (0.75 s a call at 100000 x 1000)
        columns = views if all(v.dtype == np.dtype(dtype) for v in views) else list(fe_stack_rows(views, dtype))
        got = warp_scores_device(
            columns, names, None if len(rows) == n_total else rows, target_arrays, codes, ky, fold,
            n_folds=N_FOLDS, n_bins=N_BINS, shrink=SHRINK, mi_bins=N_MI_BINS, min_rows=_MIN_ROWS, few_cap=FEW_CLASSES_MAX, bulk_trim=BULK_TRIM, frame=X,
        )  # fmt: skip
        if got is None:
            return None
        usable_parts.append(got[0])
        stats_parts.append(got[1])
    usable = np.concatenate(usable_parts)
    stats = np.concatenate(stats_parts, axis=1)
    out: list = []
    for j, c in enumerate(cols):
        if not usable[j]:
            continue
        for t, (cls, target) in enumerate(targets):
            mi_r, mi_w, se, bulk_gain, bulk_se = (float(v) for v in stats[t, j])
            out.append(
                {
                    "col": c, "cls": cls, "x": None, "X": X, "fit": None, "rows": rows, "mi_raw": mi_r, "mi_warp": mi_w, "gain": mi_w - mi_r, "se": se,
                    "bulk_gain": bulk_gain, "bulk_se": bulk_se, "target": target, "seed": seed, "scored_on": "device",
                }
            )
    return out


def _candidate_x(cand: dict) -> np.ndarray:
    """The full column of a candidate: held by the host scan's candidates, read from the frame on demand for the device scan's (they would otherwise keep every scanned column alive)."""
    x = cand.get("x")
    if x is None:
        from ._fe_frame_ops import fe_column_values

        x = fe_column_values(cand["X"], cand["col"])
    return x


def candidate_fit(cand: dict) -> dict:
    """The warp fit of a candidate (``oof``, ``cx``, ``cy``, ``fill``): the one the host scan made, or the host service's fit made now for a candidate the device scored."""
    fit = cand.get("fit")
    if fit is None:
        fit = cand["fit"] = fit_oof_warp1d(_candidate_x(cand)[cand["rows"]], cand["target"], seed=cand["seed"])
    return dict(fit)


def training_column(cand: dict) -> np.ndarray:
    """The warp column over every row: the cross-fitted value on the fitting rows, the full table on the others."""
    fit = candidate_fit(cand)
    col = apply_warp1d(_candidate_x(cand), fit["cx"], fit["cy"], fit["fill"])
    col[cand["rows"]] = fit["oof"]
    return col

def hybrid_oof_warp_fe(
    X: "pd.DataFrame",
    y: np.ndarray,
    *,
    num_cols: Optional[Sequence[str]] = None,
    top_k: int = 5,
    scan_rows: int = DEFAULT_SCAN_ROWS,
    min_relative_gain: float = DEFAULT_MIN_RELATIVE_GAIN,
    reject_sink: Optional[Callable[..., None]] = None,
    multiclass: str = "rank",
) -> "tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]":
    """Warp every usable numeric column and keep at most ``top_k`` whose held-out MI beats the raw column significantly (see the module docstring).

    Returns ``(X_aug, appended, recipes, enc_df)``; ``y`` only steers the fit and the acceptance, recipes carry the table, never ``y``."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_oof_warp_fe: X must be a pandas DataFrame; got {type(X).__name__}")
    empty: tuple[pd.DataFrame, list, list, pd.DataFrame] = (X, [], [], pd.DataFrame())
    cols = [c for c in (num_cols if num_cols else X.columns) if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if not cols or y is None:
        return empty
    accepted = []
    for cand in warp_candidates(X, y, cols, scan_rows=scan_rows, multiclass=multiclass):
        if (
            cand["gain"] > SIGNIFICANCE_Z * cand["se"]
            and cand["gain"] > float(min_relative_gain) * max(cand["mi_raw"], 0.0)
            and cand["bulk_gain"] > SIGNIFICANCE_Z * cand["bulk_se"]
        ):
            accepted.append(cand)
        elif reject_sink is not None:
            reject_sink(
                gate="oof_warp_gain", candidate=f"oofwarp({cand['col']})", operand_names=str(cand["col"]), operator="oof_warp1d", observed=cand["gain"],
                threshold=SIGNIFICANCE_Z * cand["se"], reason="held-out MI gain over the raw column not significant, below the practical effect, or not carried by the bulk of the column",
            )
    accepted.sort(key=lambda c: -c["gain"])
    new_cols, recipes = {}, []
    for cand in accepted[: int(top_k)]:
        name = f"oofwarp({cand['col']})" if cand["cls"] is None else f"oofwarp({cand['col']},ovr{cand['cls']})"
        if name in X.columns or name in new_cols:
            continue
        col = training_column(cand)
        new_cols[name] = col
        fit = candidate_fit(cand)
        recipes.append(build_oof_warp1d_recipe(name=name, src=cand["col"], cx=fit["cx"], cy=fit["cy"], fill=fit["fill"], lo=float(col.min()), hi=float(col.max())))
    if not new_cols:
        return empty
    enc_df = fe_frame_from_columns(new_cols, X.index)
    return pd.concat([X, enc_df], axis=1), list(new_cols), recipes, enc_df
