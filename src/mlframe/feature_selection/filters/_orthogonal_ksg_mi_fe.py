"""Layer 65: KSG / k-NN MI ranking for hybrid orth-poly FE.

Kernels
-------

The discrete-target estimator is the numba kernel of ``_ksg_cd_fast`` (parallel over columns) with its CUDA twin ``_ksg_cd_gpu`` (one launch per column block, the backend picked per host by the
kernel-tuning cache); this module ranks the candidates with it. Profile record: ``audits/2026-10-22/profiles/_orthogonal_ksg_mi_fe.md``.

Why this layer
--------------

Layer 21's ``score_features_by_mi_uplift`` ranks engineered columns via the
plug-in quantile-binned MI estimator (``_mi_classif_batch``): each feature
is digitised into ``nbins`` quantile bins, then the joint frequency table
gives the plug-in MI. The binning is fast (numba-jit, batched across
columns) and accurate enough for coarse signal - but it has a known weak
spot: SMOOTH continuous structure that lives BELOW the bin resolution gets
averaged out. A subtle He_3-style cubic ripple inside a bin contributes 0
to the binned MI even though k-NN distance-based estimators see it
clearly.

This module ranks engineered columns via the Kraskov-Stoegbauer-Grassberger
k-NN MI estimator (Kraskov et al. 2004, Ross 2014 for the mixed
continuous-discrete variant used by ``sklearn.feature_selection.
mutual_info_classif``). It is the standard non-binning baseline in the
continuous-MI literature (Czyz et al. NeurIPS 2023) and is asymptotically
unbiased for continuous variables, recovering smooth signal that the
binned plug-in misses.

Layer 65 vs Layer 62 / Layer 63
-------------------------------

* Layer 62 (bootstrap): same MI estimator (plug-in), different SCORING
  AGGREGATION (LCB over B replicates).
* Layer 63 (three-gate + OOF): same MI estimator (plug-in), different
  SELECTION GATES (OOF + CMI).
* Layer 65 (this): different MI ESTIMATOR (KSG k-NN), same two-gate
  selection as Layer 21. Captures smooth-signal cases where binning
  hides the win.

Recipe replay
-------------

Each emitted column is backed by an ``orth_univariate`` recipe - the
SAME kind Layer 21 uses - because the engineered VALUES are bit-equal to
Layer 21; only the SCORING (and therefore the selection) changes. Replay
reuses the existing ``_apply_orth_univariate`` path.

NOT wired into ``MRMR.fit`` by default - opt-in via
``fe_hybrid_orth_ksg_enable=True``.
"""
from __future__ import annotations

from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name, split_engineered_name

import logging
from typing import Optional, Sequence

import numpy as np

import pandas as pd

from ._orthogonal_univariate_fe import generate_univariate_basis_features
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._lazy_host_codes import length_of
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

# Below this baseline a source is treated as no-signal: the uplift ratio is
# suppressed (it would otherwise explode) and an absolute MI floor is required
# instead - the same guard JMIM applies (Layer 21/65+).
_BASELINE_EPS = 1e-6
_ABS_MI_FLOOR = 1e-3

__all__ = [
    "score_features_by_ksg_mi_uplift",
    "hybrid_orth_mi_ksg_fe",
    "hybrid_orth_mi_ksg_fe_with_recipes",
]

def _is_discrete_target(y: np.ndarray) -> bool:
    """Decide classif vs regression dispatch for KSG MI.

    Heuristic: integer-dtype OR floating-dtype with <= 32 unique values
    routes to ``mutual_info_classif`` (each class is a conditioning regime);
    higher-cardinality floats route to ``mutual_info_regression`` (KSG with
    continuous y). Mirrors the qcut-or-cast logic used downstream so
    Layer 65 stays consistent with the wider hybrid_orth wiring.
    """
    arr = np.asarray(y)
    if np.issubdtype(arr.dtype, np.integer):
        return True
    if arr.dtype.kind == "b":
        return True
    if arr.dtype.kind in "fc":
        return int(np.unique(arr).size) <= 32
    return True

def _ksg_mi_batch_with_missing(X: np.ndarray, y: np.ndarray, finite: np.ndarray, *, n_neighbors: int, random_state: int) -> np.ndarray:
    """:func:`_ksg_mi_batch` for a matrix with non-finite values: complete columns in one call, every other column on the rows where it is finite (0.0 when fewer than ``n_neighbors + 2`` rows remain)."""
    out = np.zeros(X.shape[1], dtype=np.float64)  # Intentional float64: MI output vector (output contract of the ranking consumers)
    complete = finite.all(axis=0)
    if complete.any():
        out[complete] = _ksg_mi_batch(X[:, complete], y, n_neighbors=n_neighbors, random_state=random_state)
    for j in np.flatnonzero(~complete):
        rows = finite[:, j]
        if int(rows.sum()) >= n_neighbors + 2:
            column = np.ascontiguousarray(X[rows, j][:, None])  # one column of the kept rows, not every column of them first (X[rows][:, [j]] copied n x p per incomplete column)
            out[j] = _ksg_mi_batch(column, y[rows], n_neighbors=n_neighbors, random_state=random_state)[0]
    return out


def _ksg_mi_batch(
    X: np.ndarray, y: np.ndarray, *, n_neighbors: int = 3,
    random_state: int = 0,
) -> np.ndarray:
    """Per-column KSG MI(X[:, j]; y) via sklearn's k-NN MI estimators.

    Dispatches to ``mutual_info_classif`` (Ross 2014 mixed-KSG variant)
    for discrete y, ``mutual_info_regression`` (classical Kraskov 2004
    KSG) for continuous y. Both are k-NN distance-based and
    asymptotically unbiased on continuous features - the headline
    accuracy claim over the plug-in quantile-binned MI estimator.

    Returns shape ``(n_features,)`` in nats. We pass
    ``discrete_features=False`` because the orth-poly engineered columns
    are continuous-valued by construction.
    """
    # The input keeps its own dtype until a path needs double: ``ksg_mi_discrete_target`` makes its own float64 working copy, and a second whole-block copy here sat beside it at the 500000-row memory peak
    # (440 MB at 110 columns). The values are the same: a float32 or float64 column widens exactly.
    X_in = np.asarray(X)
    if X_in.ndim == 1:
        X_in = X_in.reshape(-1, 1)
    y_arr = np.asarray(y).ravel()
    finite = np.isfinite(X_in)
    if not finite.all():
        # sklearn's k-NN MI rejects NaN: the finite columns are scored together and a column with a missing value on its own rows (as the plug-in batch MI does); a column with too few rows scores 0.
        X = np.asarray(X_in, dtype=np.float64)  # Intentional float64: a float32 cast quantises columns with a large offset before the k-NN distances
        return _ksg_mi_batch_with_missing(X, y_arr, finite, n_neighbors=int(n_neighbors), random_state=int(random_state))
    del finite
    if _is_discrete_target(y_arr):
        if not np.issubdtype(y_arr.dtype, np.integer):
            # densify via np.unique(return_inverse=...) rather than
            # truncating .astype(int64) - non-integer labels (e.g. 0.1/0.2/...) would otherwise
            # all collapse to class 0.
            _, y_arr = np.unique(y_arr, return_inverse=True)
            y_arr = y_arr.astype(np.int64, copy=False)
        # Same estimate as sklearn (scaling, Kraskov noise stream and nextafter radius reproduced; agrees to ~1e-12), 20-50x faster for single continuous columns. The columns are all finite here
        # (a matrix with a missing value was handed to ``_ksg_mi_batch_with_missing`` above).
        # per column (each column its own noise stream) and remembered for the fit: the ensemble scorer asks for the same columns with the same k and seed
        from ._orthogonal_univariate_fe._orth_scoring_memo import cached_ksg_columns

        return cached_ksg_columns(X_in, y_arr, n_neighbors=int(n_neighbors), random_state=int(random_state))
    else:
        # Same estimate as sklearn's ``mutual_info_regression`` (scaling, Kraskov noise stream and nextafter radius reproduced; agrees to ~1e-13), 17-40x faster: no trees, no joblib.
        from ._ksg_cc_fast import ksg_mi_continuous_target

        X = np.asarray(X_in, dtype=np.float64)  # Intentional float64: a float32 cast quantises columns with a large offset before the k-NN distances
        return ksg_mi_continuous_target(X, y_arr.astype(np.float64), n_neighbors=int(n_neighbors), random_state=int(random_state))

_KSG_FRAME_BLOCK_BYTES = 128 * 1024 * 1024


def _frame_block(frame: pd.DataFrame, j0: int, j1: int, stored: bool = True, raw: "pd.DataFrame | None" = None) -> np.ndarray:
    """The criterion-dtype host matrix of the columns ``j0:j1`` of ``frame``; ``stored`` registers it under the column names so the device scorer reads the frame store's columns instead of uploading the block
    (a frame of one-shot engineered columns is not registered: the store would keep columns nothing reads again and push the raw ones out)."""
    from ._fe_frame_device_store import register_matrix

    # bench-attempt-rejected (2026-12-12): stacking fe_column_values views with stack_columns took 233 ms at 100000 x 400 float32, against 0 ms (one block, a view)
    # and 68 ms (one block per column) for this pandas copy.
    host: np.ndarray = frame.iloc[:, j0:j1].to_numpy(dtype=_crit_np_dtype())
    if stored:
        register_matrix(host, frame, list(frame.columns[j0:j1]))
    elif raw is not None:
        from ._fe_cells_device import register_cells

        register_cells(host, raw, list(frame.columns[j0:j1]))  # the device rebuilds the cells from the stored raw columns instead of uploading them
    return host


def _ksg_mi_frame(frame: pd.DataFrame, y_arr: np.ndarray, *, n_neighbors: int, random_state: int, stored: bool = True, raw: "pd.DataFrame | None" = None) -> np.ndarray:
    """:func:`_ksg_mi_batch` of a frame's columns in the criterion dtype (the estimator scales and adds its noise in double precision from the widened values, on the device when it can). A discrete target scores every column
    on its own noise stream, so the copy of the frame is made in column blocks of at most 128 MB (a 458 MB double copy at 30000 x 2000 failed to allocate beside a wide fit); a continuous target draws one noise stream across the columns and takes the whole block."""
    n, k = len(frame), frame.shape[1]
    width = max(1, _KSG_FRAME_BLOCK_BYTES // max(1, 8 * n))  # sized by the double copy the estimator makes of a block
    if k <= width or not _is_discrete_target(y_arr):
        return _ksg_mi_batch(_frame_block(frame, 0, k, stored, raw), y_arr, n_neighbors=n_neighbors, random_state=random_state)
    out = np.empty(k, dtype=np.float64)  # Intentional float64: MI output vector (output contract of the ranking consumers)
    for j0 in range(0, k, width):
        out[j0 : j0 + width] = _ksg_mi_batch(_frame_block(frame, j0, j0 + width, stored, raw), y_arr, n_neighbors=n_neighbors, random_state=random_state)
    return out


def score_features_by_ksg_mi_uplift(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_neighbors: int = 3,
    random_state: int = 0,
) -> pd.DataFrame:
    """KSG / k-NN-based variant of :func:`score_features_by_mi_uplift`.

    Parameters
    ----------
    raw_X : DataFrame
        Original source columns (used to compute the per-source baseline
        KSG-MI(source; y)). Indexing-position aligned to ``y``.
    engineered_X : DataFrame
        Output of :func:`generate_univariate_basis_features`. Column
        names must carry the ``"{source}__{basis_code}{degree}"`` suffix
        so the baseline can be looked up by source.
    y : array-like (n,)
        Discrete target. KSG variant from Ross 2014 handles binary /
        multiclass directly via per-class k-NN distances; no qcut needed.
    n_neighbors : int
        ``k`` in the KSG estimator. Standard literature defaults are
        ``3..6``; sklearn defaults to ``3``. Larger k = more bias toward
        marginal independence (smaller MI) but lower variance. ``3`` is
        the asymptotically-unbiased recommendation from Kraskov 2004 and
        the Czyz 2023 NeurIPS benchmark sweet spot.
    random_state : int
        RNG seed for sklearn's internal tie-breaking jitter.

    Returns
    -------
    DataFrame with columns ``[engineered_col, source_col, baseline_mi,
    engineered_mi, uplift]`` sorted by ``uplift`` descending. ``baseline_mi``
    and ``engineered_mi`` are KSG-estimated and may be SMALLER in absolute
    value than the plug-in equivalents on coarse-binned signal but LARGER
    on smooth signal that binning erases.
    """
    if len(raw_X) != len(engineered_X):
        raise ValueError(
            f"score_features_by_ksg_mi_uplift: raw_X has {len(raw_X)} rows " f"but engineered_X has {len(engineered_X)}; positional row " f"alignment required."
        )
    if len(raw_X) != length_of(y):
        raise ValueError(f"score_features_by_ksg_mi_uplift: raw_X has {len(raw_X)} rows " f"but y has {length_of(y)}; positional row alignment " f"required.")
    y_arr = np.asarray(y).ravel()
    raw_cols = list(raw_X.columns)
    if engineered_X.empty:
        return pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi",
            "engineered_mi", "uplift",
        ])
    raw_mi = _ksg_mi_frame(raw_X, y_arr, n_neighbors=int(n_neighbors), random_state=int(random_state))
    raw_mi_map = dict(zip(raw_cols, raw_mi.tolist()))
    eng_mi = _ksg_mi_frame(engineered_X, y_arr, n_neighbors=int(n_neighbors), random_state=int(random_state), stored=False, raw=raw_X)
    rows = []
    for j, eng_name in enumerate(engineered_X.columns):
        source = source_of_engineered_name(eng_name)
        baseline = float(raw_mi_map.get(source, 0.0))
        emi = float(eng_mi[j])
        # Near-zero baseline makes the uplift ratio explode past the gate even
        # on a no-signal source; suppress the ratio there and let the absolute
        # MI floor decide (mirrors the JMIM guard).
        # This used to hard-set uplift=0.0 (always failing
        # gate 1, uplift>=min_uplift) whenever emi was below the FIXED _ABS_MI_FLOOR=1e-3 - but the real
        # absolute-MI gate (gate 2, `engineered_mi >= abs_floor`) uses a DYNAMIC MAD-based abs_floor that
        # can sit BELOW 1e-3, so a candidate with 1e-4 <= emi < 1e-3 could get hard-rejected here even
        # though it would have cleared the intended dynamic gate 2. Always let gate 2 decide for a
        # near-zero-baseline candidate (uplift=inf never fails gate 1) - this only ever WIDENS acceptance
        # relative to the pre-fix behaviour, never narrows it, so it cannot admit a candidate the intended
        # dynamic floor itself would reject.
        if baseline < _BASELINE_EPS:
            uplift = float("inf")
        else:
            uplift = emi / baseline
        rows.append({
            "engineered_col": eng_name,
            "source_col": source,
            "baseline_mi": baseline,
            "engineered_mi": emi,
            "uplift": uplift,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("uplift", ascending=False).reset_index(drop=True)
    return df

def hybrid_orth_mi_ksg_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    n_neighbors: int = 3,
    random_state: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """KSG-MI variant of :func:`hybrid_orth_mi_fe`.

    Replaces the plug-in quantile-binned MI estimator with the KSG k-NN
    estimator (sklearn's ``mutual_info_classif``, n_neighbors=k).
    Selection rule mirrors Layer 21: (1) uplift >= ``min_uplift``,
    (2) engineered_mi >= ``min_abs_mi_frac * max(raw_baseline_mi)``,
    then top-K by uplift.

    The smooth-signal win: on engineered columns whose discriminating
    structure lives BELOW the plug-in's ``nbins=10`` quantile bin
    resolution (e.g. a He_3 cubic ripple modulating class probability
    inside a bin), the plug-in scores zero MI gain while the KSG k-NN
    estimator scores the genuine MI uplift and the column enters
    the top-K.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with the KSG-ranked top-K winners appended.
        scores : the full KSG-MI ranking DataFrame (winners + rejects).
    """
    engineered = generate_univariate_basis_features(
        X, cols=cols, degrees=degrees, basis=basis, y=y,
    )
    if engineered.empty:
        return X, pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi",
            "engineered_mi", "uplift",
        ])
    raw_X = X[[
        c for c in (cols or X.columns)
        if c in X.columns and pd.api.types.is_numeric_dtype(X[c])
    ]]
    scores = score_features_by_ksg_mi_uplift(
        raw_X, engineered, y,
        n_neighbors=int(n_neighbors), random_state=int(random_state),
    )
    if scores.empty:
        return X, scores
    # Two-gate selection on KSG-estimated MI:
    # 1. relative: uplift >= min_uplift
    # 2. absolute: engineered_mi >= max(legacy_floor, MAD-noise floor)
    raw_baselines = scores["baseline_mi"].to_numpy()
    max_raw_baseline = float(raw_baselines.max()) if raw_baselines.size else 0.0
    legacy_floor = float(min_abs_mi_frac) * max(0.0, max_raw_baseline)
    # MAD-based noise floor on baseline distribution - legitimate signal
    # is an extreme outlier above the noise band's median+sigma*MAD.
    if raw_baselines.size >= 4:
        med = float(np.median(raw_baselines))
        mad = float(np.median(np.abs(raw_baselines - med)))
        noise_floor = med + 3.5 * 1.4826 * mad
    else:
        noise_floor = 0.0
    eng_mis = scores["engineered_mi"].to_numpy()
    if eng_mis.size >= 4:
        med_e = float(np.median(eng_mis))
        mad_e = float(np.median(np.abs(eng_mis - med_e)))
        eng_noise_floor = med_e + 3.5 * 1.4826 * mad_e
    else:
        eng_noise_floor = 0.0
    abs_floor = max(legacy_floor, noise_floor, eng_noise_floor)
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor)]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores

@fe_timed("orth_mi_ksg")
def hybrid_orth_mi_ksg_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    n_neighbors: int = 3,
    random_state: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_ksg_fe` plus a list of
    ``orth_univariate`` recipes - one per appended column - so that
    ``MRMR.transform`` can recompute each engineered column on test data
    without re-running the KSG MI ranking.

    Recipes are byte-identical to Layer 21 because the engineered VALUES
    are byte-identical - only the SCORING (and therefore the selection)
    differs. The recipe parser logic is reused unchanged.
    """
    from .engineered_recipes import build_orth_univariate_recipe
    from ._orthogonal_univariate_fe import _evaluate_basis_column

    X_aug, scores = hybrid_orth_mi_ksg_fe(
        X, y,
        cols=cols, degrees=degrees, basis=basis,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        n_neighbors=int(n_neighbors), random_state=int(random_state),
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    recipes = []
    code_to_basis = CODE_TO_BASIS
    for name in appended:
        if "__" not in name:
            continue
        src, suffix = split_engineered_name(name)
        chosen_basis = None
        chosen_degree = None
        for code in BASIS_NAME_CODES:
            if suffix.startswith(code):
                rest = suffix[len(code) :]
                if rest.isdigit():
                    chosen_basis = code_to_basis[code]
                    chosen_degree = int(rest)
                    break
        if chosen_basis is None or chosen_degree is None:
            log_throttle(
                logger,
                "orth_ksg_mi_fe_cannot_parse_basis_degree",
                logging.WARNING,
                "hybrid_orth_mi_ksg_fe_with_recipes: cannot parse " "basis/degree from column name %r; skipping recipe build.",
                name,
            )
            continue
        # freeze the fit-time basis-preprocess params into the recipe so
        # transform() replays byte-exactly (mirrors the BUG2 FIX already applied to the canonical
        # Layer-21 hybrid_orth_mi_fe_with_recipes - see that function's identical block for the full
        # rationale). Recomputing on the FULL fit-time column (X[src]) is safe/exact: it reproduces the
        # same preprocess params the fit path used, it does not refit on any transform-time slice.
        _pp = None
        try:
            _col_full = np.asarray(X[src].values, dtype=np.float64)  # Intentional float64: the params the replay applies must be the ones the fit-time values used (float64 basis axis)
            _, _pp = _evaluate_basis_column(_col_full, chosen_basis, int(chosen_degree), return_params=True)
        except Exception as exc:
            # Was a bare except with zero logging,
            # silently reverting this column to the pre-B-17 refit-at-replay behaviour on any
            # exception (including a genuine programming bug), with no diagnostic trace.
            log_throttle(logger, "orthogonal_ksg_mi_fe.hot_loop_warning", logging.WARNING, "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r", exc)
            _pp = None
        recipes.append(build_orth_univariate_recipe(
            name=name, src_name=src,
            basis=chosen_basis, degree=chosen_degree,
            preprocess_params=_pp,
        ))
    return X_aug, scores, recipes
