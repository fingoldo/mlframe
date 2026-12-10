"""Layer 63: THREE-GATE + K-fold OOF MI ranking for hybrid orth-poly FE.

Why this layer
--------------

Layer 21 / Layer 62 select engineered orth-poly columns via a TWO-gate
rule on a PLUG-IN MI estimator that sees the SAME rows the column was
engineered from. Two failure modes follow:

  1. **Plug-in MI is biased UP on small n.** The estimator overestimates
     the true MI by roughly ``(K - 1) / (2n)`` per source / engineered
     column (Miller-Madow first-order correction). On rare-imbalance or
     small-fold settings the bias is large enough to push a noise-driven
     candidate past the absolute MAD floor: it's pure inflation, but the
     floor doesn't know that. K-fold OOF MI - score on held-out folds and
     average - naturally regularises the bias because the held-out rows
     never contributed to the column's bin edges.

  2. **Two gates miss "duplicate signal" candidates.** ``y = sign(x^2 -
     1)`` is already covered by ``x__He2``. A second basis column like
     ``x__T2`` or even another quadratic form has near-identical marginal
     MI (both monotone in ``|x|``) and clears both gates - but it adds
     no new information conditional on the already-selected support.
     The third gate ``CMI(candidate; y | support) >= cmi_min`` kills
     exactly this case: once ``x__He2`` is in the support, ``CMI(x__T2;
     y | x__He2)`` collapses near zero, and the candidate is dropped.

Layer 63 combines both ideas into a single selection criterion:

  * **OOF MI baseline + engineered.** ``score_features_by_kfold_oof_mi``
    splits the rows into K folds, scores baseline_mi / engineered_mi on
    each held-out fold using bin edges fitted on the training fold, then
    averages. The returned uplift is OOF / OOF (both regularised).

  * **Three-gate selection.**
      Gate 1 (relative): ``uplift_oof >= min_uplift`` (default 1.05).
      Gate 2 (absolute): ``engineered_oof_mi >= max(legacy_floor,
                                                    MAD_noise_floor)``
                         - same MAD construction as Layer 21 but on the
                         OOF distribution.
      Gate 3 (conditional): when ``current_support`` is non-empty,
                         ``CMI(candidate; y | support) >= cmi_min``.
                         When the support is empty Gate 3 is skipped
                         (CMI reduces to marginal MI which Gate 1 already
                         covers).

  * **Top-K by uplift_oof** among gate-survivors.

Recipe replay
-------------

Each emitted column is backed by an ``orth_univariate`` recipe (same kind
Layer 21 emits): the engineered VALUES are bit-equal to Layer 21 because
``generate_univariate_basis_features`` is shared. Only the SELECTION rule
changes. Replay therefore reuses the existing ``_apply_orth_univariate``
path - no new recipe kind required.

NOT wired into ``MRMR.fit`` by default - opt-in via
``fe_hybrid_orth_three_gate_enable=True``.
"""

from __future__ import annotations

from mlframe.system import host_memory
from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name, split_engineered_name

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

from typing import Any

import numpy as np

from mlframe.utils.env_flags import env_int

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from ._fe_cells_device import register_cells
from ._fe_frame_device_store import register_matrix, select_columns
from ._orthogonal_shared import coerce_y_classif
from ._orthogonal_univariate_fe import (
    _mi_classif_batch,
    generate_univariate_basis_features,
)
from ._mi_greedy_cmi_fe import (
    _cmi_from_binned,
    _quantile_bin,
    _renumber_joint,
)
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._lazy_host_codes import length_of
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

# CPX12b: the batched-across-columns train-edge binner
# (_bin_with_train_edges_batched) shares one np.quantile partition per fold across
# all columns. Measured (bench_oof_three_gate_train_edge_binning.py): a clean win at
# small/mid per-fold train sizes (2.23x @ n=2k/p=50, 1.29x @ n=5k/p=100) that fades
# to neutral by ~16k train rows and turns into a slight regression (~0.93x @ 50k/100)
# as the batched quantile loses the per-column cache locality of the scalar path.
# We therefore GATE on per-fold TRAIN-row count: batch below the threshold, fall back
# to the bit-identical scalar per-column path above it. Override via env var for
# hardware retuning.
_OOF_BATCH_BINNING_MAX_TRAIN_ROWS = 16000  # default; the env override is read on every call

__all__ = [
    "score_features_by_kfold_oof_mi",
    "hybrid_orth_mi_three_gate_fe",
    "hybrid_orth_mi_three_gate_fe_with_recipes",
]


def _stratified_fold_indices(
    y_int: np.ndarray,
    n_folds: int,
    seed: int,
) -> list[np.ndarray]:
    """Build K stratified test-fold index arrays.

    Stratification preserves per-class proportions so each fold has at
    least one example of each class whenever possible. Falls back to
    plain shuffled K-fold when a class has fewer than ``n_folds``
    examples (avoids 0-size strata).
    """
    n = int(y_int.size)
    n_folds_eff = max(2, int(n_folds))
    rng = np.random.default_rng(int(seed))
    classes, inv = np.unique(y_int, return_inverse=True)
    # Fallback: plain K-fold if any class is too small to stratify.
    counts = np.bincount(inv)
    if classes.size < 2 or counts.min() < n_folds_eff:
        perm = rng.permutation(n)
        return [perm[i::n_folds_eff] for i in range(n_folds_eff)]
    # Stratified: distribute each class's indices round-robin into folds.
    fold_lists: list[list[int]] = [[] for _ in range(n_folds_eff)]
    for k in range(classes.size):
        idx_k = np.where(inv == k)[0]
        idx_k = rng.permutation(idx_k)
        for j, gi in enumerate(idx_k):
            fold_lists[j % n_folds_eff].append(int(gi))
    return [np.array(sorted(f), dtype=np.int64) for f in fold_lists]


def _bin_with_train_edges(
    train_vals: np.ndarray,
    test_vals: np.ndarray,
    nbins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantile-bin train_vals at ``nbins`` equi-frequency cuts; apply the
    SAME cut edges to test_vals (np.searchsorted with right=False).

    Returns ``(train_bins, test_bins)`` as int64 arrays. Edges fitted on
    train only -> no leakage from test rows into the binning step.
    Constant columns (only 1 unique edge) collapse to bin 0 everywhere.
    """
    train = np.ascontiguousarray(train_vals, dtype=np.float64)  # Intentional float64: train operand for the three-gate MI statistic
    test = np.ascontiguousarray(test_vals, dtype=np.float64)  # Intentional float64: test operand for the three-gate MI statistic
    qs = np.linspace(0.0, 1.0, int(nbins) + 1)[1:-1]
    if qs.size == 0 or train.size == 0:
        return (
            np.zeros(train.size, dtype=np.int64),
            np.zeros(test.size, dtype=np.int64),
        )
    finite_train = train[np.isfinite(train)]
    if finite_train.size == 0:
        return (
            np.zeros(train.size, dtype=np.int64),
            np.zeros(test.size, dtype=np.int64),
        )
    # The edges come from the finite train values (a NaN in the sample would turn every edge into NaN and drop the column's whole signal); NaN rows get their own bin.
    edges = np.unique(np.quantile(finite_train, qs))
    train_bins = np.searchsorted(edges, train, side="right").astype(np.int64)
    test_bins = np.searchsorted(edges, test, side="right").astype(np.int64)
    train_bins[np.isnan(train)] = edges.size + 1
    test_bins[np.isnan(test)] = edges.size + 1
    return train_bins, test_bins


def _bin_with_train_edges_batched(
    train_arr: np.ndarray,
    test_arr: np.ndarray,
    nbins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched-across-columns equivalent of :func:`_bin_with_train_edges`.

    For a single fold, fit equi-frequency quantile edges on the TRAIN rows of
    ALL columns at once via one ``np.quantile(train_arr, qs, axis=0)`` call,
    then apply those train-fitted edges (per-column ``np.searchsorted``) to both
    the train and test rows of every column. The edges depend ONLY on the train
    rows - test rows never influence a cut boundary - so this is the SAME
    leakage-free K-fold OOF binning the scalar per-column path produces, just
    vectorised across columns (one quantile partition for the batch instead of
    ``p`` separate calls).

    Bit-identical to looping :func:`_bin_with_train_edges` over columns: the inner
    quantile cuts ``qs = linspace(0, 1, nbins+1)[1:-1]``, the per-column
    ``np.unique`` edge dedup, and the ``side='right'`` searchsorted convention all
    match exactly, including the degenerate empty-edges (constant column -> bin 0)
    and empty-quantile (nbins<=1) cases.

    Parameters
    ----------
    train_arr, test_arr : (n_train, p) / (n_test, p) float arrays
        Positionally column-aligned. Edges are fitted on ``train_arr`` only.
    """
    train = np.ascontiguousarray(train_arr, dtype=np.float64)  # Intentional float64: train operand for the three-gate MI statistic
    test = np.ascontiguousarray(test_arr, dtype=np.float64)  # Intentional float64: test operand for the three-gate MI statistic
    n_train = train.shape[0]
    p = train.shape[1] if train.ndim == 2 else 0
    n_test = test.shape[0]
    train_bins = np.zeros((n_train, p), dtype=np.int64)
    test_bins = np.zeros((n_test, p), dtype=np.int64)
    qs = np.linspace(0.0, 1.0, int(nbins) + 1)[1:-1]
    if qs.size == 0 or n_train == 0 or p == 0:
        return train_bins, test_bins
    # One batched quantile partition for all columns -> (qs.size, p). This is the
    # whole point: amortise the partition-based selector across columns instead of
    # p separate np.quantile calls, while keeping the edges train-row-only.
    with np.errstate(invalid="ignore"):
        edges_all = np.quantile(train, qs, axis=0)  # shape (qs.size, p)
    # a column with a NaN in the TEST block goes through the scalar path too: searchsorted would put NaN in the top bin, the scalar path gives it its own bin
    all_finite: np.ndarray = np.asarray(np.isfinite(train).all(axis=0) & ~np.isnan(test).any(axis=0))
    for j in range(p):
        if not all_finite[j]:
            train_bins[:, j], test_bins[:, j] = _bin_with_train_edges(train[:, j], test[:, j], nbins)
            continue
        edges = np.unique(edges_all[:, j])  # per-column dedup, matches scalar path
        if edges.size == 0:
            continue
        train_bins[:, j] = np.searchsorted(edges, train[:, j], side="right")
        test_bins[:, j] = np.searchsorted(edges, test[:, j], side="right")
    return train_bins, test_bins


def _fold_test_bins(
    arr: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_cols: int,
    nbins: int,
) -> np.ndarray:
    """Test-row bin codes for all columns of one fold, train-edges only.

    Dispatches between the batched-across-columns binner (small/mid folds, a
    measured win) and the scalar per-column path (large folds, where the batched
    quantile loses cache locality). Both paths fit edges on the fold's TRAIN rows
    only and are bit-identical - the gate only affects performance, never the
    OOF MI values. See :data:`_OOF_BATCH_BINNING_MAX_TRAIN_ROWS`.
    """
    if train_idx.size <= env_int("MLFRAME_OOF_BATCH_BINNING_MAX_TRAIN_ROWS", _OOF_BATCH_BINNING_MAX_TRAIN_ROWS, minimum=0):
        _, test_bins = _bin_with_train_edges_batched(
            arr[train_idx, :],
            arr[test_idx, :],
            nbins=nbins,
        )
        return test_bins
    test_bins = np.zeros((test_idx.size, n_cols), dtype=np.int64)
    for j in range(n_cols):
        _, tb = _bin_with_train_edges(
            arr[train_idx, j],
            arr[test_idx, j],
            nbins=nbins,
        )
        test_bins[:, j] = tb
    return test_bins


def _y_entropy(y_bin: np.ndarray) -> "tuple[float, int]":
    """``(H(y), observed support)`` of a binned label array exactly as :func:`_mi_from_binned_xy` computes them, for passing as its ``y_entropy``."""
    n = float(y_bin.size)
    counts = np.bincount(y_bin)
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0, 0
    p = counts.astype(np.float64) / n  # Intentional float64: probability vector for the entropy statistic
    return float(-np.sum(p * np.log(p))), int(counts.size)


def _mi_from_binned_xy(x_bin: np.ndarray, y_bin: np.ndarray, *, clip_zero: bool = True, y_entropy: "tuple[float, int] | None" = None) -> float:
    """Miller-Madow-corrected plug-in MI ``H(X) + H(Y) - H(X, Y)`` from
    binned int arrays.

    The raw plug-in MI on a finite sample carries a positive bias from
    the second-order Miller-Madow expansion. On the small held-out folds
    K-fold OOF creates (n_test ~ n / K), that bias dominates a noise
    column's true MI - without the correction OOF MI on noise reports
    VALUES STRICTLY LARGER than the full-frame plug-in MI, defeating
    the regularisation claim of Gate 2.

    We use the *maximum-support* form of Miller-Madow:
        bias ~= (K_X * K_Y - K_X - K_Y + 1) / (2 n)
    where K_X and K_Y are the MAXIMUM possible support sizes (==
    number of distinct values that COULD appear), not the observed
    sizes. On the small folds the observed K_XY is typically below
    K_X * K_Y due to under-sampling of joint cells, and using observed
    K_XY undershoots the true bias - the very phenomenon that makes
    naive plug-in MI inflate on small samples. Using the maximum
    support gives the correct asymptotic correction and matches the
    Treves-Panzeri / Paninski analysis for small-n estimators.
    """
    if x_bin.size == 0 or y_bin.size == 0:
        return 0.0
    n = float(x_bin.size)
    xy, _ = _renumber_joint(x_bin, y_bin)

    def _h_and_k(arr: np.ndarray) -> tuple[float, int]:
        """Plug-in entropy (nats) and observed support size of a binned int array via bincount frequencies."""
        if arr.size == 0:
            return 0.0, 0
        counts = np.bincount(arr)
        counts = counts[counts > 0]
        if counts.size == 0:
            return 0.0, 0
        p = counts.astype(np.float64) / n  # Intentional float64: probability vector for the entropy statistic
        return float(-np.sum(p * np.log(p))), int(counts.size)

    h_x, k_x = _h_and_k(x_bin)
    # ``y_entropy``: ``(H(y), support)`` computed once by a caller that scores many columns against the same ``y_bin`` (:func:`_y_entropy`), the same values
    h_y, k_y = y_entropy if y_entropy is not None else _h_and_k(y_bin)
    h_xy, _ = _h_and_k(xy)
    mi_raw = h_x + h_y - h_xy
    # Use the MAXIMUM joint support (k_x * k_y) rather than the OBSERVED
    # joint count - on small folds observed joint count is depressed by
    # under-sampling, which under-corrects the bias and lets noise MI
    # inflate.
    if n > 0 and k_x > 0 and k_y > 0:
        k_xy_max = k_x * k_y
        bias = (k_xy_max - k_x - k_y + 1) / (2.0 * n)
        mi_corrected = mi_raw - bias
    else:
        mi_corrected = mi_raw
    # Per-fold clipping at zero would inject a positive bias when we
    # subsequently average folds (max(0, noisy_estimator) -> E > 0 even
    # when E[estimator] = 0). The caller clips the K-fold AVERAGE
    # instead by setting clip_zero=False on the per-fold call.
    if clip_zero:
        return max(0.0, mi_corrected)
    return mi_corrected


def _folds_on_device(raw_arr, eng_arr, y_arr, fold_test_idx, n, nbins):
    """``_one_fold`` of every fold on the device (``_kfold_oof_mi_gpu``), same ``None`` for an empty or single-class fold; ``None`` overall when the device
    is not used or any fold fails there (the host pool then runs every fold). Columns holding a NaN / inf (the device twin bins by plain train quantiles) are
    scored on the host NaN-aware binner while the rest of the block stays on the device."""
    from ._kfold_oof_mi_gpu import kfold_oof_mi_device_enabled

    if not kfold_oof_mi_device_enabled(n, raw_arr.shape[1] + eng_arr.shape[1]):
        return None
    raw_fin = np.isfinite(raw_arr).all(axis=0)
    eng_fin = np.isfinite(eng_arr).all(axis=0)
    if not (raw_fin.any() or eng_fin.any()):
        return None
    return _folds_on_device_loop(raw_arr, eng_arr, y_arr, fold_test_idx, n, nbins, raw_fin, eng_fin)


def _fold_specs(y_arr: np.ndarray, fold_test_idx: Any, n: int) -> list:
    """Per fold ``(train rows, test rows, test labels as codes, their entropy)``, or ``None`` for an empty or single-class fold."""
    specs: list = []
    for test_idx in fold_test_idx:
        if test_idx.size == 0 or np.unique(y_arr[test_idx]).size < 2:
            specs.append(None)
            continue
        _, y_test_bin = np.unique(y_arr[test_idx], return_inverse=True)
        y_test_bin = y_test_bin.astype(np.int64)
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        specs.append((np.where(train_mask)[0], test_idx, y_test_bin, _y_entropy(y_test_bin)))
    return specs


def _device_column_blocks(arr: np.ndarray, columns: np.ndarray) -> "list[np.ndarray]":
    """``columns`` cut into runs whose host block the pool can hold on the device for the folds (four times its size is the ``held_on_device`` admission); one run when everything fits or the pool is unreadable."""
    try:
        import cupy as cp

        from ._fe_gpu_vram import pool_room_bytes

        per_column = max(1, int(arr.shape[0]) * int(arr.itemsize))
        width = max(1, int((pool_room_bytes(cp) // 5) // per_column))
    except Exception as exc:  # no device or no readable pool: one block, the folds' own admission decides
        logger.debug("k-fold OOF MI: column block width unknown (%r)", exc)
        return [columns]
    return [columns[i : i + width] for i in range(0, int(columns.size), width)]


def _matrix_fold_mi(arr: np.ndarray, finite_cols: np.ndarray, specs: list, nbins: int) -> "np.ndarray | None":
    """``(folds, columns)`` OOF MI of ``arr``: the all-finite columns on the device, a block of columns at a time with every fold run on the block while it is held (the matrix goes up once, not once per fold, whatever
    its size against the pool), the columns holding a NaN / inf on the host NaN-aware binner of ``_kfold_one_fold``; ``None`` when the device fails. Columns are scored independently of each other, so the routes and
    the blocks give each column the value it has alone."""
    from ._kfold_oof_mi_gpu import fold_mi_device, held_on_device

    out = np.zeros((len(specs), arr.shape[1]), dtype=np.float64)  # Intentional float64: score statistic output contract
    finite = np.flatnonzero(finite_cols)
    for cols in _device_column_blocks(arr, finite) if finite.size else []:
        block = arr if cols.size == arr.shape[1] else select_columns(arr, cols)
        with held_on_device(block):
            for i, spec in enumerate(specs):
                if spec is None:
                    continue
                dev = fold_mi_device(block, spec[0], spec[1], spec[2], nbins)
                if dev is None:
                    return None
                out[i, cols] = dev
    odd = np.flatnonzero(~finite_cols)
    if odd.size:
        for i, spec in enumerate(specs):
            if spec is None:
                continue
            bins = _fold_test_bins(arr[:, odd], spec[0], spec[1], int(odd.size), nbins)
            out[i, odd] = [_mi_from_binned_xy(bins[:, j], spec[2], clip_zero=False, y_entropy=spec[3]) for j in range(odd.size)]
    return out


def _folds_on_device_loop(raw_arr, eng_arr, y_arr, fold_test_idx, n, nbins, raw_fin, eng_fin):
    """The folds of :func:`_folds_on_device`: ``[(raw MI, engineered MI) or None]`` per fold, ``None`` overall when a device fold fails."""
    specs = _fold_specs(y_arr, fold_test_idx, n)
    raw_mi = _matrix_fold_mi(raw_arr, raw_fin, specs, nbins)
    eng_mi = _matrix_fold_mi(eng_arr, eng_fin, specs, nbins)
    if raw_mi is None or eng_mi is None:
        return None
    return [None if spec is None else (raw_mi[i], eng_mi[i]) for i, spec in enumerate(specs)]


def _kfold_inputs(raw_X: pd.DataFrame, engineered_X: pd.DataFrame, y: np.ndarray, n_folds: int) -> "tuple[np.ndarray, int]":
    """``(class-coerced y, effective fold count)`` of :func:`score_features_by_kfold_oof_mi`; raises when the frames and ``y`` are not row-aligned."""
    if len(raw_X) != len(engineered_X):
        raise ValueError(
            f"score_features_by_kfold_oof_mi: raw_X has {len(raw_X)} rows "
            f"but engineered_X has {len(engineered_X)}; positional joint "
            f"K-fold splitting requires aligned indices."
        )
    if len(raw_X) != length_of(y):
        raise ValueError(f"score_features_by_kfold_oof_mi: raw_X has {len(raw_X)} rows " f"but y has {length_of(y)}; aligned indices required.")

    y_arr = coerce_y_classif(y)
    n = len(raw_X)
    n_folds_eff = max(2, int(n_folds))
    if n < 2 * n_folds_eff:
        logger.warning(
            "score_features_by_kfold_oof_mi: n=%d < 2 * n_folds=%d; " "falling back to n_folds=2 to retain at least one held-out " "row per fold.",
            n,
            n_folds_eff,
        )
        n_folds_eff = 2

    return y_arr, n_folds_eff


def _kfold_one_fold(test_idx: np.ndarray, n: int, y_arr: np.ndarray, raw_arr: np.ndarray, eng_arr: np.ndarray, n_raw: int, n_eng: int, nbins: int) -> Any:
    """``(raw MI, engineered MI)`` of one held-out fold of :func:`score_features_by_kfold_oof_mi`, or ``None`` when the fold is empty or single-class;
    the folds only read the shared arrays."""
    if test_idx.size == 0:
        return None
    train_mask = np.ones(n, dtype=bool)
    train_mask[test_idx] = False
    train_idx = np.where(train_mask)[0]
    # Guard against degenerate single-class folds (rare-imbalance
    # frames). Skip the fold contribution to MI when y_test has < 2
    # classes - can't compute joint entropy meaningfully.
    y_test = y_arr[test_idx]
    if np.unique(y_test).size < 2:
        return None
    # Bin y_test as a dense renumbering of classes (consistent with
    # _quantile_bin's int output for the support).
    _, y_test_bin = np.unique(y_test, return_inverse=True)
    y_test_bin = y_test_bin.astype(np.int64)

    # Raw columns. NOTE: clip_zero=False per fold - clipping each
    # fold to >=0 before averaging would inject a positive bias
    # whenever the true MI is zero (E[max(0, noisy)] > 0). We clip
    # the K-fold AVERAGE below, which is the correct unbiased OOF
    # estimator.
    #
    # CPX12b: bin every column for this fold via a single,
    # train-row-only quantile partition shared across COLUMNS (gated on
    # per-fold train size - see _OOF_BATCH_BINNING_MAX_TRAIN_ROWS). The edges
    # are still fitted on TRAIN rows only (leakage-free K-fold OOF) and the
    # output is bit-identical to the prior per-column _bin_with_train_edges
    # loop; only the quantile partition is shared. Above the threshold the
    # batched quantile loses cache locality, so we keep the scalar fallback.
    raw_test_bins = _fold_test_bins(
        raw_arr,
        train_idx,
        test_idx,
        n_raw,
        nbins,
    )
    y_h = _y_entropy(y_test_bin) if y_test_bin.size else None  # the fold's H(y), shared by every column below
    raw_mi_k = np.array(
        [_mi_from_binned_xy(raw_test_bins[:, j], y_test_bin, clip_zero=False, y_entropy=y_h) for j in range(n_raw)],
        dtype=np.float64,  # Intentional float64: score statistic output contract
    )

    # Engineered columns (same per-fold non-clipping rule).
    eng_test_bins = _fold_test_bins(
        eng_arr,
        train_idx,
        test_idx,
        n_eng,
        nbins,
    )
    eng_mi_k = np.array(
        [_mi_from_binned_xy(eng_test_bins[:, j], y_test_bin, clip_zero=False, y_entropy=y_h) for j in range(n_eng)],
        dtype=np.float64,  # Intentional float64: score statistic output contract
    )
    return raw_mi_k, eng_mi_k


def _kfold_fold_jobs(n: int, n_cols: int, itemsize: int, n_folds: int) -> int:
    """Folds of :func:`score_features_by_kfold_oof_mi` in flight: each copies the train rows of every column (about twice over while it bins), so they are
    bounded by 40% of the available memory."""
    from ._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(None, n_folds)
    try:
        per_fold = int(0.8 * n) * n_cols * itemsize * 2
        return max(1, min(jobs, int(0.4 * host_memory()[0] // max(1, per_fold))))
    except Exception as exc:  # best-effort: only the number of folds in flight changes, never a score
        logger.debug("fold pool memory bound unavailable (%s); two folds at most", exc)
        return min(jobs, 2)


def score_features_by_kfold_oof_mi(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 0,
    nbins: int = 10,
) -> pd.DataFrame:
    """K-fold OOF MI uplift scorer.

    For each of K stratified folds:
      * Fit per-column equi-frequency quantile bin edges on the TRAIN
        rows of raw_X and engineered_X (concat helper internally).
      * Apply the train edges to the TEST rows; compute plug-in MI on
        the held-out fold for every raw column and every engineered
        column.

    Average the K per-fold MI estimates per column. The OOF MI is by
    construction smaller (or at most equal) to the plug-in MI on the
    full frame because the held-out rows did not influence the bin
    boundaries - this regularises away the plug-in bias that drives
    the Layer 21 false-positive incidents.

    Returns
    -------
    DataFrame columns:
        engineered_col, source_col, baseline_mi_oof, engineered_mi_oof,
        uplift_oof
    sorted by ``uplift_oof`` descending.

    Notes
    -----
    * Joint subsampling at the index level: raw_X / engineered_X / y must
      share positional alignment (Layer 62 pattern). The function raises
      if row counts disagree - silent coercion would hide real bugs.
    """
    y_arr, n_folds_eff = _kfold_inputs(raw_X, engineered_X, y, n_folds)
    raw_cols = list(raw_X.columns)
    eng_cols = list(engineered_X.columns)
    n = len(raw_X)

    src_map = {eng_name: (source_of_engineered_name(eng_name)) for eng_name in eng_cols}
    from ._fe_usability_signal import _crit_np_dtype

    _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
    raw_arr = raw_X.to_numpy(dtype=_dt)
    register_matrix(raw_arr, raw_X, list(raw_X.columns))
    eng_arr = engineered_X.to_numpy(dtype=_dt)
    register_cells(eng_arr, raw_X, list(engineered_X.columns))  # the device rebuilds the cells from the stored raw columns instead of uploading them

    fold_test_idx = _stratified_fold_indices(y_arr, n_folds_eff, seed)
    raw_fold_mis: list[np.ndarray] = []
    eng_fold_mis: list[np.ndarray] = []

    from ._fe_deadline import _state as _deadline_state, fe_deadline_scope

    deadline = getattr(_deadline_state, "deadline", None)

    def _run(test_idx):
        """``_kfold_one_fold`` with the fit's wall-clock budget published to the worker thread."""
        with fe_deadline_scope(deadline):
            return _kfold_one_fold(test_idx, n, y_arr, raw_arr, eng_arr, len(raw_cols), len(eng_cols), nbins)

    jobs = _kfold_fold_jobs(n, len(raw_cols) + len(eng_cols), int(raw_arr.dtype.itemsize), len(fold_test_idx))
    fold_results = _folds_on_device(raw_arr, eng_arr, y_arr, fold_test_idx, n, nbins)
    if fold_results is not None:
        pass
    elif jobs > 1 and len(fold_test_idx) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            fold_results = list(pool.map(_run, fold_test_idx))
    else:
        fold_results = [_run(t) for t in fold_test_idx]
    for res in fold_results:
        if res is not None:
            raw_fold_mis.append(res[0])
            eng_fold_mis.append(res[1])

    if not raw_fold_mis:
        # All folds degenerated. Fall back to plug-in MI on full frame so
        # caller still gets a usable ranking (documented behaviour).
        logger.warning("score_features_by_kfold_oof_mi: every fold collapsed to a " "single-class held-out set; falling back to plug-in MI.")
        raw_mi = _mi_classif_batch(raw_arr, y_arr, nbins=nbins)
        eng_mi = _mi_classif_batch(eng_arr, y_arr, nbins=nbins)
    else:
        # Average across folds, then clip the AGGREGATE at zero. Per-fold
        # clipping (see _mi_from_binned_xy clip_zero arg) would inflate
        # the OOF mean on noise columns above the plug-in baseline,
        # defeating the bias-regularisation contract.
        raw_mi = np.clip(np.mean(np.vstack(raw_fold_mis), axis=0), 0.0, None)
        eng_mi = np.clip(np.mean(np.vstack(eng_fold_mis), axis=0), 0.0, None)

    raw_mi_map = dict(zip(raw_cols, raw_mi.tolist()))

    rows = []
    for j, eng_name in enumerate(eng_cols):
        baseline = float(raw_mi_map.get(src_map[eng_name], 0.0))
        emi = float(eng_mi[j])
        uplift = relative_uplift(emi, baseline)
        rows.append(
            {
                "engineered_col": eng_name,
                "source_col": src_map[eng_name],
                "baseline_mi_oof": baseline,
                "engineered_mi_oof": emi,
                "uplift_oof": uplift,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("uplift_oof", ascending=False).reset_index(drop=True)
    return df


def _quantile_bin_batched(mat: np.ndarray, nbins: int, dtype: "np.dtype | type" = np.int64) -> np.ndarray:
    """Column-batched equivalent of ``_mi_greedy_cmi_fe._quantile_bin``: one ``np.quantile(mat, qs,
    axis=0)`` call over every ALL-FINITE column instead of ``p`` separate per-column ``np.quantile``
    calls (the O(n log n) partition-select cost ``_quantile_bin`` pays once per column).

    Bit-identical to looping ``_quantile_bin`` over columns (verified empirically over 500 randomized
    trials incl. skewed/tied/constant/NaN-bearing columns): same ``qs = linspace(0, 1, nbins + 1)``
    INCLUDING the 0th/100th percentile, same per-column ``np.unique`` dedup, same ``edges[1:-1]`` trim,
    same ``<=2``-edge degenerate handling, same ``side='right'`` searchsorted convention.

    NOT the same algorithm as :func:`_bin_with_train_edges_batched` (which computes ONLY the inner
    ``linspace(0, 1, nbins + 1)[1:-1]`` percentiles directly, never the 0th/100th) - that convention
    silently diverges from ``_quantile_bin`` whenever a middle percentile collides with the true min/max
    (measured ~40% mismatch rate on tied/skewed synthetic columns), so it is deliberately NOT reused here.

    Columns containing any non-finite value fall back to the scalar ``_quantile_bin`` per column
    (mirrors that function's own finite-mask branch, not worth vectorizing for the rare partial-NaN case).
    """
    # a float32 matrix stays float32: its values are exact in double, the quantile-codes block interpolates its edges in double either way, and a large float32 block is coded on the device
    mat = np.ascontiguousarray(mat, dtype=np.float32 if mat.dtype == np.float32 else np.float64)  # Intentional float64: matrix operand for the MI statistic
    n_rows, p = mat.shape
    if n_rows == 0 or p == 0:
        return np.zeros((n_rows, p), dtype=dtype)
    finite_per_col = np.isfinite(mat).all(axis=0)
    if finite_per_col.all():
        from ._orthogonal_shared import quantile_bin_batched

        # every column finite (the usual case): the batched codes are the answer; writing them into a zeroed matrix through a fancy column index was as slow as the binning itself
        # (100000 x 2400 uint8: 5.1 s for the assignment)
        return quantile_bin_batched(mat, int(nbins), dtype)
    out = np.zeros((n_rows, p), dtype=dtype)
    dense_idx = np.where(finite_per_col)[0]
    partial_idx = np.where(~finite_per_col)[0]
    if dense_idx.size:
        from ._orthogonal_shared import quantile_bin_batched

        dense_mat = mat[:, dense_idx] if dense_idx.size != p else mat
        out[:, dense_idx] = quantile_bin_batched(
            dense_mat, int(nbins), dtype
        )  # the same edges, dedup and searchsorted convention, from the compiled quantile-codes block where every edge is distinct
    for j in partial_idx:
        out[:, j] = _quantile_bin(np.asarray(mat[:, j], dtype=np.float64), nbins=nbins)  # Intentional float64: the per-column numpy quantiles are taken in double
    return out


def _cmi_gate_scores(
    engineered_X: pd.DataFrame,
    y_int: np.ndarray,
    current_support: pd.DataFrame,
    *,
    nbins: int = 10,
) -> dict[str, float]:
    """``CMI(eng_col; y | support_joint)`` for every engineered column.

    Mirrors the Layer 60 marginal-MI / CMI computation path: bin every
    column with quantile cuts, build the support joint via dense
    renumbering, then call the shared Miller-Madow-corrected CMI helper.

    Notes
    -----
    * When ``current_support`` is empty, returns ``{}`` - caller must
      skip Gate 3 in that case. We deliberately do NOT collapse to
      marginal MI here because the marginal MI is ALREADY the basis of
      Gate 1; calling it again would double-count.
    * When ``y_int`` has < 2 unique classes, CMI is ill-defined; we
      return zero for every engineered column (the gate will admit
      nothing, which is the safe default).
    """
    if current_support.empty or current_support.shape[1] == 0:
        return {}
    if np.unique(y_int).size < 2:
        return {c: 0.0 for c in engineered_X.columns}
    # Build the support joint key. Batched via _quantile_bin_batched - one np.quantile call
    # per matrix instead of one per column; bit-identical to the scalar _quantile_bin loop (see that
    # function's docstring for the verified-equivalence note).
    # float32 support columns stay float32 (the same values, coded on the device like the engineered block below); anything else is widened as before
    sup_f32 = all(dt == np.float32 for dt in current_support.dtypes)
    sup_mat = current_support.to_numpy(dtype=np.float32 if sup_f32 else np.float64)  # Intentional float64: support matrix for the CMI statistic (float32 columns stay float32)
    sup_bins_mat = _quantile_bin_batched(sup_mat, nbins)
    z_joint = _support_joint(sup_bins_mat, int(engineered_X.shape[1]))
    _, y_bin = np.unique(y_int, return_inverse=True)
    y_bin = y_bin.astype(np.int64)
    # The engineered columns go through in blocks: every column's CMI is independent of the others, and one (n, p) pass keeps about 34 bytes a cell alive at once (the float64 matrix and its C copy, the int64
    # codes, the transposed copy and the int16 codes): 30000 rows x 3018 columns was 3 GB of host memory in the 500000 x 1000 fit.
    columns = list(engineered_X.columns)
    all_f32 = bool(len(columns)) and all(dt == np.float32 for dt in engineered_X.dtypes)
    block = _cmi_gate_block_columns(int(engineered_X.shape[0]), len(columns))
    scores = np.empty(len(columns), dtype=np.float64)  # Intentional float64: CMI statistic vector
    for c0 in range(0, len(columns), block):
        c1 = min(len(columns), c0 + block)
        eng_mat = engineered_X.iloc[:, c0:c1].to_numpy(dtype=np.float32 if all_f32 else np.float64)  # Intentional float64: engineered matrix for the CMI statistic (float32 columns stay float32: the same values, coded on the device when large)
        eng_bins_mat = _quantile_bin_batched(eng_mat, nbins, dtype=np.uint8 if int(nbins) <= 255 else np.int64)  # codes narrow; the batched route and the per-column route below cast to int64 at the point of use
        batched = _cmi_gate_scores_batched(eng_bins_mat, y_bin, z_joint)
        if batched is not None:
            scores[c0:c1] = batched
        else:
            for k in range(c1 - c0):
                scores[c0 + k] = float(_cmi_from_binned(np.ascontiguousarray(eng_bins_mat[:, k], dtype=np.int64), y_bin, z_joint))
        del eng_mat, eng_bins_mat
    return {c: float(scores[k]) for k, c in enumerate(columns)}


def _support_joint(sup_bins_mat: np.ndarray, n_candidates: int) -> np.ndarray:
    """Dense class ids ``0..k-1`` of the joint of the binned support columns. When the candidates' CMI goes to the device (the same gate as :func:`_cmi_gate_scores_batched`) the joint is folded there
    (``_renumber_joint_gpu``: ids in value order instead of first-seen order, the same partition, which is all the CMI reads); otherwise, or on any device fault, by the host fold. The host fold of a wide
    support was 1.6 s of one core in the 100000 x 1000 fit while the card waited."""
    n_rows, k = int(sup_bins_mat.shape[0]), int(sup_bins_mat.shape[1])
    from ._mi_greedy_cmi_fe_steps import _cmi_candidate_batch_on_device, _cmi_gpu_enabled

    if k >= 2 and n_candidates >= 2 and (_cmi_gpu_enabled(n=n_rows, p=n_candidates) or _cmi_candidate_batch_on_device(n=n_rows, p=n_candidates)):
        try:
            import cupy as cp

            from ._mi_greedy_cmi_fe_steps import _dense_renumber_device

            lo, hi = int(sup_bins_mat.min()), int(sup_bins_mat.max())
            if lo < 0:
                raise ValueError("negative bin code")
            base = hi + 1
            # several columns are packed into one int64 key per sort: ids stay below n_rows, so ``joint * base**g + digits`` fits in 62 bits for g columns (12 at 10 bins and 100000 rows), and
            # one dense renumber per group gives the partition the column-by-column fold gives (300 columns of 100000 rows: 0.63 s one sort per column)
            per = max(1, int((62 - np.log2(max(2, n_rows))) // np.log2(max(2, base))))
            dev = cp.asarray(np.ascontiguousarray(sup_bins_mat)).astype(cp.int64)
            joint, _ = _dense_renumber_device(cp, dev[:, 0].copy())
            for j0 in range(1, k, per):
                key = joint
                for j in range(j0, min(k, j0 + per)):
                    key = key * base + dev[:, j]
                joint, _ = _dense_renumber_device(cp, key)
            return np.asarray(cp.asnumpy(joint), dtype=np.int64)
        except Exception as exc:  # the host fold answers
            log_throttle(logger, "three_gate.support_joint_device", logging.WARNING, "three-gate support joint on the device failed (%s: %s); host fold", type(exc).__name__, exc)
    z_joint, _ = _renumber_joint(*[np.ascontiguousarray(sup_bins_mat[:, j]) for j in range(k)])
    return z_joint


_CMI_GATE_BLOCK_BYTES = 256 * 1024 * 1024  # host bytes one block of engineered columns may keep alive in the binning pass
_CMI_GATE_BYTES_PER_CELL = 34


def _cmi_gate_block_columns(n_rows: int, n_cols: int) -> int:
    """Columns per block so that a block's temporaries stay within ``_CMI_GATE_BLOCK_BYTES``; the blocks are balanced (no tiny tail that would fall under the device CMI size gate) and a matrix that fits is one block."""
    per_block = max(1, _CMI_GATE_BLOCK_BYTES // (_CMI_GATE_BYTES_PER_CELL * max(1, int(n_rows))))
    if n_cols <= per_block:
        return max(1, int(n_cols))
    n_blocks = -(-int(n_cols) // per_block)
    return -(-int(n_cols) // n_blocks)


def _cmi_gate_scores_batched(eng_bins_mat: np.ndarray, y_bin: np.ndarray, z_joint: np.ndarray) -> Optional[np.ndarray]:
    """The Miller-Madow CMI of every binned column against ``y`` given ``z`` in ONE device pass (``batched_cmi_gpu``), or ``None`` when the device CMI route is off or fails (the caller then scores the
    columns one by one). The per-column route costs three joint-entropy launches and three blocking reads per column (120 columns x 30000 rows: 0.36 s against the batched pass); the statistic is the same
    plug-in entropy combination over the same codes."""
    from ._mi_greedy_cmi_fe_steps import _cmi_candidate_batch_on_device, _cmi_gpu_enabled

    n_rows, n_cols = int(eng_bins_mat.shape[0]), int(eng_bins_mat.shape[1])
    # STRICT forces the device; otherwise the swept crossover of the batched candidate CMI decides, as in ``mi_greedy`` (the device counts the same partitions, scores equal to rounding)
    if n_cols < 2 or not (_cmi_gpu_enabled(n=n_rows, p=n_cols) or _cmi_candidate_batch_on_device(n=n_rows, p=n_cols)):
        return None
    try:
        from ._fe_batched_mi_blocks import batched_cmi_gpu

        return np.asarray(batched_cmi_gpu(np.ascontiguousarray(eng_bins_mat, dtype=np.int64), y_bin, z_joint), dtype=np.float64)  # Intentional float64: CMI statistic vector
    except Exception as exc:
        if type(exc).__name__ == "OutOfMemoryError" and eng_bins_mat.shape[1] >= 4:
            # The joint table of the block (columns x Kx x Kyz of a wide support) did not fit the card: every column's CMI is independent of the others, so each half is scored in its own device pass
            # (a failure of a half still falls back to the column-by-column route for the whole block, as before).
            half = eng_bins_mat.shape[1] // 2
            first = _cmi_gate_scores_batched(eng_bins_mat[:, :half], y_bin, z_joint)
            second = _cmi_gate_scores_batched(eng_bins_mat[:, half:], y_bin, z_joint) if first is not None else None
            if first is not None and second is not None:
                return np.asarray(np.concatenate([first, second]), dtype=np.float64)  # Intentional float64: CMI statistic vector
        log_throttle(logger, "three_gate.batched_cmi", logging.WARNING, "three-gate batched CMI failed (%s: %s); scoring the columns one by one", type(exc).__name__, exc)
        return None


def hybrid_orth_mi_three_gate_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    current_support: Optional[pd.DataFrame] = None,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    cmi_min: float = 0.001,
    n_folds: int = 5,
    seed: int = 0,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three-gate variant of :func:`hybrid_orth_mi_fe` with OOF MI scoring.

    Gates:
      1. ``uplift_oof >= min_uplift`` (relative uplift on OOF MI).
      2. ``engineered_mi_oof >= max(legacy_floor, MAD_noise_floor)``
         (absolute floor on the OOF distribution; mirrors Layer 21).
      3. ``CMI(candidate; y | support) >= cmi_min`` (conditional gate;
         SKIPPED when ``current_support`` is None or empty - in that
         case marginal MI from Gate 1 already covers the case).

    Parameters
    ----------
    current_support : DataFrame or None
        The features already in the selection support. When non-empty,
        Gate 3 evaluates CMI of each engineered column conditional on
        the JOINT of these columns; candidates whose CMI sits at or
        below ``cmi_min`` are excluded as duplicate-signal even if they
        passed Gates 1 and 2. Pass ``None`` to skip Gate 3 entirely.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : X with the three-gate top-K winners appended.
        scores : the full OOF ranking (winners + rejects) WITH a
            ``cmi_support`` column (NaN when support is empty),
            sorted by ``uplift_oof`` descending.
    """
    engineered = generate_univariate_basis_features(
        X,
        cols=cols,
        degrees=degrees,
        basis=basis, y=y,
    )
    empty_cols = [
        "engineered_col",
        "source_col",
        "baseline_mi_oof",
        "engineered_mi_oof",
        "uplift_oof",
        "cmi_support",
    ]
    if engineered.empty:
        return X, pd.DataFrame(columns=empty_cols)

    raw_X = X[[c for c in (cols or X.columns) if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]]
    scores = score_features_by_kfold_oof_mi(
        raw_X,
        engineered,
        y,
        n_folds=n_folds,
        seed=seed,
        nbins=nbins,
    )
    if scores.empty:
        return X, pd.DataFrame(columns=empty_cols)

    # Gate 3: CMI conditional on current_support.
    y_int = coerce_y_classif(y)
    use_cmi_gate = (
        current_support is not None and isinstance(current_support, pd.DataFrame) and current_support.shape[1] > 0 and len(current_support) == len(engineered)
    )
    if use_cmi_gate:
        cmi_map = _cmi_gate_scores(
            engineered,
            y_int,
            current_support,
            nbins=nbins,
        )
        scores["cmi_support"] = scores["engineered_col"].map(cmi_map).astype(np.float64)  # Intentional float64: score statistic output contract
    else:
        scores["cmi_support"] = np.nan

    # Gate 2: MAD floor on the OOF engineered MI distribution, plus the
    # legacy `frac * max(baseline_oof)` floor (Layer 21 construction
    # repointed at OOF columns). On all-noise frames the MAD floor sits
    # comfortably above the median noise band; on real-signal frames
    # legitimate signals are statistical outliers and pass through.
    max_baseline_oof = float(scores["baseline_mi_oof"].max())
    legacy_floor = float(min_abs_mi_frac) * max(0.0, max_baseline_oof)
    eng_oof = scores["engineered_mi_oof"].to_numpy()
    if eng_oof.size >= 4:
        med = float(np.median(eng_oof))
        mad = float(np.median(np.abs(eng_oof - med)))
        noise_floor = med + 3.5 * 1.4826 * mad
    else:
        noise_floor = 0.0
    abs_floor = max(legacy_floor, noise_floor)

    mask = (scores["uplift_oof"] >= float(min_uplift)) & (scores["engineered_mi_oof"] >= abs_floor)
    if use_cmi_gate:
        mask = mask & (scores["cmi_support"] >= float(cmi_min))

    qualified = scores[mask]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores


@fe_timed("orth_mi_three_gate")
def hybrid_orth_mi_three_gate_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    current_support: Optional[pd.DataFrame] = None,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    cmi_min: float = 0.001,
    n_folds: int = 5,
    seed: int = 0,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_three_gate_fe` but additionally returns
    a list of ``orth_univariate`` recipes - one per appended column - so
    that ``MRMR.transform`` can recompute each engineered column on test
    data without re-running the OOF MI ranking or the CMI gate.

    Recipes are byte-identical to Layer 21 / Layer 62 (engineered VALUES
    are bit-equal; only the SELECTION rule differs).
    """
    from .engineered_recipes import build_orth_univariate_recipe
    from ._orthogonal_univariate_fe import _evaluate_basis_column

    X_aug, scores = hybrid_orth_mi_three_gate_fe(
        X,
        y,
        current_support,
        cols=cols,
        degrees=degrees,
        basis=basis,
        top_k=top_k,
        min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        cmi_min=cmi_min,
        n_folds=n_folds,
        seed=seed,
        nbins=nbins,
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
                "orth_three_gate_mi_fe_cannot_parse_basis_degree",
                logging.WARNING,
                "hybrid_orth_mi_three_gate_fe_with_recipes: cannot parse " "basis/degree from column name %r; skipping recipe build.",
                name,
            )
            continue
        _pp = None
        try:
            _col_full = np.asarray(
                X[src].to_numpy(), dtype=np.float64  # Intentional float64: double-precision variant: the statistic needs the full mantissa
            )  # Intentional float64: engineered operand for the CMI statistic, compared at full precision
            _, _pp = _evaluate_basis_column(_col_full, chosen_basis, int(chosen_degree), return_params=True)
        except Exception as exc:
            # Was a bare except with zero logging,
            # silently reverting this column to the pre-B-17 refit-at-replay behaviour on any
            # exception (including a genuine programming bug), with no diagnostic trace.
            log_throttle(
                logger,
                "orthogonal_three_gate_mi_fe.hot_loop_warning",
                logging.WARNING,
                "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r",
                exc,
            )
            _pp = None
        recipes.append(
            build_orth_univariate_recipe(
                name=name,
                src_name=src,
                basis=chosen_basis,
                degree=chosen_degree,
                preprocess_params=_pp,
            )
        )
    return X_aug, scores, recipes
