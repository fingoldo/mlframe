"""Binning with train-fold edges and the conditional-MI gate of the three-gate orthogonal FE (carved out of _orthogonal_three_gate_mi_fe for its size; re-exported there)."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from ._mi_greedy_cmi_fe import _cmi_from_binned
from ._mi_greedy_cmi_fe import _quantile_bin
from ._mi_greedy_cmi_fe import _renumber_joint
from mlframe.utils.log_throttle import log_throttle
from typing import Optional

logger = logging.getLogger(__name__)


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
        out[:, j] = _quantile_bin(
            # Intentional float64: quantile binning and CMI read the columns in double, as the host three-gate scorer
            np.asarray(mat[:, j], dtype=np.float64), nbins=nbins
        )  # Intentional float64: the per-column numpy quantiles are taken in double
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
    sup_mat = current_support.to_numpy(
        # Intentional float64: quantile binning and CMI read the columns in double, as the host three-gate scorer
        dtype=np.float32 if sup_f32 else np.float64
    )  # Intentional float64: support matrix for the CMI statistic (float32 columns stay float32)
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
        eng_mat = engineered_X.iloc[:, c0:c1].to_numpy(
            # Intentional float64: quantile binning and CMI read the columns in double, as the host three-gate scorer
            dtype=np.float32 if all_f32 else np.float64
        )  # Intentional float64: engineered matrix for the CMI statistic (float32 columns stay float32: the same values, coded on the device when large)
        eng_bins_mat = _quantile_bin_batched(
            eng_mat, nbins, dtype=np.uint8 if int(nbins) <= 255 else np.int64
        )  # codes narrow; the batched route and the per-column route below cast to int64 at the point of use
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
            log_throttle(
                logger,
                "three_gate.support_joint_device",
                logging.WARNING,
                "three-gate support joint on the device failed (%s: %s); host fold",
                type(exc).__name__,
                exc,
            )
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

        return np.asarray(
            # Intentional float64: quantile binning and CMI read the columns in double, as the host three-gate scorer
            batched_cmi_gpu(np.ascontiguousarray(eng_bins_mat, dtype=np.int64), y_bin, z_joint), dtype=np.float64
        )  # Intentional float64: CMI statistic vector
    except Exception as exc:
        if type(exc).__name__ == "OutOfMemoryError" and eng_bins_mat.shape[1] >= 4:
            # The joint table of the block (columns x Kx x Kyz of a wide support) did not fit the card: every column's CMI is independent of the others, so each half is scored in its own device pass
            # (a failure of a half still falls back to the column-by-column route for the whole block, as before).
            half = eng_bins_mat.shape[1] // 2
            first = _cmi_gate_scores_batched(eng_bins_mat[:, :half], y_bin, z_joint)
            second = _cmi_gate_scores_batched(eng_bins_mat[:, half:], y_bin, z_joint) if first is not None else None
            if first is not None and second is not None:
                return np.asarray(np.concatenate([first, second]), dtype=np.float64)  # Intentional float64: CMI statistic vector
        log_throttle(
            logger, "three_gate.batched_cmi", logging.WARNING, "three-gate batched CMI failed (%s: %s); scoring the columns one by one", type(exc).__name__, exc
        )
        return None
