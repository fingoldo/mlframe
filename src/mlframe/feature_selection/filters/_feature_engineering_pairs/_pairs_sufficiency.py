"""Out-of-fold regression tests of a pair's winning engineered column: is it an honest one-dimensional summary of the pair, and does the pair carry an interaction at all?

The joint-prevalence gate compares ``MI(best column; y)`` with ``MI(pair; y)``, a 1-D feature binned into ``k`` classes against a 2-D joint binned into about ``k^2`` cells. The ratio is depressed for a column that
loses nothing, partly by the finite-sample bias of the larger table (``(k_x-1)(k_y-1)/2n``, the term the Miller-Madow debias subtracts) and mostly by the resolution of the two partitions, which no bias correction
touches (measured 2026-11-24 on ``y = sin(x1) + x2``, n = 6000: ratio 0.77, Miller-Madow 0.80, permutation-debiased 0.80, against a bar of 0.90, while the winner loses 0.6 % of the out-of-fold R^2 of a 2-D smoother).

This module compares fitted values instead of bin counts. Every model is a ridge regression on a piecewise-linear (hat) basis of RANK-transformed inputs, scored on out-of-fold rows by the MEAN ABSOLUTE ERROR
(the primary metric: R^2 goes negative and misbehaves on heavy-tailed and financial targets; it is reported as a secondary number only). The skill of a model is ``1 - MAE / MAE(median)``:

  * ``g``   a 1-D smooth of the winning candidate column;
  * ``add`` an additive smooth of the two operands (no interaction);
  * ``ten`` a tensor smooth of the two operands (any interaction).

``t_g_vs_ten`` is the paired t statistic of the out-of-fold absolute errors of ``g`` against ``ten``: positive and large means the winner is NOT a sufficient summary of the pair. ``t_add_vs_ten`` is the same for
``add`` against ``ten``: positive and large means the pair has an interaction a sum of two 1-D effects cannot express. Rank transforms make the bases invariant to monotone re-scalings of the inputs, and the paired
statistic on the same rows and folds needs no fixed threshold on the ratio of two plug-in quantities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from mlframe._finite import all_finite

#: Hat functions per 1-D smooth, and per axis of the tensor smooth.
HATS_1D = 20
HATS_2D = 10
#: Out-of-fold folds and the ridge strength (per row, scaled by the basis width).
FOLDS = 5
RIDGE = 1e-3
#: Rows used at most: a bigger frame is subsampled once (seeded), the statistics do not need more.
MAX_ROWS = 20000
#: A winner is an honest 1-D summary of the pair when its out-of-fold MAE skill is within this share of the tensor smooth's (measured: exact winners lose -0.6 to 1.5 percent, a degraded one 86 percent).
SUFFICIENCY_LOSS_MAX = 0.05
#: A pair has an interaction when the tensor smooth beats the additive one by this paired t statistic of the absolute errors (about four standard errors) AND by this much MAE skill (measured on the weak F2, n = 20000:
#: genuine pairs t 16 to 47 and skill gain 0.03 to 0.12, additive cross pairs and noise t -5 to 0 and skill gain -0.002 to 0; with R^2 the same split, t 15 to 36 against -4.4 to -1.8).
INTERACTION_T_MIN = 5.0
INTERACTION_SKILL_MIN = 0.01
#: The raw MI ratio below which a winner cannot be a summary of the pair, and the test is not run (the regression costs about 50 ms).
MIN_MI_RATIO_TO_TEST = 0.5


def _rank01(x: np.ndarray) -> np.ndarray:
    """Average rank (ties share one position) of every row mapped into (0, 1); non-finite values count as the median."""
    # Intentional float64: R^2 and t statistics of the sufficiency test
    x = np.asarray(x, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    from scipy.stats import rankdata

    ranks = rankdata(x, method="average") - 1.0
    return np.asarray((ranks + 0.5) / x.size, dtype=np.float32)


def _hats(u: np.ndarray, k: int) -> np.ndarray:
    """``(n, k)`` piecewise-linear hat basis on ``k`` equally spaced knots of [0, 1]."""
    knots = np.linspace(0.0, 1.0, k, dtype=np.float32)
    width = knots[1] - knots[0]
    return np.asarray(np.maximum(0.0, 1.0 - np.abs(u[:, None] - knots[None, :]) / width))


def _hat_cells(u: np.ndarray, k: int) -> "tuple[np.ndarray, np.ndarray]":
    """The two knots of the ``k``-knot hat basis that a point of [0, 1] touches, as ``(first knot (n,), weight of the first (n,))``; the second knot is the next one with weight ``1 - w``. The values of :func:`_hats` row by row."""
    position = np.asarray(u, dtype=np.float32) * np.float32(k - 1)
    first = np.minimum(np.floor(position).astype(np.int64), k - 2)
    return first, np.float32(1.0) - (position - first.astype(np.float32))


def _sparse_basis(n: int, columns: "list[np.ndarray]", weights: "list[np.ndarray]", width: int) -> Any:
    """CSR matrix of ``n`` rows with one entry per ``(columns[i], weights[i])`` pair of each row (every row has exactly ``len(columns)`` stored entries)."""
    from scipy import sparse

    per_row = len(columns)
    indices = np.stack(columns, axis=1).reshape(-1)
    data = np.stack(weights, axis=1).reshape(-1).astype(np.float32)
    return sparse.csr_matrix((data, indices, np.arange(0, n * per_row + 1, per_row)), shape=(n, width))


def _g_basis(u_win: np.ndarray) -> Any:
    """The design matrix of the 1-D smooth of the winner as a sparse matrix: an intercept and the ``HATS_1D`` hats (two touched per row)."""
    n = u_win.size
    fw, ww = _hat_cells(u_win, HATS_1D)
    return _sparse_basis(n, [np.zeros(n, dtype=np.int64), 1 + fw, 2 + fw], [np.ones(n, dtype=np.float32), ww, np.float32(1.0) - ww], 1 + HATS_1D)


def _bases(u_win: np.ndarray, u_a: np.ndarray, u_b: np.ndarray) -> dict:
    """The three design matrices of the test as sparse matrices: the 1-D smooth of the winner, the additive smooth of the two operands and their tensor smooth (the values of ``_hats`` stacked as before, without
    ever materialising the dense ``n x 100`` tensor)."""
    return {"g": _g_basis(u_win), **_operand_bases(u_a, u_b)}


def _operand_bases(u_a: np.ndarray, u_b: np.ndarray) -> dict:
    """The additive and tensor design matrices of the two operands (the ``add`` and ``ten`` entries of :func:`_bases`)."""
    n = u_a.size
    one = np.ones(n, dtype=np.float32)
    zero = np.zeros(n, dtype=np.int64)
    fa, wa = _hat_cells(u_a, HATS_1D)
    fb, wb = _hat_cells(u_b, HATS_1D)
    ga, va = _hat_cells(u_a, HATS_2D)
    gb, vb = _hat_cells(u_b, HATS_2D)
    cells_a = [(ga, va), (ga + 1, np.float32(1.0) - va)]
    cells_b = [(gb, vb), (gb + 1, np.float32(1.0) - vb)]
    tensor_cols = [ca * HATS_2D + cb for ca, _ in cells_a for cb, _ in cells_b]
    tensor_w = [wa_ * wb_ for _, wa_ in cells_a for _, wb_ in cells_b]
    return {
        "add": _sparse_basis(n, [zero, 1 + fa, 2 + fa, 1 + HATS_1D + fb, 2 + HATS_1D + fb], [one, wa, np.float32(1.0) - wa, wb, np.float32(1.0) - wb], 1 + 2 * HATS_1D),
        "ten": _sparse_basis(n, tensor_cols, tensor_w, HATS_2D * HATS_2D),
    }


def _solve_spd(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``matrix @ w = rhs`` for the symmetric positive definite normal-equation matrix (a Gram matrix plus the ridge). The Cholesky route takes 0.11 ms for a 100 x 100 system; ``np.linalg.solve`` (LU) took 3 ms on
    an idle 8-thread OpenBLAS and 13 ms inside a fit, where its threads contend with the other stages (15 solves of a pair's test were 0.19 of its 0.34 s). A matrix that is not numerically positive definite falls back to LU.
    """
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    try:
        return np.asarray(cho_solve(cho_factor(matrix, check_finite=False), rhs, check_finite=False))
    except LinAlgError:  # best-effort: LU solves the same system when the matrix is not numerically positive definite
        return np.asarray(np.linalg.solve(matrix, rhs))


def _oof_errors(basis: np.ndarray, y: np.ndarray, folds: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """Per-row out-of-fold ``(absolute error, squared error)`` of a ridge fit of ``y`` on ``basis`` (normal equations per fold; the Gram matrix is the sum of the fold Gram matrices).

    The hat bases have two non-zeros per row and factor (four in the tensor basis of 100 columns), so the fold Gram matrices and moments are sparse products: 12 ms of dense products per basis at 10000 rows
    became about 3 ms, and only the ``width x width`` Cholesky solves stay dense."""
    from scipy import sparse

    n, width = basis.shape
    sp = basis if sparse.issparse(basis) else sparse.csr_matrix(basis)
    fold_rows = [np.flatnonzero(folds == fold) for fold in range(FOLDS)]
    helds = [sp[rows] for rows in fold_rows]
    fold_grams = [(held.T @ held).toarray() for held in helds]
    fold_moments = [held.T @ y[rows] for held, rows in zip(helds, fold_rows)]
    # Intentional float64: R^2 and t statistics of the sufficiency test
    gram = np.sum(fold_grams, axis=0).astype(np.float64)
    # Intentional float64: R^2 and t statistics of the sufficiency test
    moment = np.sum(fold_moments, axis=0).astype(np.float64)
    penalty = RIDGE * n / width * np.eye(width)
    # Intentional float64: R^2 and t statistics of the sufficiency test
    residual = np.empty(n, dtype=np.float64)
    for rows, held, fold_gram, fold_moment in zip(fold_rows, helds, fold_grams, fold_moments):
        weights = _solve_spd(gram - fold_gram + penalty, moment - fold_moment)
        residual[rows] = y[rows] - held @ weights
    return np.abs(residual), residual**2


def _paired_t(worse: np.ndarray, better: np.ndarray) -> float:
    """Paired t statistic of ``mean(worse - better)``; positive when ``better`` has the smaller out-of-fold error."""
    diff = worse - better
    return _paired_t_from_sums(float(diff.mean()), float(diff.std()), int(diff.size))


def _paired_t_from_sums(mean: float, std: float, n: int) -> float:
    """:func:`_paired_t` from the mean and the (population) standard deviation of the ``n`` paired differences."""
    standard_error = std / float(np.sqrt(n))
    return mean / standard_error if standard_error > 1e-12 else mean * 1e12  # a constant difference is as significant as the sign says


def pair_regression_stats(winner: Any, operand_a: np.ndarray, operand_b: np.ndarray, y: np.ndarray, *, seed: int = 0, winner_device: Any = None) -> dict:
    """Out-of-fold MAE skill (``skill_g``, ``skill_add``, ``skill_ten``) of the 1-D, additive and tensor smooths, the two paired statistics of the absolute errors (``t_g_vs_ten``, ``t_add_vs_ten``) and the secondary
    R^2 of the same models (``r2_*``); ``{}`` when the inputs cannot be modelled (fewer than 200 rows, a constant target).

    ``winner``, ``operand_a``, ``operand_b`` and ``y`` are equally long vectors of continuous values; ``y`` is the continuous target (a class code works as a regression target for a binary problem).
    ``winner`` may be a callable returning the host vector: it is called only when the host computes the winner's smooth. ``winner_device`` (the winner as a device vector) computes that smooth on the
    device (``_pairs_sufficiency_gpu``), so the column is not copied back; the host route runs when the device one cannot.
    """
    # Intentional float64: R^2 and t statistics of the sufficiency test
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if n < 200 or not all_finite(y) or float(y.std()) <= 0.0:
        return {}
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, MAX_ROWS, replace=False)) if n > MAX_ROWS else slice(None)
    y = y[rows]
    y = ((y - np.median(y)) / y.std()).astype(np.float32)
    folds = rng.permutation(y.size) % FOLDS
    u_a, u_b = (_rank01(np.asarray(v)[rows]) for v in (operand_a, operand_b))
    errors = {name: _oof_errors(basis, y, folds) for name, basis in _operand_bases(u_a, u_b).items()}
    # Intentional float64: R^2 and t statistics of the sufficiency test
    mae_null = float(np.abs(y.astype(np.float64)).mean())
    # Intentional float64: R^2 and t statistics of the sufficiency test
    se_null = float((y.astype(np.float64) ** 2).mean())
    out = {}
    for name, (absolute, squared) in errors.items():
        out[f"skill_{name}"] = 1.0 - float(absolute.mean()) / max(mae_null, 1e-300)
        out[f"r2_{name}"] = 1.0 - float(squared.mean()) / max(se_null, 1e-300)
    g = None if winner_device is None else _g_on_device(winner_device, rows, y, folds, errors["ten"][0])
    if g is None:
        u_win = _rank01(np.asarray(winner() if callable(winner) else winner)[rows])
        absolute, squared = _oof_errors(_g_basis(u_win), y, folds)
        g = {"mae_g": float(absolute.mean()), "se_g": float(squared.mean()), "t_g_vs_ten": _paired_t(absolute, errors["ten"][0])}
    out["skill_g"] = 1.0 - g["mae_g"] / max(mae_null, 1e-300)
    out["r2_g"] = 1.0 - g["se_g"] / max(se_null, 1e-300)
    out["t_g_vs_ten"] = g["t_g_vs_ten"]
    out["t_add_vs_ten"] = _paired_t(errors["add"][0], errors["ten"][0])
    return out


def _g_on_device(winner_device: Any, rows: Any, y: np.ndarray, folds: np.ndarray, ten_abs: np.ndarray) -> "dict | None":
    """The winner's smooth (``mae_g``, ``se_g``, ``t_g_vs_ten``) from its device column, or ``None`` when the device route cannot run (the caller then reads the host column)."""
    try:
        import cupy as cp

        from ._pairs_sufficiency_gpu import device_rank01, g_errors_device

        x = winner_device if isinstance(rows, slice) else winner_device[cp.asarray(rows)]
        u_win = device_rank01(cp, x)
        if u_win is None:
            return None
        return g_errors_device(cp, u_win, y, folds, ten_abs, HATS_1D, FOLDS, RIDGE)
    except Exception as e:  # the host route gives the same statistics
        import logging

        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logging.getLogger(__name__), "pairs_sufficiency.device", logging.WARNING, "pair sufficiency test: the device route failed (%s: %s); the winner is read on the host", type(e).__name__, e)
        return None


def interaction_verdict(stats: dict) -> "tuple[bool, str]":
    """Whether the winner is an honest 1-D summary of a pair that has an interaction, and the reason when it is not. ``stats`` is the result of :func:`pair_regression_stats` (MAE skills and t statistics)."""
    if not stats:
        return False, "the pair could not be modelled"
    skill_ten = stats["skill_ten"]
    if skill_ten <= 0.0:
        return False, "the pair explains none of the target"
    loss = (skill_ten - stats["skill_g"]) / skill_ten
    if loss > SUFFICIENCY_LOSS_MAX:
        return False, f"the winner loses {100 * loss:.1f} percent of the pair's out-of-fold MAE skill: not a summary of the pair"
    gain = skill_ten - stats["skill_add"]
    if stats["t_add_vs_ten"] < INTERACTION_T_MIN or gain < INTERACTION_SKILL_MIN:
        return False, f"the pair is additive (interaction t={stats['t_add_vs_ten']:.1f}, MAE skill gain {gain:.3f}): its operands already carry it"
    return True, f"interaction t={stats['t_add_vs_ten']:.1f}, MAE skill gain {gain:.3f}, winner loss {100 * loss:.1f} percent"
