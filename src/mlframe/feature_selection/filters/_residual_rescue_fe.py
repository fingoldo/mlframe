"""Residual rescue: candidate columns the rank-MI selection dropped, judged on the residual of the selected design in the target's own scale.

The greedy MI selection ranks candidates by information about the (quantile-binned) target. A term that is weak in rank space but carries most of the target's variance is invisible to it:
``a**2/b`` next to ``3*log(c)*sin(d)`` with 3% outliers has 83% of the variance (half of it in five rows) and MI 0.07 against 1.85, so the screen never picks it. The error metric of the
downstream models is MAE / RMSE, i.e. the target's own scale, so this stage asks the regression question instead:

* the selected design (raw and engineered columns: a linear part first, then a free-form main effect of ``main_effect_bins`` levels each) is fitted on the even rows against the fence-clipped,
  standardised target (``_pair_residual_screen``: clipping keeps the additive structure of the bulk of the rows, a rank transform would squash it);
* every other column of the pool gets the even-row mean residual in its quantile bins (shrunk toward 0 by ``SHRINK`` pseudo-counts), applied to the odd rows; the evidence is the paired per-row
  reduction of the squared residual ``d_i = e_i^2 - (e_i - m_bin(i))^2`` and its t statistic ``mean(d) / (sd(d) / sqrt(n_odd))``;
* the best column is admitted when its t exceeds the one-sided normal quantile of a family-wise ``alpha`` over the pool (Bonferroni) and its relative gain ``mean(d)`` over the odd-row variance of the target is at least
  ``min_relative_gain`` (a practical-effect floor, a constructor parameter of the estimator); it joins the design and the residual is refitted, up to ``max_admit`` rounds, so a column that
  merely repeats an admitted one scores nothing in the next round.

Columns are binned by their own quantiles (no target information), the bin means come from even rows and are scored on odd rows, so a noise column cannot score beyond the family-wise level.

The scoring of the pool columns has a device twin, ``_residual_rescue_gpu.score_columns_gpu`` (one block per column, column blocks sized from the free pool room), and the choice between it and the
numba loop below is made per host by the kernel-tuning entry of ``_residual_rescue_ktc`` (``residual_rescue_score_backend``).
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from typing import Optional
from collections.abc import Mapping

import numpy as np
from ._fe_usability_signal import _crit_np_dtype
from numba import get_num_threads, njit, prange

from ._fe_scan_common import scan_index
from ._numba_utils import _backfit
from ._pair_residual_screen import BACKFIT_SWEEPS, FAMILY_ALPHA, OUTER_FENCE, SHRINK, _winsorised, main_effect_bins
from ._residual_rescue_ktc import codes_matrix_dispatch, score_columns_dispatch
from ._y_encoding import FEW_CLASSES_MAX

__all__ = ["residual_rescue", "design_residual", "linear_oos_gain", "MAX_POOL", "DEFAULT_SCAN_ROWS", "MIN_ROWS"]

MAX_POOL = 300  # columns scored per round: the pool is cut to the highest marginal variation of the residual in its bins
DEFAULT_SCAN_ROWS = 50_000
CODE_SAMPLE = 4096  # finite values per column that set its bin edges
MIN_ROWS = 800  # fewer rows: the held-out evidence is too thin to admit or to prune anything


@njit(parallel=True, cache=True, nogil=True)
def _score_columns(Q, resid, even, n_bins, shrink):
    """Per column of ``Q``: the t statistic and the mean of ``d`` (odd-row reduction of the squared residual by the even-row bin means),"""
    p, n = Q.shape
    t = np.zeros(p)
    gain = np.zeros(p)
    for j in prange(p):
        s = np.zeros(n_bins)
        c = np.zeros(n_bins)
        for i in range(n):
            if even[i]:
                s[Q[j, i]] += resid[i]
                c[Q[j, i]] += 1.0
        m1 = 0.0
        m2 = 0.0
        cnt = 0
        for i in range(n):
            if not even[i]:
                b = Q[j, i]
                mc = s[b] / (c[b] + shrink)
                e = resid[i]
                d = e * e - (e - mc) * (e - mc)
                cnt += 1
                delta = d - m1
                m1 += delta / cnt
                m2 += delta * (d - m1)
        if cnt > 1:
            mean = m1
            var = max(m2 / cnt, 0.0)  # Welford running mean and M2: no E[d^2] - mean^2 cancellation
            se = np.sqrt(var / cnt)
            t[j] = mean / se if se > 0.0 else mean * 1e300
            gain[j] = mean
    return t, gain


@njit(parallel=True, cache=True, nogil=True)
def _codes_matrix(M, n_bins, sample, min_finite, few_classes):
    """Equal-frequency bin codes of every row of ``M`` (columns of the data) and a usable mask.

    The edges are the quantiles of a strided sample of ``sample`` finite values (a full sort of every column is the whole cost of this stage otherwise); non-finite values go to bin 0. A column
    is unusable when it has fewer than ``min_finite`` finite values or at most ``few_classes`` distinct values in the sample (constant or nominal-like)."""
    p, n = M.shape
    codes = np.zeros((p, n), dtype=np.int64)
    ok = np.zeros(p, dtype=np.bool_)
    for j in prange(p):
        fin = 0
        for i in range(n):
            if np.isfinite(M[j, i]):
                fin += 1
        if fin < min_finite:
            continue
        step = max(n // sample, 1)
        buf = np.empty((n + step - 1) // step)
        m = 0
        for i in range(0, n, step):
            if np.isfinite(M[j, i]):
                buf[m] = M[j, i]
                m += 1
        if m < 2:
            continue
        s = np.sort(buf[:m])
        distinct = 1
        for k in range(1, m):
            if s[k] != s[k - 1]:
                distinct += 1
        if distinct <= few_classes:
            continue
        edges = np.empty(n_bins - 1)
        for k in range(n_bins - 1):
            edges[k] = s[min(int((k + 1) * m / n_bins), m - 1)]
        for i in range(n):
            v = M[j, i]
            if np.isfinite(v):
                codes[j, i] = np.searchsorted(edges, v, side="right")
        ok[j] = True
    return codes, ok


def _code_columns(cols: "Mapping[str, np.ndarray]", rows: np.ndarray, n_bins: int) -> "tuple[list[str], np.ndarray]":
    """Names and ``(p, len(rows))`` codes of the usable columns of ``cols`` on ``rows``."""
    names = list(cols)
    if not names:
        return [], np.empty((0, len(rows)), dtype=np.int64)
    M = np.ascontiguousarray(np.stack([np.asarray(cols[k])[rows] for k in names]).astype(_crit_np_dtype(), copy=False))
    codes, ok = codes_matrix_dispatch(_codes_matrix, M, n_bins, CODE_SAMPLE, MIN_ROWS, FEW_CLASSES_MAX)  # numba loop or device coding, by the tuned crossover
    keep = np.flatnonzero(ok)
    return [names[k] for k in keep], np.ascontiguousarray(codes[keep])


def _standardised(v: np.ndarray) -> Optional[np.ndarray]:
    """``v`` with non-finite values set to the median, clipped to Tukey's far-out fences and standardised; ``None`` for a constant column."""
    v = np.asarray(v, dtype=_crit_np_dtype())
    finite = np.isfinite(v)
    if not finite.any():
        return None
    v = np.where(finite, v, np.median(v[finite]))
    q1, q3 = np.quantile(v, (0.25, 0.75))
    iqr = q3 - q1
    if iqr > 0:
        v = np.clip(v, q1 - OUTER_FENCE * iqr, q3 + OUTER_FENCE * iqr)
    sd = float(v.std())
    return (v - v.mean()) / sd if sd > 0 else None


_NJIT_GRAM_MAX_P = 16  # widest design the njit Gram pass serves until the machine's route is measured (``_residual_rescue_gram_route_ktc``); BLAS wins from there (p=80 at 100k rows: 34 ms against 110 ms)
_NJIT_GRAM_MAX_ROWS = 20_000  # at 10k rows p=8: 0.5 ms against 0.8 ms for BLAS; at 100k rows the two tie
_GRAM_MIN_CONDITION = (
    1e-6  # smallest eigenvalue over the largest of A'A for which the normal equations stand in for lstsq: the solve then loses at most ~1e-10 relative
)
_GRAM_RANK_CUTOFF = (
    1e-13  # eigenvalues of A'A below this share of the largest are numerically empty directions (singular values below ~3e-7 of the largest) and are dropped
)


def _gram_rhs_njit_form(A64: np.ndarray, B: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(A'A, A'B)`` of the double-precision design ``A64`` by the parallel njit pass; the right-hand side comes back two-dimensional."""
    from ._numba_utils_fe_kernels import gram_rhs_njit

    return gram_rhs_njit(np.ascontiguousarray(A64), np.ascontiguousarray(B, dtype=np.float64).reshape(A64.shape[0], -1), 4 * get_num_threads())  # type: ignore[no-any-return]  # Intentional float64: as above


def _ols_solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of ``A`` (rows x p) for the target(s) ``B``: the normal equations when A'A is well conditioned, its eigen-decomposition pseudo-inverse when the design is rank-deficient or near-collinear, ``np.linalg.lstsq`` only if the decomposition fails.

    The design columns are standardised and the rows many, so A'A is a small p x p matrix that is solved in microseconds, where the SVD of ``lstsq`` costs seconds for the hundreds of
    fits of a rescue scan (n=100000, p=80: 243 -> 15 ms, equal to 4e-15). A near-collinear design (a raw operand beside a composite built from it) fails the conditioning check and takes the pseudo-inverse of A'A.
    """
    # Intentional float64: the Gram matrix squares the condition number, so it is formed and solved in double precision whatever the criterion dtype of the columns is
    A64 = A if A.dtype == np.float64 else A.astype(np.float64)
    try:
        from ._residual_rescue_gram_route_ktc import gram_route

        if gram_route(A64.shape[0], A64.shape[1]) == "njit":  # the parallel njit pass or BLAS, as the machine's measured route says
            G, rhs = _gram_rhs_njit_form(A64, B)
            return _solve_normal_equations(G, rhs[:, 0] if B.ndim == 1 else rhs)
        return _solve_normal_equations(A64.T @ A64, A64.T @ B)
    except np.linalg.LinAlgError:
        pass
    return np.asarray(np.linalg.lstsq(A, B, rcond=None)[0])


def _solve_normal_equations(G: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solution of ``G w = rhs`` for a Gram matrix ``G = A'A`` (double precision) as ``_ols_solve`` takes it: ``solve`` when well conditioned, else the minimum-norm solution on the eigen-directions that carry variance.
    Raises ``numpy.linalg.LinAlgError`` when the decomposition fails (the caller then runs ``lstsq`` on the design)."""
    w, V = np.linalg.eigh(G)
    if w[0] > _GRAM_MIN_CONDITION * w[-1] > 0.0:
        return np.asarray(np.linalg.solve(G, rhs))
    # A rank-deficient or near-collinear design (duplicate columns, a raw operand beside a composite built from it): the minimum-norm solution on the eigen-directions of A'A that carry
    # variance, from the decomposition already in hand instead of an SVD of the whole matrix. For an exactly rank-deficient design the fitted values are lstsq's; a copy of a column plus noise
    # below the resolution of A'A (relative 1e-13 of the largest eigenvalue) is dropped as well, so the fit is that of the identifiable model, where an SVD solve would fit the noise direction.
    if w[-1] > 0.0:
        keep = w > _GRAM_RANK_CUTOFF * w[-1]
        Vk = V[:, keep]
        coef = (Vk.T @ rhs) / (w[keep] if rhs.ndim == 1 else w[keep][:, None])
        return np.asarray(Vk @ coef)
    raise np.linalg.LinAlgError("empty Gram matrix")


def _without_linear_part(lin_cols: "list[np.ndarray]", yr: np.ndarray, even: np.ndarray) -> np.ndarray:
    """``yr`` minus its least-squares fit (even rows) on the standardised design columns and an intercept. The free-form effects below are binned, so a smooth trend inside a bin is left in their
    residual and a column that shares the trend (a raw operand beside an engineered column built from it) scores a spurious gain; fitting the linear part first removes that artefact.
    """
    L = stack_columns([*lin_cols, np.ones(len(yr))]) if lin_cols else np.ones((len(yr), 1))
    from ._residual_rescue_ols_ktc import ols_solve_auto

    beta = ols_solve_auto(L[even], yr[even])
    return np.asarray(yr - L @ beta)


def _residual(Qm: np.ndarray, yr: np.ndarray, even: np.ndarray, n_main: int) -> np.ndarray:
    """Residual of the additive free-form model of the design columns ``Qm`` (rows are columns) on the standardised target."""
    if Qm.shape[0] == 0:
        return np.asarray(yr - yr[even].mean())
    f, mu = _backfit(Qm, yr, even, n_main, BACKFIT_SWEEPS)
    pred = np.zeros(len(yr))
    for j in range(Qm.shape[0]):
        pred += f[j, Qm[j]]
    return np.asarray(yr - mu - pred)


def design_precompute(design: Mapping[str, np.ndarray], n: int, scan_rows: int = DEFAULT_SCAN_ROWS) -> dict:
    """Per-column pieces of ``design`` that do not depend on which other columns are present: the bin codes on the scan rows and the standardised column on both the scan rows and the full length.

    Coding and standardising are per-column operations, so a caller that scores many subsets of one design (each leaving out a different column) computes them once and passes them as
    ``precomputed`` to ``residual_rescue`` and ``std_full`` to ``linear_oos_gain``. Every name the subsets use must be a key of ``design``."""
    rows = scan_index(n, scan_rows)
    n_main = main_effect_bins((len(rows) + 1) // 2)
    names, codes = _code_columns(design, rows, n_main)
    return {
        "rows": rows,
        "n_main": n_main,
        "codes": {nm: codes[i] for i, nm in enumerate(names)},
        "std_rows": {k: _standardised(np.asarray(v)[rows]) for k, v in design.items()},
        "std_full": {k: _standardised(v) for k, v in design.items()},
    }


def linear_oos_gain(
    rest: Mapping[str, np.ndarray], candidate: np.ndarray, y: np.ndarray, std_full: Optional[Mapping[str, Optional[np.ndarray]]] = None
) -> "tuple[float, float]":
    """Held-out gain of ``candidate`` for a LINEAR model on the other columns: ``(t statistic, share of the target variance)``.

    OLS (fence-clipped, standardised columns and an intercept) fitted on the even rows with and without the candidate; the evidence is the paired per-row reduction of the squared error on the odd rows,
    ``d_i = e0_i^2 - e1_i^2``, its t statistic and its mean over the odd-row variance of the target. This is the question a linear downstream model asks of a column, whatever the free-form
    effects of the other columns could absorb: a raw ``a`` beside ``add(exp(a), ...)`` has no free-form gain (the compound is a proxy of ``a``) but a linear model can only use the compound as one
    block, so a private linear term of ``a`` is a real gain there."""
    # Intentional float64: target labels kept f64 (exact binning / comparison contract)
    yr = _winsorised(np.asarray(y, dtype=np.float64).ravel())
    n = len(yr)
    even = np.arange(n) % 2 == 0
    if std_full is None:
        cols = [c for c in (_standardised(v) for v in rest.values()) if c is not None]
    else:
        cols = [c for c in (std_full[k] for k in rest) if c is not None]
    x = _standardised(candidate)
    if x is None:
        return 0.0, 0.0

    # The base design (the other columns and an intercept) is built once and split into its even (fit) and odd (score) rows; the design with the candidate adds one column to the even rows,
    # and the odd-row residual of either model is read from the odd rows only (the previous form built both full designs and multiplied all n rows to keep half: 1.4 times slower at
    # n = 50000, p = 10 to 80, the same residuals to 3e-15).
    odd = ~even
    base = stack_columns([*cols, np.ones(n)])
    a_even, a_odd = base[even], base[odd]
    from ._residual_rescue_ols_ktc import ols_solve_auto

    e0 = yr[odd] - a_odd @ ols_solve_auto(a_even, yr[even])
    beta1 = ols_solve_auto(stack_columns([a_even, x[even]]), yr[even])
    # Intentional float64: the standardised column is in the criterion dtype, and a float32 product here would carry its rounding into the paired difference of the two residuals
    e1 = yr[odd] - (a_odd @ beta1[:-1] + x[odd].astype(np.float64) * beta1[-1])
    d = e0**2 - e1**2
    sd = float(d.std())
    total = float(np.var(yr[~even])) or 1.0
    se = sd / np.sqrt(len(d))
    return float(d.mean() / se) if se > 0.0 else float(d.mean() * 1e300), float(d.mean() / total)


def linear_oos_gain_each(std_full: Mapping[str, Optional[np.ndarray]], names: "list[str]", y: np.ndarray) -> "dict[str, tuple[float, float]]":
    """``linear_oos_gain`` of every column of ``names`` against ALL the other columns of ``std_full`` (the standardised columns of one design, ``None`` for a constant one), in one pass.

    The results are those of ``linear_oos_gain({others}, column, y, std_full)`` per name. What is shared: the winsorised target, the even / odd split, the design matrix, its Gram matrix and the fit WITH every column
    (the model of the candidate is the full design, the same for each of them); per name only the fit WITHOUT it differs, solved from the Gram matrix with its row and column removed, and its odd-row residual.
    A pass over ``k`` columns costs one ``n x k`` Gram and ``k`` small solves instead of ``k`` stackings and Grams of ``n x k``."""
    keys = [k for k, v in std_full.items() if v is not None]
    # Intentional float64: target labels kept f64 (exact binning / comparison contract)
    yr = _winsorised(np.asarray(y, dtype=np.float64).ravel())
    n = len(yr)
    even = np.arange(n) % 2 == 0
    odd = ~even
    out: "dict[str, tuple[float, float]]" = {name: (0.0, 0.0) for name in names}
    if not keys:
        return out
    present: "list[np.ndarray]" = [c for c in (std_full[k] for k in keys) if c is not None]
    base = stack_columns([*present, np.ones(n)])
    a_even, a_odd = base[even], base[odd]
    # Intentional float64: the Gram matrix squares the condition number, so it is formed and solved in double precision
    a64 = a_even.astype(np.float64)
    gram = a64.T @ a64
    rhs = a64.T @ yr[even]
    y_odd = yr[odd]
    from ._residual_rescue_ols_ktc import solve_normal_equations_auto

    try:
        beta_full = solve_normal_equations_auto(gram, rhs)
    except np.linalg.LinAlgError:
        beta_full = np.asarray(np.linalg.lstsq(a_even, yr[even], rcond=None)[0])
    e1 = y_odd - a_odd @ beta_full
    total = float(np.var(yr[~even])) or 1.0
    position = {k: i for i, k in enumerate(keys)}
    for name in names:
        c = position.get(name)
        if c is None:
            continue
        keep = np.arange(gram.shape[0]) != c
        sub = gram[np.ix_(keep, keep)]
        try:
            beta_sub = solve_normal_equations_auto(sub, rhs[keep])
        except np.linalg.LinAlgError:
            beta_sub = np.asarray(np.linalg.lstsq(a_even[:, keep], yr[even], rcond=None)[0])
        beta0 = np.zeros(gram.shape[0])
        beta0[keep] = beta_sub
        e0 = y_odd - a_odd @ beta0
        d = e0**2 - e1**2
        sd = float(d.std())
        se = sd / np.sqrt(len(d))
        out[name] = (float(d.mean() / se) if se > 0.0 else float(d.mean() * 1e300), float(d.mean() / total))
    return out


def design_residual(design: Mapping[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    """Residual of the free-form additive model of the ``design`` columns on the winsorised, standardised target, one value per row (the model is backfitted on the even rows, so the odd
    rows are out of sample). The scale is the standardised target's, whatever the scale of ``y``."""
    n = len(y)
    rows = np.arange(n)
    # Intentional float64: target labels kept f64 (exact binning / comparison contract)
    yr = _winsorised(np.asarray(y, dtype=np.float64).ravel())
    even = rows % 2 == 0
    n_main = main_effect_bins((n + 1) // 2)
    _, dcodes = _code_columns(design, rows, n_main)
    lin = [c for c in (_standardised(v) for v in design.values()) if c is not None]
    return _residual(np.ascontiguousarray(dcodes), _without_linear_part(lin, yr, even), even, n_main)


def _linear_scores(Z: np.ndarray, L: np.ndarray, r0: np.ndarray, even: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """Held-out gain of each row of ``Z`` (a candidate column per row) for a LINEAR model that already holds the columns of ``L``: ``(t statistic, mean reduction of the squared error)``.

    ``r0`` is the linear residual of the target on ``L`` (fitted on the even rows). By the Frisch-Waugh argument adding a candidate to the OLS is the same as regressing ``r0`` on the candidate
    orthogonalised against ``L`` (also on the even rows); the paired per-row reduction ``r0^2 - (r0 - b x)^2`` on the odd rows is the evidence, exactly as in ``linear_oos_gain`` but for a whole block.
    """
    from ._residual_rescue_ols_ktc import ols_solve_auto

    ts, gains = [], []
    for start in range(0, Z.shape[0], 64):
        block = Z[start : start + 64].T.astype(_crit_np_dtype())
        G = ols_solve_auto(L[even], block[even])
        P = block - L @ G
        den = np.maximum((P[even] ** 2).sum(0), 1e-12)
        b = (P[even] * r0[even, None]).sum(0) / den
        d = (r0[:, None] ** 2 - (r0[:, None] - P * b) ** 2)[~even]
        sd = d.std(0)
        se = sd / np.sqrt(d.shape[0])
        ts.append(np.divide(d.mean(0), se, out=d.mean(0) * 1e300, where=se > 0.0))
        gains.append(d.mean(0))
    return np.concatenate(ts), np.concatenate(gains)


def residual_rescue(
    design: Mapping[str, np.ndarray],
    pool: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    alpha: float = FAMILY_ALPHA,
    min_relative_gain: float = 0.001,
    max_admit: int = 8,
    scan_rows: int = DEFAULT_SCAN_ROWS,
    max_pool: int = MAX_POOL,
    linear_channel: bool = False,
    linear_only: "frozenset[str]" = frozenset(),
    precomputed: Optional[dict] = None,
) -> "list[tuple[str, float, float]]":
    """Pool columns that reduce the held-out squared residual of the design, as ``(name, t statistic, relative gain)`` in admission order.

    ``design`` and ``pool`` map names to full-length columns; ``y`` is the continuous target. Empty when there are too few rows, no usable pool column or nothing passes.

    With ``linear_channel`` a candidate also qualifies when it improves the held-out fit of a LINEAR model on the design (a nonlinear form of a column the design holds raw, ``tanh(2 x)`` beside
    ``x``, has no free-form gain and a large linear one); the family-wise level is then shared by the two channels. Candidates named in ``linear_only`` are scored by the linear channel alone.
    """
    from scipy.stats import norm

    n = len(y)
    if n < MIN_ROWS or not len(pool) or int(max_admit) <= 0:
        return []
    rows = precomputed["rows"] if precomputed is not None else scan_index(n, scan_rows)
    # Intentional float64: target labels kept f64 (exact binning / comparison contract)
    yr = _winsorised(np.asarray(y, dtype=np.float64).ravel()[rows])
    even = np.arange(len(rows)) % 2 == 0
    # Odd-row variance of the target: gains are relative to it, not to the shrinking residual. A zero variance (constant target) is a real value
    # that would divide by zero, so it is replaced explicitly by 1.0 here rather than through a truthiness default that would also swallow a genuine 0.0.
    total = float(np.mean((yr[~even] - yr[~even].mean()) ** 2))
    if total == 0.0:
        total = 1.0
    n_main = precomputed["n_main"] if precomputed is not None else main_effect_bins((len(rows) + 1) // 2)
    if precomputed is None:
        _, dcodes = _code_columns(design, rows, n_main)
        design_codes = list(dcodes)
        lin_cols = [c for c in (_standardised(np.asarray(v)[rows]) for v in design.values()) if c is not None]
    else:
        design_codes = [precomputed["codes"][k] for k in design if k in precomputed["codes"]]
        lin_cols = [c for c in (precomputed["std_rows"][k] for k in design) if c is not None]
    pool_names, Qp = _code_columns(pool, rows, n_main)
    if not pool_names:
        return []
    only_linear = np.array([nm in linear_only for nm in pool_names], dtype=bool)
    if linear_channel:
        standardised = [_standardised(np.asarray(pool[nm])[rows]) for nm in pool_names]
        Zp = np.stack([s if s is not None else np.zeros(len(rows)) for s in standardised]).astype(np.float32)
    out: "list[tuple[str, float, float]]" = []
    alive = np.ones(len(pool_names), dtype=bool)
    for _ in range(int(max_admit)):
        if not alive.any():
            break  # every pool column has been admitted: there is nothing left to score (the linear block below would be empty)
        Qd = np.ascontiguousarray(np.stack(design_codes)) if design_codes else np.empty((0, len(rows)), dtype=np.int64)
        resid = _residual(Qd, _without_linear_part(lin_cols, yr, even), even, n_main)
        idx = np.flatnonzero(alive & ~only_linear)
        if idx.size > max_pool:
            var = np.array(
                [float(np.var(np.bincount(Qp[j], weights=resid, minlength=n_main) / np.maximum(np.bincount(Qp[j], minlength=n_main), 1))) for j in idx]
            )
            idx = idx[np.argsort(-var, kind="stable")[:max_pool]]
        t = np.full(len(pool_names), -np.inf)
        gain = np.zeros(len(pool_names))
        if idx.size:
            t[idx], gain[idx] = score_columns_dispatch(_score_columns, np.ascontiguousarray(Qp[idx]), resid, even, n_main, SHRINK)  # host loop or device kernel, by the tuned crossover
        if linear_channel:
            lin_idx = np.flatnonzero(alive)
            L = stack_columns([*lin_cols, np.ones(len(rows))])
            t_lin, g_lin = _linear_scores(Zp[lin_idx], L, _without_linear_part(lin_cols, yr, even), even)
            better = t_lin > t[lin_idx]
            t[lin_idx] = np.where(better, t_lin, t[lin_idx])
            gain[lin_idx] = np.where(better, g_lin, gain[lin_idx])
        channels = 2 if linear_channel else 1
        z = float(norm.isf(float(alpha) / (channels * max(len(pool_names), 1))))
        rel = gain / total
        ok = np.flatnonzero((t > z) & (rel >= float(min_relative_gain)) & alive)
        if ok.size == 0:
            break
        j = int(ok[np.argmax(t[ok])])
        out.append((pool_names[j], float(t[j]), float(rel[j])))
        alive[j] = False
        design_codes.append(Qp[j])
        added = _standardised(np.asarray(pool[pool_names[j]])[rows])
        if added is not None:
            lin_cols.append(added)
    return out
