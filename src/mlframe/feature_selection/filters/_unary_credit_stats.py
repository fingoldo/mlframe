"""Linear-usability credit of a unary transform of one feature: the statistics, with no MRMR state.

Why it exists. MRMR ranks by mutual information on rank-based bins, which is the same for every monotone transform of a column and, for any transform, is ZERO conditionally on the column itself (``sin(x)`` is a
function of ``x``). So an MI selector can propose ``log(x)`` for a lognormal column or ``sin(x1)`` for ``y = sin(x1) + x2`` and can never credit them (``mrmr_gain`` is NaN; research tt_a2, tt_b2, tt_b4, 2026-11-24).
A linear or additive downstream model, however, gains a great deal from the right form. This module asks that question directly and calibrates the answer with a null, no downstream model is trained.

The statistic. For a selected column ``x_j`` let ``D`` be the other selected columns plus an intercept and ``r`` the residual of ``y`` on ``D``. For each candidate ``f`` the squared Pearson correlation
``s_f = rho^2(f(x_j) | D, r)`` is computed on ``f(x_j)`` PARTIALLED on ``D`` (Freedman-Lane: a candidate correlated with the selected columns gets credit only for what the design lacks; the fix of the
correlated-covariate failure of the plain version, 38 of 40 harmful picks to 0 of 40). The gain of the column is ``T = max_{f != id} (s_f - s_id)``. The null permutes ``r`` (re-projected on the complement of ``D``) and
takes the same maximum over candidates, so the extra freedom of choosing among candidates is paid for in the threshold. Across the ``m`` selected columns the p-values are Bonferroni-corrected, and a decision is
accepted only if the gain REPLICATES on a held-out half of the rows (its own null).

Validated by the reference implementation of research B4 (0 to 2 percent family-wise error with 100 to 500 mostly-noise columns, 148 of 149 strong transforms found, 0 of 57 linear columns given a transform).
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import njit

#: Candidate unary forms. ``sq`` / ``abs`` / ``tanh`` / ``asinh`` are centred on the median (the fixed-zero forms capture a third of the gain on an off-centre column, B4), ``sq0`` is the plain ``x * x`` (a column centred at zero is better served by it: the median-centred square leaves a small linear component of the column to be corrected, and ties go to the simpler form); ``sin`` / ``cos`` take the raw column.
CANDIDATES = ("log", "sqrt", "recip", "sq0", "sq", "abs", "tanh", "cbrt", "asinh", "sin", "cos", "rankgauss")
#: The family-wise level of the decision.
ALPHA = 0.05
#: A column whose interquartile range (over 1.349) is not above this is scaled by its standard deviation instead.
SPREAD_FLOOR = 1e-12
#: A target with fewer distinct values among its first ``DISTINCT_SAMPLE_ROWS`` rows is a class label or a small count, not a continuous target: no unary form is credited against it.
MIN_DISTINCT_TARGET_VALUES = 20
DISTINCT_SAMPLE_ROWS = 5000
#: Rows used at most for the screen (a seeded draw above it).
MAX_ROWS = 20000


#: Candidates from the simplest to the most flexible: among candidates whose gain is within ``TIE_FRACTION`` of the best, the simplest wins (``log`` of a lognormal column is also reached by ``rankgauss``; the recipe should name the closed form).
SIMPLICITY_ORDER = ("log", "sqrt", "cbrt", "recip", "sq0", "sq", "abs", "sin", "cos", "tanh", "asinh", "rankgauss")
TIE_FRACTION = 0.95
#: Folds of the out-of-fold replacement check that decides which candidate forms may be credited at all.
OOF_FOLDS = 5
#: Null draws come in batches; a column stops as soon as its p-value cannot reach the level any more (most columns stop after the first batch).
BATCH = 50
MAX_DRAWS = 2000


#: A candidate is tied with the best predicting one when the paired test of their out-of-fold squared errors (Diebold-Mariano, equal degrees of freedom) is below this z: the data cannot tell them apart.
TIE_Z = 2.5


def indistinguishable(errors: np.ndarray, best: int, candidates: np.ndarray, z_crit: float = TIE_Z) -> np.ndarray:
    """Mask of the ``candidates`` (a boolean mask over the columns of ``errors``) whose pointwise squared error on the leftover is not significantly larger than that of column ``best``.

    ``errors`` is (rows, forms): for each form the pointwise squared error of its model. The paired z is ``mean(d) / (sd(d) / sqrt(n))`` with ``d = e_i - e_best``, so a form that the best one beats by a
    consistent sliver (``tanh(x)`` against ``sin(x)`` on a normal column) is told apart and one that differs by noise (``sin`` against ``tanh(x / 2)`` on [-1, 1]) is not.
    """
    n = errors.shape[0]
    tied = np.zeros(errors.shape[1], dtype=bool)
    for i in np.flatnonzero(candidates):
        d = errors[:, i] - errors[:, best]
        spread = float(d.std(ddof=1))
        tied[i] = i == best or float(d.mean()) <= z_crit * spread / np.sqrt(n) if spread > 0.0 else True
    return tied


def simplest_tied(gains: np.ndarray, names: "list[str]", slack: float = 0.0) -> int:
    """Index of the simplest candidate whose gain is within ``max(slack, (1 - TIE_FRACTION) * best)`` of the best gain (the argmax when nothing ties).

    ``slack`` is the spread of the best candidate's gain under the null: candidates the data cannot tell apart from the best by more than one null standard deviation are tied, and the simplest closed form wins
    (``sin`` before ``tanh`` on a column where both are the same curve to within noise)."""
    best = float(gains.max())
    margin = max(float(slack), (1.0 - TIE_FRACTION) * best)
    tied = [i for i in range(len(names)) if gains[i] >= best - margin]
    return min(tied, key=lambda i: (SIMPLICITY_ORDER.index(names[i]) if names[i] in SIMPLICITY_ORDER else len(SIMPLICITY_ORDER), -gains[i]))


def adaptive_max_pvalue(observed: float, draw_maxima: Callable[[int], np.ndarray], level: float) -> float:
    """Permutation p-value ``(1 + #{null >= observed}) / (draws + 1)`` of a maximum statistic, decided against ``level`` with as few draws as needed.

    ``draw_maxima(k)`` returns ``k`` fresh null maxima. In the worst case ``2 / level`` draws are made (so a Bonferroni level over many columns is reachable at all), up to ``MAX_DRAWS``; the loop stops as soon
    as the exceedances already make the final p-value exceed ``level``. The returned value is the p-value at the point of stopping (a conservative number when stopped early).
    """
    total = int(min(MAX_DRAWS, max(BATCH, np.ceil(2.0 / max(level, 1e-9)))))
    done = exceed = 0
    while done < total:
        batch = min(BATCH, total - done)
        exceed += int((np.asarray(draw_maxima(batch)) >= observed).sum())
        done += batch
        if (1.0 + exceed) / (total + 1.0) > level:
            break
    return (1.0 + exceed) / (done + 1.0)


#: How the null residual vectors are drawn: ``signflip`` (every residual keeps its magnitude and gets a random sign: a wild bootstrap whose null variance is the heteroscedastic one) or ``permute`` (rows shuffled, the
#: homoscedastic null). Measured on ``y = cbrt(x1) * asinh(x2)`` with a t3 column (residual variance tied to the column): permute credited a form in 3 of 40 datasets, signflip in 0 of 40; power and the
#: homoscedastic controls are the same.
NULL_KIND = "signflip"


def null_residuals(r: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """``k`` null draws (columns) of the residual vector ``r`` under the hypothesis that the tested column explains nothing of it."""
    if NULL_KIND == "signflip":
        # the same stream as rng.choice([-1.0, 1.0]) (its index draw), without the generic choice path
        return np.asarray(r[:, None] * (2.0 * rng.integers(0, 2, size=(r.shape[0], k)) - 1.0))
    block = np.empty((r.shape[0], k))
    for b in range(k):
        block[:, b] = r[rng.permutation(r.shape[0])]
    return block


def adaptive_two_pvalues(observed: "tuple[float, float]", draw_stats: "Callable[[int], tuple[np.ndarray, np.ndarray]]", level: float) -> "tuple[float, float]":
    """Permutation p-values ``(1 + #{null >= observed}) / (draws + 1)`` of two statistics computed on the SAME draws, each decided against ``level`` with as few draws as needed.

    ``draw_stats(k)`` returns two arrays of ``k`` null values. The loop stops when neither statistic can reach ``level`` any more (the exceedances of both already make their final p-values larger); a statistic
    that cannot reach it keeps its conservative p-value at the point of stopping."""
    total = int(min(MAX_DRAWS, max(BATCH, np.ceil(2.0 / max(level, 1e-9)))))
    done = 0
    exceed = [0, 0]
    while done < total:
        batch = min(BATCH, total - done)
        null_a, null_b = draw_stats(batch)
        exceed[0] += int((np.asarray(null_a) >= observed[0]).sum())
        exceed[1] += int((np.asarray(null_b) >= observed[1]).sum())
        done += batch
        if all((1.0 + e) / (total + 1.0) > level for e in exceed):
            break
    return (1.0 + exceed[0]) / (done + 1.0), (1.0 + exceed[1]) / (done + 1.0)


def robust_scaled(x: np.ndarray) -> np.ndarray:
    """``x`` less its median over its robust spread (the interquartile range over 1.349, the standard deviation when that is not above ``SPREAD_FLOOR``), clipped at 5: a heavy tail does not own the scale."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    x = np.asarray(x, dtype=np.float64)
    spread = float(np.subtract(*np.percentile(x, [75, 25]))) / 1.349
    return np.asarray(np.clip((x - np.median(x)) / (spread if spread > SPREAD_FLOOR else max(float(x.std()), SPREAD_FLOOR)), -5.0, 5.0))


def has_continuous_target_values(y: np.ndarray) -> bool:
    """Whether the first ``DISTINCT_SAMPLE_ROWS`` values of ``y`` hold at least ``MIN_DISTINCT_TARGET_VALUES`` distinct ones."""
    return int(np.unique(y[:DISTINCT_SAMPLE_ROWS]).size) >= MIN_DISTINCT_TARGET_VALUES


def curvature_basis(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Orthonormal basis (n, <=2) of the second and third powers of the robustly scaled column, partialled on the design ``q`` (which already holds the column itself): the generic curvature the omnibus test asks about.

    The scale is the median and the interquartile range (clipped at 5), so a heavy tail does not own the basis."""
    u = robust_scaled(x)
    basis = stack_columns([u**2, u**3])
    basis = basis - q @ (q.T @ basis)
    qb, rr = np.linalg.qr(basis)
    return qb[:, np.abs(np.diag(rr)) > 1e-9]


@dataclass(frozen=True)
class UnaryForm:
    """One unary candidate with the constants fitted on the discovery rows, so the same column can be rebuilt on any rows (a recipe)."""

    name: str
    median: float
    scale: float
    #: Sorted unique values and normal scores of the discovery rows (``rankgauss`` only; empty otherwise).
    grid_values: tuple = ()
    grid_scores: tuple = ()
    #: A scaled variant of a base form (``tanh`` at a multiple of the base scale): it competes for the NAME of a credited column but not for the significance of the credit.
    variant: bool = False
    #: Value that replaces a non-finite output: the median of the form's output on the discovery rows, fixed at fit time so a replay does not depend on the batch it is applied to
    #: (NaN = not recorded, e.g. a recipe frozen before this field existed: the median of the batch's finite outputs is used instead).
    fill: float = float("nan")


def _column_stats(x: np.ndarray) -> tuple:
    """``(finite values, median, (q1, q3), std)`` of one column: the statistics every form of the column is fitted from, computed once per column."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return finite, 0.0, (0.0, 0.0), 0.0
    q1, q3 = np.percentile(finite, [25.0, 75.0])
    return finite, float(np.median(finite)), (float(q1), float(q3)), float(finite.std())


def _fit_unfilled(name: str, x: np.ndarray, scale_mult: float = 1.0, stats: "tuple | None" = None) -> "UnaryForm | None":
    """The form ``name`` fitted on ``x`` without its ``fill`` (the discovery-rows median of the output, set by the caller); ``None`` when the domain does not hold."""
    finite, median, (q1, q3), std = _column_stats(x) if stats is None else stats
    if finite.size < 8 or std <= 0.0:
        return None
    if name in ("log", "recip") and not float(finite.min()) > 0.0:
        return None
    if name == "sqrt" and not float(finite.min()) >= 0.0:
        return None
    scale = (float(q3 - q1) if q3 - q1 > 1e-12 else float(std)) * float(scale_mult)
    if name == "rankgauss":
        from scipy.special import ndtri

        values, _inverse, counts = np.unique(finite, return_inverse=True, return_counts=True)
        mid = np.cumsum(counts) - 0.5 * counts
        return UnaryForm(name, median, scale, tuple(values.tolist()), tuple(ndtri(mid / finite.size).tolist()))
    return UnaryForm(name, median, scale)


def _raw_form_values(form: UnaryForm, x: np.ndarray) -> np.ndarray:
    """The raw form output on ``x`` as :func:`_form_values` gives it, the closed forms through the njit kernel (non-finite stays NaN)."""
    from ._unary_credit_oof_batch import FORM_CODES, _apply_form_nb

    code = FORM_CODES.get(form.name)
    if code is None:
        return _form_values(form, x)
    xv = np.ascontiguousarray(x, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    out = np.empty(xv.size)
    _apply_form_nb(code, xv, float(form.median), float(form.scale), float("nan"), out)
    return out


#: The forms with a free scale are tried at these multiples of the interquartile range of the column, a factor of the square root of two apart (``tanh(x)`` and ``tanh(x / 4)`` are different shapes on the same column,
#: and a scale off by a factor of 1.5 makes ``asinh`` the better fit of a ``tanh``).
SCALE_MULTS = tuple(2.0 ** (k / 2.0) for k in range(-4, 5))
SCALED_FORMS = ("tanh", "asinh")


def candidate_forms(x: np.ndarray, names: "tuple[str, ...]" = CANDIDATES) -> "list[UnaryForm]":
    """Every candidate form fitted on ``x`` (those whose domain holds), the scaled ones at each multiple of ``SCALE_MULTS``. The ``fill`` of all forms comes from one batched transform of the discovery rows."""
    from ._unary_credit_oof_batch import raw_values_matrix

    stats = _column_stats(x)  # the column's sorts once, shared by every form and scale
    finite = stats[0]
    fitted = []
    for name in names:
        for mult in SCALE_MULTS if name in SCALED_FORMS else (1.0,):
            form = _fit_unfilled(name, x, mult, stats)
            if form is not None:
                fitted.append((form, mult == 1.0))
    if not fitted:
        return []
    raw = raw_values_matrix([form for form, _ in fitted], finite)
    forms = []
    for j, (form, base) in enumerate(fitted):
        out = raw[:, j]
        out = out[np.isfinite(out)]
        filled = dataclasses.replace(form, fill=float(np.median(out)) if out.size else 0.0)
        forms.append(filled if base else dataclasses.replace(filled, variant=True))
    return forms


def _form_values(form: UnaryForm, x: np.ndarray) -> np.ndarray:
    """The raw form output on ``x`` (non-finite where the form is undefined)."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    x = np.asarray(x, dtype=np.float64)
    name = form.name
    with np.errstate(all="ignore"):
        if name == "log":
            out = np.log(np.maximum(x, 1e-12))
        elif name == "sqrt":
            out = np.sqrt(np.maximum(x, 0.0))
        elif name == "recip":
            out = 1.0 / np.maximum(x, 1e-12)
        elif name == "sq0":
            out = x * x
        elif name == "sq":
            out = (x - form.median) ** 2
        elif name == "abs":
            out = np.abs(x - form.median)
        elif name == "tanh":
            out = np.tanh((x - form.median) / form.scale)
        elif name == "cbrt":
            out = np.cbrt(x)
        elif name == "asinh":
            out = np.arcsinh((x - form.median) / form.scale)
        elif name == "sin":
            out = np.sin(x)
        elif name == "cos":
            out = np.cos(x)
        elif name == "rankgauss":
            from ._unary_credit_oof_batch import _grid_arrays

            grid_x, grid_y = _grid_arrays(form.grid_values, form.grid_scores)
            out = np.interp(x, grid_x, grid_y)
        else:
            raise ValueError(f"unknown unary form {name!r}")
    return np.asarray(out)


def apply_form(form: UnaryForm, x: np.ndarray) -> np.ndarray:
    """The transformed column; non-finite results are replaced by the form's fixed ``fill`` (the discovery-rows median) so a replay never returns NaN and never depends on the batch.

    A form without a recorded ``fill`` (a legacy recipe) falls back to the median of the batch's finite outputs, or 0.0 when none is finite."""
    out = _form_values(form, x)
    finite = np.isfinite(out)
    if not finite.all():
        fill = form.fill if np.isfinite(form.fill) else (float(np.median(out[finite])) if finite.any() else 0.0)
        out = np.where(finite, out, fill)
    return np.asarray(out)


#: Smallest singular value of a (column-normalised) block, relative to its largest, that still counts as a direction.
_BLOCK_RANK_TOL = 1e-7


def orthonormal_block(block: np.ndarray) -> np.ndarray:
    """Orthonormal basis ``(n, r)`` of the column space of ``block`` (a few columns, many rows): the columns are scaled to unit length (the span does not change, and a column of another scale is no longer judged against the largest), then the
    eigen decomposition of the Gram matrix is applied twice (the second pass removes the loss of orthogonality the squared condition number of the first leaves) and the directions under ``_BLOCK_RANK_TOL`` of the largest singular
    value are dropped. The span of the SVD, where a Householder QR without pivoting keeps a rounding-noise direction for a duplicate column and then orthogonalises the later columns against it (about one percent of the column space lost);
    a tenth of the QR's time on ``(10000, 10)``."""
    q = np.asarray(block, dtype=np.float64)  # Intentional float64: regression sums of squares and p-values of the credit test
    lengths = np.sqrt(np.einsum("ij,ij->j", q, q))
    q = q[:, lengths > 0.0] / lengths[lengths > 0.0]
    for tol in (_BLOCK_RANK_TOL, 1e-6):
        if q.shape[1] == 0:
            break
        w, v = np.linalg.eigh(q.T @ q)
        keep = w > (tol * tol) * float(w[-1])
        q = q @ (v[:, keep] / np.sqrt(w[keep]))
    return np.asarray(q)


def _orthonormal_design(columns: "list[np.ndarray]", n: int) -> np.ndarray:
    """Orthonormal basis (n, k) of the intercept and the given columns (a collinear one adds no direction)."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    return orthonormal_block(stack_columns([np.ones(n)] + [np.asarray(c, dtype=np.float64) for c in columns]))


@dataclass(frozen=True)
class ColumnVerdict:
    """The decision for one column: the best non-identity form, its gain over the identity (in nats of ``0.5 log((1 - s_id) / (1 - s_f))``), the family-wise p-value and the replication outcome. ``effect`` is the relative reduction of the held-out MAE of a linear model that uses the form instead of the identity (regression) or the held-out deviance gain in nats per row (binary)."""

    form: "UnaryForm | None"
    gain: float
    p_value: float
    replicated: bool
    effect: float
    identity_score: float
    best_score: float
    #: Names of the other forms the data cannot tell from the credited one (their out-of-fold errors are not significantly larger): the generating form is among ``form`` and these.
    tied: tuple = ()


def gate_mask(forms: "list[UnaryForm]") -> np.ndarray:
    """Which candidates count for the significance of a credit: the base forms (a scaled variant only competes for the name afterwards), or all of them when nothing but variants is left (the replication on held-out rows)."""
    gate = np.array([not f.variant for f in forms])
    return gate if gate.any() else np.ones(len(forms), dtype=bool)


def _partialled(forms: "list[UnaryForm]", x: np.ndarray, q: np.ndarray, values: "np.ndarray | None" = None) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(candidates, norms, ok)``: the identity and the forms of ``x``, centred and partialled on the design ``q``; their squared norms and whether each one kept a non-negligible part."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    from ._unary_credit_oof_batch import apply_forms_matrix

    xv = np.asarray(x, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    cand = np.empty((xv.size, len(forms) + 1))
    cand[:, 0] = xv
    cand[:, 1:] = apply_forms_matrix(forms, xv) if values is None else values
    cand = cand - cand.mean(axis=0)
    raw_norms = np.einsum("ij,ij->j", cand, cand)
    cand = cand - q @ (q.T @ cand)
    norms = np.einsum("ij,ij->j", cand, cand)
    return cand, norms, norms > 1e-10 * np.maximum(raw_norms, 1e-300)


def _scores(forms: "list[UnaryForm]", x: np.ndarray, q: np.ndarray, residuals: np.ndarray, partialled: "tuple[np.ndarray, np.ndarray, np.ndarray] | None" = None) -> np.ndarray:
    """``s`` of every candidate against every residual vector (columns of ``residuals``: the observed one first, then the permuted ones): (1 + n_candidates, n_vectors), the identity in row 0.

    ``partialled`` is :func:`_partialled` of ``(forms, x, q)`` when the caller holds it (it does not depend on the residuals: the null draws of one column reuse it).
    """
    cand, norms, ok = partialled if partialled is not None else _partialled(forms, x, q)
    res_norm = np.einsum("ij,ij->j", residuals, residuals)
    cross = cand.T @ residuals
    return np.where(ok[:, None], cross**2 / (np.where(ok, norms, 1.0)[:, None] * np.maximum(res_norm, 1e-300)[None, :]), 0.0)


def _test_column(
    x: np.ndarray, y: np.ndarray, others: "list[np.ndarray]", forms: "list[UnaryForm]", level: float, rng: np.random.Generator
) -> "tuple[int, float, float, float, float, float, tuple[str, ...]]":
    """``(best candidate index, T, p, s_id, s_best, residual share, tied form names)`` of one column against the residual of ``y`` on the intercept and ``others``; p is the max-over-candidates permutation p-value decided at
    ``level`` (see :func:`adaptive_max_pvalue`) and the residual share is the fraction of the variance of ``y`` the others leave. Among the candidates the null spread cannot tell from the best, the simplest is reported.
    """
    n = x.shape[0]
    # the design holds the column ITSELF: the residual is what the identity leaves, and a candidate is scored by what it explains of that leftover (an added-variable test of curvature, far more powerful than the
    # difference of two near-collinear correlations: ``sin`` against ``x`` on [-1, 1] is detectable at 3600 rows by this and not by that)
    # Intentional float64: regression sums of squares and p-values of the credit test
    q = _orthonormal_design([*list(others), np.asarray(x, dtype=np.float64)], n)
    # Intentional float64: regression sums of squares and p-values of the credit test
    yc = np.asarray(y, dtype=np.float64)
    r = yc - q @ (q.T @ yc)
    from ._unary_credit_oof_batch import apply_forms_matrix

    form_values = apply_forms_matrix(forms, x)  # the transformed column once, shared by the partialled candidates and the out-of-fold fits
    partialled = _partialled(forms, x, q, form_values)  # the candidates partialled on the design, shared by the observed scores and every batch of null draws
    s_obs = _scores(forms, x, q, r[:, None], partialled)[:, 0]
    gains = s_obs[1:] - s_obs[0]
    gate = gate_mask(forms)
    curvature = curvature_basis(x, q)
    r_norm = max(float(r @ r), 1e-300)
    omnibus_observed = float(((curvature.T @ r) ** 2).sum() / r_norm) if curvature.shape[1] else 0.0

    def draw_stats(k: int) -> "tuple[np.ndarray, np.ndarray]":
        """``k`` null values of ``max_f (s_f - s_id)`` and of the omnibus statistic (the residual permuted and re-projected on the complement of the design)."""
        block = null_residuals(r, k, rng)
        block -= q @ (q.T @ block)
        s = _scores(forms, x, q, block, partialled)
        null_gains = s[1:] - s[0][None, :]
        omnibus = ((curvature.T @ block) ** 2).sum(axis=0) / np.maximum(np.einsum("ij,ij->j", block, block), 1e-300) if curvature.shape[1] else np.zeros(k)
        return null_gains[gate].max(axis=0), omnibus

    # two tests of the same hypothesis ("the column itself leaves curvature"), each at half the level: the max over the candidate forms (best when one form is exact and strong), and an omnibus on the second and
    # third powers (best when the curvature is faint, as the cubic term of a sine on [-1, 1]: credited in 8 of 12 seeds at 3600 rows against 3 of 12 by the candidates alone)
    draw_batch = draw_stats  # the host batch; the card runs the same products when the KTC chooser says so (sign-flip null only)
    if NULL_KIND == "signflip":
        from ._unary_credit_stats_gpu import column_draw_stats_dev, column_null_device_chosen

        if column_null_device_chosen(n * len(forms)):
            draw_batch = column_draw_stats_dev(partialled, q, r, curvature, gate, seed=int(rng.integers(0, 2**31 - 1)))
    p_forms, p_omnibus = adaptive_two_pvalues((float(gains[gate].max()), omnibus_observed), draw_batch, level / 2.0)
    p = min(1.0, 2.0 * min(p_forms, p_omnibus))
    if p > level:
        return int(np.argmax(gains)), float(gains.max()), p, float(s_obs[0]), float(s_obs[1 + int(np.argmax(gains))]), float(r @ r) / max(float(((yc - yc.mean()) ** 2).sum()), 1e-300), ()
    # only a form that also wins as a REPLACEMENT out of fold may be credited (the added-variable score keeps the raw column in the design and cannot see what a replacement throws away)
    mae_id = identity_fold_mae_single(yc, others, x)  # the identity's reference, once for all forms of the column
    from ._unary_credit_oof_batch import oof_fold_gains_batch

    fold_gains = oof_fold_gains_batch(yc, others, x, forms, mae_id, values=form_values)
    if fold_gains is None:
        fold_gains = np.array([oof_fold_gains(yc, others, x, f, mae_id=mae_id) for f in forms])
    usable = fold_gains.mean(axis=1) > 0.0
    masked = np.where(usable, gains, -np.inf)
    if not np.isfinite(masked).any() or float(masked.max()) <= 0.0:
        return int(np.argmax(gains)), float(gains.max()), 1.0, float(s_obs[0]), float(s_obs[1 + int(np.argmax(gains))]), float(r @ r) / max(float(((yc - yc.mean()) ** 2).sum()), 1e-300), ()
    # the form that PREDICTS best out of fold (squared error, as a replacement) is the reference; every form the paired test of the pointwise errors cannot tell from it is tied with it and the simplest closed form wins
    errors = stack_columns([oof_squared_errors(yc, others, x, f) if usable[i] else np.full(yc.size, np.inf) for i, f in enumerate(forms)])
    top = int(np.argmin(np.where(usable, errors.mean(axis=0), np.inf)))
    best = simplest_tied(np.where(indistinguishable(errors, top, usable), gains, -np.inf), [f.name for f in forms], float(gains.max()))
    share = float(r @ r) / max(float(((yc - yc.mean()) ** 2).sum()), 1e-300)
    # the forms the paired test cannot tell from the best predicting one: the verdict reads them from here, the out-of-fold fits behind them were just made
    tied = tuple(sorted({forms[k].name for k in np.flatnonzero(indistinguishable(errors, top, usable))} - {forms[best].name}))
    return best, float(gains[best]), p, float(s_obs[0]), float(s_obs[1 + best]), share, tied


def heldout_mae_gain(
    y_fit: np.ndarray,
    others_fit: "list[np.ndarray]",
    x_fit: np.ndarray,
    y_test: np.ndarray,
    others_test: "list[np.ndarray]",
    x_test: np.ndarray,
    form: UnaryForm,
) -> float:
    """Relative reduction of the MAE on the test rows of a least-squares model on ``[1, others, f(x)]`` against ``[1, others, x]``, both fitted on the fit rows: the effect of a credit in the metric the owner reads (MAE first)."""

    def mae(v_fit: np.ndarray, v_test: np.ndarray) -> float:
        """MAE of the model with the column ``v`` on the test rows."""
        # Intentional float64: regression sums of squares and p-values of the credit test
        design_fit = stack_columns([np.ones(y_fit.size)] + [np.asarray(o, dtype=np.float64) for o in others_fit] + [v_fit])
        # Intentional float64: regression sums of squares and p-values of the credit test
        design_test = stack_columns([np.ones(y_test.size)] + [np.asarray(o, dtype=np.float64) for o in others_test] + [v_test])
        coef = np.linalg.lstsq(design_fit, y_fit, rcond=None)[0]
        return float(np.abs(y_test - design_test @ coef).mean())

    # Intentional float64: regression sums of squares and p-values of the credit test
    mae_id = mae(np.asarray(x_fit, dtype=np.float64), np.asarray(x_test, dtype=np.float64))
    mae_form = mae(apply_form(form, x_fit), apply_form(form, x_test))
    return (mae_id - mae_form) / max(mae_id, 1e-300)


#: Ridge added to the column-scaled Gram matrix of a training fold (unit diagonal): exactly collinear columns, which the products of a column with its partner's basis often are, get the same predictions as the minimum-norm solution, and the
#: relative error of the fitted values stays near 1e-7.
_GRAM_RIDGE = 1e-9


def fold_coefficients(design: np.ndarray, y: np.ndarray, folds: int = OOF_FOLDS) -> "list[np.ndarray]":
    """Least-squares coefficients of ``y`` on ``design`` fitted without the rows ``i`` with ``i % folds == k``, one vector per fold ``k``.

    The Gram matrix and the right-hand side are accumulated once per fold and the training ones are the totals minus the fold's own, so the cost is two passes over the design instead of ``folds`` SVD decompositions of
    most of it (the unary-credit pass fits ~26000 of them at 10000 x 5). The column-scaled Gram matrix carries a small ridge (``_GRAM_RIDGE``); a fold whose solution is not finite is solved by the SVD ``lstsq`` of the training rows.
    """
    # Intentional float64: regression sums of squares and p-values of the credit test
    design = np.asarray(design, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the credit test
    y = np.asarray(y, dtype=np.float64)
    k = design.shape[1]
    grams = np.empty((folds, k, k))
    rhs = np.empty((folds, k))
    for f in range(folds):  # the rows ``i % folds == f`` are the slice ``f::folds``
        part = design[f::folds]
        grams[f] = part.T @ part
        rhs[f] = part.T @ y[f::folds]
    gram, b = grams.sum(axis=0) - grams, rhs.sum(axis=0) - rhs  # the training Gram matrices and right-hand sides, one per fold
    scale = np.sqrt(np.maximum(np.einsum("fii->fi", gram), 1e-300))
    scaled = gram / (scale[:, :, None] * scale[:, None, :]) + _GRAM_RIDGE * np.eye(k)
    try:
        coefs: "np.ndarray | None" = np.linalg.solve(scaled, (b / scale)[..., None])[..., 0] / scale
    except np.linalg.LinAlgError:
        coefs = None
    out = []
    for f in range(folds):
        coef = None if coefs is None else coefs[f]
        if coef is None or not np.isfinite(coef).all():
            keep = np.arange(y.size) % folds != f
            coef = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        out.append(coef)
    return out


@njit(cache=True, nogil=True)
def _solve_in_place_nb(g: np.ndarray, b_: np.ndarray, coef: np.ndarray) -> bool:
    """Solve ``g @ coef = b_`` by Gaussian elimination with partial pivoting (``g`` and ``b_`` are overwritten); ``False`` when a pivot is zero."""
    k = g.shape[0]
    for c in range(k):
        piv = c
        for r in range(c + 1, k):
            if abs(g[r, c]) > abs(g[piv, c]):
                piv = r
        if g[piv, c] == 0.0:
            return False
        if piv != c:
            for q in range(k):
                tmp = g[c, q]
                g[c, q] = g[piv, q]
                g[piv, q] = tmp
            tmp = b_[c]
            b_[c] = b_[piv]
            b_[piv] = tmp
        for r in range(c + 1, k):
            m = g[r, c] / g[c, c]
            for q in range(c, k):
                g[r, q] -= m * g[c, q]
            b_[r] -= m * b_[c]
    for c in range(k - 1, -1, -1):
        acc = b_[c]
        for q in range(c + 1, k):
            acc -= g[c, q] * coef[q]
        coef[c] = acc / g[c, c]
    return True


@njit(cache=True, nogil=True)
def _fold_coefs_nb(design: np.ndarray, y: np.ndarray, folds: int, ridge: float) -> np.ndarray:
    """``(folds, k)`` least-squares coefficients without each fold by the Gram-total method of :func:`fold_coefficients`; a fold whose solve fails is a row of ``nan`` (the caller falls back)."""
    n, k = design.shape
    grams = np.zeros((folds, k, k))
    rhs = np.zeros((folds, k))
    for i in range(n):
        f = i % folds
        for a in range(k):
            da = design[i, a]
            rhs[f, a] += da * y[i]
            for b in range(a, k):
                grams[f, a, b] += da * design[i, b]
    out = np.empty((folds, k))
    for f in range(folds):
        g = np.zeros((k, k))
        b_ = np.zeros(k)
        for a in range(k):
            tot_r = 0.0
            for q in range(folds):
                tot_r += rhs[q, a]
            b_[a] = tot_r - rhs[f, a]
            for b in range(a, k):
                tot = 0.0
                for q in range(folds):
                    tot += grams[q, a, b]
                g[a, b] = tot - grams[f, a, b]
                g[b, a] = g[a, b]
        sc = np.empty(k)
        for a in range(k):
            sc[a] = np.sqrt(max(g[a, a], 1e-300))
        for a in range(k):
            for b in range(k):
                g[a, b] = g[a, b] / (sc[a] * sc[b])
            g[a, a] += ridge
            b_[a] = b_[a] / sc[a]
        coef = np.empty(k)
        if not _solve_in_place_nb(g, b_, coef):
            out[f, :] = np.nan
            continue
        for a in range(k):
            out[f, a] = coef[a] / sc[a]
    return out


@njit(cache=True, nogil=True)
def _fold_mae_nb(design: np.ndarray, y: np.ndarray, folds: int, ridge: float) -> np.ndarray:
    """Out-of-fold MAE per fold from :func:`_fold_coefs_nb`; ``nan`` for a fold without a solution."""
    n, k = design.shape
    coefs = _fold_coefs_nb(design, y, folds, ridge)
    out = np.empty(folds)
    for f in range(folds):
        acc_abs = 0.0
        cnt = 0
        for i in range(f, n, folds):
            pred = 0.0
            for a in range(k):
                pred += design[i, a] * coefs[f, a]
            acc_abs += abs(y[i] - pred)
            cnt += 1
        out[f] = acc_abs / cnt if cnt > 0 else np.nan
    return out


@njit(cache=True, nogil=True)
def _fold_sqerr_nb(design: np.ndarray, y: np.ndarray, folds: int, ridge: float) -> np.ndarray:
    """Pointwise out-of-fold squared errors (row ``i`` is predicted by the fit without fold ``i % folds``); all ``nan`` when any fold has no solution."""
    n, k = design.shape
    coefs = _fold_coefs_nb(design, y, folds, ridge)
    out = np.empty(n)
    for i in range(n):
        f = i % folds
        pred = 0.0
        for a in range(k):
            pred += design[i, a] * coefs[f, a]
        out[i] = (y[i] - pred) ** 2
    return out


def fold_mae(y: np.ndarray, design: np.ndarray, folds: int = OOF_FOLDS) -> np.ndarray:
    """Out-of-fold MAE of a least-squares fit on ``design``, one value per fold (the rows ``i`` with ``i % folds == k`` are the test fold ``k``)."""
    # Intentional float64: regression design and response of the fold-MAE kernel
    fast = _fold_mae_nb(np.ascontiguousarray(design, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64), int(folds), _GRAM_RIDGE)
    if np.isfinite(fast).all():
        return np.asarray(fast)
    out = np.empty(folds)
    for k, coef in enumerate(fold_coefficients(design, y, folds)):
        out[k] = float(np.abs(y[k::folds] - design[k::folds] @ coef).mean())
    return out


def identity_fold_mae_single(y: np.ndarray, others: "list[np.ndarray]", x: np.ndarray, folds: int = OOF_FOLDS) -> np.ndarray:
    """Out-of-fold MAE per fold of ``[1, others, x]``: the reference of :func:`oof_fold_gains`, the same for every form of one column."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    y = np.asarray(y, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the credit test
    base = stack_columns([np.ones(y.size), *[np.asarray(o, dtype=np.float64) for o in others]])
    # Intentional float64: regression sums of squares and p-values of the credit test
    return np.asarray(fold_mae(y, stack_columns([base, np.asarray(x, dtype=np.float64)]), folds))


def oof_fold_gains(y: np.ndarray, others: "list[np.ndarray]", x: np.ndarray, form: UnaryForm, folds: int = OOF_FOLDS, mae_id: "np.ndarray | None" = None) -> np.ndarray:
    """Out-of-fold relative MAE reduction of ``[1, others, f(x)]`` against ``[1, others, x]``, one value per fold.

    The added-variable score keeps the column in the design and so cannot see what a REPLACEMENT loses: ``cbrt`` of a column that is a sine on [-1, 1] explains some of the leftover curvature and throws the
    linear signal away (held-out MAE worse by 8 percent), ``sin`` keeps both. A form with no gain here is not a candidate."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    y = np.asarray(y, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the credit test
    base = stack_columns([np.ones(y.size), *[np.asarray(o, dtype=np.float64) for o in others]])
    if mae_id is None:  # the caller passes :func:`identity_fold_mae_single` when it scores several forms of the column
        # Intentional float64: regression sums of squares and p-values of the credit test
        mae_id = fold_mae(y, stack_columns([base, np.asarray(x, dtype=np.float64)]), folds)
    return np.asarray((mae_id - fold_mae(y, stack_columns([base, apply_form(form, x)]), folds)) / np.maximum(mae_id, 1e-300))


def oof_squared_errors(y: np.ndarray, others: "list[np.ndarray]", x: np.ndarray, form: UnaryForm, folds: int = OOF_FOLDS) -> np.ndarray:
    """Pointwise out-of-fold squared errors (one per row) of the replacement model ``[1, others, f(x)]``: the input of the paired test that tells forms apart by how well they PREDICT."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    y = np.asarray(y, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the credit test
    design = stack_columns([np.ones(y.size), *[np.asarray(o, dtype=np.float64) for o in others], apply_form(form, x)])
    fast = _fold_sqerr_nb(np.ascontiguousarray(design), y, int(folds), _GRAM_RIDGE)
    if np.isfinite(fast).all():
        return np.asarray(fast)
    err = np.empty(y.size)
    for k, coef in enumerate(fold_coefficients(design, y, folds)):
        err[k::folds] = (y[k::folds] - design[k::folds] @ coef) ** 2
    return err


def _split(n: int, rng: np.random.Generator) -> "tuple[np.ndarray, np.ndarray]":
    """Random halves of the rows: discovery and replication."""
    order = rng.permutation(n)
    half = n // 2
    return np.sort(order[:half]), np.sort(order[half:])


def credit_columns(
    X: np.ndarray,
    y: np.ndarray,
    *,
    candidates: "tuple[str, ...]" = CANDIDATES,
    alpha: float = ALPHA,
    seed: int = 0,
    passes: int = 2,
    controls: "np.ndarray | None" = None,
    ties: bool = True,
) -> "list[ColumnVerdict]":
    """One verdict per column of ``X`` (the columns already selected, in the order of their rank): which unary form, if any, a linear model should use instead of the identity.

    Columns are tested one at a time against the others, which enter the design in their current form (a column credited in the first pass enters the second pass transformed, so a transform that explains
    what a partner also explains is not credited twice). ``passes`` is the number of such sweeps; the decision of the last one stands. ``y`` is a continuous target (a binary class code works).

    ``controls`` (rows x k, optional): columns the output already holds (the engineered survivors of the fit). They enter the design of every test as fixed partners, so a form is credited only for what the
    output does not carry yet: a raw column the fused compound subsumes earns no form (it used to, and the credited forms then stood beside the compound as fragments).
    """
    # Intentional float64: regression sums of squares and p-values of the credit test
    X = np.asarray(X, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the credit test
    y = np.asarray(y, dtype=np.float64)
    n, m = X.shape
    rng = np.random.default_rng(seed)
    if n > MAX_ROWS:
        keep = np.sort(rng.choice(n, MAX_ROWS, replace=False))
        X, y = X[keep], y[keep]
        n = MAX_ROWS
        if controls is not None:
            controls = controls[keep]
    none = ColumnVerdict(None, 0.0, 1.0, False, 0.0, 0.0, 0.0)
    if n < 400 or m == 0 or not np.isfinite(y).all() or float(y.std()) <= 0.0:
        return [none] * m
    disc, held = _split(n, rng)
    verdicts = [none] * m
    current = [X[:, j].copy() for j in range(m)]
    finite = [bool(np.isfinite(X[:, j]).all()) for j in range(m)]
    fixed = [] if controls is None else [controls[:, k] for k in range(controls.shape[1]) if np.isfinite(controls[:, k]).all() and float(controls[:, k].std()) > 0.0]
    for _ in range(max(1, passes)):
        for j in range(m):
            raw = X[:, j]
            if not finite[j]:
                continue
            forms = candidate_forms(raw[disc], candidates)
            if not forms:
                continue
            # a column with a non-finite value takes no part in the design of the others either
            others_disc = [current[k][disc] for k in range(m) if k != j and finite[k]] + [c[disc] for c in fixed]
            best, gain, p_raw, s_id, s_best, _, tied_names = _test_column(raw[disc], y[disc], others_disc, forms, alpha / m, rng)
            p_family = min(1.0, p_raw * m)
            if p_family > alpha or gain <= 0.0:
                current[j], verdicts[j] = raw.copy(), none
                continue
            best_form = forms[best]
            others_held = [current[k][held] for k in range(m) if k != j and finite[k]] + [c[held] for c in fixed]
            _, gain_h, p_h, _, _, _, _ = _test_column(raw[held], y[held], others_held, [best_form], alpha, rng)
            effect = heldout_mae_gain(y[disc], others_disc, raw[disc], y[held], others_held, raw[held], best_form)
            replicated = p_h <= alpha and gain_h > 0.0 and effect > 0.0
            if not replicated:
                current[j], verdicts[j] = raw.copy(), none
                continue
            nats = 0.5 * float(np.log((1.0 - min(s_id, 0.999999)) / (1.0 - min(s_best, 0.999999))))
            verdicts[j] = ColumnVerdict(best_form, nats, p_family, True, effect, s_id, s_best, tied_names if ties else ())
            current[j] = apply_form(best_form, raw)
    return verdicts
