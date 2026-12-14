"""Credit of a unary form for a column whose effect on the target runs through PRODUCTS with other columns (``y = u1(x1) * u2(x2)``, ``y = sum_{i<j} u_i(x_i) u_j(x_j)``).

The added-variable test of ``_unary_credit_stats`` asks whether ``f(x_i)`` explains what the identity leaves of ``y`` linearly. When the column acts only through a product its linear effect is zero (``sin(x1) * log(x2)``
has no main effect in either factor), so that test is blind. Conditional on the partner ``x_j`` the target is linear in ``u_i(x_i)`` with a coefficient that is a function of ``x_j``; the test here lets the
coefficient be flexible: the candidate block is ``[f(x_i), f(x_i) * h_1(x_j), ..., f(x_i) * h_K(x_j)]`` with ``h_k`` the rank-hat basis of the partner (any smooth shape of ``x_j``), the null design holds the same
block of the IDENTITY, so a form is scored by what it explains of the leftover beyond the identity (a multi-degree-of-freedom added-variable statistic, ``||Q_f' r||^2 / ||r||^2``). The maximum over the candidate
forms and over the partners is calibrated by one sign-flip null of the residuals (a wild bootstrap: heteroscedastic residuals keep their variance), adaptive and replicated on a held-out half exactly like the single-column test; among forms the null spread cannot tell
apart the simplest closed form is named, and a form must also win as a REPLACEMENT out of fold (the same filter as the single-column test).

Where the columns come from is the caller's business (``_fe_unary_credit``): the operands of the accepted pair features, whose partners are the other operands. The pass is purely additive.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._fe_credit_parsimony import rank_hats
from ._unary_credit_folds_gpu import folds_device_chosen
from ._unary_credit_stats import (
    ALPHA,
    CANDIDATES,
    MAX_ROWS,
    OOF_FOLDS,
    ColumnVerdict,
    UnaryForm,
    _orthonormal_design,
    _split,
    adaptive_max_pvalue,
    apply_form,
    candidate_forms,
    gate_mask,
    fold_coefficients,
    fold_mae,
    indistinguishable,
    simplest_tied,
)
from ._unary_credit_stats_ktc import robust_scaled_auto as robust_scaled

#: Hats of the partner's rank (the coefficient of the column is any smooth function of the partner on this many knots).
HATS = 8
#: The partners of one column (the first ones of the list the caller passes).
MAX_PARTNERS = 12
#: The interaction tests run at this share of the family-wise level (they come on top of the single-column tests).
LEVEL_SHARE = 0.5


def partner_basis(raw: np.ndarray, current: np.ndarray, credited: bool = False) -> np.ndarray:
    """``(n, 1 + HATS)`` basis of a partner: its current (credited) form, robustly standardised, and the rank hats of the raw column (any smooth shape of it); the form alone (``(n, 1)``) once the partner is credited.

    The hats cover a partner nobody has credited yet; the standardised form is the exact coefficient once the partner's own form is found (a long-tailed form is not a piecewise-linear function of rank), and then it is
    the only degree of freedom the test needs: nine degrees of freedom less, the power of a faint product in a heavy-tailed column is much higher."""
    z = robust_scaled(current)
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    return z[:, None] if credited else stack_columns([z, rank_hats(np.asarray(raw, dtype=np.float64), HATS)])


def design_threads(items: int) -> int:
    """Threads for the independent per-partner designs: ``MLFRAME_CREDIT_THREADS`` (0 or 1 = serial) when set, else half the cores, never more than ``items``."""
    raw = os.environ.get("MLFRAME_CREDIT_THREADS", "").strip()
    want = int(raw) if raw.isdigit() else max(1, (os.cpu_count() or 1) // 2)
    return max(1, min(want, int(items)))


def _build_designs(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", bases: "list[np.ndarray]", forms: "list[UnaryForm]") -> "list[_PartnerDesign]":
    """The null designs of every partner, built on threads when there are several (they share no state, the work is BLAS and eigen decompositions that release the interpreter lock)."""
    workers = design_threads(len(bases))
    if workers <= 1 or len(bases) < 3:
        return [_PartnerDesign(x, y, mains, basis, forms) for basis in bases]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda basis: _PartnerDesign(x, y, mains, basis, forms), bases))


#: Forms kept per column by the cheap screen below (0 or less keeps every form), and the rows the screen reads.
SHORTLIST_FORMS = 6
SCREEN_ROWS = 2_000


def shortlist_forms(x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", bases: "list[np.ndarray]", forms: "list[UnaryForm]") -> "list[UnaryForm]":
    """The ``SHORTLIST_FORMS`` forms whose blocks explain most of the leftover of ``y`` on a strided subsample of ``SCREEN_ROWS`` rows (best over the partners), in the order of ``forms``.

    The discovery test builds one orthonormal block per form and partner on every row; this reads about a fifth of the rows for all of them and the full test then runs on the few that lead. The screen only narrows the
    candidates of the discovery half: the form that comes out is still tested on the held-out half alone, so a form lost here costs power and never validity. ``MLFRAME_CREDIT_SHORTLIST`` sets the count (0 = off).
    """
    raw = os.environ.get("MLFRAME_CREDIT_SHORTLIST", "").strip()
    keep_n = int(raw) if raw.isdigit() else SHORTLIST_FORMS
    n = x.shape[0]
    if keep_n <= 0 or len(forms) <= keep_n or n < 2 * SCREEN_ROWS or not bases:
        return forms
    step = n // SCREEN_ROWS
    sub = slice(None, None, step)
    designs = _build_designs(x[sub], y[sub], [m[sub] for m in mains], [b[sub] for b in bases], forms)
    score = np.array([d.scores(d.residual[:, None])[:, 0] for d in designs]).max(axis=0)
    lead = set(int(i) for i in np.argsort(-score, kind="stable")[:keep_n])
    return [f for i, f in enumerate(forms) if i in lead]


def _block(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``[v, v * b_1, ..., v * b_K]``: the column and its product with every function of the partner."""
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    values = np.asarray(values, dtype=np.float64)
    return stack_columns([values, values[:, None] * basis])


class _PartnerDesign:
    """The null design of one partner (intercept, the other columns, the partner's basis as a main effect, the identity block of the column), the residual of ``y`` on it and the orthonormal candidate blocks of every form partialled on it. Built from the column ``x``, the target ``y``, the other columns ``mains``, the partner's ``basis`` and the candidate ``forms``."""

    def __init__(self, x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray, forms: "list[UnaryForm]") -> None:
        from ._unary_credit_design_gpu import design_arrays_dispatch

        self.q0, self.residual, self.blocks = design_arrays_dispatch(x, y, mains, basis, forms)

    def scores(self, residuals: np.ndarray) -> np.ndarray:
        """Share of every residual vector (columns) that each form's block explains: (forms, vectors)."""
        norms = np.maximum(np.einsum("ij,ij->j", residuals, residuals), 1e-300)
        if self.blocks and hasattr(self.blocks[0], "__cuda_array_interface__"):  # a device-built design: the products run where the blocks are, only the (forms, vectors) shares come back
            import cupy as cp

            if self.blocks[0].dtype == cp.float32:
                # the stacked blocks of the null scorer: one product for every form and one segment sum, where the loop below made three small launches a form (2448 allocations of the 10000 x 5 fit)
                from ._unary_credit_null_gpu import _state

                _q0, q_all, seg, _residual, n_forms = _state(self)
                if q_all.shape[1] == 0:
                    return np.zeros((n_forms, residuals.shape[1]))
                t = q_all.T @ cp.asarray(residuals, dtype=cp.float32)
                # Intentional float64: the shares are compared with the float64 null quantiles
                return np.asarray(cp.asnumpy(seg.T @ (t * t)).astype(np.float64) / norms)
            r = cp.asarray(residuals, dtype=self.blocks[0].dtype)
            # Intentional float64: the shares are compared with the float64 null quantiles
            sums = cp.asnumpy(cp.stack([((q.T @ r) ** 2).sum(axis=0) for q in self.blocks])).astype(np.float64)
            return np.asarray(sums / norms)
        return np.array([((q.T @ residuals) ** 2).sum(axis=0) / norms for q in self.blocks])

    def null_scores(self, signs: np.ndarray) -> np.ndarray:
        """Scores of the residual under the random sign vectors in the columns of ``signs`` (every residual keeps its magnitude: the null variance is the heteroscedastic one), re-projected on the complement of the design."""
        from ._unary_credit_null_gpu import null_scores_dispatch

        return null_scores_dispatch(self, signs)


def _interaction_base(y: np.ndarray, mains: "list[np.ndarray]", basis: np.ndarray) -> np.ndarray:
    """The design ``[1, mains, basis]`` shared by the identity block and every form's block."""
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    return stack_columns([np.ones(y.size), *[np.asarray(m, dtype=np.float64) for m in mains], basis])


def identity_fold_mae(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Out-of-fold MAE per fold of ``[1, mains, basis, x block]``: the reference every form's gain is measured against, the same for all forms of one column and partner."""
    return fold_mae(y, stack_columns([_interaction_base(y, mains, basis), _block(x, basis)]))


def oof_fold_gains_interaction(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, basis: np.ndarray, form: UnaryForm, mae_id: "np.ndarray | None" = None) -> np.ndarray:
    """Out-of-fold relative MAE reduction per fold of ``[1, mains, basis, f(x) block]`` against ``[1, mains, basis, x block]``: a form that only explains part of the leftover and throws the identity's effect away is no candidate.

    ``mae_id`` is the identity block's :func:`identity_fold_mae` when the caller has it (it is the same for every form of the column and the partner), else it is computed here.
    """
    if mae_id is None:
        mae_id = identity_fold_mae(y, mains, x, basis)
    return np.asarray((mae_id - fold_mae(y, stack_columns([_interaction_base(y, mains, basis), _block(apply_form(form, x), basis)]))) / np.maximum(mae_id, 1e-300))


def oof_replacement_gain_interaction(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, basis: np.ndarray, form: UnaryForm, mae_id: "np.ndarray | None" = None) -> float:
    """Mean over the folds of :func:`oof_fold_gains_interaction`."""
    return float(oof_fold_gains_interaction(y, mains, x, basis, form, mae_id).mean())


def oof_squared_errors_interaction(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, basis: np.ndarray, form: UnaryForm, folds: int = OOF_FOLDS) -> np.ndarray:
    """Pointwise out-of-fold squared errors of ``[1, mains, basis, f(x) block]``."""
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    design = stack_columns([np.ones(y.size), *[np.asarray(m, dtype=np.float64) for m in mains], basis, _block(apply_form(form, x), basis)])
    err = np.empty(y.size)
    for k, coef in enumerate(fold_coefficients(design, y, folds)):
        err[k::folds] = (y[k::folds] - design[k::folds] @ coef) ** 2
    return err


def _fold_gains_device(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, bases: "list[np.ndarray]", forms: "list[UnaryForm]", partner_of: "list[int]") -> np.ndarray:
    """``oof_fold_gains_interaction`` of every form, in ONE batched device solve: each design carries its own base (its partner's) and its own block, the identity reference of every partner is one more design of the same batch. A form whose device solve is not finite is recomputed by the host function."""
    from ._unary_credit_folds_gpu import fold_fits_dev

    parts = list(dict.fromkeys(partner_of))
    slot = {j: k for k, j in enumerate(parts)}
    bases_b = [_interaction_base(y, mains, bases[j]) for j in parts] + [_interaction_base(y, mains, bases[partner_of[i]]) for i in range(len(forms))]
    blocks_b = [_block(x, bases[j]) for j in parts] + [_block(apply_form(f, x), bases[partner_of[i]]) for i, f in enumerate(forms)]
    mae, _sq, ok = fold_fits_dev(y, np.stack(bases_b), np.stack(blocks_b))
    mae, ok = np.asarray(mae.get()), np.asarray(ok.get())
    ident = mae[[slot[j] for j in partner_of]]
    gains = (ident - mae[len(parts) :]) / np.maximum(ident, 1e-300)
    usable_device = ok[len(parts) :] & ok[[slot[j] for j in partner_of]]
    for i in np.flatnonzero(~usable_device):
        gains[i] = oof_fold_gains_interaction(y, mains, x, bases[partner_of[i]], forms[i], identity_fold_mae(y, mains, x, bases[partner_of[i]]))
    return np.asarray(gains, dtype=np.float64)  # Intentional float64: credit gains are compared with float64 p-values and null quantiles


def _errors_device(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, basis: np.ndarray, forms: "list[UnaryForm]", usable: np.ndarray) -> np.ndarray:
    """``(forms, rows)`` pointwise out-of-fold squared errors on ``basis`` for the usable forms (``inf`` elsewhere), the forms solved together on the device."""
    import cupy as cp

    from ._unary_credit_folds_gpu import fold_fits_dev

    base = _interaction_base(y, mains, basis)
    blocks = np.stack([_block(apply_form(f, x), basis) for f in forms])
    _m, sq, ok = fold_fits_dev(y, base, blocks)
    sq, ok = cp.asnumpy(sq), cp.asnumpy(ok)
    out = np.full((y.size, len(forms)), np.inf)
    for i, f in enumerate(forms):
        if not usable[i]:
            continue
        out[:, i] = sq[i] if ok[i] else oof_squared_errors_interaction(y, mains, x, basis, f)
    return out


def _observed_shares(designs: "list[_PartnerDesign]") -> np.ndarray:
    """``(partners, forms)`` observed shares of every design's own residual, one host copy for all of them when every design is on the card (each design's ``scores`` read back separately before)."""
    if designs and all(d.blocks and hasattr(d.blocks[0], "__cuda_array_interface__") and d.blocks[0].dtype == np.float32 for d in designs):
        import cupy as cp

        from ._unary_credit_null_gpu import _state

        # every design's columns and residual at once: one GEMM of all columns against all residuals (the diagonal blocks are the projections
        # of each design on its own residual), and one segment sum over the (design, form) pairs
        states = [_state(d) for d in designs]
        n_designs = len(designs)
        n_forms = int(states[0][2].shape[1])
        colform: list = []
        owner: list = []
        for i, d in enumerate(designs):
            for f, q in enumerate(d.blocks):
                w = int(q.shape[1])
                colform.extend([i * n_forms + f] * w)
                owner.extend([i] * w)
        n_cols = len(colform)
        if n_cols == 0:
            # Intentional float64: statistic kept in double precision for the selection comparison
            return np.zeros((n_designs, n_forms), dtype=np.float64)
        q_cat = cp.concatenate([cp.asarray(s[1]) for s in states], axis=1)  # (n, columns of all designs)
        resid = cp.stack([cp.asarray(s[3]).reshape(-1) for s in states], axis=1)  # (n, designs)
        # Intentional float64: statistic kept in double precision for the selection comparison
        norm = cp.maximum(cp.einsum("ij,ij->j", resid, resid).astype(cp.float64), 1e-300)
        cols = cp.arange(n_cols)
        t = (q_cat.T @ resid)[cols, cp.asarray(np.asarray(owner, dtype=np.int64))]
        seg = cp.zeros((n_cols, n_designs * n_forms), dtype=cp.float32)
        seg[cols, cp.asarray(np.asarray(colform, dtype=np.int64))] = 1.0
        # Intentional float64: statistic kept in double precision for the selection comparison
        sums = (((t * t) @ seg).astype(cp.float64)).reshape(n_designs, n_forms)
        # Intentional float64: the shares are compared with the float64 observed shares and null quantiles
        return np.asarray(cp.asnumpy(sums / norm[:, None]), dtype=np.float64)
    return np.array([d.scores(d.residual[:, None])[:, 0] for d in designs])


def _test_column(
    x: np.ndarray, y: np.ndarray, mains: "list[np.ndarray]", bases: "list[np.ndarray]", forms: "list[UnaryForm]", level: float, rng: np.random.Generator
) -> "tuple[int, float, float, int]":
    """``(best form index, explained share of the leftover, p, best partner index)`` of one column: the maximum over forms and partners, decided at ``level`` with as few permutation draws as needed."""
    n = x.shape[0]
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    x = np.asarray(x, dtype=np.float64)
    designs = _build_designs(x, y, mains, bases, forms)
    observed = _observed_shares(designs)  # (partners, forms)
    per_form = observed.max(axis=0)
    gate = gate_mask(forms)

    gate_cache: dict = {}  # the device copy of the gated form indices, uploaded once for this column

    def draw_maxima(k: int) -> np.ndarray:
        """``k`` null values of the maximum over forms and partners."""
        from ._unary_credit_null_gpu import device_signs, null_max_over_designs

        if all(d.blocks and hasattr(d.blocks[0], "__cuda_array_interface__") for d in designs):
            # one route per draw: the signs drawn on the card (selection-equivalent: the same distribution as the host draw) and the maxima taken there; a device refusal falls to the per-design route
            # below with the host draw, never through a second device attempt on the same draw
            on_device = null_max_over_designs(designs, device_signs(k, n, int(rng.integers(0, 2**31 - 1))), gate, gate_cache)
            if on_device is not None:
                return on_device
            signs = rng.choice([-1.0, 1.0], size=(n, k))
        else:
            signs = rng.choice([-1.0, 1.0], size=(n, k))
        if all(d.blocks and hasattr(d.blocks[0], "__cuda_array_interface__") for d in designs):
            # the host draw on device designs: the signs go up once (the card keeps the last upload) and the maxima come back in ONE copy, not one copy per design
            on_device = null_max_over_designs(designs, signs, gate, gate_cache)
            if on_device is not None:
                return on_device
        null = np.array([d.null_scores(signs) for d in designs])  # (partners, forms, k)
        return np.asarray(null[:, gate].max(axis=(0, 1)))

    p = adaptive_max_pvalue(float(observed[:, gate].max()), draw_maxima, level)
    if p > level:
        best = int(np.argmax(per_form))
        return best, float(per_form[best]), p, int(np.argmax(observed[:, best]))
    partner_of = [int(np.argmax(observed[:, f])) for f in range(len(forms))]
    on_device = folds_device_chosen(n * len(forms))  # KTC: the batched device fold fits, or the host loops below (the reference, kept)
    if on_device:
        fold_gains = _fold_gains_device(y, mains, x, bases, forms, partner_of)
    else:
        reference = {j: identity_fold_mae(y, mains, x, bases[j]) for j in dict.fromkeys(partner_of)}  # the identity block's errors, once per partner
        fold_gains = np.array([oof_fold_gains_interaction(y, mains, x, bases[partner_of[f]], forms[f], reference[partner_of[f]]) for f in range(len(forms))])
    usable = fold_gains.mean(axis=1) > 0.0
    if not usable.any():
        best = int(np.argmax(per_form))
        return best, float(per_form[best]), 1.0, int(np.argmax(observed[:, best]))
    masked = np.where(usable, per_form, -np.inf)
    which = int(np.argmax(observed[:, int(np.argmax(masked))]))
    if on_device:
        errors = _errors_device(y, mains, x, bases[which], forms, usable)
    else:
        errors = stack_columns([oof_squared_errors_interaction(y, mains, x, bases[which], f) if usable[i] else np.full(y.size, np.inf) for i, f in enumerate(forms)])
    top = int(np.argmin(np.where(usable, errors.mean(axis=0), np.inf)))
    best = simplest_tied(np.where(indistinguishable(errors, top, usable), per_form, -np.inf), [f.name for f in forms], float(per_form.max()))
    return best, float(per_form[best]), p, int(np.argmax(observed[:, best]))


def tied_form_names_interaction(y: np.ndarray, mains: "list[np.ndarray]", x: np.ndarray, basis: np.ndarray, forms: "list[UnaryForm]", chosen: int) -> "tuple[str, ...]":
    """Names of the forms (other than the chosen one's) the out-of-fold errors of the block models cannot tell from the best predicting form."""
    mae_id = identity_fold_mae(y, mains, x, basis)
    usable = np.array([oof_replacement_gain_interaction(y, mains, x, basis, f, mae_id) > 0.0 for f in forms])
    if not usable.any():
        return ()
    errors = stack_columns([oof_squared_errors_interaction(y, mains, x, basis, f) if usable[i] else np.full(y.size, np.inf) for i, f in enumerate(forms)])
    top = int(np.argmin(np.where(usable, errors.mean(axis=0), np.inf)))
    return tuple(sorted({forms[i].name for i in np.flatnonzero(indistinguishable(errors, top, usable))} - {forms[chosen].name}))


def heldout_mae_gain_interaction(
    y_fit: np.ndarray,
    mains_fit: "list[np.ndarray]",
    x_fit: np.ndarray,
    basis_fit: np.ndarray,
    y_test: np.ndarray,
    mains_test: "list[np.ndarray]",
    x_test: np.ndarray,
    basis_test: np.ndarray,
    form: UnaryForm,
) -> float:
    """Relative reduction of the MAE on the test rows of the model with the form's block against the one with the identity's block, both fitted on the fit rows."""

    def mae(v_fit: np.ndarray, v_test: np.ndarray) -> float:
        """MAE of the model with the block of ``v`` on the test rows."""
        # Intentional float64: regression sums of squares and p-values of the interaction credit test
        design_fit = stack_columns([np.ones(y_fit.size), *[np.asarray(m, dtype=np.float64) for m in mains_fit], basis_fit, _block(v_fit, basis_fit)])
        # Intentional float64: regression sums of squares and p-values of the interaction credit test
        design_test = stack_columns([np.ones(y_test.size), *[np.asarray(m, dtype=np.float64) for m in mains_test], basis_test, _block(v_test, basis_test)])
        coef = np.linalg.lstsq(design_fit, y_fit, rcond=None)[0]
        return float(np.abs(y_test - design_test @ coef).mean())

    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    mae_id = mae(np.asarray(x_fit, dtype=np.float64), np.asarray(x_test, dtype=np.float64))
    return (mae_id - mae(apply_form(form, x_fit), apply_form(form, x_test))) / max(mae_id, 1e-300)


def credit_interactions(
    X: np.ndarray,
    y: np.ndarray,
    *,
    start: "list[UnaryForm | None] | None" = None,
    skip: "tuple[int, ...]" = (),
    candidates: "tuple[str, ...]" = CANDIDATES,
    alpha: float = ALPHA,
    seed: int = 0,
    passes: int = 2,
    ties: bool = True,
) -> "tuple[list[ColumnVerdict], list[int | None]]":
    """``(verdicts, partners)`` of the columns of ``X``: the unary form each column's PRODUCT effect with the other columns calls for, and the index of the partner it showed in.

    ``start`` holds the forms already credited to a column by the single-column test (they enter as the partners' current forms); ``skip`` lists the columns not to test. A column is tested against at most
    ``MAX_PARTNERS`` others, in the order of ``X`` (the caller puts the likeliest partners first). The decision of the last pass stands; the family-wise level is ``LEVEL_SHARE * alpha`` over the columns tested.
    """
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    X = np.asarray(X, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    y = np.asarray(y, dtype=np.float64)
    n, m = X.shape
    rng = np.random.default_rng(seed)
    if n > MAX_ROWS:
        keep = np.sort(rng.choice(n, MAX_ROWS, replace=False))
        X, y = X[keep], y[keep]
        n = MAX_ROWS
    none = ColumnVerdict(None, 0.0, 1.0, False, 0.0, 0.0, 0.0)
    verdicts = [none] * m
    partner_of: "list[int | None]" = [None] * m
    if n < 400 or m < 2 or not np.isfinite(y).all() or float(y.std()) <= 0.0:
        return verdicts, partner_of
    disc, held = _split(n, rng)

    def initial(j: int) -> np.ndarray:
        """The column ``j`` as the single-column test left it: its credited form, or the raw column."""
        form = None if start is None else start[j]
        return X[:, j].copy() if form is None else np.asarray(apply_form(form, X[:, j]))

    current = [initial(j) for j in range(m)]
    tested = [j for j in range(m) if j not in skip and np.isfinite(X[:, j]).all()]
    level = LEVEL_SHARE * alpha / max(len(tested), 1)
    for _ in range(max(1, passes)):
        for j in tested:
            raw = X[:, j]
            forms = candidate_forms(raw[disc], candidates)
            partners = [k for k in range(m) if k != j][:MAX_PARTNERS]
            if not forms or not partners:
                continue
            # the products of the pairs already credited sit in the null design: the leftover of ``y`` would otherwise hold their (large) signal, whose variance depends on the partners and makes the permutation null liberal
            nuisance = [current[i] * current[k] for i, k in enumerate(partner_of) if k is not None and i != j and k != j]
            mains_disc = [current[k][disc] for k in range(m) if k != j] + [c[disc] for c in nuisance]
            bases_disc = [partner_basis(X[disc, k], current[k][disc]) for k in partners]
            forms = shortlist_forms(raw[disc], y[disc], mains_disc, bases_disc, forms)
            best, share, p_raw, which = _test_column(raw[disc], y[disc], mains_disc, bases_disc, forms, level, rng)
            p_family = min(1.0, p_raw * len(tested))
            if p_family > LEVEL_SHARE * alpha or share <= 0.0:
                current[j] = initial(j)
                verdicts[j], partner_of[j] = none, None
                continue
            form = forms[best]
            mains_held = [current[k][held] for k in range(m) if k != j] + [c[held] for c in nuisance]
            bases_held = [partner_basis(X[held, k], current[k][held]) for k in partners]
            _, share_h, p_h, _ = _test_column(raw[held], y[held], mains_held, bases_held, [form], alpha, rng)
            effect = heldout_mae_gain_interaction(y[disc], mains_disc, raw[disc], bases_disc[which], y[held], mains_held, raw[held], bases_held[which], form)
            if not (p_h <= alpha and share_h > 0.0 and effect > 0.0):
                current[j] = initial(j)
                verdicts[j], partner_of[j] = none, None
                continue
            nats = -0.5 * float(np.log(max(1.0 - min(share, 0.999999), 1e-12)))
            verdicts[j] = ColumnVerdict(form, nats, p_family, True, effect, 0.0, share, tied_form_names_interaction(y[disc], mains_disc, raw[disc], bases_disc[which], forms, best) if ties else ())
            partner_of[j] = partners[which]
            current[j] = apply_form(form, raw)
    return verdicts, partner_of


def _product_stat(x: np.ndarray, y: np.ndarray, design: np.ndarray, rng: np.random.Generator, level: "float | None") -> "tuple[float, float]":
    """``(share of the leftover the product column explains, p)``: the added-variable test of one column ``x`` on the intercept-and-``design`` model, against the sign-flip null decided at ``level`` (``None``: the share only, p is 1)."""
    n = y.shape[0]
    q = _orthonormal_design([c for c in design.T], n)
    r = y - q @ (q.T @ y)
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    c = np.asarray(x, dtype=np.float64) - np.asarray(x, dtype=np.float64).mean()
    c = c - q @ (q.T @ c)
    norm = float(c @ c)
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    if norm <= 1e-10 * max(float(np.asarray(x, dtype=np.float64).var() * n), 1e-300):
        return 0.0, 1.0
    c = c / np.sqrt(norm)
    r_norm = max(float(r @ r), 1e-300)
    observed = float((c @ r) ** 2 / r_norm)
    if level is None:
        return observed, 1.0

    def draw_maxima(k: int) -> np.ndarray:
        """``k`` null values of the share (the residual keeps its magnitudes, random signs)."""
        draws = r[:, None] * rng.choice([-1.0, 1.0], size=(n, k))
        return np.asarray((c @ draws) ** 2 / np.maximum(np.einsum("ij,ij->j", draws, draws), 1e-300))

    return observed, adaptive_max_pvalue(observed, draw_maxima, level)


def select_products(X: np.ndarray, y: np.ndarray, forms: "list[UnaryForm | None]", pairs: "list[tuple[int, int]]", *, alpha: float = ALPHA, seed: int = 0) -> "list[tuple[int, int]]":
    """The pairs ``(i, j)`` of columns whose product ``f_i(x_i) * f_j(x_j)`` (the credited forms, the identity where ``None``) the target needs beyond the columns in their credited forms and the products accepted before.

    Forward selection on a discovery half: the best remaining product is tested (added variable, sign-flip null, Bonferroni over the pairs) and accepted only if it replicates on the held-out half (own test at ``alpha``
    and a lower held-out MAE of the least-squares fit); the first rejection ends the search. A product of two columns that only act additively is not accepted, however well each form fits.
    """
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    X = np.asarray(X, dtype=np.float64)
    # Intentional float64: regression sums of squares and p-values of the interaction credit test
    y = np.asarray(y, dtype=np.float64)
    n, m = X.shape
    rng = np.random.default_rng(seed)
    if n > MAX_ROWS:
        keep = np.sort(rng.choice(n, MAX_ROWS, replace=False))
        X, y = X[keep], y[keep]
        n = MAX_ROWS
    if n < 400 or not pairs or not np.isfinite(y).all() or float(y.std()) <= 0.0:
        return []
    z = stack_columns([X[:, k] if f is None else apply_form(f, X[:, k]) for k in range(m) for f in [forms[k]]])
    disc, held = _split(n, rng)
    level = alpha / len(pairs)
    accepted: "list[tuple[int, int]]" = []
    remaining = list(pairs)
    while remaining:
        design_disc = stack_columns([z[disc]] + [z[disc, i] * z[disc, j] for i, j in accepted]) if accepted else z[disc]
        stats = [_product_stat(z[disc, i] * z[disc, j], y[disc], design_disc, rng, None)[0] for i, j in remaining]
        i, j = remaining[int(np.argmax(stats))]
        share, p = _product_stat(z[disc, i] * z[disc, j], y[disc], design_disc, rng, level)
        if p > level or share <= 0.0:
            break
        design_held = stack_columns([z[held]] + [z[held, a] * z[held, b] for a, b in accepted]) if accepted else z[held]
        share_h, p_h = _product_stat(z[held, i] * z[held, j], y[held], design_held, rng, alpha)
        base = stack_columns([np.ones(disc.size), design_disc])
        extended = stack_columns([base, z[disc, i] * z[disc, j]])
        coef0 = np.linalg.lstsq(base, y[disc], rcond=None)[0]
        coef1 = np.linalg.lstsq(extended, y[disc], rcond=None)[0]
        base_h = stack_columns([np.ones(held.size), design_held])
        mae0 = float(np.abs(y[held] - base_h @ coef0).mean())
        mae1 = float(np.abs(y[held] - stack_columns([base_h, z[held, i] * z[held, j]]) @ coef1).mean())
        if not (p_h <= alpha and share_h > 0.0 and mae1 < mae0):
            break
        accepted.append((i, j))
        remaining.remove((i, j))
    return accepted


def merge_product_components(
    X: np.ndarray, y: np.ndarray, forms: "list[UnaryForm | None]", accepted: "list[tuple[int, int]]", *, seed: int = 0
) -> "list[tuple[int, ...]]":
    """The accepted products as factor tuples: the pairs of a connected group of three or more columns become ONE product of all of them when that fits the held-out half better.

    ``select_products`` accepts pairs, so ``y = sq0(a) * recip(b) * log(c) * sin(d)`` came out as the star ``sin(d)`` times each of the others, three columns a linear head cannot multiply back
    together (held-out Ridge R^2 0.955 against 0.995 for the true product). For each connected group of the accepted pairs, the least-squares fit on the discovery half with the group's pair products is
    compared on the replication half (MAE) with the fit that has the product of every column of the group instead; the full product replaces the pairs only when its held-out MAE is lower. The other
    accepted pairs stay in both designs."""
    if len(accepted) < 2:
        return [tuple(pq) for pq in accepted]
    parent = {k: k for pq in accepted for k in pq}

    def root(k: int) -> int:
        """Union-find root of column ``k``."""
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, j in accepted:
        parent[root(i)] = root(j)
    groups: "dict[int, list[int]]" = {}
    for k in parent:
        groups.setdefault(root(k), []).append(k)
    big = [sorted(g) for g in groups.values() if len(g) >= 3]
    if not big:
        return [tuple(pq) for pq in accepted]
    # Intentional float64: regression sums of squares of the interaction credit test
    X = np.asarray(X, dtype=np.float64)
    # Intentional float64: regression sums of squares of the interaction credit test
    y = np.asarray(y, dtype=np.float64)
    n, m = X.shape
    rng = np.random.default_rng(seed)
    if n > MAX_ROWS:
        keep = np.sort(rng.choice(n, MAX_ROWS, replace=False))
        X, y = X[keep], y[keep]
        n = MAX_ROWS
    z = stack_columns([X[:, k] if f is None else apply_form(f, X[:, k]) for k in range(m) for f in [forms[k]]])
    if not np.isfinite(z).all():
        return [tuple(pq) for pq in accepted]
    disc, held = _split(n, rng)

    def held_mae(columns: "list[np.ndarray]") -> float:
        """Replication-half MAE of the least-squares fit on the discovery half of ``z``, the intercept and ``columns``."""
        design = stack_columns([np.ones(n), z, *columns])
        coef = np.linalg.lstsq(design[disc], y[disc], rcond=None)[0]
        return float(np.abs(y[held] - design[held] @ coef).mean())

    out: "list[tuple[int, ...]]" = []
    merged_pairs: "set[tuple[int, int]]" = set()
    for group in big:
        inside = [pq for pq in accepted if pq[0] in group]
        outside = [z[:, i] * z[:, j] for i, j in accepted if i not in group]
        full = np.prod(z[:, group], axis=1)
        if held_mae([*outside, full]) < held_mae([*outside, *(z[:, i] * z[:, j] for i, j in inside)]):
            out.append(tuple(group))
            merged_pairs.update(inside)
    return out + [tuple(pq) for pq in accepted if pq not in merged_pairs]
