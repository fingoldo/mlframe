"""Parsimony of the output once a unary credit has fired (goal 4: 2 signal features give 2 to 3 columns, not 8 to 12).

When the linear-usability credit (``_fe_unary_credit``) finds the exact form of a column (``sin(x1)``, ``log(x1)``), every other engineered column that only re-expresses what the output already holds is noise for the
reader: basis legs of the same source (``fourier3``, ``T3``, hinges, ``round``), single-index directions, products with noise columns that survived the MI screens by chance, ``rff`` / ``mahal`` summaries of all
columns, and the raw source the form replaces. This pass removes them by backward elimination on a design of the final output columns, one column at a time, cheapest first. A column goes only when BOTH out-of-fold
legs agree that it is not needed (its removal costs less than ``R2_DROP`` of the variance of ``y``, an effect size, not a significance: with enough rows every column has a significant sliver):

* LINEAR leg: a ridge head on the columns themselves (what a linear model sees);
* SMOOTH leg: a ridge head on the column itself plus a hat-function smooth of its rank, per column (what an additive or tree model sees: any monotone or non-monotone shape per column, but no interaction between columns).

An earlier version asked the debiased conditional-MI test of the retention guard for the second leg; at 3600 rows it called ``rff`` and ``mahal`` "not subsumed" on a fixture where at 6000 rows it called them subsumed
(binned CMI given three conditioning columns is a sparse table). The out-of-fold smooth is stable across both sizes.

Protected: a credited form while it is the one credited form of its source, and every raw column that is neither the source of a single-source engineered column nor a column the credit gave a form this fit. The pass runs ONLY when a credit fired in this fit (the evidence that a simple exact form explains structure
the families approximated), and only for a regression target; with no credit the selection is byte-identical. Rollback: ``MLFRAME_FE_CREDIT_PARSIMONY=0``."""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
from typing import Any, Optional

import numpy as np
from mlframe._finite import all_finite
from numba import get_num_threads

from mlframe.utils.env_flags import env_reader, switch_on_unless_false
from mlframe.utils.log_throttle import log_throttle

from ._unary_credit_stats import has_continuous_target_values

logger = logging.getLogger(__name__)


#: A column is removable when its removal costs less than this share of the variance of ``y`` in out-of-fold R^2, on both legs.
R2_DROP = 0.003
#: Rows of the design (a seeded draw above it), ridge folds and strength (per row, relative to the column count), hat functions per column of the smooth leg.
MAX_ROWS = 6000
FOLDS = 5
_NJIT_MAX_COLUMNS = 64  # widest design the njit pass serves; the BLAS form is faster from about 90 columns
RIDGE = 1e-4
HATS = 8

_enabled_reader = env_reader("MLFRAME_FE_CREDIT_PARSIMONY")


def credit_parsimony_enabled() -> bool:
    """On unless ``MLFRAME_FE_CREDIT_PARSIMONY`` is set to a false spelling."""
    return switch_on_unless_false(_enabled_reader)


def _standardise(matrix: np.ndarray) -> np.ndarray:
    """Columns scaled to zero mean and unit variance, clipped at 8 standard deviations (a heavy-tailed engineered column must not own the ridge)."""
    matrix = matrix - matrix.mean(axis=0)
    sd = matrix.std(axis=0)
    return np.asarray(np.clip(matrix / np.where(sd > 0, sd, 1.0), -8.0, 8.0))


def oof_squared_error(design: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Per-row out-of-fold squared error of a ridge fit of ``y`` on the intercept and the (standardised) ``design`` columns.

    The parallel njit pass (8 to 10 times faster than the BLAS form at 6 columns, 2 times at 48) or the BLAS form (which wins from about 90 columns) runs as the machine's measured route says (``_fe_credit_parsimony_route_ktc``); until it is measured, ``_NJIT_MAX_COLUMNS`` columns is the crossover.
    """
    k = design.shape[1]
    from ._fe_credit_parsimony_route_ktc import oof_route

    if oof_route(k) == "njit":
        from ._numba_utils_fe_kernels import oof_squared_error_njit

        # Intentional float64: the ridge system is formed and solved in double precision, as the BLAS form does
        return np.asarray(
            oof_squared_error_njit(
                # Intentional float64: the host ridge fit solves in double precision, as the device twin's double module
                np.ascontiguousarray(design, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64), np.ascontiguousarray(folds, dtype=np.int64), RIDGE, FOLDS, 4 * get_num_threads()
            )
        )
    return _oof_squared_error_blas(design, y, folds)


def _oof_squared_error_blas(design: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """BLAS form of ``oof_squared_error``: per fold, the training Gram is the total minus the held-out ``held.T @ held``."""
    n, k = design.shape
    full = stack_columns([np.ones(n), design])
    gram = full.T @ full
    moment = full.T @ y
    penalty = RIDGE * n * np.eye(k + 1)
    penalty[0, 0] = 0.0
    squared = np.empty(n)
    for fold in range(FOLDS):
        test = folds == fold
        held = full[test]
        weights = np.linalg.solve(gram - held.T @ held + penalty, moment - held.T @ y[test])
        squared[test] = (y[test] - held @ weights) ** 2
    return squared


def rank_hats(column: np.ndarray, k: int = HATS) -> np.ndarray:
    """``(n, k)`` piecewise-linear hat basis of the rank of ``column`` on equally spaced knots of [0, 1]: any shape of the column, invariant to a monotone rescaling."""
    order = np.empty(column.size)
    order[np.argsort(column, kind="stable")] = np.arange(column.size)
    u = (order + 0.5) / column.size
    knots = np.linspace(0.0, 1.0, k)
    return np.asarray(np.maximum(0.0, 1.0 - np.abs(u[:, None] - knots[None, :]) / (knots[1] - knots[0])))


def eliminate(columns: np.ndarray, y: np.ndarray, removable: "list[int]", *, seed: int = 0) -> "list[int]":
    """Column indices of ``columns`` to drop, by backward elimination over the ``removable`` ones (see the module docstring for the two legs).

    One removal per round, the one that costs least; the design shrinks after every removal so a later column is judged against what is left."""
    n = columns.shape[0]
    folds = np.random.default_rng(seed).permutation(n) % FOLDS
    # the target is bounded like the columns: a column clipped at 8 standard deviations cannot follow a target whose tail is 80 standard deviations out (``a ** 2 / b`` with b uniform on (0, 1): kurtosis 3560), so
    # the out-of-fold error was the error on a few rows and ranked the columns by it, a composite that IS the signal (correlation 1.000) came out as removable. Unchanged when nothing is clipped: the losses are
    # relative to the variance and the ridge solution is linear in the target.
    y = _standardise(np.asarray(y, dtype=np.float64)[:, None])[:, 0]  # Intentional float64: held-out error statistics of the parsimony pass
    design = _standardise(columns)
    # the linear term of the column rides in its block, so the coarse hats are not asked to rebuild a straight line (without it a second column that merely re-orders the same variable looked useful by refining the hats)
    smooth = [np.hstack([design[:, [j]], rank_hats(columns[:, j])]) for j in range(columns.shape[1])]
    variance = max(float(np.var(y)), 1e-300)
    alive = list(range(columns.shape[1]))
    dropped: "list[int]" = []
    from ._fe_credit_parsimony_ktc import oof_squared_error_auto

    while len(alive) > 1:
        base_lin = oof_squared_error_auto(design[:, alive], y, folds).mean()
        base_smooth = oof_squared_error_auto(np.hstack([smooth[j] for j in alive]), y, folds).mean()
        best = None
        for j in removable:
            if j not in alive:
                continue
            rest = [a for a in alive if a != j]
            loss_lin = (oof_squared_error_auto(design[:, rest], y, folds).mean() - base_lin) / variance
            loss_smooth = (oof_squared_error_auto(np.hstack([smooth[a] for a in rest]), y, folds).mean() - base_smooth) / variance
            logger.debug("credit parsimony: column %d without it loses %.5f (linear head), %.5f (smooth head) of the variance; the limit is %.5f", j, loss_lin, loss_smooth, R2_DROP)
            if loss_lin < R2_DROP and loss_smooth < R2_DROP and (best is None or loss_lin + loss_smooth < best[0]):
                best = (loss_lin + loss_smooth, j)
        if best is None:
            break
        alive.remove(best[1])
        dropped.append(best[1])
    return dropped


def raws_orphaned_by_drop(X: Any, labels: list, dropped: "list[int]", columns: "list[np.ndarray]", y: np.ndarray, floor: float, raw_names: "Optional[list[str]]" = None) -> "list[str]":
    """Raw inputs to put back after the elimination: every column of the output that held one was dropped, and the raw itself is a significant linear gain beside the kept columns.

    The residual rescue prunes a raw operand when engineered columns carry it; this pass then drops those carriers one by one as small next to the credited form, and the input left the
    selection with no column judging it: on ``y = a**2*b + 0.2*dd`` with outliers ``dd`` went with ``(a__add__dd)``, ``(a__sub__dd)`` and ``rankgauss__dd`` (each mixes ``dd`` with ``a``, so
    each cost less than ``R2_DROP``). The raw is judged again with the criterion that pruned it, the residual rescue's operand test on all rows (``linear_oos_gain``: t above the family
    level and a share of at least ``floor``): this pass's own measure, on a row sample with the target clipped at 8 standard deviations, put ``dd`` at 0.005% of the variance under heavy
    tails, where the rescue's test gives t = 16.5 and 0.56%."""
    import pandas as pd
    from scipy.stats import norm

    from ._mrmr_fit_impl._residual_rescue_stage import _raw_sources
    from ._pair_residual_screen import FAMILY_ALPHA
    from ._residual_rescue_fe import linear_oos_gain

    # the fit frame also holds the engineered columns by name: only the caller's input columns are raws
    raw_set = frozenset(str(c) for c in (X.columns if raw_names is None else raw_names))
    gone = set(dropped)
    kept_idx = [k for k in range(len(labels)) if k not in gone]
    held = frozenset().union(*(_raw_sources(labels[k][1], raw_set) for k in kept_idx))
    orphans = sorted(frozenset().union(*(_raw_sources(labels[k][1], raw_set) for k in gone)) - held)
    z = float(norm.isf(FAMILY_ALPHA))
    kept = {str(labels[k][1]): columns[k] for k in kept_idx}
    restored: "list[str]" = []
    for name in orphans:
        if name not in X.columns or not pd.api.types.is_numeric_dtype(X[name].dtype):
            continue
        # Intentional float64: held-out error statistics of the parsimony pass
        raw = np.asarray(X[name].to_numpy(), dtype=np.float64)
        if not all_finite(raw):
            continue
        t_stat, share = linear_oos_gain(kept, raw, y)
        logger.debug("credit parsimony: raw %r, whose carriers were all dropped, has t = %.2f and %.5f of the variance beside the kept columns (limits %.2f, %.5f)", name, t_stat, share, z, floor)
        if t_stat > z and share >= floor:
            restored.append(name)
    return restored


def _parsimony_design(self: Any, X: Any, selected_vars: list, cols: Any) -> "tuple[list, list, list]":
    """The candidate design of the parsimony pass: ``(columns, labels, removable)``, the selected raw columns then every replayable engineered one."""
    import pandas as pd

    from ._fe_retention_subsumption import replay_candidate_host
    from .engineered_recipes.shared import apply_recipe

    raw_names = [str(cols[int(v)]) for v in selected_vars if 0 <= int(v) < len(cols)]
    recipes = list(self._engineered_recipes_ or [])
    soft = set(getattr(self, "_unary_credit_soft_", None) or ())  # single forms credited only through a product
    # a raw column is a candidate for removal when some engineered column is a function of it alone (a credited form, or the same form an MI-greedy family emitted under its own name): the two legs decide
    credited_sources = {r.src_names[0] for r in recipes if len(r.src_names) == 1}
    # a raw the residual rescue admitted was judged against the design of that pass; once columns it was measured beside are gone it must hold its place on its own (a noise
    # column admitted beside the cell table ``oofcell(a,zn)`` stayed after the table was dropped here)
    rescued_raws = set(getattr(self, "_residual_rescue_raws_", None) or ())
    # a raw column the credit gave a form this fit stays a candidate after a later stage pruned that form (rankgauss(c1) went in the residual rescue, the raw c1, a
    # 0.8-correlated copy of a signal column, then sat protected in the output)
    credited_sources |= {str(k) for k in (getattr(self, "_unary_credit_form_objs_", None) or {})}
    # one exact form per source: when two credit calls of a fit credited different forms of the same column (cbrt(c4) then sin(c4)), neither is the exact form
    # the protection is for, so both face the two legs like any other engineered column
    credited_per_source: "dict[str, int]" = {}
    for r in recipes:
        if r.kind == "unary_credit" and str(r.name) not in soft and r.src_names:
            credited_per_source[r.src_names[0]] = credited_per_source.get(r.src_names[0], 0) + 1
    columns: list[Any] = []
    labels: list[Any] = []
    removable: list[Any] = []
    drop_raw = bool(getattr(self, "fe_drop_redundant_raw_operands", True))  # the toggle of the other drop sweeps of the tail: off keeps every raw column, only engineered ones are candidates
    for nm in raw_names:
        if nm in X.columns and pd.api.types.is_numeric_dtype(X[nm].dtype):
            if drop_raw and (nm in credited_sources or nm in rescued_raws):
                removable.append(len(columns))
            # Intentional float64: held-out error statistics of the parsimony pass
            columns.append(np.asarray(X[nm].to_numpy(), dtype=np.float64))
            labels.append(("raw", nm))
    for recipe in recipes:
        try:
            # Intentional float64: held-out error statistics of the parsimony pass
            values = np.asarray(replay_candidate_host(recipe, X, apply_recipe), dtype=np.float64).ravel()
        except Exception as exc:  # an unreplayable column stays, untouched
            log_throttle(logger, "credit_parsimony.replay", logging.WARNING, "credit parsimony: %r not replayed (%r); kept", getattr(recipe, "name", "?"), exc)
            continue
        if values.shape[0] != len(X) or not all_finite(values):
            continue
        if recipe.kind != "unary_credit" or str(recipe.name) in soft or credited_per_source.get(recipe.src_names[0], 0) > 1:
            removable.append(len(columns))
        columns.append(values)
        labels.append(("eng", str(recipe.name)))
    return columns, labels, removable


def run_credit_parsimony(self: Any, X: Any, selected_vars: list, cols: Any, classes_y: Any, y: Any, verbose: int = 0) -> "tuple[bool, list]":
    """Remove the columns the credited forms make redundant; ``(changed, selected_vars)``. A no-op unless a credit fired in this fit and the target is continuous."""
    import pandas as pd

    if not credit_parsimony_enabled() or not getattr(self, "_unary_credit_fired_", False) or not isinstance(X, pd.DataFrame):
        return False, selected_vars
    try:
        y_cont = getattr(self, "_fe_prewarp_y_continuous_", None)
        if y_cont is None:
            y_cont = np.asarray(y.values if hasattr(y, "values") else y).reshape(-1)
        y_cont = np.asarray(y_cont)
        if y_cont.shape[0] != len(X) or not np.issubdtype(y_cont.dtype, np.number) or not has_continuous_target_values(y_cont):
            return False, selected_vars
        columns, labels, removable = _parsimony_design(self, X, selected_vars, cols)
        if len(columns) < 3 or not removable:
            return False, selected_vars
        n = len(X)
        rng = np.random.default_rng(int(getattr(self, "random_seed", 0) or 0))
        rows = np.sort(rng.choice(n, MAX_ROWS, replace=False)) if n > MAX_ROWS else np.arange(n)
        # Intentional float64: held-out error statistics of the parsimony pass
        target = y_cont[rows].astype(np.float64)
        logger.debug("credit parsimony design: %s; removable: %s", [lab[1] for lab in labels], [labels[j][1] for j in removable])
        dropped = eliminate(stack_columns([c[rows] for c in columns]), target, removable, seed=int(getattr(self, "random_seed", 0) or 0))
        floor = float(getattr(self, "fe_residual_rescue_operand_min_linear_gain", R2_DROP))
        names_in = getattr(self, "feature_names_in_", None)
        input_names = [str(c) for c in names_in] if names_in is not None else None
        restored = raws_orphaned_by_drop(X, labels, dropped, columns, y_cont, floor, input_names) if dropped else []
    except Exception as exc:  # never let the optional pass break a fit
        log_throttle(logger, "credit_parsimony.failed", logging.WARNING, "credit parsimony skipped (%s: %s)", type(exc).__name__, exc)
        return False, selected_vars
    if not dropped:
        return False, selected_vars
    raw_to_drop = {labels[j][1] for j in dropped if labels[j][0] == "raw"}
    eng_to_drop = {labels[j][1] for j in dropped if labels[j][0] == "eng"}
    col_pos = {str(c): i for i, c in enumerate(cols)}
    restored_idx = [col_pos[name] for name in restored if name in col_pos]
    if restored:
        logger.info("MRMR credit parsimony: kept raw column(s) %s, every output column that carried them was dropped and each one alone still explains the target.", restored)
    if verbose:
        logger.info("MRMR credit parsimony: dropped %d column(s) the credited form(s) make redundant: %s", len(dropped), sorted(raw_to_drop | eng_to_drop))
    keep_pos = [i for i, r in enumerate(self._engineered_recipes_) if str(r.name) not in eng_to_drop]
    self._engineered_recipes_ = [self._engineered_recipes_[i] for i in keep_pos]
    self._engineered_features_ = [f for f in self._engineered_features_ if str(f) not in eng_to_drop]
    new_selected = [v for v in selected_vars if str(cols[int(v)]) not in raw_to_drop]
    new_selected += [i for i in restored_idx if i not in {int(v) for v in new_selected}]
    # the raw columns the passes before this one re-attached live in ``support_`` only (the list this pass is handed does not hold them): the support is edited, not replaced by that list, or every
    # re-attached raw operand went with the first engineered column dropped here
    current = getattr(self, "support_", None)
    kept_support = new_selected if current is None else [int(v) for v in current if str(cols[int(v)]) not in raw_to_drop]
    kept_support += [i for i in restored_idx if i not in kept_support]
    self.support_ = np.array(kept_support, dtype=np.int64)
    self.n_features_ = len(kept_support) + len(self._engineered_recipes_)
    return True, new_selected
