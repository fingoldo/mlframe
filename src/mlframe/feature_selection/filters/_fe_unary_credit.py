"""Linear-usability credit of unary transforms of the SELECTED raw columns (a default post-FE pass, the sibling of the pure-form retention of ``_fe_pure_form_retention``).

MRMR selects by mutual information, which cannot credit ``log(x)`` of a lognormal column or ``sin(x1)`` of ``y = sin(x1) + x2``: a function of a selected column has zero conditional MI, and rank-binned MI is the
same for every monotone transform. A linear or additive head still gains a great deal from the right form (research tt_a2 / tt_b2 / tt_b4). This pass asks that question with the statistics of
``_unary_credit_stats`` (partialled Pearson gain against the residual of the other selected columns, a max-over-candidates permutation null, family-wise correction over the selected columns, replication on a
held-out half) and appends every credited form as a replayable ``unary_credit`` recipe to ``_engineered_recipes_``, exactly like a retained pure form: ``transform()`` replays it, ``get_feature_names_out`` lists it,
``support_`` and the screening matrix are not touched. Purely additive; a column the null does not credit adds nothing, so a selection with no transformable column is byte-identical.

Interaction credit (regression target only): a column whose effect on the target runs through a PRODUCT with another column (``sin(x1) * log(x2)``, a sum of such products) has no linear effect for the test above to
see. The raw columns that are the two sources of an engineered pair column are tested with ``_unary_credit_interaction`` (a column's form against flexible functions of its partners); the credited pairs become
replayable ``unary_credit_product`` recipes, ``mul(sin(x1),log(x2))``, which the credit parsimony then weighs against the approximations the pair engine built. The detected form of every column, credited alone or
through a product, is recorded in ``unary_forms_`` (``{'x1': 'sin', 'x2': 'log'}``); where the data cannot tell the credited form from others (``asinh`` of a normal column and ``tanh`` at a different scale
predict equally well), ``unary_forms_tied_`` lists the alternatives (``{'x2': ('asinh',)}``): the generating form is among the two.

Scope: a regression target (continuous ``y``) and linear / additive heads. A tree head gains nothing from a transform of a feature (measured: at most 0.008 R^2 / 0.0014 nats), so it is neither helped nor
hurt. Rollback of the pass: ``MLFRAME_FE_UNARY_CREDIT=0``."""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
import os
from typing import Any, cast

import numpy as np
from mlframe._finite import all_finite

from mlframe.utils.env_flags import env_reader, switch_on_unless_false

logger = logging.getLogger(__name__)


#: The credit runs on at most this many selected numeric columns (the strongest by selection order); the family-wise correction counts exactly these.
MAX_COLUMNS = 30
#: The interaction credit tests at most this many columns (the most frequent sources of the engineered pair columns) against each other.
MAX_INTERACTION_COLUMNS = 8
#: An engineered column with at most this many raw sources counts as evidence of an interaction among them.
MAX_PAIR_SOURCES = 4

_enabled_reader = env_reader("MLFRAME_FE_UNARY_CREDIT")


def unary_credit_enabled() -> bool:
    """On unless ``MLFRAME_FE_UNARY_CREDIT`` is set to a false spelling."""
    return switch_on_unless_false(_enabled_reader)


#: Rows the credit tests run on at most: 10000 by default (owner decision; ``MLFRAME_FE_CREDIT_MAX_ROWS=0`` runs all rows, another integer sets the cap); at 10000 a faint product keeps 14 of 16 detections (16 at 20000) and single-column forms all 16. With a cap the tests run on the shared FE subsample of the fit when it exists (frames above 30000 rows and
#: within the cap), else on a deterministic draw of that many rows. Measured: a cap of 5000 rows takes the 10000 x 5 fit (fe_max_steps=2) from 84-94 s to 57-66 s and 3000 to 47-58 s with the same
#: selection, and 100000 x 100 (all families) with the 30000-row shared subsample is 39.7 / 43.1 s against 43.4 / 42.2 s without it (inside the host noise); single-column forms keep their power at 3000 rows (16 of 16 faint
#: forms) and the false-credit rate stays 0, but a product of two columns loses it: effect 0.30 is found 16 / 14 / 4 / 1 times of 16 at 20000 / 10000 / 5000 / 3000 rows, effect 0.45 16 / 16 / 16 / 8.
CREDIT_MAX_ROWS = 10_000


def credit_max_rows() -> int:
    """Rows the credit tests run on at most (0 = all): ``MLFRAME_FE_CREDIT_MAX_ROWS`` when it is a non-negative integer, else :data:`CREDIT_MAX_ROWS`."""
    raw = os.environ.get("MLFRAME_FE_CREDIT_MAX_ROWS", "").strip()
    return int(raw) if raw.isdigit() else CREDIT_MAX_ROWS


def credit_rows(mrmr: Any, n: int) -> "np.ndarray | None":
    """Sorted row indices the credit tests run on, or ``None`` for all ``n`` rows: the fit's shared FE subsample when it is within :func:`credit_max_rows` (the rows every other FE consumer reads, so the frame is cut once),
    else a deterministic draw of that many rows when ``n`` exceeds it."""
    cap = credit_max_rows()
    own = getattr(mrmr, "_credit_rows_cap", None)  # a dry run of the target-link choice sets its own, lower cap
    if own is not None and own > 0:
        cap = min(cap, int(own)) if cap > 0 else int(own)
    if cap <= 0:
        return None
    shared = getattr(mrmr, "_fe_shared_subsample_idx", None)
    if shared is not None and 0 < len(shared) <= cap:
        return np.asarray(shared, dtype=np.int64)
    if n <= cap:
        return None
    seed = getattr(mrmr, "random_seed", None)
    return np.sort(np.random.default_rng(0 if seed is None else int(seed)).choice(n, size=cap, replace=False))


#: Out-of-fold R-squared of the target on the raw columns from which the credit stage is skipped: what the linear model leaves unexplained (under 0.1 percent of the variance) is below what a unary form or a
#: product can add and still be detected, so the tests could only report chance.
LINEAR_SKIP_R2 = 0.999


def linear_explains_target(X: Any, y: np.ndarray, names: "list[str]") -> bool:
    """Whether a linear fit of the continuous target on ``names`` already explains it out of fold (R-squared at least ``LINEAR_SKIP_R2``), judged BEFORE the credit tests from the raw columns alone.

    Not used with missing values or constant targets (the answer is then False and the stage runs)."""
    from ._unary_credit_stats import _GRAM_RIDGE, _fold_sqerr_nb

    # Intentional float64: regression sums of squares of the credit gate
    yy = np.asarray(y, dtype=np.float64)
    var = float(np.var(yy)) if yy.size else 0.0
    if not np.isfinite(var) or var <= 0.0 or yy.size < 200:
        return False
    # Intentional float64: target and column statistics of the credit pass
    cols = [np.asarray(X[nm].to_numpy(), dtype=np.float64) for nm in names]
    if not cols or not all(all_finite(c) for c in cols):
        return False
    design = np.ascontiguousarray(np.column_stack([np.ones(yy.size), *cols]))
    err = _fold_sqerr_nb(design, np.ascontiguousarray(yy), 5, _GRAM_RIDGE)
    if not all_finite(err):
        return False
    return 1.0 - float(err.mean()) / var >= LINEAR_SKIP_R2


def credit_unary_forms(
    mrmr: Any, X: Any, y_continuous: "np.ndarray | None", selected_names: "list[str]", *, seed: int = 0, verbose: int = 0
) -> "list[tuple[Any, str]]":
    """``[(recipe, name)]`` of the unary forms credited for the numeric columns among ``selected_names`` (empty when nothing is credited).

    ``X`` is the original frame (a DataFrame), ``y_continuous`` the target aligned with its rows: a continuous one takes the Pearson-information criterion (``_unary_credit_stats``), a two-valued one the
    logit-deviance criterion (``_unary_credit_logit``), anything else (multiclass, constant) is left alone. Names already used by an engineered column of the fit are skipped.
    """
    import pandas as pd

    from ._unary_credit_logit import credit_columns_binary
    from ._unary_credit_stats import credit_columns, has_continuous_target_values
    from .engineered_recipes import build_unary_credit_recipe

    if not unary_credit_enabled() or not bool(getattr(mrmr, "fe_unary_credit_enable", True)) or y_continuous is None or not isinstance(X, pd.DataFrame):
        return []
    y = np.asarray(y_continuous)
    if y.ndim != 1 or y.shape[0] != len(X) or not np.issubdtype(y.dtype, np.number):
        return []
    # Intentional float64: target and column statistics of the credit pass
    levels = np.unique(y[~np.isnan(y.astype(np.float64))]) if y.size else y
    binary = levels.size == 2
    if not binary and not has_continuous_target_values(y):
        return []
    names = [nm for nm in dict.fromkeys(selected_names) if nm in X.columns and pd.api.types.is_numeric_dtype(X[nm].dtype)][:MAX_COLUMNS]
    # the second call of a fit (after the late restores) sees the same columns, the same target and the same engineered recipes (the sources of the interaction stage) as the first one when nothing was restored: its
    # verdicts would repeat the first call's, which already emitted its recipes, so the tests (the cost of the stage: one bootstrap null per column) are not run again
    # the credit's own recipes are left out: the first call appends them, and they are not inputs of the tests (the controls skip them too), so counting them made the second call never match
    recipe_names = tuple(str(getattr(r, "name", "")) for r in (getattr(mrmr, "_engineered_recipes_", None) or []) if not str(getattr(r, "kind", "")).startswith("unary_credit"))
    fingerprint = (tuple(names), recipe_names, int(y.shape[0]), float(np.nansum(y)), float(np.nansum(y[:: max(1, y.shape[0] // 997)])))
    if getattr(mrmr, "_unary_credit_done_key_", None) == fingerprint:
        return []
    mrmr._unary_credit_done_key_ = fingerprint
    rows = credit_rows(mrmr, int(y.shape[0]))
    if rows is not None:
        from .engineered_recipes import scoped_row_frame

        # the same frame object for both calls of a fit, so the second call's control replays reuse the first call's host copies
        X, y = scoped_row_frame(X, rows), y[rows]
    if not binary and names and linear_explains_target(X, y, names):
        return []
    taken = {str(n) for n in (getattr(mrmr, "_engineered_features_", None) or [])}
    forms_seen = getattr(mrmr, "unary_forms_", None)
    forms_seen = dict(forms_seen) if isinstance(forms_seen, dict) else {}
    single_verdicts: "dict[str, Any]" = {}
    if names:
        # Intentional float64: target and column statistics of the credit pass
        block = stack_columns([np.asarray(X[nm].to_numpy(), dtype=np.float64) for nm in names])
        if binary:
            # Intentional float64: target and column statistics of the credit pass
            verdicts = credit_columns_binary(block, (y == levels[1]).astype(np.float64), seed=seed)
        else:
            # Intentional float64: target and column statistics of the credit pass
            verdicts = credit_columns(block, np.asarray(y, dtype=np.float64), seed=seed, controls=_engineered_controls(mrmr, X), ties=bool(getattr(mrmr, "_credit_ties", True)))
        single_verdicts = {nm: v for nm, v in zip(names, verdicts) if v.form is not None}
    single_form = {nm: v.form for nm, v in single_verdicts.items()}
    # the interaction credit judges the sources of the pair columns, selected or not, with the main effect inside its block: where it credits a form it replaces the single-column form of the same column
    interaction: "dict[str, Any]" = {}
    interaction_verdicts: "dict[str, Any]" = {}
    products: "list[tuple[Any, str]]" = []
    if not binary:
        # Intentional float64: target and column statistics of the credit pass
        interaction_verdicts, products = _credit_products(mrmr, X, np.asarray(y, dtype=np.float64), names, single_form, taken, seed=seed, verbose=verbose)
        interaction = {nm: v.form for nm, v in interaction_verdicts.items()}
    final = {**single_form, **{nm: f for nm, f in interaction.items() if f is not None}}
    mrmr._unary_credit_form_objs_ = {**(getattr(mrmr, "_unary_credit_form_objs_", None) or {}), **final}
    engineered = {str(n) for n in (getattr(mrmr, "_engineered_features_", None) or [])}
    forms_seen.update({nm: f.name for nm, f in final.items() if nm not in engineered})
    tied_seen = getattr(mrmr, "unary_forms_tied_", None)
    tied_seen = dict(tied_seen) if isinstance(tied_seen, dict) else {}
    verdict_of = {**single_verdicts, **interaction_verdicts}
    tied_seen.update({nm: verdict_of[nm].tied for nm in final if nm not in engineered and nm in verdict_of and verdict_of[nm].tied})
    soft = set(getattr(mrmr, "_unary_credit_soft_", None) or ())
    out = []
    for nm in final:
        form = final[nm]
        new_name = f"{form.name}({nm})"
        if new_name in taken:
            continue
        out.append((build_unary_credit_recipe(name=new_name, src_name=nm, form=form), new_name))
        if nm in interaction:
            soft.add(new_name)  # credited only through a product: the parsimony may drop it when the product carries the signal
        if verbose and nm in single_verdicts:
            v = single_verdicts[nm]
            logger.info("MRMR unary credit: %s (linear gain %.3f nats, held-out effect %.4f, p %.3f)", new_name, v.gain, v.effect, v.p_value)
    out.extend(products)
    mrmr.unary_forms_ = forms_seen
    mrmr.unary_forms_tied_ = tied_seen
    mrmr._unary_credit_soft_ = soft
    return out


#: The credit conditions on at most this many engineered survivors (their continuous values, replayed from the recipes).
MAX_CONTROLS = 12


def _engineered_controls(mrmr: Any, X: Any) -> "np.ndarray | None":
    """The continuous values of the engineered columns the fit holds (every recipe except a credited form), as a ``(rows, k)`` matrix, or ``None`` when there are none or none replays.

    The credit asks what a transform of a selected raw column adds to a linear head; the head also has the engineered columns, and a raw column a fused compound subsumes adds nothing to it.
    """
    from .engineered_recipes import scope_memo

    recipes = [r for r in (getattr(mrmr, "_engineered_recipes_", None) or [])[: 4 * MAX_CONTROLS] if not str(getattr(r, "kind", "")).startswith("unary_credit")]
    # the two dry credit runs of the target-link choice ask for the same controls on the same rows at once: within a shared replay scope they are replayed (and read back from
    # the device) once, the second run waiting for the first
    key = ("credit_controls", id(X), len(X), tuple((str(getattr(r, "name", "")), str(getattr(r, "kind", ""))) for r in recipes))
    return cast("np.ndarray | None", scope_memo(key, lambda: _replayed_controls(recipes, X), anchor=X))


def _replayed_controls(recipes: list, X: Any) -> "np.ndarray | None":
    """The ``(rows, k)`` matrix of the continuous replays of ``recipes`` on ``X`` that are finite and not constant (at most ``MAX_CONTROLS``), or ``None``."""
    from ._fe_retention_subsumption import replay_candidate_host
    from .engineered_recipes.shared import apply_recipe

    columns: "list[np.ndarray]" = []
    for recipe in recipes:
        try:
            # Intentional float64: regression design of the credit test
            values = np.asarray(replay_candidate_host(recipe, X, apply_recipe), dtype=np.float64).ravel()
        except Exception as exc:  # an unreplayable column cannot condition the test
            logger.debug("unary credit: control %r not replayed (%s)", getattr(recipe, "name", "?"), exc)
            continue
        if values.shape[0] == len(X) and all_finite(values) and float(values.std()) > 0.0:
            columns.append(values)
        if len(columns) >= MAX_CONTROLS:
            break
    return stack_columns(columns) if columns else None


def _raw_ancestors(source: str, raw: "list[str]") -> "list[str]":
    """The raw columns a source of an engineered recipe stands for: itself when it is raw, else the raw names that occur in it as whole words (``(x2__ratio_log__x3)`` -> ``x2``, ``x3``)."""
    import re

    if source in raw:
        return [source]
    return [nm for nm in raw if re.search(rf"(?<![A-Za-z0-9]){re.escape(nm)}(?![A-Za-z0-9])", source)]


def pair_operand_names(mrmr: Any, X: Any) -> "list[str]":
    """Numeric raw columns of ``X`` that are among the (two to four) raw ancestors of an engineered column of the fit, the most frequent first: the likeliest partners of a product effect."""
    import pandas as pd

    engineered = {str(n) for n in (getattr(mrmr, "_engineered_features_", None) or [])}
    given = getattr(mrmr, "feature_names_in_", None)
    pool = [str(c) for c in (given if given is not None else X.columns) if str(c) in X.columns and str(c) not in engineered]
    raw = sorted((c for c in pool if pd.api.types.is_numeric_dtype(X[c].dtype)), key=lambda c: -len(c))
    counts: "dict[str, int]" = {}
    for recipe in getattr(mrmr, "_engineered_recipes_", None) or []:
        ancestors = dict.fromkeys(a for src in (getattr(recipe, "src_names", ()) or ()) for a in _raw_ancestors(str(src), raw))
        if 2 <= len(ancestors) <= MAX_PAIR_SOURCES:
            for a in ancestors:
                counts[a] = counts.get(a, 0) + 1
    return sorted(counts, key=lambda c: -counts[c])


def credited_forms_in_use(mrmr: Any, taken: "set[str]") -> "dict[str, Any]":
    """``{column: form}`` of the forms earlier credit calls of the fit found whose application ``form(column)`` still stands in a surviving recipe of the credit itself (alone or inside a credited product).

    Only the credit's own recipes count: the same name inside another family's column (``sin(x1)`` in a fused compound) is a different operator, and a column whose credited form was pruned is tested again.
    """
    earlier = getattr(mrmr, "_unary_credit_form_objs_", None) or {}
    own = [str(r.name) for r in (getattr(mrmr, "_engineered_recipes_", None) or []) if str(getattr(r, "kind", "")).startswith("unary_credit") and str(r.name) in taken]
    return {nm: f for nm, f in earlier.items() if f is not None and any(n == f"{f.name}({nm})" or f"{f.name}({nm})," in n or f",{f.name}({nm}))" in n for n in own)}


def _credit_products(
    mrmr: Any, X: Any, y: np.ndarray, selected: "list[str]", single_form: "dict[str, Any]", taken: "set[str]", *, seed: int, verbose: int
) -> "tuple[dict[str, Any], list[tuple[Any, str]]]":
    """``(verdicts of the interaction credit by column, [(recipe, name)] of the products)`` among the sources of the engineered pair columns (see the module docstring)."""
    from ._unary_credit_interaction import credit_interactions, merge_product_components, select_products
    from .engineered_recipes import build_unary_credit_multi_product_recipe, build_unary_credit_product_recipe

    # a column with a missing or infinite value cannot stand in the regression designs of the interaction test (every other column's design holds it as a main effect, and its decomposition does not converge)
    # Intentional float64: inf and NaN tests need numbers, so object-dtype numeric columns are converted before np.isfinite
    candidates = [nm for nm in pair_operand_names(mrmr, X) if all_finite(np.asarray(X[nm].to_numpy(), dtype=np.float64))][:MAX_INTERACTION_COLUMNS]
    if len(candidates) < 2:
        return {}, []
    # Intentional float64: inf and NaN tests need numbers, so object-dtype numeric columns are converted before np.isfinite
    columns = [nm for nm in (candidates + [nm for nm in selected if nm not in candidates])[: MAX_INTERACTION_COLUMNS + 4] if nm in candidates or all_finite(np.asarray(X[nm].to_numpy(), dtype=np.float64))]
    # Intentional float64: target and column statistics of the credit pass
    block = stack_columns([np.asarray(X[nm].to_numpy(), dtype=np.float64) for nm in columns])
    kept = credited_forms_in_use(mrmr, taken)
    # a column an earlier call of the fit credited, whose form still stands in a surviving recipe, is not tested again (one bootstrap null per column is the cost of the stage): it enters the other columns' designs with that form
    skip = tuple(i for i, nm in enumerate(columns) if nm not in candidates or nm in kept)
    start = [kept.get(nm, single_form.get(nm)) for nm in columns]
    verdicts, _partner_of = credit_interactions(block, y, start=start, skip=skip, seed=seed, passes=int(getattr(mrmr, "_credit_passes", 2)), ties=bool(getattr(mrmr, "_credit_ties", True)))
    found_verdicts = {nm: v for nm, v in zip(columns, verdicts) if v.form is not None}
    found = {**{nm: f for nm, f in kept.items() if nm in candidates}, **{nm: v.form for nm, v in found_verdicts.items()}}
    form_of = {nm: found.get(nm, single_form.get(nm)) for nm in candidates}
    pairs = [(i, j) for i in range(len(candidates)) for j in range(i + 1, len(candidates)) if form_of[candidates[i]] is not None or form_of[candidates[j]] is not None]
    # Intentional float64: target and column statistics of the credit pass
    block_c = stack_columns([np.asarray(X[nm].to_numpy(), dtype=np.float64) for nm in candidates])
    accepted = select_products(block_c, y, [form_of[nm] for nm in candidates], pairs, seed=seed)
    out = []
    for factors in merge_product_components(block_c, y, [form_of[nm] for nm in candidates], accepted, seed=seed):
        sources = [candidates[k] for k in factors]
        forms = [form_of[nm] for nm in sources]
        name = "mul(" + ",".join(f"{f.name}({nm})" if f else nm for nm, f in zip(sources, forms)) + ")"
        if name in taken:
            continue
        if len(sources) == 2:
            recipe = build_unary_credit_product_recipe(name=name, src_a=sources[0], form_a=forms[0], src_b=sources[1], form_b=forms[1])
        else:
            recipe = build_unary_credit_multi_product_recipe(name=name, sources=sources, forms=forms)
        out.append((recipe, name))
        if verbose:
            logger.info("MRMR interaction credit: %s", name)
    return found_verdicts, out
