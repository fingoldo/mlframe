"""Dynamic Cluster Discovery (DCD) discover/swap block carved out of
``screen_predictors`` (``_screen_predictors.py``).

This is the inline ``if dcd_state is not None:`` block that previously lived
inside the select-loop's ``for var in best_candidate:`` body. It shares many
mutable locals with the orchestration function, so the carve threads every
local it reads/writes EXPLICITLY (no closure capture) and RETURNS the four
loop-locals it reassigns on a committed swap (``factors_data`` /
``factors_nbins`` / ``factors_names`` / ``data_copy``). ``dcd_state`` /
``selected_vars`` / ``predictors`` / ``entropy_cache`` / ``cached_MIs`` / ``ctx``
are mutated in place by the DCD primitives, so they need no return.

Behaviour is byte-for-byte identical to the pre-carve inline block.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Sequence, cast

import numpy as np
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from mlframe.feature_selection.filters._lazy_host_codes import length_of
from mlframe.utils.log_throttle import log_throttle

if TYPE_CHECKING:
    from ._confirm_predictor import ScreenContext
    from ._dynamic_cluster_discovery import DCDState

logger = logging.getLogger(__name__)


def _rebind_swapped_refs(ctx: "ScreenContext", data_ref: dict, factors_data: np.ndarray, factors_nbins: np.ndarray, factors_names: Sequence[str]) -> tuple:
    """Adopt the extended matrix refs a swap left in ``data_ref`` (``data``/``nbins``/``cols``) and publish them on ``ctx``; returns the four loop-local refs."""
    swapped = data_ref.get("data", factors_data)
    if swapped is not factors_data and int(swapped.shape[0]) != int(factors_data.shape[0]):
        # the swap works on the DCD state's matrix, which holds every row, while the screen runs on its subsample (its target codes have the subsample's length): the columns the swap appended are cut to
        # the screen's rows, or the later confirmations would pair full-row data with the subsample's target (the fused relevance kernel then read the target past its end)
        rows = ctx.honest_eval_rows
        if rows is None or length_of(rows) != int(factors_data.shape[0]):
            raise RuntimeError(f"DCD swap: the swapped matrix has {int(swapped.shape[0])} rows, the screen {int(factors_data.shape[0])}, and no subsample index maps one onto the other")
        extra = swapped[:, int(factors_data.shape[1]) :]
        swapped = np.ascontiguousarray(np.column_stack([factors_data, extra[np.asarray(rows, dtype=np.int64)]])) if extra.shape[1] else factors_data
    factors_data = swapped
    factors_nbins = data_ref.get("nbins", factors_nbins)
    factors_names = data_ref.get("cols", factors_names)
    # data_copy is re-aliased to the extended factors_data; the Fleuret permutation njit saves+restores the columns it shuffles, so no whole-matrix copy is needed.
    data_copy = factors_data
    # confirm_one_predictor reads ctx.factors_data / ctx.data_copy at the top of every call: without these writes later confirmations index the OLD matrix with the NEW post-swap index.
    ctx.factors_data = factors_data
    ctx.factors_nbins = cast(Sequence[int], factors_nbins)
    ctx.factors_names = factors_names
    ctx.data_copy = data_copy
    return factors_data, factors_nbins, factors_names, data_copy


@fe_timed("stage:dcd_discover_and_swap")
def screen_dcd_discover_and_swap(
    *,
    dcd_state: DCDState,
    var: int,
    factors_data: np.ndarray,
    factors_nbins: np.ndarray,
    factors_names: Sequence[str],
    data_copy: np.ndarray,
    selected_vars: list[int],
    entropy_cache: dict,
    cached_MIs: dict,
    full_npermutations: int | None,
    y: np.ndarray,
    engineered_recipes: dict,
    predictors: list,
    ctx: ScreenContext,
    verbose: bool,
) -> tuple[np.ndarray, np.ndarray, Sequence[str], np.ndarray]:
    """DCD discover + anchor->PC1 swap step (verbatim carve of the select-loop block).

    Returns the (possibly swap-extended) loop-local matrix refs:
    ``(factors_data, factors_nbins, factors_names, data_copy)``.
    """
    _data_ref: dict = {}
    try:
        from ._dynamic_cluster_discovery import (
            discover_cluster_members as _dcd_discover,
            evaluate_swap_candidate as _dcd_eval_swap,
            commit_swap as _dcd_commit_swap,
        )
        # candidate_pool = surviving non-pruned non-selected indices. ``selected_vars`` stays a list at the
        # caller (order matters there), but membership here only needs set semantics - a single ``set(...)``
        # build turns the O(pool_size) comprehension's per-column ``in selected_vars`` from an O(k) linear
        # scan into O(1), for O(p+k) total instead of O(p*k). Can't be cached ACROSS calls: the true mutation
        # sites (``_screen_predictors.py``'s select-loop append, ``_dcd_swap.commit_swap``'s in-place
        # anchor->member REPLACE) live outside this module, and a replace-in-place leaves ``len()`` unchanged
        # so a length-keyed incremental cache would silently miss it.
        _selected_vars_set = set(selected_vars)
        assert dcd_state.pool_pruned_mask is not None
        _pool = [i for i in range(factors_data.shape[1]) if i != var and not dcd_state.pool_pruned_mask[i] and i not in _selected_vars_set]
        _dcd_discover(
            dcd_state, var, _pool,
            entropy_cache=entropy_cache,
            factors_data=factors_data,
            factors_nbins=factors_nbins,
            selected_vars=selected_vars,
        )
        # Anchor -> PC1 swap: when the freshly-grown cluster reaches ``cluster_size_threshold``, evaluate a PC1
        # aggregate. If ``conditional_mi(rep ; y | Selected - anchor)`` beats anchor's by ``swap_gain_threshold``,
        # commit_swap extends ``factors_data`` and replaces ``var`` in ``selected_vars`` atomically.
        _cluster_members = dcd_state.cluster_anchors.get(int(var), set())
        if len(_cluster_members) >= int(dcd_state.cluster_size_threshold):
            _decision = _dcd_eval_swap(
                dcd_state, int(var), selected_vars,
                target_y=y,
                factors_data=factors_data,
                factors_nbins=factors_nbins,
                entropy_cache=entropy_cache,
                cached_MIs=cached_MIs,
                full_npermutations=int(full_npermutations) if full_npermutations is not None else 0,
            )
            if _decision.accept:
                # Layer 43 (PART A) fix:
                # pass the host MRMR's engineered_recipes
                # dict so commit_swap registers the PC1
                # aggregate as an EngineeredRecipe. Pre-
                # fix this was hardcoded to None and the
                # aggregate name was dropped by the
                # _mrmr_fit_impl.py remap that copies
                # engineered_recipes.get(name) into
                # self._engineered_recipes_. Net result:
                # support_ silently shrank when swap fired.
                _new_idx = _dcd_commit_swap(
                    dcd_state, int(var), _decision,
                    selected_vars=selected_vars,
                    data_ref=_data_ref,
                    engineered_recipes=engineered_recipes,
                    predictors_log=predictors,
                )
                factors_data, factors_nbins, factors_names, data_copy = _rebind_swapped_refs(ctx, _data_ref, factors_data, factors_nbins, factors_names)
                if verbose:
                    logger.info(
                        "DCD swap: anchor %s -> aggregate idx %d (%d members)",
                        var, _new_idx, len(_cluster_members),
                    )
    except (IndexError, AttributeError, KeyError, TypeError) as _dcd_exc:
        #
        # programming errors MUST surface. Silently
        # swallowing IndexError under verbose=0 is
        # how the matrix-propagation gap slipped
        # past testing in the first place. Numerical
        # / binning edge cases (NaN/Inf in SU, SVD
        # convergence) are caught one level down in
        # the DCD module itself.
        raise RuntimeError(
            f"DCD discover/swap raised a programming " f"error -- this indicates an mlframe bug, " f"not a data issue: {_dcd_exc!r}"
        ) from _dcd_exc
    except Exception as _dcd_exc:
        # Genuinely best-effort - numeric / fitting
        # failures inside DCD (e.g. all-constant
        # cluster, degenerate PC1) should not break
        # the screen. These ARE expected on pathologic
        # inputs; surface with a warning regardless of
        # verbose level.
        log_throttle(logger, "screen_dcd_swap.step_failed", logging.WARNING, "DCD discover/swap step failed: %r", _dcd_exc)
        # commit_swap mutates the DCD state and selected_vars before it can fail: a swap that already extended the matrix must be adopted, or selected_vars
        # would hold an index past the end of the matrix the loop keeps using.
        if _data_ref:
            factors_data, factors_nbins, factors_names, data_copy = _rebind_swapped_refs(ctx, _data_ref, factors_data, factors_nbins, factors_names)

    return factors_data, factors_nbins, factors_names, data_copy
