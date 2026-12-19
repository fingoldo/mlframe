"""``MRMR._fit_impl`` main fit body for ``mlframe.feature_selection.filters.mrmr``.

Split out of ``mrmr.py`` to keep the parent below the 1k-line monolith threshold. ``_fit_impl`` is bound back onto the ``MRMR`` class at the parent's module
bottom, so call sites that invoke ``self._fit_impl(...)`` continue to work unchanged.

Heavy lifting: signature/cache key build, content-hash short-circuit, sub-sample loop, FE-step orchestration, MI ranking and the per-fold selection. Many
helpers (logger, signature hashing, target coercion) live in the parent and are imported lazily inside this body to avoid the ``mrmr -> _mrmr_fit_impl -> mrmr``
import cycle.
"""

from __future__ import annotations

import logging


import numpy as np

import pandas as pd
from mlframe.utils.log_throttle import log_throttle  # noqa: F401 - kept as a facade name (moved callers live in _fit_impl_gains)

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


# _pgn_raw_budget re-exported from the ``_assign_support`` sub-split (Tier F) for backward-compat direct imports (e.g.
# tests/feature_selection/filters/test_mrmr_pgn_engineered_budget.py) that import it from this module's own namespace.
from ._assign_support import _pgn_raw_budget  # noqa: F401 - re-exported facade name, imported directly by tests/test_mrmr_pgn_engineered_budget.py

# Above this many bytes of nullable-column data, densify masked columns one-per-``assign`` instead of all at once
# so peak extra RAM stays ~one float64 column rather than ~2x the whole nullable subset (100GB-frame safe).
_NULLABLE_DENSIFY_EAGER_MAX_BYTES = 2 * 1024**3


from ._fit_impl_gains import _align_mrmr_gains, _gains_paired_with_output, _resolve_screen_shared_idx  # noqa: F401 - re-exported facade names (tests import _align_mrmr_gains)

"""MRMR._fit_impl main fit body.

The irreducible single function _fit_impl (bound onto the MRMR class
at the mrmr package facade) lives here verbatim. It is LOC-budget exempt:
one giant function cannot be split without distorting the fit control flow.
Its many lazy in-body from ..X import ... imports break the
mrmr -> _mrmr_fit_impl -> mrmr cycle; the small free helpers it calls live
in the sibling _helpers.py.
"""


from ._helpers import _mrmr_cache_bytes_total
from ._fit_impl_core_parts import _MRMR_FIT_CACHE_LOCK, _fit_impl_part7, _fit_impl_part9


def _fit_impl(self, X: pd.DataFrame | np.ndarray, y: pd.DataFrame | pd.Series | np.ndarray, groups: pd.Series | np.ndarray = None, **fit_params):
    """We run N selections on data subsets, and pick only features that appear in all selections"""
    from .._orthogonal_univariate_fe._orth_dedup import dedup_collinear_memo_scope

    from mlframe.feature_selection.filters.hermite_fe.shared import heavy_tail_memo_scope
    from .._orthogonal_univariate_fe._orth_scoring_memo import orth_scoring_memo_scope

    # the source-column dedup, the per-column spike-contamination verdicts and the raw-column MI baselines / correlation matrices of the FE families are shared by the
    # whole fit, worker threads of the stage cascades included
    from .._gpu_alloc_trace import gpu_alloc_trace_scope

    with dedup_collinear_memo_scope(), heavy_tail_memo_scope(), orth_scoring_memo_scope(), gpu_alloc_trace_scope(self):
        return _fit_impl_scoped(self, X, y, groups, **fit_params)


def _fit_impl_scoped(self, X: pd.DataFrame | np.ndarray, y: pd.DataFrame | pd.Series | np.ndarray, groups: pd.Series | np.ndarray = None, **fit_params):
    """The body of ``_fit_impl``, inside the fit-wide memo scopes."""
    from .._fe_accuracy_gate import probe_failure_count
    from .._numba_warmup import start_background_prewarm

    self._fe_probe_failures_at_start = probe_failure_count()  # ``fit_meta_['fe_probe_failures']`` is the difference at the end of this fit
    from .. import _fe_execution_log as _xlog

    self._exec_log_mark = _xlog.mark()  # ``fe_execution_log_`` is the log from here to the end of this fit
    self._residual_rescue_raws_ = set()  # the raw columns the residual rescue admitted in this fit (``_residual_rescue_stage``): the parsimony pass judges them again
    self.unary_forms_, self.unary_forms_tied_, self._unary_credit_soft_ = {}, {}, set()  # the unary forms the credit detects in this fit (``_fe_unary_credit``); the credit passes add to them
    self._unary_credit_done_key_ = None  # the (columns, target) of the last credit pass of this fit: an identical second pass is skipped
    self._unary_credit_form_objs_ = {}  # the forms the credit calls of this fit found: a later call does not test a column whose form still stands
    self._target_transform_cache_ = None  # the target-transform search runs once per fit (``_target_transform_record``)
    # The raw-drop verdicts and their subsumers belong to one fit: a refit on other data that inherited them kept raws out of the rescue pools for children it never built.
    self._raw_redundancy_dropped_, self._raw_redundancy_subsumers_, self._residual_rescue_pruned_raw_, self._redundancy_emptied_raw_ = set(), {}, [], False
    start_background_prewarm()  # one-time numba warmups overlap the first stages instead of stalling the middle of the first fit
    # a frame built from a 2-D array has its float columns strided in memory: made contiguous once here, every later per-column pass is 2-15 times cheaper (a 300000 x 500 fit: 207-219 s -> 158-168 s)
    from .._fast_host_ops import column_contiguous_frame
    from .._mrmr_fe_step._step_pairs_prevalence import _host_free_bytes_safe

    X = column_contiguous_frame(X, _host_free_bytes_safe())
    _ret_fit_impl_part7 = _fit_impl_part7(
        y, self, X, groups,
    )
    _ret_fit_impl_part9 = _fit_impl_part9(
        _ret_fit_impl_part7, self, y,
    )
    if _ret_fit_impl_part9[0]:
        return _ret_fit_impl_part9[1]
    MRMR, _hashable_params_signature, recipes, fe, _y_np, X, signature, _cache_key, start_time, ran_out_of_time, _fe_family_on, verbose, cols, data, nbins, target_indices, categorical_vars_names, engineered_recipes, _effective_min_relevance_gain, _persisted_dcd_state, selected_vars, predictors, cached_MIs, classes_y, _eng_continuous_snapshot, _friend_graph_analysis, _persisted_screen_caches, freqs_y = _ret_fit_impl_part9[1:]

    cols, data, nbins, selected_vars = _friend_graph_analysis(
        self,
        X,
        classes_y,
        cols,
        data,
        nbins,
        target_indices,
        y,
        verbose,
        cached_MIs,
        engineered_recipes,
        _eng_continuous_snapshot,
        selected_vars,
        _effective_min_relevance_gain,
        recipes,
        _persisted_dcd_state,
        _y_np,
        _fe_family_on,
    )
    # ---------------------------------------------------------------------------------------------------------------
    # selected_vars: cols-indices -> names -> original-frame indices (categorize_dataset may rearrange cat columns).
    # ---------------------------------------------------------------------------------------------------------------

    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._post_selection import _map_selected_to_original_indices

    _fni_idx, selected_vars = _map_selected_to_original_indices(self, cols, selected_vars, verbose, engineered_recipes)

    # ---------------------------------------------------------------------------------------------------------------
    # additional_rfecv run
    # ---------------------------------------------------------------------------------------------------------------

    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._post_selection import _run_additional_rfecv

    _run_additional_rfecv(self, X, selected_vars, verbose, y, categorical_vars_names, _fni_idx)

    # ---------------------------------------------------------------------------------------------------------------
    # Assign support
    # ---------------------------------------------------------------------------------------------------------------

    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._post_selection import _assign_support

    _assign_support(
        self,
        X,
        classes_y,
        cols,
        data,
        nbins,
        target_indices,
        y,
        verbose,
        fe,
        cached_MIs,
        engineered_recipes,
        predictors,
        _eng_continuous_snapshot,
        selected_vars,
    )

    # Per-column statistics the fit already holds (bins, marginal / confirmed MI, entropy): kept as ``column_stats_`` / ``fit_meta_``. Training data of the MBHO meta-learner, see ``_column_stats``.
    from .._column_stats import record_column_stats

    record_column_stats(self, cols, nbins, cached_MIs, _persisted_screen_caches, freqs_y, classes_y, _effective_min_relevance_gain)

    # ---------------------------------------------------------------------------------------------------------------
    # Report FS results
    # ---------------------------------------------------------------------------------------------------------------
    from ._finalise import _finalise_fs_results

    return _finalise_fs_results(
        self,
        MRMR=MRMR,
        X=X,
        classes_y=classes_y,
        cols=cols,
        data=data,
        nbins=nbins,
        predictors=predictors,
        start_time=start_time,
        verbose=verbose,
        cache_key=_cache_key,
        signature=signature,
        ran_out_of_time=ran_out_of_time,
        hashable_params_signature=_hashable_params_signature,
        mrmr_cache_bytes_total=_mrmr_cache_bytes_total,
        align_mrmr_gains=_align_mrmr_gains,
        fit_cache_lock=_MRMR_FIT_CACHE_LOCK,
    )
