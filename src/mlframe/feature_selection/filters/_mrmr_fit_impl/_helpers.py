"""``MRMR._fit_impl`` main fit body for ``mlframe.feature_selection.filters.mrmr``.

Split out of ``mrmr.py`` to keep the parent below the 1k-line monolith threshold. ``_fit_impl`` is bound back onto the ``MRMR`` class at the parent's module
bottom, so call sites that invoke ``self._fit_impl(...)`` continue to work unchanged.

Heavy lifting: signature/cache key build, content-hash short-circuit, sub-sample loop, FE-step orchestration, MI ranking and the per-fold selection. Many
helpers (logger, signature hashing, target coercion) live in the parent and are imported lazily inside this body to avoid the ``mrmr -> _mrmr_fit_impl -> mrmr``
import cycle.
"""
from __future__ import annotations

from mlframe.system import host_memory
import logging
from mlframe.utils.log_throttle import log_throttle
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import functools
import weakref
import threading
from time import perf_counter

from mlframe.feature_selection.filters._fe_family_timing import fe_timed, record_fe_family_wall
from mlframe.feature_selection.filters._fe_frame_device_store import ROWS_ATTR

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

"""Small top-level helpers for MRMR._fit_impl.

Carved verbatim out of the former flat _mrmr_fit_impl.py when it was
promoted to a subpackage. The single giant _fit_impl body lives in the
sibling _fit_impl_core.py; these are the few small free functions it and
external callers (LRU byte-cap gate, orth-FE scorer dispatch) rely on.
"""


# Layer 85 — default-scorer dispatcher for the Layer 21 hybrid orth-poly univariate basis-selection stage. Imports the alternate scorer module lazily so callers
# paying for "plug_in" (the default) do not pay the import cost. Every alternate scorer's ``*_with_recipes`` returns the same ``(X_aug, scores_df, recipes_list)``
# 3-tuple as Layer 21's plain univariate path - so the caller plumbing in ``_fit_impl`` is unchanged.
def _engineered_recipe_name(_r):
    """Resolve an ``EngineeredRecipe`` to its materialised column name (via ``.name``), falling back to ``str(r)`` for a legacy bare-string entry."""
    _nm = getattr(_r, "name", None)
    return str(_nm) if _nm is not None else str(_r)


def _orth_fe_numeric_cols(X, cols):
    """Keep only numeric (incl. bool) scalar columns from ``cols`` for the orthogonal / polynomial hybrid-FE family, which converts operands to float. Raw categorical
    / string columns (e.g. a string-coded cat 'B') would otherwise raise ``ValueError: could not convert string to float`` and the whole FE pass would be silently
    dropped. Duplicated column names (``X[c]`` -> DataFrame, ndim 2) are skipped as ambiguous. Format-agnostic (pandas / polars)."""
    from .._fe_frame_ops import fe_is_numeric_col
    return [c for c in cols if fe_is_numeric_col(X, c)]


def _dispatch_default_scorer(
    scorer: str,
    *,
    X: pd.DataFrame,
    y: np.ndarray,
    cols,
    degrees,
    basis: str,
    top_k: int,
):
    """Route a non-``plug_in`` ``fe_hybrid_orth_default_scorer`` value to the matching ``*_with_recipes`` univariate-stage builder.

    Returns the same ``(X_aug, scores_df, recipes_list)`` tuple every alternate scorer's ``with_recipes`` variant exposes. Raises ``ValueError`` on an unrecognised
    scorer string (defensive: the public validation entry point catches this in ``_validate_string_params``).
    """
    if scorer == "cmim":
        from .._orthogonal_cmim_fe import (
            hybrid_orth_mi_cmim_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "jmim":
        from .._orthogonal_jmim_fe import (
            hybrid_orth_mi_jmim_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "tc":
        from .._orthogonal_total_correlation_fe import (
            hybrid_orth_mi_tc_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "ksg":
        from .._orthogonal_ksg_mi_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_ksg_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "copula":
        from .._orthogonal_copula_mi_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_copula_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "dcor":
        from .._orthogonal_dcor_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_dcor_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "hsic":
        from .._orthogonal_hsic_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_hsic_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "lasso":
        from .._orthogonal_lasso_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_lasso_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "elasticnet":
        from .._orthogonal_elasticnet_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_elasticnet_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "auto":
        from .._orthogonal_scorer_auto_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_auto_scorer_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "ensemble":
        from .._orthogonal_scorer_auto_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_ensemble_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "meta":
        from .._orthogonal_meta_scorer_fe import (  # type: ignore[assignment]
            hybrid_orth_mi_meta_fe_with_recipes as _fn,
        )
        return _fn(X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k)
    if scorer == "auto_oracle":
        # Layer 100 — UNIFIED scorer-selection. The OracleScorerSelector resolves a concrete scorer for this dataset's fingerprint (learned-best when the oracle has
        # confident history, else the L76 cold-start cascade), then we delegate to THAT scorer's univariate builder. The bake-off that populates the oracle
        # (``benchmark_all_scorers``) runs out-of-band, so fit-time cost is one recommend + one scorer run, not the full L68 sweep.
        from .._oracle_scorer_select import OracleScorerSelector
        _selector = OracleScorerSelector()
        _resolved = _selector.recommend_scorer(X, y)
        # ``auto_oracle`` never resolves to itself / "plug_in"-by-default is routed through the plug_in builders below; any other resolved scorer recurses into its own
        # branch of this dispatcher.
        if _resolved == "plug_in":
            from .._orthogonal_univariate_fe import (  # type: ignore[assignment]
                hybrid_orth_mi_fe_with_recipes as _fn,
            )
            return _fn(
                X, y, cols=cols, degrees=degrees, basis=basis, top_k=top_k,
            )
        return _dispatch_default_scorer(
            _resolved, X=X, y=y, cols=cols, degrees=degrees,
            basis=basis, top_k=top_k,
        )
    raise ValueError(
        f"_dispatch_default_scorer: unrecognised scorer={scorer!r}. "
        f"This is a defensive bug -- ``_validate_string_params`` should "
        f"have caught the bad value before fit reached the dispatcher."
    )


#: Element types that never carry array bytes: skipped before the attribute lookup, whose miss raises and catches an AttributeError inside ``getattr`` (the ~500000 rejection-ledger
#: tuples of a 100000 x 1000 fit made the walk 0.95 s for two calls).
_NO_NBYTES_TYPES = (tuple, str, int, float, bool, type(None))


def _ndarray_nbytes(value: Any) -> int:
    """``.nbytes`` of ``value`` if it exposes one as a plain ``int``, else 0. Never raises."""
    if isinstance(value, _NO_NBYTES_TYPES):
        return 0
    _nb = getattr(value, "nbytes", None)
    return _nb if isinstance(_nb, int) else 0


def _mrmr_instance_state_size_bytes(instance: Any) -> int:
    """Best-effort byte estimate for a single fitted MRMR instance's selector + engineered-features state.

    Used by the LRU eviction byte gate (``fit_cache_max_mb``). Walks EVERY instance attribute (``vars(instance)``) rather than a hand-maintained allowlist - the
    allowlist (``mi_scores_``, ``_selectors_``, ``ranking_``, ``selected_features_``) named attributes MRMR never actually assigns (verified: grepped the whole
    ``feature_selection/filters`` tree, no ``self.mi_scores_ =`` / ``self._selectors_ =`` / ``self.ranking_ =`` / ``self.selected_features_ =`` assignment anywhere
    in the MRMR class; those are OTHER selectors' attribute names), so the estimator returned ~0 on a realistic fitted instance and the ``fit_cache_max_mb``
    eviction loop never fired. A generic walk self-corrects as new fit-time state (``_engineered_continuous_``, ``fe_rejection_ledger_``, ``mrmr_gains_``,
    provenance dicts, ...) gets added, instead of silently drifting stale. For each attribute: a direct ndarray counts its ``.nbytes``; a dict counts ``.nbytes`` of
    any ndarray-valued entry (dict-of-ndarray, e.g. ``_engineered_continuous_``); a list/tuple counts ``.nbytes`` of any ndarray element (list-of-ndarray).
    Non-array attributes (scalars, strings, small config, DataFrame/Series references) are skipped - MRMR does not retain the fit-time X/y as instance attributes,
    so this stays scoped to the estimator's OWN state, matching the byte gate's intent (bound the cache's aggregate footprint), without paying ``pickle.dumps`` cost
    on every eviction probe.
    """
    total = 0
    try:
        # ``.copy()`` (a single C-level bulk operation that never releases the GIL mid-call), NOT ``list(vars(instance).values())`` -- the latter still walks the LIVE
        # dict via the normal iterator protocol (checked against a mutation counter on every ``next()``) and can raise the exact same ``RuntimeError: dictionary changed
        # size during iteration`` while building the list that ``.copy()`` avoids by not using that protocol at all. This is a best-effort byte estimate called from
        # inside the process-wide cache lock while other in-flight fits on OTHER instances proceed unlocked (the lock only ever serialised the ``_FIT_CACHE`` container
        # itself, never a stored value's own further attribute writes) -- a cross-thread interleaving that adds/removes an attribute on THIS instance mid-walk raised the
        # RuntimeError on the live view (reproduced live via ``test_concurrent_real_fits_no_exception_and_bounded_cache``, intermittent -- not fully closed by relocating
        # the cache-store site to publish only a fully-finalised instance, since ``vars()`` gives no atomicity guarantee against ANY concurrent write to this specific
        # object). Worst case with the snapshot is a slightly stale byte estimate, already the documented "best-effort" contract.
        _attrs = vars(instance).copy()
    except TypeError as _exc:
        logger.debug("_mrmr_instance_state_size_bytes fell back to its default after %s", type(_exc).__name__)
        return 0
    for _v in _attrs.values():
        try:
            _nb = _ndarray_nbytes(_v)
            if _nb:
                total += _nb
                continue
            if isinstance(_v, dict):
                for _vv in _v.values():
                    total += _ndarray_nbytes(_vv)
            elif isinstance(_v, (list, tuple)):
                for _item in _v:
                    total += _ndarray_nbytes(_item)
        except Exception as e:  # nosec B112 - swallow converted to debug-log, non-fatal by design
            logger.debug("suppressed in _helpers.py _mrmr_instance_state_size_bytes: %s", e)
            continue
    return total


def _prune_engineered_continuous_store(instance: Any, cols: Sequence[str], selected_vars: Iterable[int]) -> int:
    """Drop ``_engineered_continuous_`` entries for engineered columns that did not survive the latest mRMR redundancy screen, so the fit-time scratch store
    (full-length arrays, one per engineered column ever produced) does not grow unboundedly across FE rounds instead of shrinking back down each round.

    Safe by construction (see ``_step_pool.build_fe_operand_pool``): the synergy-bootstrap / GBM-seeder / gradient-interaction pool-widening proposers that could
    resurrect an UNSELECTED column into a later round's FE operand pool only ever fire on the very FIRST FE step (``num_fs_steps == 0``, before any engineered
    column exists) and only ever add RAW (not engineered) columns. From the second FE step onward the operand pool passed to ``check_prospective_fe_pairs`` is
    exactly ``selected_vars`` (further narrowed by ``fe_ntop_features``/categorical/``factors_to_use``, never widened) - so any engineered column absent from the
    FRESH ``selected_vars`` a screen just produced can never again be read as an operand for the rest of the fit. Call this right after ``screen_predictors``
    finalises ``selected_vars`` for a round, before the next ``_run_fe_step`` call reads the store.

    Returns the number of entries dropped (0 when the store is empty/absent or nothing qualifies for pruning).
    """
    store = getattr(instance, "_engineered_continuous_", None)
    if not store:
        return 0
    keep_names = {cols[i] for i in selected_vars if 0 <= int(i) < len(cols)}
    drop_names = [nm for nm in store if nm not in keep_names]
    for nm in drop_names:
        del store[nm]
    return len(drop_names)


def _mrmr_cache_bytes_total() -> int:
    """Sum of state bytes across every cached MRMR instance in MRMR._FIT_CACHE."""
    from mlframe.feature_selection.filters.mrmr import MRMR
    return sum(_mrmr_instance_state_size_bytes(_v) for _v in MRMR._FIT_CACHE.values())


# Cap the stored screening-matrix footprint (rows). The replay state is a per-fit diagnostic substrate; on the 8GB-shared box a multi-million-row binned matrix
# would be wasteful. A few thousand rows give a stable bootstrap frequency.
MAX_STABILITY_REPLAY_ROWS = 4000


def _build_stability_replay_state(
    self, *, data, cols, nbins, target_indices, selected_vars, engineered_recipes,
) -> None:
    """Persist a compact REPLAY substrate for ``MRMR.selection_stability_report``.

    Stores (a) the already-discretised candidate bin codes (target column excluded) row-subsampled to ``MAX_STABILITY_REPLAY_ROWS``, (b) the target codes, (c) the
    per-candidate selection outcome mask, and (d) for each ``unary_binary`` engineered recipe the frozen engineered + source-operand bin codes so recipe survival
    can be replayed with the #15 held-out uplift-gate statistic. No copy of the raw frame, no recipe re-application: bootstrap resampling reads these frozen bins
    only - the #15 "replay not refit" contract.
    """
    data = np.asarray(data)
    n_rows = int(data.shape[0])
    n_cols = int(data.shape[1])
    if n_rows < 2 or n_cols < 2:
        self._stability_replay_state_ = None
        return

    t_idx = int(np.asarray(target_indices).ravel()[0])
    cols = list(cols)
    _col_of_name = {str(nm): c for c, nm in enumerate(cols)}

    # ``selected_vars`` arrives in feature_names_in_ INDEX SPACE (the fit body rebinds it to ``original_indices`` before _assign_support runs), while ``cols`` is
    # categorize_dataset's output: it carries the injected target column, every engineered column, and a categorical-first reorder. Indexing one with the other
    # silently named the wrong columns in ``selection_stability_report`` -- it does not raise, it returns a plausible table. Translate through NAMES instead, which is
    # the only space both sides agree on. Engineered selections live in ``_engineered_features_`` (they are absent from feature_names_in_ entirely, so the old index
    # set could never have contained them either).
    _selected_names: list[str] = []
    _fni = getattr(self, "feature_names_in_", None)
    if _fni is not None:
        _fni = np.asarray(_fni)
        _selected_names.extend(str(_fni[int(v)]) for v in np.asarray(selected_vars, dtype=np.intp).ravel() if 0 <= int(v) < _fni.shape[0])
    _selected_names.extend(str(nm) for nm in (getattr(self, "_engineered_features_", None) or []))
    sel_set = {_col_of_name[nm] for nm in _selected_names if nm in _col_of_name}

    cand_cols = [c for c in range(n_cols) if c != t_idx]
    cand_names = [str(cols[c]) for c in cand_cols]
    selected_mask = np.array([c in sel_set for c in cand_cols], dtype=bool)

    rng = np.random.default_rng(int(getattr(self, "random_seed", 0) or 0))
    if n_rows > MAX_STABILITY_REPLAY_ROWS:
        row_idx = np.sort(rng.choice(n_rows, size=MAX_STABILITY_REPLAY_ROWS, replace=False))
    else:
        row_idx = np.arange(n_rows)

    cand_codes = np.ascontiguousarray(data[np.ix_(row_idx, np.asarray(cand_cols, dtype=np.int64))], dtype=np.int32)
    y_codes = np.ascontiguousarray(data[row_idx, t_idx], dtype=np.int32)

    # Per-recipe frozen bin codes for the unary_binary survival replay. ``data`` already carries every engineered column the screen scored, keyed by name in ``cols``;
    # the recipe's source operands are likewise present (raw or nested).
    name_to_col = _col_of_name  # same map the selection translation above already built
    _recipes = engineered_recipes or {}
    if isinstance(_recipes, (list, tuple)):
        _recipes = {getattr(r, "name", str(i)): r for i, r in enumerate(_recipes)}
    recipe_replay: dict = {}
    for nm, r in _recipes.items():
        if getattr(r, "kind", None) != "unary_binary":
            continue
        eng_c = name_to_col.get(str(nm))
        if eng_c is None:
            continue
        src = tuple(getattr(r, "src_names", ()) or ())
        a_c = name_to_col.get(str(src[0])) if len(src) >= 1 else None
        b_c = name_to_col.get(str(src[1])) if len(src) >= 2 else None
        _rx = getattr(r, "extra", None) or {}
        alt = any(
            _k in _rx for _k in (
                "prewarp_a_coef", "prewarp_b_coef",
                "gate_med_a_median", "gate_med_b_median",
            )
        )
        recipe_replay[str(nm)] = {
            "eng_codes": np.ascontiguousarray(data[row_idx, eng_c], dtype=np.int32),
            "a_codes": None if a_c is None else np.ascontiguousarray(data[row_idx, a_c], dtype=np.int32),
            "b_codes": None if b_c is None else np.ascontiguousarray(data[row_idx, b_c], dtype=np.int32),
            "alt": bool(alt),
        }

    self._stability_replay_state_ = {
        "cand_codes": cand_codes,
        "cand_names": cand_names,
        "selected_mask": selected_mask,
        "y_codes": y_codes,
        "recipe_replay": recipe_replay,
    }

_SUBSAMPLE_LOCK = threading.Lock()
_SUBSAMPLE_CACHE: dict = {"X": None, "idx": None, "X_sub": None, "tok": None}
#: The last gather of a ROOT frame (one with no appended-column lineage). Concurrent stages alternate between the raw frame and frames with columns appended, and the one slot above
#: evicted the raw cut each time: the 100000 x 1000 fit gathered the same 1000 columns at the same rows six times (0.69 s). This slot keeps it while the frame lives.
_LINEAGE_MAX_DEPTH = 64
_LARGE_REPLAY_BYTES = 1 << 30
"""Full-n bytes (float32) of a family's replayed winners past which ``fe_decide_on_subsample`` names the family at warning level."""
_SUBSAMPLE_ROOT: dict = {"X": None, "idx": None, "X_sub": None, "tok": None}


def _same_rows(a: Any, b: Any) -> bool:
    """Whether two row-index arrays name the same rows in the same order: the object itself, or equal values (every family builds its own array of the fit's one draw, 30000 integers: 30 us to compare)."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    try:
        return bool(np.array_equal(a, b))
    except (TypeError, ValueError) as exc:  # an array-like that cannot be compared is another draw: a full gather, never a wrong frame
        log_throttle(logger, "_helpers.same_rows", logging.WARNING, "row indices could not be compared (%s: %s); the subsample is gathered in full", type(exc).__name__, exc)
        return False


def _extended_subsample(c: dict, X: Any, idx: np.ndarray) -> Any:
    """The subsample of ``X`` built from the cached subsample of its parent when ``X`` is that parent with columns appended (``fe_append_columns``), else ``None``.

    Every family that engineers columns hands the next one a frame that is the old frame plus those columns, and each decision gathered all ~1000 raw columns again (0.6 s a decision, 22 s over the 36
    decisions of a 500000 x 1000 fit). Only the appended columns are gathered; the rest are the cached ones. The result is the frame a full gather gives (same columns in the same order, same dtypes),
    else ``None`` and the caller gathers in full."""
    from .._fe_frame_ops import appended_lineage, fe_subsample_to_pandas, is_pandas

    cached = c["X_sub"]
    if cached is None or not _same_rows(c["idx"], idx) or c.get("tok") is None or not is_pandas(X):
        return None
    # matched by token, not by the frame: the fit rebinds ``X`` to the child, so the parent is usually collected by the time the child is read, and a parent that was never gathered
    # is walked through to the nearest ancestor that was (a family that appends twice before the next decision)
    from .._fe_frame_ops import frame_token

    lineage = appended_lineage(X)
    tok = frame_token(X) if lineage is not None else None
    names: list = []
    depth = 0
    while tok is not None and tok.parent is not None and depth < _LINEAGE_MAX_DEPTH:
        names = list(tok.names) + names
        tok = tok.parent
        depth += 1
        if tok is c["tok"]:
            break
    else:
        return None
    if tok is not c["tok"]:
        return None
    if list(X.columns) != list(cached.columns) + names or len(set(names)) != len(names):
        return None
    try:
        # the rows of the appended columns come from the small frame they were appended from, not from ``X``: the first column selection of a freshly concatenated frame rebuilds pandas' block bookkeeping
        added = lineage[2] if depth == 1 and lineage is not None and lineage[2] is not None else X[names]
        return pd.concat([cached, fe_subsample_to_pandas(added, idx)], axis=1)
    except Exception as exc:  # best-effort speed-up: a full gather is always right
        log_throttle(logger, "_helpers.extended_subsample", logging.INFO, "incremental subsample failed (%s: %s); gathering in full", type(exc).__name__, exc)
        return None


def _slot_holds(slot: dict, X: Any, idx: np.ndarray) -> bool:
    """Whether the cache ``slot`` holds the gather of this ``X`` (the same object) at the rows ``idx``."""
    return slot["X"] is not None and slot["X"]() is X and _same_rows(slot["idx"], idx) and slot["X_sub"] is not None


def _is_root_frame(X: Any) -> bool:
    """Whether ``X`` is not a frame made by appending columns to another (the raw frame of the fit)."""
    from .._fe_frame_ops import appended_lineage

    return appended_lineage(X) is None


def _gathered_subsample(X: Any, y: Any, idx: np.ndarray) -> "tuple[Any, np.ndarray]":
    """The rows ``idx`` of ``X`` as a pandas frame and of ``y``, the frame gathered once for the fit and shared by every family that decides on the same draw.

    The last gather is kept while the same ``X`` (held weakly, so the training frame is not kept alive) and the same index array come back. Each caller gets a shallow copy of the frame, so a family
    that adds a column to its subsample does not change what the next family reads. ``y`` is cut every time: the families hand over their own encodings of it, and the cut is a few thousand values.
    """
    from .._fe_frame_ops import fe_subsample_to_pandas, frame_token

    y_sub = np.asarray(y)[idx]
    with _SUBSAMPLE_LOCK:
        c = next((slot for slot in (_SUBSAMPLE_CACHE, _SUBSAMPLE_ROOT) if _slot_holds(slot, X, idx)), None)
        if c is None:
            c = _SUBSAMPLE_CACHE
            extended = _extended_subsample(c, X, idx)
            if extended is None:
                extended = _extended_subsample(_SUBSAMPLE_ROOT, X, idx)
            c["X_sub"] = fe_subsample_to_pandas(X, idx) if extended is None else extended
            c["idx"] = idx
            c["X_sub"].attrs[ROWS_ATTR] = _rows_signature(idx)
            try:
                c["X"] = weakref.ref(X)
                c["tok"] = frame_token(X)
            except TypeError:  # an object that cannot be weakly referenced is gathered every time
                c["X"] = None
                c["tok"] = None
                return c["X_sub"], y_sub
            if _is_root_frame(X):  # a raw frame's cut is also kept in the root slot, which the frames with appended columns do not evict
                _SUBSAMPLE_ROOT.update(X=c["X"], idx=idx, X_sub=c["X_sub"], tok=c["tok"])
        sub_frame = c["X_sub"].copy(deep=False)
        sub_frame.attrs[ROWS_ATTR] = c["X_sub"].attrs.get(ROWS_ATTR)
        return sub_frame, y_sub


def _rows_signature(idx: np.ndarray) -> str:
    """A short signature of the row positions ``idx``: the columns of a frame gathered at the same rows from the same fit share device copies in the frame store."""
    from mlframe.utils.disk_cache import hash_array_content

    return str(hash_array_content(np.ascontiguousarray(idx)))


def _group_and_number(recipe: Any) -> dict:
    """The sources of a group-statistic winner as arguments of its family: the group column(s) and the numeric column (the recipe's ``src_names`` are the groups, then the number)."""
    return {"group_cols": tuple(recipe.src_names[:-1]), "num_cols": (recipe.src_names[-1],)}


def refit_winners(fn: Callable[..., tuple], narrow: Callable[[Any], dict], **open_gates: Any) -> Callable[..., tuple]:
    """``refit`` for :func:`fe_decide_on_subsample` of a group-statistic family: the winners computed again on all rows by the family itself.

    ``narrow(recipe)`` gives the arguments that restrict ``fn`` to the sources of that winner (its group and numeric columns); ``open_gates`` replace the family's selection gates
    (top-k and the score floors) so that every candidate of the narrowed call is returned, and the winners are picked out by name. The call keeps all the family's other arguments (``kwargs`` of the
    original call), so the winner's tables are the ones a full-data run of the family produces for it. A winner the call does not return raises, which sends the caller to the full-data decision.
    """

    def refit(X: Any, y: Any, recipes: list, kwargs: dict) -> "tuple[dict, list]":
        """Columns (by name) and recipes of ``recipes`` computed on all rows of ``X``."""
        by_source: dict = {}
        for r in recipes:
            by_source.setdefault(tuple(sorted((k, tuple(v)) for k, v in narrow(r).items())), []).append(r.name)
        columns: dict = {}
        fitted: dict = {}
        for source, names in by_source.items():
            out = fn(X, y, **{**kwargs, **{k: list(v) for k, v in source}, **open_gates})
            X_full, full_recipes = out[0], out[2]  # the family's own layout: (frame, appended, recipes, ...)
            by_name = {fr.name: fr for fr in full_recipes}
            for name in names:
                fitted[name] = by_name[name]
                columns[name] = np.asarray(X_full[name])
        return columns, [fitted[r.name] for r in recipes]

    return refit


def _recipes_last(fn: Callable[..., tuple], position: int) -> Callable[..., tuple]:
    """``fn`` with the recipe list of its result moved from ``position`` to the end (the layout ``fe_decide_on_subsample`` works on)."""

    @functools.wraps(fn)
    def canonical(X_in: Any, y_in: Any, **kw: Any) -> tuple:
        """The family's result with its recipe list last."""
        out = fn(X_in, y_in, **kw)
        return (*out[:position], *out[position + 1 :], out[position])

    return canonical


def fe_subsample_kwargs(self: Any) -> dict:
    """The arguments of ``fe_decide_on_subsample`` that every FE family shares: the fit's one row draw, its size and the seed of the legacy draw."""
    return {
        "subsample_n": int(getattr(self, "fe_check_pairs_subsample_n", 0) or 0),
        "subsample_seed": int(getattr(self, "random_seed", 0) or 0),
        "shared_subsample_idx": getattr(self, "_fe_shared_subsample_idx", None),
    }


@fe_timed("stage:decide_on_subsample")
def _subsample_row_index(n: int, subsample_n: Any, subsample_seed: int, shared_subsample_idx: "np.ndarray | None") -> "np.ndarray | None":
    """Sorted row indices of the decision subsample, or ``None`` when the family should run on the full frame (subsampling disabled or the frame already small).

    Prefers the fit's ONE shared row-index draw when it is valid (so a closed-form family scores the SAME rows as the pair-search / polynom / sufficiency floor); otherwise draws
    ``subsample_n`` rows with the legacy seeded generator."""
    shared = None
    if shared_subsample_idx is not None:
        try:
            candidate = np.asarray(shared_subsample_idx)
            if candidate.ndim == 1 and 0 < candidate.shape[0] < n and int(candidate.max()) < n:
                shared = candidate.astype(np.int64, copy=False)
        except Exception as e:
            logger.warning("shared_subsample_idx validation/cast failed: %s", e)
            shared = None
    if shared is not None:
        return shared
    if not (isinstance(subsample_n, int) and 0 < subsample_n < n):
        return None
    return np.sort(np.random.default_rng(int(subsample_seed)).choice(n, size=int(subsample_n), replace=False))


def _warn_large_replay(fit_with_recipes_fn: Any, n_recipes: int, n: int) -> None:
    """Name at warning level a family whose replayed winners take more than ``_LARGE_REPLAY_BYTES`` at full n (float32): thousands of winners, whose full-n columns the fit
    then holds."""
    full_bytes = int(n_recipes) * int(n) * 4
    if full_bytes > _LARGE_REPLAY_BYTES:
        name = getattr(fit_with_recipes_fn, "__name__", "FE family")
        log_throttle(
            logger, f"fe_decide_large_replay.{name}", logging.WARNING,
            "fe_decide_on_subsample: %s keeps %d winner(s); their full-n replay takes %.1f GB", name, n_recipes, full_bytes / 1e9,
        )


def fe_decide_on_subsample(
    fit_with_recipes_fn: Callable[..., tuple],
    X: Any,
    y: Any,
    *,
    subsample_n: int = 0,
    subsample_seed: int = 42,
    shared_subsample_idx: np.ndarray | None = None,
    recipes_at: int = -1,
    refit: "Callable[..., tuple] | None" = None,
    frameless: bool = False,
    **kwargs: Any,
) -> tuple:
    """Run an ``*_with_recipes`` FE family on a row-SUBSAMPLE for its DECISION, then rebuild the chosen columns at FULL n by replaying the returned recipes.

    ``recipes_at``: index of the recipe list in the tuple the family returns (default: last). A family that returns ``(X, appended, recipes, scores)`` passes ``recipes_at=2``; the result
    then has the family's own layout, so the call site changes only by routing the call through this function.

    ``frameless``: for a closed-form family that returns ``(appended, recipes)`` and no frame (its caller builds the columns from the recipes on all rows): the family runs on the subsample and its result is
    returned as it is.

    ``refit``: for a family whose recipes carry statistics fitted on the rows they saw (group tables, lookups), replaying the subsample's recipes would apply tables fitted on the subsample. A
    ``refit(X, y, recipes, kwargs)`` returning ``(columns by name, recipes)`` computes the winners again on ALL rows instead (see :func:`refit_winners`); any failure falls back to the full-data decision.

    CORRECTNESS BOUNDARY - CLOSED-FORM families ONLY. This wrapper rebuilds the output by REPLAYING each recipe (``apply_recipe`` = the transform-time path). That
    equals the fit-time column ONLY when the engineered column is a PURE FUNCTION of x (the orthogonal-polynomial / Fourier / spline basis families: orth univariate
    / pair / triplet / quadruplet / extra-basis / the alternate-scorer variants, whose recipe is a closed-form basis eval). Do NOT use it for families whose
    fit-time output is an OUT-OF-FOLD / data-dependent encoding - e.g. ``binned_numeric_agg`` (k-fold OOF target-mean/stat encoding): replaying its recipe uses
    full-train cell stats, which is the LEAKY transform-time value, not the OOF fit-time column. Such families must subsample only their pair/edge DECISION while
    keeping the OOF stat computation at full n (a per-family change, not this wrapper). MDLP / discretization edge selection is likewise a separate
    (edges-then-searchsorted) integration.

    The MRMR FE families historically ranked/selected on the FULL training frame, while the pair-search (``check_prospective_fe_pairs``) decides on a ~30k row
    subsample and replays winners at full n. This wrapper gives every CLOSED-FORM family the SAME treatment WITHOUT editing each function: it calls
    ``fit_with_recipes_fn`` on the seeded subsample (so the CPU-heavy MI / detection sweep sees ~subsample_n rows, not n), then replays each returned
    ``EngineeredRecipe`` on the full X via :func:`apply_recipe`. The recipes are closed-form, so the appended columns equal a full-data fit GIVEN the same winners
    - selection-equivalence is validated by the FE pins.

    Output-safety fallbacks (return the FULL-data call, never lose columns):
      * subsample disabled / frame already small (``subsample_n`` <= 0 or >= n);
      * the family returned NO recipes (nothing replayable);
      * a winner column has no replayable recipe (partial coverage) - rather than silently drop it, fall back to the full-data decision for the whole family.
    Any per-recipe replay error also triggers the full-data fallback.
    """
    if recipes_at != -1:
        *head, recipes = fe_decide_on_subsample(
            _recipes_last(fit_with_recipes_fn, recipes_at), X, y, subsample_n=subsample_n, subsample_seed=subsample_seed, shared_subsample_idx=shared_subsample_idx, refit=refit, **kwargs
        )
        return (*head[:recipes_at], recipes, *head[recipes_at:])
    n = len(X)
    from .._fe_frame_ops import fe_to_pandas
    _idx = _subsample_row_index(n, subsample_n, subsample_seed, shared_subsample_idx)
    if _idx is None:
        return fit_with_recipes_fn(fe_to_pandas(X), y, **kwargs)
    # Format-agnostic subsample: pandas -> .iloc, polars -> native gather + to_pandas on the SMALL subsample only (the
    # family decision bodies are pandas-native). Materialises ~len(_idx) rows, never the full frame - so a 100+ GB polars
    # frame is not duplicated, and every FE family now runs on polars input (previously skipped by isinstance guards).
    _t_gather = perf_counter()
    _X_sub, _y_sub = _gathered_subsample(X, y, _idx)
    record_fe_family_wall("stage:decide_gather", perf_counter() - _t_gather)
    # Arity-agnostic: every ``*_with_recipes`` family returns the augmented frame FIRST and the recipe list LAST (3-tuple (X, scores, recipes) for univariate / extra
    # / triplet / scorers; 4-tuple (X, uni_sc, cross_sc, recipes) for the pair family). Preserve the middle elements verbatim.
    _t_call = perf_counter()
    _ret = fit_with_recipes_fn(_X_sub, _y_sub, **kwargs)
    record_fe_family_wall("stage:decide_family_call", perf_counter() - _t_call)
    if frameless:
        return _ret
    if not (isinstance(_ret, tuple) and len(_ret) >= 2):
        logger.warning(
            "fe_decide_on_subsample: %s returned an unexpected shape on the %d-row subsample; re-running the DECISION "
            "on the FULL %d rows (this is the costly full-n path the subsample was meant to avoid).",
            getattr(fit_with_recipes_fn, "__name__", "FE family"), len(_idx), n,
        )
        return fit_with_recipes_fn(fe_to_pandas(X), y, **kwargs)  # unexpected shape -> full call
    X_aug_sub, recipes, _middle = _ret[0], _ret[-1], _ret[1:-1]
    _appended_sub = [c for c in X_aug_sub.columns if c not in _X_sub.columns]
    # EMPTY RESULT is a VALID decision, not a coverage failure: when the subsample DECISION engineered no columns, the family simply found nothing worth adding for
    # this target - re-running the whole (expensive) decision on the full n would just re-discover "nothing" at full cost (this was the 3x full-n FE re-run wasting
    # minutes on TVT, where the orth pair/triplet/quadruplet families legitimately find no uplift). Return X unchanged (no columns to replay) with the subsample's
    # middle payload + empty recipes; DO NOT pay the full-n path for an empty set.
    if not _appended_sub:
        return (X, *_middle, recipes)
    # Partial recipe coverage (SOME columns appended but not all have a replayable recipe) -> full-data decision (correctness over speed). Surfaced (not silent):
    # worth fixing at the family (incomplete recipe emission), not paying the full-n cost each fit.
    if not recipes or len({r.name for r in recipes}) < len(_appended_sub):
        logger.warning(
            "fe_decide_on_subsample: %s produced %d engineered column(s) on the %d-row subsample but only %d replayable "
            "recipe(s); re-running the DECISION on the FULL %d rows (costly full-n path -- the subsample bypass is lost).",
            getattr(fit_with_recipes_fn, "__name__", "FE family"),
            len(_appended_sub), len(_idx), len({r.name for r in (recipes or [])}), n,
        )
        return fit_with_recipes_fn(fe_to_pandas(X), y, **kwargs)
    from ..engineered_recipes import apply_recipe
    from .._fe_frame_ops import fe_append_columns
    _warn_large_replay(fit_with_recipes_fn, len(recipes), n)
    _full_cols: dict = {}
    r = None  # the recipe being replayed, for the message of a failure
    try:
        # apply_recipe is format-agnostic (per-column _extract_column), so full-n replay reads polars/pandas/ndarray operands as views - no whole-matrix copy. the recipes
        # evaluate in float64 (their fit/replay contract); the fit keeps the replayed column at its own float dtype (float32 by default): 40 MB instead of 80 MB per
        # column at 10 million rows, where these columns were the bulk of the fit's resident memory (MLFRAME_FE_REPLAY_KEEP_F64=1 keeps float64)
        _store = _replay_store_dtype()
        _t_replay = perf_counter()
        if refit is not None:
            _full_cols, recipes = refit(X, y, recipes, kwargs)
        else:
            _defer = _replay_is_deferred(X, _store)
            _eager = []
            for r in recipes:
                _lazy_col = _deferred_replay_column(r, X, _store, (_idx, _X_sub)) if _defer else None
                if _lazy_col is not None:
                    _full_cols[r.name] = _lazy_col
                else:
                    _full_cols[r.name] = None  # keeps the recipe order of the appended columns
                    _eager.append(r)
            r = None
            failed: list = []

            def _replay(recipe: Any) -> Any:
                """The full-length column of one winner at the fit's dtype; the recipes are independent closed-form replays (numpy and nogil kernels), so they run on the edge pool."""
                try:
                    _v = np.asarray(apply_recipe(recipe, X))
                except Exception:
                    failed.append(recipe)
                    raise
                # Intentional float64: narrows only a float64 replay result to the fit's dtype
                return _v.astype(_store, copy=False) if (_store is not None and _v.dtype == np.float64) else _v

            from .._edge_pool import map_on_edge_pool

            try:
                for _rec, _vals in zip(_eager, map_on_edge_pool(_replay, _eager, min_items=4)):
                    _full_cols[_rec.name] = _vals
            except Exception:
                r = failed[0] if failed else None
                raise
        record_fe_family_wall("stage:decide_replay", perf_counter() - _t_replay)
    except Exception as exc:
        logger.warning(
            "fe_decide_on_subsample: %s: full-n replay failed for %r (%s: %s); falling back to full-data decision.",
            getattr(fit_with_recipes_fn, "__name__", "FE family"), getattr(r, "name", "?"), type(exc).__name__, exc,
        )
        return fit_with_recipes_fn(fe_to_pandas(X), y, **kwargs)
    # Append the engineered columns in X's OWN framework (polars with_columns / pandas concat) - only the new columns are materialised, never a copy of X.
    X_aug = fe_append_columns(X, _full_cols)
    return (X_aug, *_middle, recipes)


def _replay_is_deferred(X: Any, store: Any) -> bool:
    """Whether the winners of a decision are kept as recipes and replayed when read: a pandas frame of at least ``MLFRAME_FE_LAZY_REPLAY_MIN_ROWS`` rows whose engineered columns are kept in float32."""
    from .._lazy_engineered import lazy_replay_min_rows

    floor = lazy_replay_min_rows()
    return bool(floor > 0 and store is not None and np.dtype(store) == np.float32 and hasattr(X, "iloc") and len(X) >= floor)


def _deferred_replay_column(recipe: Any, X: Any, store: Any, subsample: "tuple[np.ndarray, Any] | None" = None) -> Any:
    """The winner ``recipe`` as a :class:`LazyEngineeredColumn` replayed on ``X`` when it is read, or ``None`` when its values are not floats (codes keep their own dtype and are replayed now).

    The recipe is tried on the first rows first, so a recipe that cannot be replayed fails here, at the decision, as the eager replay did, and the family falls back to the full-data decision.

    ``subsample`` is the decision subsample ``(sorted row index, the frame of those rows)``: with the bin pool on (``MLFRAME_FE_LAZY_BIN_POOL``) the column holds the recipe's values on those rows and
    can replay any row block, so the discretisation reads int8 codes streamed block by block instead of the full-length values (see ``_lazy_bin_pool``)."""
    from ..engineered_recipes import apply_recipe
    from .._lazy_bin_pool import bin_pool_enabled
    from .._lazy_engineered import LazyEngineeredColumn

    head = np.asarray(apply_recipe(recipe, X.iloc[: min(len(X), 2048)]))
    if head.dtype.kind != "f":
        return None
    pool = subsample is not None and bin_pool_enabled()
    sub_idx = sub_values = None
    if pool and subsample is not None:
        sub_idx = np.asarray(subsample[0], dtype=np.int64)
        sub_values = np.asarray(apply_recipe(recipe, subsample[1])).astype(store, copy=False)
        if sub_values.shape[0] != sub_idx.shape[0] or not bool(np.all(np.diff(sub_idx) > 0)):
            sub_idx = sub_values = None

    def compute_block(start: int, stop: int) -> np.ndarray:
        """The replay on the rows ``start:stop`` alone."""
        return np.asarray(apply_recipe(recipe, X.iloc[start:stop])).astype(store, copy=False)

    def compute() -> np.ndarray:
        """The replay of the recipe on every row, in the dtype the eager replay stored."""
        return np.asarray(apply_recipe(recipe, X)).astype(store, copy=False)

    def compute_head(rows: int) -> np.ndarray:
        """The replay on the first ``rows`` rows alone (what a slice of the column at the top of a frame reads, without the full-length replay)."""
        return np.asarray(apply_recipe(recipe, X.iloc[:rows])).astype(store, copy=False)

    return LazyEngineeredColumn(compute, len(X), head_replay=compute_head, block_replay=compute_block if pool else None, sub_idx=sub_idx, sub_values=sub_values)


def _replay_store_dtype() -> Any:
    """The dtype full-n replayed engineered columns are kept at in the fit's frame: the fit's float dtype when it is narrower than double, else ``None`` (kept as returned)."""
    import os

    if os.environ.get("MLFRAME_FE_REPLAY_KEEP_F64", "0").strip() == "1":
        return None
    from .._fe_usability_signal import _crit_np_dtype

    dt = np.dtype(_crit_np_dtype())
    return dt if dt.itemsize < 8 else None


def _pgn_raw_budget(ceiling: int, n_engineered: int) -> int:
    """Raw-feature budget under the p>=n FP-control cap: the total ``ceiling`` (= ``max(20, p//3)``) minus the engineered survivors that already reach the transform
    output, floored at 0. Engineered features are charged against the ceiling so the p>=n total (raw + engineered) never exceeds it; a higher ``n_engineered``
    therefore tightens the raw budget. Pulled out as a pure function so the cap arithmetic is unit-testable in isolation. Shared by ``_assign_support`` and
    ``_assign_support_tail`` (moved here 2026-08-15 when the latter was split off, to avoid a circular import between the two sibling files)."""
    return max(0, int(ceiling) - int(n_engineered))


def _frame_nbytes(X: Any) -> int:
    """``X.memory_usage(index=False, deep=False).sum()`` of a pandas frame, summed over its blocks (``memory_usage`` built a Series per column: 0.63 s at 10000 columns); a polars frame's
    ``estimated_size``; 0 for anything else."""
    blocks = getattr(getattr(X, "_mgr", None), "blocks", None)
    if blocks is not None and hasattr(X, "memory_usage"):
        return int(sum(int(b.values.nbytes) for b in blocks))
    if hasattr(X, "memory_usage"):
        return int(X.memory_usage(index=False, deep=False).sum())
    return int(getattr(X, "estimated_size", lambda: 0)())


def collect_garbage_if_frame_is_large(X: Any) -> bool:
    """Run ``gc.collect`` before discretisation only when the frame is at least 1/64 of the free RAM (the pass bounds the peak RSS and costs ~0.17 s of a 100000 x 100 fit, whose 80 MB frame stays below that on a 16 GB host).

    Returns whether the collection ran."""
    import gc

    try:
        frame_bytes = _frame_nbytes(X)
        collect = frame_bytes * 8 >= host_memory()[0] // 8
    except Exception as _exc:
        logger.warning("frame-size probe failed, collecting garbage unconditionally: %s", _exc)
        collect = True
    if collect:
        gc.collect()
    return collect
