"""Anchor-building phase of ``drop_redundant_raw_operands`` (``_fe_raw_redundancy_drop.py``).

Carved out to keep the parent module under the 1k LOC ceiling. Holds everything the per-raw DPI-trap / redundancy verdict loop needs BEFORE it can score a
single raw operand: the raw-consumer index, the equi-frequency target/engineered binning (with optional GPU-resident device twins), the per-raw marginal-signal
cache/tests, the "which engineered survivors are true multi-source combinations" (DPI-trap) classification, and the BUG1 nested clean-sub-expression
conditioning anchors. Returns a ``SimpleNamespace`` bundling both the resolved data AND the closures (``_raw_codes`` / ``_raw_dev`` / ``_raw_marginal`` / ...)
the caller's per-raw loop still needs to call, since the residency cache + binning caches they close over are private to this build phase.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np
from mlframe._finite import all_finite
from ._fe_usability_signal import _crit_np_dtype

from mlframe.utils.log_throttle import log_throttle
from ._fast_host_ops import count_distinct_int
from ._lazy_host_codes import LazyHostCodes, host_as, length_of
from ._fe_raw_redundancy_helpers import _excess_and_floor, _recipe_subexprs, _subexpr_continuous
from types import SimpleNamespace as _SimpleNamespace
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# Split an engineered name into identifier tokens (``div(sqr(a),abs(b))`` -> {div, sqr, a, abs, b}); the raw operands are the tokens that are raw columns.
_TOKEN_SPLIT = re.compile(r"[^A-Za-z0-9_]+")

# Equi-frequency bins for raw / engineered / target columns (mirrors ``_BINS`` in the parent module).
_BINS = 10

# Conditioning-support fragmentation guard divisor (mirrors ``_SUPPORT_FRAG_DIVISOR`` in the parent module).
_SUPPORT_FRAG_DIVISOR = 5


@oom_resilient
def build_raw_redundancy_anchors(
    *,
    data: np.ndarray,
    cols: Sequence[str],
    sel: list,
    raw_name_set: set,
    y_binned: np.ndarray,
    y_continuous: Optional[np.ndarray],
    engineered_continuous: Optional[dict],
    replayable_eng_names: Optional[set],
    recipes: Optional[dict],
    raw_X: Any,
    seed: int,
    verbose: int,
    n_rows: int,
    gate_resident: bool,
) -> SimpleNamespace:
    """Build the anchor/consumer/binning context ``drop_redundant_raw_operands`` scores each raw against.

    Returns a namespace with ``early_return`` set to ``(sel, [])`` when the degenerate/guard paths short-circuit (no engineered or raw survivors, no replayable
    anchor, no consumer map) - the caller must check it first and return immediately when non-``None``. Otherwise every field the per-raw loop needs is populated.
    """
    st = _SimpleNamespace()  # long-lived locals of this function (see the stage helpers below)
    _gate_resident = gate_resident

    _dev_from_cont = _build_raw_redundancy_step1_def_dev_cont(_gate_resident)

    def _dev_from_codes(_codes) -> Any:
        """RESIDENT int64 codes for an ALREADY-BINNED host int column (the lossy ``data`` screening codes), uploaded ONCE and kept resident so the scored candidate's
        device sites read it without re-crossing H2D. Routed through the content-keyed resident cache (``cmi_cand_x``), so the SAME content the gate / anchor already
        uploaded HITS that copy. ``None`` when residency is off or cupy faults."""
        if not _gate_resident:
            return None
        try:
            from ._fe_resident_operands import resident_code_operand
            return resident_code_operand(np.asarray(_codes).ravel(), "cmi_cand_x")
        except Exception as exc:  # fallback: hot per-candidate path, debug-only; the caller re-uploads host codes
            # Hot per-candidate path: debug-only. Caller re-uploads host codes as before.
            reraise_oom(exc)
            log_throttle(logger, "raw_redundancy.resident_code_upload", logging.WARNING, "resident code-operand upload failed, falling back to host codes: %s", exc)
            return None

    st.sel_names = [cols[i] for i in sel]
    st.eng_idx = [i for i, nm in zip(sel, st.sel_names) if nm not in raw_name_set]
    st.raw_sel_idx = [i for i, nm in zip(sel, st.sel_names) if nm in raw_name_set]
    if not st.eng_idx or not st.raw_sel_idx:
        return SimpleNamespace(early_return=(sel, []))

    # REPLAYABLE-ANCHOR GUARD: restrict the engineered subsumer/anchor set to survivors that will actually survive into the fitted ``transform()`` output (see the
    # parent module docstring for the full nested-engineered-anchor rationale).
    if replayable_eng_names is not None:
        _replayable = set(replayable_eng_names)
        st.eng_idx = [i for i in st.eng_idx if cols[i] in _replayable]
        if not st.eng_idx:
            if verbose:
                logger.info(
                    "raw-redundancy: no REPLAYABLE engineered survivor anchors the "
                    "redundancy verdict (all engineered survivors are nested / "
                    "un-replayable and would be dropped from transform output); "
                    "keeping all raw operands."
                )
            return SimpleNamespace(early_return=(sel, []))

    # raw_name -> list of engineered survivor column indices that consume it.
    st.eng_consumers = {}
    st._eng_base_sets = {}
    _build_raw_redundan_raw_name_list_engineered(st.eng_idx, cols, raw_name_set, st._eng_base_sets, st.eng_consumers)

    if not st.eng_consumers:
        return SimpleNamespace(early_return=(sel, []))

    # Target codes (equi-frequency re-binning of a skewed continuous target; see the parent module docstring).
    y_arr = np.ascontiguousarray(np.asarray(y_binned)).ravel()
    if not np.issubdtype(y_arr.dtype, np.integer):
        y_arr = y_arr.astype(np.int64)
    st._target_card = int(np.unique(y_arr).size)
    y_arr = _build_raw_redundan_continuous_none(y_continuous, n_rows, st._target_card, y_arr)

    _eng_card = int(min(max(_BINS, int(np.unique(y_arr).size)), max(2, n_rows // (_BINS * _SUPPORT_FRAG_DIVISOR))))
    st._eng_cont = engineered_continuous or {}

    _raw_codes_cache: dict = {}
    _raw_dev_cache: dict = {}

    _raw_codes, _raw_dev, _raw_marg_cache = _build_raw_redundancy_step2_def_raw_codes(_raw_codes_cache, data, raw_X, _eng_card, n_rows, _dev_from_cont, _dev_from_codes, _raw_dev_cache, st, cols, y_arr, seed)

    _raw_marginal = _build_raw_redundancy_step3_def_raw_marginal(_raw_marg_cache, cols, _raw_codes, _raw_dev, y_arr, seed)

    def _raw_is_signal_bearing(_rname: str) -> bool:
        """True iff the raw's marginal CMI clears its own permutation floor with positive debiased excess."""
        _mcmi, _mfloor, _mexc = _raw_marginal(_rname)
        return bool(_mcmi > _mfloor and _mexc > 0.0)

    st._eng_signal_parents = {}
    _build_raw_redundan_ei_eng_idx(st.eng_idx, st._eng_base_sets, cols, raw_name_set, _raw_is_signal_bearing, st._eng_signal_parents)

    # NESTED-OPERAND CLEAN-SUBEXPRESSION ANCHOR (BUG1); see the parent module docstring.
    st._recipes = recipes or {}
    st._clean_subexpr_bin = {}
    st._clean_subexpr_bin_dev = {}
    st._clean_subexpr_leaf_pair = {}
    _build_raw_redundan_recipes_raw_none(st._recipes, raw_X, st.eng_idx, cols, raw_name_set, _raw_is_signal_bearing, st._eng_signal_parents, n_rows, _dev_from_cont, _eng_card, st._clean_subexpr_bin, st._clean_subexpr_bin_dev, st._clean_subexpr_leaf_pair, verbose)

    _join_dev = _build_raw_redundancy_step4_def_join_dev()

    return SimpleNamespace(
        early_return=None,
        sel_names=st.sel_names,
        eng_idx=st.eng_idx,
        raw_sel_idx=st.raw_sel_idx,
        eng_consumers=st.eng_consumers,
        y_arr=y_arr,
        eng_bin=st.eng_bin,
        eng_bin_dev=st.eng_bin_dev,
        eng_anchor_excess=st.eng_anchor_excess,
        eng_signal_parents=st._eng_signal_parents,
        clean_subexpr_bin=st._clean_subexpr_bin,
        clean_subexpr_bin_dev=st._clean_subexpr_bin_dev,
        clean_subexpr_leaf_pair=st._clean_subexpr_leaf_pair,
        raw_marginal=_raw_marginal,
        raw_is_signal_bearing=_raw_is_signal_bearing,
        raw_codes=_raw_codes,
        raw_dev=_raw_dev,
        join_dev=_join_dev,
    )


@oom_resilient
def _build_raw_redundancy_step1_def_dev_cont(_gate_resident):
    """Step 1 of build_raw_redundancy_anchors: lines starting at ``def _dev_from_cont(_vals, _eng_card_local: int) -> Any:``."""
    def _dev_from_cont(_vals, _eng_card_local: int) -> Any:
        """RESIDENT int64 codes from CONTINUOUS values via the device equi-frequency binner (identical partition to ``_quantile_bin``), or ``None`` when residency is off /
        the column is non-finite / cupy faults - the caller then keeps the host ``_quantile_bin`` codes."""
        if not _gate_resident:
            return None
        try:
            _v = np.asarray(_vals, dtype=_crit_np_dtype())
            if not all_finite(_v):
                return None
            from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin_gpu_resident
            return _quantile_bin_gpu_resident(_v, int(_eng_card_local))
        except Exception as exc:
            # Hot per-candidate path: debug-only. Caller falls back to host _quantile_bin codes.
            reraise_oom(exc)
            log_throttle(logger, "raw_redundancy.resident_quantile_bin", logging.WARNING, "GPU-resident quantile-bin failed, falling back to host binning: %s", exc)
            return None

    def _from_recipe(_sub, _raw_X, _eng_card_local: int) -> Any:
        """RESIDENT int64 codes of a ``unary_binary`` sub-expression replayed AND binned on the device (the continuous values never reach the host), or
        ``None`` when residency is off / the recipe is not GPU-eligible / cupy faults - the caller then replays on the host as before."""
        if not _gate_resident or _sub is None or _raw_X is None or getattr(_sub, "kind", None) != "unary_binary":
            return None
        try:
            import dataclasses as _dc

            from mlframe.feature_selection.filters._mi_greedy_cmi_fe_binning import _quantile_bin_device
            from mlframe.feature_selection.filters.engineered_recipes import apply_unary_binary_gpu_resident

            _r = _dc.replace(_sub, quantization=None) if getattr(_sub, "quantization", None) is not None else _sub
            _dev = apply_unary_binary_gpu_resident(_r, _raw_X)
            return None if _dev is None else _quantile_bin_device(_dev, int(_eng_card_local))
        except Exception as exc:
            reraise_oom(exc)
            logger.warning("device sub-expression replay + binning failed, falling back to the host replay: %s", exc)
            return None

    _dev_from_cont.from_recipe = _from_recipe  # type: ignore[attr-defined]  # optional capability probed with getattr by the clean-sub-expression builder
    return _dev_from_cont


def _is_numeric_column(col: Any) -> bool:
    """Whether a pandas or polars column holds numbers (a boolean counts); string, categorical and object columns do not."""
    dtype = getattr(col, "dtype", None)
    if dtype is None:
        return False
    if hasattr(dtype, "is_numeric"):  # polars
        return bool(dtype.is_numeric()) or str(dtype) == "Boolean"
    import pandas as pd

    return bool(pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype))


def _build_raw_redundancy_step2_def_raw_codes(_raw_codes_cache, data, raw_X, _eng_card, n_rows, _dev_from_cont, _dev_from_codes, _raw_dev_cache, st, cols, y_arr, seed):
    """Step 2 of build_raw_redundancy_anchors: lines starting at ``def _raw_codes(_rname, _ridx):``."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin

    def _raw_codes(_rname, _ridx):
        """Cached binned codes for raw column ``_ridx`` at the fair-comparison resolution (up-resolved from continuous values to ``_eng_card`` only when the fit codes in
        ``data`` are coarser, never finer - see the 2026-06-15 compromise note in the parent module). Also populates the parallel resident-code cache."""
        if _ridx in _raw_codes_cache:
            return _raw_codes_cache[_ridx]
        _fit = np.asarray(data[:, _ridx]).astype(np.int64).ravel()
        _levels = (int(_fit.max()) + 1) if _fit.size else 0
        _out: Any = _fit
        _dev = None
        if raw_X is not None and 0 < _levels < _eng_card:
            try:
                _rc = None
                # a categorical raw has no finer resolution than its level codes, which the fit codes already are: only a numeric column is up-resolved
                if hasattr(raw_X, "columns") and _rname in getattr(raw_X, "columns", []) and _is_numeric_column(raw_X[_rname]):
                    _rc = np.asarray(raw_X[_rname], dtype=_crit_np_dtype()).ravel()
                if _rc is not None and _rc.shape[0] == n_rows and np.isfinite(_rc).any():
                    _clean = np.nan_to_num(_rc, nan=0.0, posinf=0.0, neginf=0.0)
                    _dev = _dev_from_cont(_clean, _eng_card)
                    if _dev is not None:
                        _out = LazyHostCodes(_dev, np.int64)
                    else:
                        _out = np.ascontiguousarray(_quantile_bin(_clean, nbins=_eng_card)).astype(np.int64)
            except Exception as exc:
                # Hot per-candidate path: one warning per distinct cause, not one per candidate. Falls back to the coarser fit codes.
                log_throttle(logger, "raw_redundancy_upresolve_failed", logging.WARNING,
                             "raw-operand up-resolve failed (%s: %s); keeping fit-resolution codes for the redundancy anchor", type(exc).__name__, exc)
                _out = _fit
                _dev = None
        if _dev is None:
            _dev = _dev_from_codes(_out)
        _raw_codes_cache[_ridx] = _out
        _raw_dev_cache[_ridx] = _dev
        return _out

    def _raw_dev(_rname, _ridx):
        """RESIDENT int64 codes for the raw operand scored as the CANDIDATE, byte-identical to ``_raw_codes``;
        ``None`` -> the caller passes the host codes (which the device sites then upload, as before)."""
        if _ridx not in _raw_codes_cache:
            _raw_codes(_rname, _ridx)
        return _raw_dev_cache.get(_ridx)

    st.eng_bin = {}
    st.eng_bin_dev = {}
    st.eng_anchor_excess = {}
    for ei in st.eng_idx:
        _ename = cols[ei]
        _cont = st._eng_cont.get(_ename)
        _eb_dev = None
        _eb_dev, eb = _build_raw_redundan_cont_none_np_asarray(_cont, n_rows, _dev_from_cont, _eng_card, data, ei, _dev_from_codes, _eb_dev)
        st.eng_bin[ei] = eb
        st.eng_bin_dev[ei] = _eb_dev
        _, _, exc = _excess_and_floor(_eb_dev if _eb_dev is not None else eb, y_arr, None, seed=seed, kx=(int(eb.max()) + 1 if getattr(eb, "size", 0) else 1))
        st.eng_anchor_excess[ei] = exc

    _raw_marg_cache: dict[str, tuple] = {}
    return _raw_codes, _raw_dev, _raw_marg_cache


def _build_raw_redundancy_step3_def_raw_marginal(_raw_marg_cache, cols, _raw_codes, _raw_dev, y_arr, seed):
    """Step 3 of build_raw_redundancy_anchors: lines starting at ``def _raw_marginal(_rname: str) -> tuple:``."""
    def _raw_marginal(_rname: str) -> tuple:
        """Cached ``(cmi, floor, debiased_excess)`` for the raw's UNCONDITIONAL relationship with ``y`` (see the parent module docstring's DPI-TRAP GUARD section)."""
        if _rname in _raw_marg_cache:
            return _raw_marg_cache[_rname]  # type: ignore[no-any-return]  # read from the untyped state namespace / cache the stage helpers share
        try:
            _ridx = cols.index(_rname)
        except ValueError:
            _raw_marg_cache[_rname] = (0.0, 0.0, 0.0)
            return _raw_marg_cache[_rname]  # type: ignore[no-any-return]  # read from the untyped state namespace / cache the stage helpers share
        _rb = _raw_codes(_rname, _ridx)
        _rb_dev = _raw_dev(_rname, _ridx)
        _res = _excess_and_floor(_rb_dev if _rb_dev is not None else _rb, y_arr, None, seed=seed, kx=(int(_rb.max()) + 1 if getattr(_rb, "size", 0) else 1))
        _raw_marg_cache[_rname] = _res
        return _res  # type: ignore[no-any-return]
    return _raw_marginal


@oom_resilient
def _build_raw_redundancy_step4_def_join_dev():
    """Step 4 of build_raw_redundancy_anchors: lines starting at ``def _join_dev(*dev_codes):``."""
    def _join_dev(*dev_codes):
        """DEVICE-BORN conditioning-support join of the resident conditioning codes (``_renumber_joint_gpu``),
        so the support never crosses H2D. ``None`` when any code lacks a resident twin or on any cupy fault."""
        if not dev_codes or any(_d is None for _d in dev_codes):
            return None
        try:
            from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _renumber_joint_gpu
            return _renumber_joint_gpu(*dev_codes)[0]
        except Exception as exc:
            # Hot per-candidate path: debug-only. Caller falls back to host-side join.
            reraise_oom(exc)
            log_throttle(logger, "raw_redundancy.device_join", logging.WARNING, "device-resident conditioning-support join failed, falling back to host join: %s", exc)
            return None
    return _join_dev


def _build_raw_redundan_raw_name_list_engineered(eng_idx, cols, raw_name_set, _eng_base_sets, eng_consumers):
    """Block of build_raw_redundancy_anchors starting at ``for ei in eng_idx:``."""
    for ei in eng_idx:
        toks = [t for t in _TOKEN_SPLIT.split(cols[ei]) if t]
        bases: set[Any] = set()
        _build_raw_redundan_toks(toks, raw_name_set, bases)
        _eng_base_sets[ei] = bases
        for base in bases:
            eng_consumers.setdefault(base, []).append(ei)


def _build_raw_redundan_toks(toks, raw_name_set, bases):
    """Block of build_raw_redundancy_anchors starting at ``for t in toks:``."""
    for t in toks:
        if t in raw_name_set:
            bases.add(t)
        elif "__" in t and t.split("__", 1)[0] in raw_name_set:
            bases.add(t.split("__", 1)[0])


def _build_raw_redundan_continuous_none(y_continuous, n_rows, _target_card, y_arr):
    """Block of build_raw_redundancy_anchors starting at ``if y_continuous is not None:``."""
    if y_continuous is not None:
        from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin
        from mlframe.feature_selection.filters._y_encoding import _has_more_distinct_than

        _yc = np.asarray(y_continuous).reshape(-1)
        if _yc.shape[0] == n_rows and np.issubdtype(_yc.dtype, np.number):
            if _has_more_distinct_than(_yc, max(2 * _BINS, 2 * _target_card)):
                _nb = int(min(max(_BINS, _target_card), max(2, n_rows // (_BINS * _SUPPORT_FRAG_DIVISOR))))
                # Intentional float64: target labels kept f64 (exact binning / comparison contract)
                y_arr = np.ascontiguousarray(_quantile_bin(_yc.astype(np.float64), nbins=_nb, host_only=True)).astype(np.int64)
                _target_card = count_distinct_int(y_arr)
    return y_arr


def _build_raw_redundan_cont_none_np_asarray(_cont, n_rows, _dev_from_cont, _eng_card, data, ei, _dev_from_codes, _eb_dev):
    """Block of build_raw_redundancy_anchors starting at ``if _cont is not None and np.asarray(_cont).shape[0] == n_rows:``."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin

    # A lazy device column knows its length without a copy, and is read once in the criterion dtype (shared with the other readers of the column).
    if _cont is not None and length_of(_cont) == n_rows:
        _cvals = host_as(_cont, _crit_np_dtype())
        _eb_dev = _dev_from_cont(_cvals, _eng_card)
        if _eb_dev is not None:
            eb: Any = LazyHostCodes(_eb_dev, np.int64)
        else:
            eb = _quantile_bin(_cvals, nbins=_eng_card)
    else:
        eb = np.asarray(data[:, ei]).astype(np.int64).ravel()
        _eb_dev = _dev_from_codes(eb)
    return _eb_dev, eb


def _build_raw_redundan_ei_eng_idx(eng_idx, _eng_base_sets, cols, raw_name_set, _raw_is_signal_bearing, _eng_signal_parents):
    """Block of build_raw_redundancy_anchors starting at ``for ei in eng_idx:``."""
    for ei in eng_idx:
        _parents = _eng_base_sets.get(ei)
        if _parents is None:
            _parents = set()
            for t in (t for t in _TOKEN_SPLIT.split(cols[ei]) if t):
                base = t if t in raw_name_set else (t.split("__", 1)[0] if ("__" in t and t.split("__", 1)[0] in raw_name_set) else None)
                if base is not None:
                    _parents.add(base)
        _eng_signal_parents[ei] = {p for p in _parents if _raw_is_signal_bearing(p)}


def _record_clean_subexpression(_rn, ei, _subtree, _sub_parents, cols, raw_X, _eng_signal_parents, n_rows, _dev_from_cont, _eng_card, _clean_subexpr_bin, _clean_subexpr_bin_dev, _clean_subexpr_leaf_pair, verbose):
    """Condition raw ``_rn`` on the cleanest sub-expression of consumer ``ei`` that references it, when that sub-expression sheds signal parents."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin

    _cands = []
    for _sname, _sub in _subtree.items():
        _sp = _sub_parents[_sname]
        if _rn in _sp and len(_sp - {_rn}) >= 1:
            _cands.append((len(_sp), _sname, _sub))
    if not _cands:
        return
    _cands.sort(key=lambda t: (t[0], len(t[1])))
    _, _best_name, _best_sub = _cands[0]
    if len(_sub_parents[_best_name]) >= len(_eng_signal_parents.get(ei, set())):
        return
    _cs_dev = getattr(_dev_from_cont, "from_recipe", lambda *_: None)(_best_sub, raw_X, _eng_card)
    if _cs_dev is not None and int(_cs_dev.shape[0]) != n_rows:
        return
    if _cs_dev is None:
        _vals = _subexpr_continuous(_best_sub, raw_X)
        if _vals is None or _vals.shape[0] != n_rows:
            return
        _cvals_clean = np.asarray(_vals, dtype=_crit_np_dtype())
        _cs_dev = _dev_from_cont(_cvals_clean, _eng_card)
    if _cs_dev is not None:
        _clean_subexpr_bin[(_rn, ei)] = LazyHostCodes(_cs_dev, np.int64)
        _clean_subexpr_bin_dev[(_rn, ei)] = _cs_dev
    else:
        _clean_subexpr_bin[(_rn, ei)] = _quantile_bin(_cvals_clean, nbins=_eng_card)
        _clean_subexpr_bin_dev[(_rn, ei)] = None
    # LEAF-PAIR marker: the clean sub-expression is a DIRECT elementary form (no further nested-parent composite of its own) over EXACTLY {rname, one other raw} - the
    # tightest possible subsumption evidence (e.g. ``mul(log(c),sin(d))``, not a further composite that merely CONTAINS rname alongside other structure). See
    # ``_LEAF_PAIR_RETAIN_FRAC`` at the call site for why this class gets a stricter self-retention bar.
    _extra = getattr(_best_sub, "extra", None) or {}
    _is_leaf = _extra.get("nested_parent_a") is None and _extra.get("nested_parent_b") is None
    _clean_subexpr_leaf_pair[(_rn, ei)] = bool(_is_leaf and len(_sub_parents[_best_name]) == 2)
    if verbose:
        logger.info(
            "raw-redundancy: conditioning raw %s on CLEAN nested sub-expression "
            "%s (isolated from fused composite %s) instead of the whole composite.",
            _rn, _best_name, cols[ei],
        )


def _build_raw_redundan_recipes_raw_none(_recipes, raw_X, eng_idx, cols, raw_name_set, _raw_is_signal_bearing, _eng_signal_parents, n_rows, _dev_from_cont, _eng_card, _clean_subexpr_bin, _clean_subexpr_bin_dev, _clean_subexpr_leaf_pair, verbose):
    """Block of build_raw_redundancy_anchors starting at ``if _recipes and raw_X is not None:``."""
    if _recipes and raw_X is not None:
        _consumer_subtrees: dict[int, dict] = {}
        for ei in eng_idx:
            _r = _recipes.get(cols[ei])
            if _r is not None:
                _consumer_subtrees[ei] = _recipe_subexprs(_r)

        def _subexpr_signal_parents(_sub) -> set:
            """Signal-bearing raw parents referenced by a recipe sub-expression node's name."""
            _p = set()
            for _t in _TOKEN_SPLIT.split(getattr(_sub, "name", "") or ""):
                if not _t:
                    continue
                _base = _t if _t in raw_name_set else (_t.split("__", 1)[0] if ("__" in _t and _t.split("__", 1)[0] in raw_name_set) else None)
                if _base is not None:
                    _p.add(_base)
            return {p for p in _p if _raw_is_signal_bearing(p)}

        for ei, _subtree in _consumer_subtrees.items():
            # ``_subexpr_signal_parents(_sub)`` depends only on ``_sub`` (fixed per ``(ei, _sname)``), NOT on
            # ``_rn`` - the old code recomputed it once per ``_rn in raw_name_set`` (hundreds of raw columns)
            # for the SAME sub-expression set, an O(|raw_name_set|) redundant recompute. Hoisted to run ONCE
            # per ``ei`` (56980 calls / 0.97s tottime on a 99401x~519 wellbore-shaped profile), reused across
            # every ``_rn`` below via a plain dict lookup. Selection-identical (same values, just computed once).
            _sub_parents = {_sname: _subexpr_signal_parents(_sub) for _sname, _sub in _subtree.items()}
            # This loop used to iterate the CALLER'S FULL raw input-feature-name set (P in the tens of thousands on a wide production frame), not just the raw names actually
            # referenced by this ei's sub-expressions - an O(P) trivial-but-non-zero pass (a set-membership + length check per raw name per sub-expression) for a decision the
            # recipe already narrows to 2-4 relevant raw names. Iterate only the (bounded) union of actually-referenced parents instead; bit-identical result (excluded raw
            # names never had a candidate anyway, since `_rn in _sp` would always be False for them).
            _all_relevant_raws = set().union(*_sub_parents.values()) if _sub_parents else set()
            for _rn in _all_relevant_raws:
                _record_clean_subexpression(
                    _rn, ei, _subtree, _sub_parents, cols, raw_X, _eng_signal_parents, n_rows, _dev_from_cont, _eng_card,
                    _clean_subexpr_bin, _clean_subexpr_bin_dev, _clean_subexpr_leaf_pair, verbose,
                )
