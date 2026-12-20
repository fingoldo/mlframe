"""Per-pair joint-MI uplift + order-2 maxT scoring stage of ``MRMR._run_fe_step``.

Carved verbatim from ``_step_core.py`` to keep that module under the 1k-LOC ceiling. ``score_prospective_pairs`` ranks the gate-surviving candidate pairs by
joint-MI uplift, applies the per-pair prevalence + order-2 Westfall-Young maxT floor (with the MM-debias / data-driven conditional-permutation admission paths),
records rejections, and returns the ``prospective_pairs`` ranking dict plus the prevalence-failed synergy rescue ledger. The loop locals are threaded in as
explicit keyword args (no closure capture); selection is byte-for-byte identical to the inline block.
"""

from __future__ import annotations

import itertools
import logging
import os
from typing import Any, Callable, Optional

import numpy as np
from collections import defaultdict, OrderedDict

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

from .._fe_rejection_ledger import record_pair_rejection as _record_pair_rejection  # noqa: F401 -- the reference loop of the scoring tests calls it here
from ._step_pairs_main_loop import (  # noqa: F401 -- carved out of this module (LOC budget); the scoring step and the tests reach them here
    _pair_perm_null_admission,
    _record_rejected_pair,
    _score_pairs_from_prepass,
    _score_pairs_verbose_loop,
    _score_prospective_pairs_part1,
    _score_pairs_main_loop,
    _score_pairs_main_loop_arrays,
)

from .._fe_usability_signal import (  # shared leaf helpers (numpy-only, no cycle)
    _single_operand_usability_corr,
    usability_operand_continuous as _usability_operand_continuous,
)
from mlframe.feature_selection.filters._fe_family_timing import fe_family_timer, fe_timed

# Pair forms the usability scan evaluates per pair (the five pair forms of ALL_PAIR_FORM_IDS).


def _pair_gate_resident_enabled(*, n: int | None = None, p: int | None = None) -> bool:
    """True when the device-born candidate-code residency is active for the prospective-pair CMI gate.

    Mirrors the CMI-redundancy gate (409d63fe): default ON under ``fe_gpu_strict_resident_enabled`` +
    ``_cmi_gpu_enabled``; opt-out ``MLFRAME_FE_GATE_RESIDENT_CANDS=0``. Any import fault -> off (host path).

    ``n``/``p`` (optional): the calling dispatch's own shape, forwarded to ``_cmi_gpu_enabled`` so the
    STRICT/AUTO decision is size-aware for THIS call. Omit to preserve the shape-blind default."""
    if os.environ.get("MLFRAME_FE_GATE_RESIDENT_CANDS", "1").strip().lower() not in ("1", "true", "on", "yes"):
        return False
    try:
        from .._gpu_strict_fe import fe_gpu_strict_resident_enabled
        from .._mi_greedy_cmi_fe import _cmi_gpu_enabled

        return bool(fe_gpu_strict_resident_enabled()) and bool(_cmi_gpu_enabled(n=n, p=p))
    except Exception as e:
        logger.warning("_pair_gate_resident_enabled: residency check failed, the prospective-pair CMI gate stays on the host path: %s", e)
        return False


@fe_timed("stage:pair_usability_verdicts")
def _batch_usability_admission_verdicts(self, *, need_usability, y_continuous, cached_operand, cached_single_corr) -> dict:
    """Batched replacement for calling ``pair_is_tail_concentrated_rankaware`` once per pair in ``need_usability`` (a list of ``raw_vars_pair`` tuples already known to
    need the usability-admission verdict - see the pre-pass in :func:`score_prospective_pairs`). Returns ``{raw_vars_pair: bool}``; best-effort - any failure
    returns an empty dict so every caller lookup defaults to False (the strict rank-MI decision stands), matching the original inline try/except's failure mode
    exactly.

    Two-stage, matching ``batch_pair_tail_concentration_rankaware``'s own internal design: the expensive
    reduction (best pair-form |corr|) is batched across ALL pairs in one dispatch; the rank-correlation leg
    - which needs the winning form's actual VALUES, not just its |corr| - only materializes those values
    for the small subset that clears the cheap min_corr/pairness gate first. See that function's own
    docstring in ``batch_pair_usability_corr_gpu.py`` for the full numerical contract."""
    _usability_verdict: dict = {}
    if not need_usability:
        return _usability_verdict
    try:
        from .._fe_usability_signal import _corr_stride, _crit_np_dtype
        from ..batch_pair_tail_rankaware import batch_pair_tail_concentration_rankaware

        _min_corr_m = float(getattr(self, "fe_pair_usability_admission_min_corr", 0.6))
        _margin_m = float(getattr(self, "fe_pair_usability_admission_pairness_margin", 1.05))
        _rank_frac_m = float(getattr(self, "fe_pair_usability_admission_rank_frac", 0.7))

        _ya_m = np.asarray(y_continuous, dtype=_crit_np_dtype()).reshape(-1)
        _stride_m = _corr_stride(_ya_m.shape[0])
        _dtype_m = _crit_np_dtype()
        _y_batch_m = np.asarray(_ya_m[::_stride_m] if _stride_m > 1 else _ya_m, dtype=_dtype_m)

        _op_row_of_m: dict = {}
        _op_order_m: list = []
        for _pk in need_usability:
            for _idx in (_pk[0], _pk[1]):
                if _idx not in _op_row_of_m:
                    _op_row_of_m[_idx] = len(_op_order_m)
                    _op_order_m.append(_idx)
        # the operand matrix is filled row by row into one block: a list of rows plus the vstack copy held two copies of it at once (the step's largest allocation, out of memory at 375000 x 1000)
        _operand_matrix_m = np.empty((len(_op_order_m), _y_batch_m.shape[0]), dtype=_dtype_m)
        _single_corr_m = np.zeros(len(_op_order_m), dtype=_dtype_m)
        _strided_m = getattr(cached_operand, "strided", None)
        for _r, _idx in enumerate(_op_order_m):
            _sub = (
                _strided_m(_idx, _stride_m) if (_strided_m is not None and _stride_m > 1) else None
            )  # only the subsample's rows leave the frame (no full-column copy)
            if _sub is None:
                _full = cached_operand(_idx)
                _sub = _full[::_stride_m] if _stride_m > 1 else _full
            _operand_matrix_m[_r] = _sub
            _sc = cached_single_corr(_idx)
            _single_corr_m[_r] = float(_sc) if _sc is not None else 0.0
        _pair_a_m = np.array([_op_row_of_m[_pk[0]] for _pk in need_usability], dtype=np.int64)
        _pair_b_m = np.array([_op_row_of_m[_pk[1]] for _pk in need_usability], dtype=np.int64)

        # a pair whose coarse best-form |corr| is far below the admission floor cannot clear it on all rows either: the batch scores only the others (verdict False for the rest, as the full pass gives them)
        from ._step_pairs_prevalence import coarse_pair_form_keep

        _keep_m = coarse_pair_form_keep(_y_batch_m, _operand_matrix_m, _pair_a_m, _pair_b_m, _min_corr_m)
        _idx_m = np.arange(len(need_usability)) if _keep_m is None else np.flatnonzero(_keep_m)
        if _idx_m.size == 0:
            return {_pk: False for _pk in need_usability}
        with fe_family_timer("stage:pair_rankaware_batch"):
            _verdicts_m = batch_pair_tail_concentration_rankaware(
                _y_batch_m,
                _operand_matrix_m,
                _pair_a_m[_idx_m],
                _pair_b_m[_idx_m],
                min_corr=_min_corr_m,
                pairness_margin=_margin_m,
                max_rank_frac=_rank_frac_m,
                single_corr=_single_corr_m,
            )
        for _pk in need_usability:
            _usability_verdict[_pk] = False
        for _i, _v in zip(_idx_m.tolist(), _verdicts_m):
            _usability_verdict[need_usability[_i]] = bool(_v)
        return _usability_verdict
    except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
        # Every lookup then defaults to False (the strict rank-MI decision stands), which removes the usability admission route for the
        # whole step, so the failure is reported with its scope.
        logger.warning(
            "usability-verdict batch lookup failed (%s: %s); the usability admission route is off for all %d candidate pair(s) in this step",
            type(e).__name__,
            e,
            len(need_usability),
        )
        return {}


from ._step_pairs_prevalence import (  # noqa: F401  -- carved: the per-pair prevalence gate
    _prescan_budget_bytes,
    _host_free_bytes_safe,
    _collect_prescan_pair_keys,
    pair_key_table,
    value_ordered_view,
    _PairKeyList,
    _dominant_pair_by_linear_corr,
    _maybe_relax_prevalence_for_tail_concentrated_pool,
    _get_col_codes_i64,
    _resolve_pair_prevalence_gate,
    _resident_cand,
)


def _in_checked_pairs(arr: np.ndarray, keys2: list, checked_pairs: Any) -> np.ndarray:
    """``[k in checked_pairs for k in keys2]`` as a boolean array, ``arr`` being the ``(len(keys2), 2)`` int64 array of ``keys2``: the pairs and the checked 2-tuples are compared as integer codes, so
    the work is one pass over the checked set and one sorted search, not a tuple hash per candidate (0.14 s of the 0.53 s of ``_eligible_pairs`` at 500000 pairs). A checked element that is not a pair of
    non-negative Python or numpy integers (it could still equal a candidate, ``(1.0, 2) == (1, 2)``) keeps the per-pair membership test."""
    codes = []
    for t in checked_pairs:
        if type(t) is not tuple or len(t) != 2:
            if isinstance(t, tuple) and len(t) != 2:
                continue  # never equal to a 2-tuple
            return np.fromiter((k in checked_pairs for k in keys2), dtype=bool, count=len(keys2))
        x, y = t
        if not (isinstance(x, (int, np.integer)) and isinstance(y, (int, np.integer))) or isinstance(x, bool) or isinstance(y, bool) or x < 0 or y < 0:
            return np.fromiter((k in checked_pairs for k in keys2), dtype=bool, count=len(keys2))
        codes.append((int(x), int(y)))
    if not codes or arr.size == 0 or arr.min() < 0:
        return np.fromiter((k in checked_pairs for k in keys2), dtype=bool, count=len(keys2)) if codes else np.zeros(len(keys2), dtype=bool)
    chk = np.asarray(codes, dtype=np.int64)
    width = int(max(arr.max(), chk.max())) + 1
    if width > (1 << 31):
        return np.fromiter((k in checked_pairs for k in keys2), dtype=bool, count=len(keys2))
    return np.isin(arr[:, 0] * width + arr[:, 1], chk[:, 0] * width + chk[:, 1])


def _eligible_pairs(sorted_pairs: dict, cached_MIs: dict, checked_pairs: Any, numeric_vars: Any, with_zero: bool = False, pair_table: Any = None) -> tuple:
    """``(pairs, pair MI, sum of operand MIs, MI of operand 0, MI of operand 1)`` of the 2-tuples of ``sorted_pairs`` (in its order) that are not in ``checked_pairs``, have both operands among
    ``numeric_vars`` and a positive sum of operand MIs. The same filter as a per-pair loop, in array form (one pass over 373501 pairs took about 5 s of Python at 500000 x 1000).

    ``with_zero``: also return ``(scan positions of those pairs, [(scan position, pair, pair MI) of the pairs that pass every filter but have a sum of operand MIs <= 0])``, the positions counting
    the 2-tuples of ``sorted_pairs`` in order, so a caller can walk both kinds in scan order (see :func:`_score_pairs_from_prepass`). ``pair_table``: :func:`pair_key_table` of ``sorted_pairs`` when the caller
    has it."""
    empty: tuple = ([], [], [], [], [], [], []) if with_zero else ([], [], [], [], [])
    if pair_table is None:
        pair_table = pair_key_table(sorted_pairs)
    if pair_table is None:
        return empty
    keys2, arr, vals = pair_table
    keep = np.ones(len(keys2), dtype=bool)
    if checked_pairs:
        keep &= ~_in_checked_pairs(arr, keys2, checked_pairs)
    nums = sorted(int(v) for v in numeric_vars)
    if not nums:
        return empty
    top = max(nums) + 1
    lut = np.zeros(top, dtype=bool)
    lut[nums] = True
    inside = (arr[:, 0] >= 0) & (arr[:, 1] >= 0) & (arr[:, 0] < top) & (arr[:, 1] < top)
    keep &= inside
    safe = np.where(inside[:, None], arr, 0)
    keep &= lut[safe[:, 0]] & lut[safe[:, 1]]
    single = np.zeros(top, dtype=np.array([cached_MIs[(nums[0],)]]).dtype)
    for v in nums:
        single[v] = cached_MIs[(v,)]
    m0, m1 = single[safe[:, 0]], single[safe[:, 1]]
    ies = m0 + m1
    positive = ies > 0
    zero_idx = (
        np.flatnonzero(keep & (ies <= 0)).tolist() if with_zero else []
    )  # a NaN sum is neither: the per-pair loop finds no gate state for it and skips it
    keep &= positive
    idx_arr = np.flatnonzero(keep)
    idx = idx_arr.tolist()
    # the kept keys by the mask in one C pass (a list index per pair was 0.26 s with the lists below at 500000 pairs); they carry their (n, 2) array, which the gate pass and the asymmetric
    # grouping read instead of parsing the tuples again (0.16 s and 0.05 s at 500000 pairs)
    kept = _PairKeyList(itertools.compress(keys2, keep.tolist()))
    kept.arr = arr[idx_arr]
    out = kept, vals[idx_arr].tolist(), ies[idx_arr].tolist(), m0[idx_arr].tolist(), m1[idx_arr].tolist()
    if not with_zero:
        return out
    # only the zero-sum pairs' values as Python numbers (the list of every value was 0.27 s at 500000 pairs)
    return (*out, idx, [(i, keys2[i], v) for i, v in zip(zero_idx, vals[np.asarray(zero_idx, dtype=np.int64)].tolist())])


@fe_timed("stage:pair_prepass")
def _prepass_gate_and_usability_candidates(
    *,
    cached_MIs,
    checked_pairs,
    numeric_vars_to_consider,
    data,
    sort_dict_by_value,
    cached_operand,
    usability_enabled,
    yc_shape_ok,
    gate_kwargs,
    sorted_pairs=None,
    prepass_out=None,
    pair_table=None,
):
    """Walk every 2-tuple candidate pair ONCE (side-effect-free: no ``vars_usage_counter`` / rejection-ledger
    writes) to (a) resolve + cache the prevalence/maxT/synergy gate state every pair needs - see
    :func:`_resolve_pair_prevalence_gate` - and (b) collect the subset that will reach the usability-
    admission gate (fails the normal gates, has positive ``pair_mi``, usability admission is enabled, and both operands resolve) for the batched verdict pass.
    Filter conditions mirror ``score_prospective_pairs``' main loop's own OWN filter chain exactly (``len==2``, not in ``checked_pairs``, both operands considered,
    ``ind_elems_mi_sum>0``) so the returned ``_gate_cache`` has an entry for every pair the main loop will look up.

    ``sorted_pairs``: - pass the caller's already-computed ``sort_dict_by_value(cached_MIs)`` view (an unmutated dict between the two calls in
    ``score_prospective_pairs``) to avoid a second full O(n log n) sort + O(n) dict-copy of the whole candidate pool. Falls back to computing it here (the original
    behaviour) when omitted, so any other caller keeps working unchanged. A single ``_col_codes_cache`` dict is shared across every pair in this walk (``data`` is
    fixed for the whole call) so the asymmetric-synergy branch's bootstrap/anchor column codes are copied at most once per distinct column touched, not once per
    pair - see ``_get_col_codes_i64``."""
    _gate_cache: dict = {}
    _need_usability: list = []
    _col_codes_cache: dict = {}
    from ._conditional_maxt import ConditionalPartnerGate

    _conditional_gate = ConditionalPartnerGate(
        data, gate_kwargs["classes_y"], sorted(numeric_vars_to_consider), int(getattr(gate_kwargs["self"], "random_seed", 0) or 0)
    )
    if sorted_pairs is None:
        sorted_pairs = sort_dict_by_value(cached_MIs)
    from ._pair_admission_batch import batched_asymmetric_relax_verdicts

    # one pass over the candidate pairs collects the eligible ones with their joint MI, the sum and the pair of operand MIs; the gate state of all of them is then resolved in array form
    _eligible, _e_pmi, _e_ies, _e_s0, _e_s1, _e_pos, _zero = _eligible_pairs(sorted_pairs, cached_MIs, checked_pairs, numeric_vars_to_consider, with_zero=True, pair_table=pair_table)
    _relax = batched_asymmetric_relax_verdicts(gate_kwargs["self"], _eligible, gate_kwargs.get("_synergy_added_idx"), data, gate_kwargs["classes_y"])
    from ._pair_gate_batch import resolve_pair_gates_batch

    _gate_arrays: dict = {}
    _gates = resolve_pair_gates_batch(
        _eligible,
        _e_pmi,
        _e_ies,
        (_e_s0, _e_s1),
        scalar_resolve=_resolve_pair_prevalence_gate,
        col_codes_cache=_col_codes_cache,
        conditional_gate=_conditional_gate,
        relax_verdicts=_relax,
        arrays_out=_gate_arrays,
        **gate_kwargs,
    )
    _gate_cache.update(zip(_eligible, _gates))
    if prepass_out is not None:
        # the scan's own walk: the eligible pairs with their values and gate states, and the zero-marginal pairs, each with its scan position (see _score_pairs_from_prepass)
        prepass_out.update(eligible=_eligible, pmi=_e_pmi, ies=_e_ies, gates=_gates, pos=_e_pos, zero=_zero, gate_arrays=_gate_arrays.get("gate_arrays"))
    if usability_enabled and yc_shape_ok:
        # Only "has a value of the right length" is asked here, never the value: it is decided once per OPERAND, not once per pair. Asking ``cached_operand`` per pair made every pair of a
        # 1000-column pool re-resolve its two operands (a pool of 1500 operands has 1.1 million pairs); an engineered operand whose column the bounded memo had evicted was rebuilt each
        # time, which kept a 500000 x 1000 fit in this loop for over half an hour. The values themselves are fetched later, only for the pairs that need them.
        _usable_operand: dict = {}

        def _has_usable_value(_op: Any) -> bool:
            """Whether the operand resolves to a column as long as ``data`` (memoised per operand)."""
            _ok = _usable_operand.get(_op)
            if _ok is None:
                _val = cached_operand(_op)
                _ok = _usable_operand[_op] = bool(_val is not None and _val.shape[0] == data.shape[0])
            return _ok

        # the pairs whose usability is consulted: failing the normal gates, with a positive pair MI, both operands usable (array form: the per-pair Python loop was 10 s of 25 at 500000 x 1000)
        if _eligible:
            _pass = np.fromiter((g[0] and g[1] for g in _gates), dtype=bool, count=len(_gates))
            _cand = np.flatnonzero(~_pass & (np.asarray(_e_pmi) > 0))
            if _cand.size:
                # operand arrays of the candidates: the distinct operands are asked once each, and the pairs with both usable are picked with a lookup table (three per-pair Python passes over
                # 347000 candidates were 0.6 s at 100000 x 1000)
                _ab = np.fromiter(itertools.chain.from_iterable(_eligible[i] for i in _cand.tolist()), dtype=np.int64, count=2 * _cand.size).reshape(-1, 2)
                _uniq = np.unique(_ab)
                _good_ops = np.fromiter((_has_usable_value(int(op)) for op in _uniq.tolist()), dtype=bool, count=_uniq.size)
                _both = _good_ops[np.searchsorted(_uniq, _ab[:, 0])] & _good_ops[np.searchsorted(_uniq, _ab[:, 1])]
                _need_usability.extend(_eligible[i] for i in _cand[_both].tolist())
    return _gate_cache, _need_usability


def _make_cached_operand(self: Any, X: Any, cols: Any, *, max_entries: int) -> Callable[[int], Optional[np.ndarray]]:
    """Build the per-call memo for an operand's continuous usability value, with least-recently-used eviction.

    Carved out of ``score_prospective_pairs`` to keep it under its length ceiling. The prescan is capped, but the gate-failure path asks
    for an operand for every pair with a positive pair MI, so an unbounded memo could hold one full-length column per operand in the pool:
    at 5000 operands and a million rows, tens of GB standing behind a memoization whose justification was CPU time. Least-recently-used
    eviction keeps the win, since a small pool of operands recurs across a much larger pool of pairs, without the footprint. Values are
    stored at the dtype both consumers cast to anyway, so nothing they compute changes.

    Args:
        self: the estimator the operand value is computed against.
        X: the frame the operand column is read from.
        cols: the column names, indexed by operand index.
        max_entries: the most operands held before the least recently used one is evicted.

    Returns:
        A one-argument callable mapping an operand index to its value, or ``None`` when it has none.
    """
    from .._fe_usability_signal import _crit_np_dtype as _op_cache_dtype

    # Two memos. An operand the cast COPIED (``owndata``) costs a full column and is bounded as before; an operand that is a VIEW of the frame's own column (a float32 column asked at float32, the usual
    # case) costs nothing, so it is bounded only by a ceiling far above the number of columns. A single LRU of 512 entries over a pool of 1000 operands that the scan walks in a cycle never hits
    # (every access evicts the entry that is needed next): 290000 extractions at 54 us each through pandas (15.6 s at 500000 x 1000, a frame of 1800 columns).
    _owned_cache: OrderedDict = OrderedDict()
    _view_cache: OrderedDict = OrderedDict()
    _view_ceiling = max(4096, 4 * len(cols)) if hasattr(cols, "__len__") else 4096
    # The entry cap of the copies is a floor: the cache also grows to the operands that fit a tenth of the free host RAM, because a pool wider than the cap made every pair re-extract its two operand
    # columns from the frame (247104 extractions, 37 s, at 600 columns; the cache held 512 of ~700 operands and the scan order cycles through all of them).
    try:
        _row_bytes = max(1, len(X)) * np.dtype(_op_cache_dtype()).itemsize
        max_entries = max(int(max_entries), int(0.1 * _host_free_bytes_safe() // _row_bytes))
    except Exception as exc:
        logger.debug("operand cache sizing kept the entry cap: %s", exc)

    def _cached_operand(_idx):
        """Return operand ``_idx``'s continuous usability value, computing and memoizing it on first use."""
        for _memo in (_view_cache, _owned_cache):
            _hit = _memo.get(_idx)
            if _hit is not None:
                _memo.move_to_end(_idx)
                return _hit
        _val = _usability_operand_continuous(self, X, cols, _idx)
        if _val is None:
            return None
        _val = np.asarray(_val, dtype=_op_cache_dtype())
        _memo, _cap = (_owned_cache, max_entries) if _val.flags.owndata else (_view_cache, _view_ceiling)
        _memo[_idx] = _val
        if len(_memo) > _cap:
            _memo.popitem(last=False)
        return _val

    def _strided(_idx, _stride):
        """Operand ``_idx`` taken at every ``_stride``-th row, contiguous: from the memo when the whole column is there, else straight from the frame without materialising (or memoising) the full column."""
        for _memo in (_view_cache, _owned_cache):
            _hit = _memo.get(_idx)
            if _hit is not None:
                return np.ascontiguousarray(_hit[::_stride])
        _val = _usability_operand_continuous(self, X, cols, _idx, contiguous=False)
        if _val is None:
            return None
        return np.ascontiguousarray(np.asarray(_val, dtype=_op_cache_dtype())[::_stride])

    _cached_operand.strided = _strided  # type: ignore[attr-defined]
    return _cached_operand


@fe_timed("stage:score_prospective_pairs")
def score_prospective_pairs(
    self,
    *,
    cached_MIs: dict,
    numeric_vars_to_consider: set,
    checked_pairs: set,
    _pair_mm_bias: Any,
    _pair_maxt_floor: Any,
    _synergy_added_idx: Any,
    fe_min_pair_mi_prevalence: float,
    _synergy_prev_resolved: Any,
    _prevalence_debias_auto: bool,
    data: np.ndarray,
    classes_y: np.ndarray,
    X: Any,
    cols: list[str],
    num_fs_steps: int,
    verbose: int,
    sort_dict_by_value: Callable[[dict], Any],
) -> tuple:
    """Rank the gate-surviving candidate pairs; return (prospective_pairs, _prevalence_failed_synergy)."""
    vars_usage_counter: defaultdict = defaultdict(int)
    prospective_pairs: dict = {}
    # Per-call memoization for ``_usability_operand_continuous``: both loops below call it twice per candidate PAIR, but each raw operand appears in O(n_candidates)
    # pairs, so the SAME column gets re-extracted from ``X`` (pandas getitem + dtype cast + ravel) once per pair it participates in. Measured 170,160 calls / 3.27s
    # cumtime on a 100k-row production profile, almost entirely this redundancy (X/cols/self are fixed for the lifetime of this one call, so the result for a given
    # ``var_idx`` never changes within it). A plain local dict is safe here - this function is called serially from ``_step_core.py`` (no threading/loky dispatch at
    # this level), so no shared-mutable-state race risk (contrast the numba-typed-dict caches elsewhere in this package that DO cross worker threads and need explicit
    # per-worker copies).
    _cached_operand = _make_cached_operand(self, X, cols, max_entries=max(512, 2 * int(getattr(self, "fe_pair_usability_prescan_max_pairs", 256) or 256)))

    # Per-call memoization for the SINGLE-operand half of usability_form_corrs's ``_cs`` (perf fix): ``pair_is_tail_concentrated_rankaware`` runs once per candidate
    # PAIR (~85k calls in a wide 100k-row FE fit) against a target fixed for this whole call, but only 2 of its 9 internal abs_pearson forms (this operand's own value
    # and its square) actually change per operand - the OTHER operand's forms and all 5 pair forms genuinely depend on the specific pairing. Since a small pool of raw
    # operands recurs across a much larger pool of pairs (same rationale as ``_cached_operand`` above), caching THIS half by operand index turns ~4 abs_pearson
    # calls/pair into ~2 calls per UNIQUE operand - cProfile on a 100k-row production run showed usability_form_corrs's single-operand share alone (a quarter of its 9
    # forms) was a meaningful slice of the ~85k-call, ~95s cumtime this predicate costs. Bit-identical: see ``_single_operand_usability_corr``'s docstring for why
    # ``max()`` of the two cached halves equals the non-cached flat ``max()`` over all 4 values exactly.
    _yc_cont_ = getattr(self, "_fe_prewarp_y_continuous_", None)
    _single_corr_cache: dict = {}

    def _cached_single_corr(_idx):
        """Return operand ``_idx``'s single-operand usability correlation, memoized across calls."""
        if _idx in _single_corr_cache:
            return _single_corr_cache[_idx]
        if _yc_cont_ is None:
            return None
        _op = _cached_operand(_idx)
        if _op is None or len(_yc_cont_) != _op.shape[0]:
            _single_corr_cache[_idx] = None
            return None
        _val = _single_operand_usability_corr(_yc_cont_, _op)
        _single_corr_cache[_idx] = _val
        return _val

    # PREVALENCE-FAILED SYNERGY RESCUE LEDGER (F2 a**2/b miss): a synergy pair (>=1 bootstrap-added operand) whose JOINT MI cleared the order-2 maxT floor but missed
    # the STRICTER ``fe_synergy_min_prevalence`` raw-MI ratio bar is recorded here as ``{(pair_idx_tuple): pair_mi}``. The raw-MI prevalence ratio structurally
    # UNDER-estimates a smooth non-bilinear ratio interaction (the genuine ``a**2/b`` scores ratio ~1.11 - below the 1.5 synergy bar - yet a leak-safe rank-1 ALS pair
    # warp beats its best single-operand warp held-out by ratio 1.24, cleanly separated from cross-mix/noise at ~1.0). Rather than LOWER the raw-MI bar
    # (bench-rejected:
    # injects optimisation-inflated noise products), these pairs are handed to the auto-escalation as a SECOND CHANCE: its ``_propose_poly`` re-tests each with the
    # held-out pair-vs-single |corr| margin (``fe_escalation_pairness_margin``=1.15) and
    # min-val-corr floor, and the proposed candidate then faces the FULL admission gates (order-2 maxT on MM-debiased MI + marginal-permutation floor + S5 CMI
    # redundancy). A false rescue only PROPOSES; the gates decide. Measured on F2: rescues the genuine (a,b) term (esc_poly candidate MI 0.032 ~ the simple a**2/b,
    # downstream R^2 0.947 -> 0.997) while cross-mix/noise pairs propose nothing or are gated out.
    _prevalence_failed_synergy: dict = {}
    from .._fe_pair_rejection_sink import close_pair_rejection_sink, open_pair_rejection_sink

    # the rejected pairs are counted per gate and reason and only the nearest misses kept as rows (``fe_rejection_ledger_pair_rows``):
    # a wide pool rejects nearly every pair it screens
    open_pair_rejection_sink(self)
    try:
        _score_prospective_pairs_part2(
            data,
            numeric_vars_to_consider,
            sort_dict_by_value,
            cached_MIs,
            self,
            num_fs_steps,
            verbose,
            fe_min_pair_mi_prevalence,
            _cached_operand,
            classes_y,
            _pair_mm_bias,
            _pair_maxt_floor,
            _synergy_added_idx,
            _synergy_prev_resolved,
            _prevalence_debias_auto,
            checked_pairs,
            _cached_single_corr,
            vars_usage_counter,
            prospective_pairs,
            cols,
            _prevalence_failed_synergy,
        )
    finally:
        close_pair_rejection_sink(self)

    return prospective_pairs, _prevalence_failed_synergy


def _pair_gate_setup(
    self: Any,
    data: np.ndarray,
    numeric_vars_to_consider: set,
    sort_dict_by_value: Callable[[dict], Any],
    cached_MIs: dict,
    num_fs_steps: int,
    verbose: int,
    fe_min_pair_mi_prevalence: float,
    _cached_operand: Any,
    classes_y: np.ndarray,
    _pair_mm_bias: Any,
    _pair_maxt_floor: Any,
    _synergy_added_idx: Any,
    _synergy_prev_resolved: Any,
    _prevalence_debias_auto: bool,
    checked_pairs: set,
    _cached_single_corr: Any,
) -> tuple:
    """``(pair_resident, sorted_pairs, prepass, gate_cache, usability_verdict)``: the gate state every pair of the scoring loops reads."""
    # DEVICE-BORN candidate-code residency for the conditional-MI gates below (asymmetric-synergy relaxation + the data-driven perm-null admission). Both read a
    # candidate operand's ALREADY-BINNED int codes from ``data`` and score CMI / conditional-perm-null on them; under residency the SCORED candidate is uploaded ONCE
    # and threaded resident (``_cmi_from_binned`` cupy resident-input branch + ``_conditional_perm_null`` resident-input branch) so it never re-crosses H2D at the
    # ``cmi_cand_x`` / ``card_cand_x`` / ``permnull_cand_x`` sites. The partner / anchor stays host (it is the conditioning ``z``, uploaded by the primitives).
    # Computed once (fit-constant predicate). Byte-identical: same int codes, same partition.
    _pair_resident = _pair_gate_resident_enabled(n=int(data.shape[0]), p=len(numeric_vars_to_consider))
    # Compute the sorted view ONCE, here (before its first consumer), and reuse it in every downstream consumer in this function - cached_MIs is not written to
    # anywhere between here and the main loop below, so re-sorting it a second or third time was a pure duplicate O(n log n) sort + O(n) dict-copy of the whole
    # candidate pool (singles + all pairs) for no reason. This same view also gives the dominant-pair prescan below a principled top-K-by-MI candidate source instead
    # of raw insertion order, at zero extra sort cost.
    _sorted_pairs = value_ordered_view(cached_MIs, sort_dict_by_value)  # the sort's order without its new dict of every item
    # See _maybe_relax_prevalence_for_tail_concentrated_pool's docstring for the full rationale (moved out
    # of this function to keep score_prospective_pairs' own cyclomatic complexity manageable).
    # the 2-tuple keys of the sorted view parsed once for the prescan and the eligible-pair filter below (each parsed them: 0.2 s apiece at 500000 pairs); a view they cannot parse leaves
    # each to its own parse and its own failure handling
    try:
        _pair_table = pair_key_table(_sorted_pairs)
    except (TypeError, ValueError, OverflowError):
        _pair_table = None
    fe_min_pair_mi_prevalence = _maybe_relax_prevalence_for_tail_concentrated_pool(
        self=self,
        cached_MIs=cached_MIs,
        numeric_vars_to_consider=numeric_vars_to_consider,
        data=data,
        num_fs_steps=num_fs_steps,
        verbose=verbose,
        fe_min_pair_mi_prevalence=fe_min_pair_mi_prevalence,
        cached_operand=_cached_operand,
        sorted_pairs=_sorted_pairs,
        pair_table=_pair_table,
    )

    # BATCHED USABILITY-ADMISSION PRE-PASS. Restores the previously-dead-but-now-fixed ``_admit_via_usability`` gate (see its own comment below) at PRODUCTION scale:
    # the per-pair inline call used to run ``_pair_is_tail_concentrated_rankaware`` (9 abs_pearson passes + a rank transform) once per pair reaching this gate - ~85k
    # calls in a wide 100k-row production fit, one of the largest hotspots profiled this session. As a side effect of needing to know
    # - for every pair, ahead of time - whether it will reach the usability gate, the prevalence/maxT/
    # synergy gate state (``_resolve_pair_prevalence_gate``) is ALSO now resolved once per pair here and cached, rather than inline in the main loop: same total work,
    # just relocated (the main loop was the only place this used to run, so no computation happens twice).
    #
    # Two-stage, matching the batched kernel's own internal design: stage 1 batches ONLY the cheap
    # best-pair-form |corr| reduction for every candidate (the streamed on-core kernel never materializes a
    # 9x-wider form matrix - see ``batch_pair_usability_corr_gpu.py``); stage 2, the rank-correlation leg
    # (which genuinely needs the winning form's VALUES, not just its |corr|), runs only on the SMALL subset
    # that clears the min_corr/pairness gate - most candidate pairs reaching this gate are noise and fail it immediately, so materializing winning-form arrays for
    # only that subset (instead of all ~85k candidates) is the whole point of the two-stage split. Bit-identical to calling ``_pair_is_tail_concentrated_rankaware``
    # once per pair - verified by ``test_score_prospective_pairs_usability_admission_batching.py`` (mirrors both code paths on synthetic data, including the
    # argmax-first-on-tie / subsample-stride / dtype-cast details the prescan batching fix above already had to get right once). Best-effort: any failure leaves
    # ``_usability_verdict`` empty so every pair's lookup below defaults to False - the strict rank-MI decision stands, exactly as the original inline try/except's
    # failure mode.
    _usability_enabled = bool(getattr(self, "fe_pair_usability_admission_enable", True))
    _yc_pass = getattr(self, "_fe_prewarp_y_continuous_", None)
    _yc_shape_ok = _yc_pass is not None and len(_yc_pass) == data.shape[0]
    _gate_kwargs = dict(
        self=self,
        data=data,
        classes_y=classes_y,
        _pair_resident=_pair_resident,
        _pair_mm_bias=_pair_mm_bias,
        _pair_maxt_floor=_pair_maxt_floor,
        _synergy_added_idx=_synergy_added_idx,
        fe_min_pair_mi_prevalence=fe_min_pair_mi_prevalence,
        _synergy_prev_resolved=_synergy_prev_resolved,
        _prevalence_debias_auto=_prevalence_debias_auto,
    )
    # _sorted_pairs was already computed once, above, before the prevalence-relaxation prescan - reused here.
    _prepass: dict = {}
    _gate_cache, _need_usability = _prepass_gate_and_usability_candidates(
        cached_MIs=cached_MIs,
        checked_pairs=checked_pairs,
        numeric_vars_to_consider=numeric_vars_to_consider,
        data=data,
        sort_dict_by_value=sort_dict_by_value,
        cached_operand=_cached_operand,
        usability_enabled=_usability_enabled,
        yc_shape_ok=_yc_shape_ok,
        gate_kwargs=_gate_kwargs,
        sorted_pairs=_sorted_pairs,
        prepass_out=_prepass,
        pair_table=_pair_table,
    )
    _usability_verdict: dict = {}
    if _need_usability:
        _usability_verdict = _batch_usability_admission_verdicts(
            self,
            need_usability=_need_usability,
            y_continuous=_yc_pass,
            cached_operand=_cached_operand,
            cached_single_corr=_cached_single_corr,
        )

    return _pair_resident, _sorted_pairs, _prepass, _gate_cache, _usability_verdict


def _score_prospective_pairs_part2(
    data: np.ndarray,
    numeric_vars_to_consider: set,
    sort_dict_by_value: Callable[[dict], Any],
    cached_MIs: dict,
    self: Any,
    num_fs_steps: int,
    verbose: int,
    fe_min_pair_mi_prevalence: float,
    _cached_operand: Any,
    classes_y: np.ndarray,
    _pair_mm_bias: Any,
    _pair_maxt_floor: Any,
    _synergy_added_idx: Any,
    _synergy_prev_resolved: Any,
    _prevalence_debias_auto: bool,
    checked_pairs: set,
    _cached_single_corr: Any,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: list[str],
    _prevalence_failed_synergy: Any,
) -> None:
    """Extracted block of ``score_prospective_pairs`` (part 2); returns the names the caller still uses."""
    _pair_resident, _sorted_pairs, _prepass, _gate_cache, _usability_verdict = _pair_gate_setup(
        self,
        data,
        numeric_vars_to_consider,
        sort_dict_by_value,
        cached_MIs,
        num_fs_steps,
        verbose,
        fe_min_pair_mi_prevalence,
        _cached_operand,
        classes_y,
        _pair_mm_bias,
        _pair_maxt_floor,
        _synergy_added_idx,
        _synergy_prev_resolved,
        _prevalence_debias_auto,
        checked_pairs,
        _cached_single_corr,
    )

    from ._pair_admission_batch import batched_perm_null_admissions

    # the permutation-null admission verdicts of every eligible pair, one batched CMI per anchor block (``_pair_perm_null_admission`` reads them)
    self._pair_perm_admit_cache = batched_perm_null_admissions(self, _gate_cache, cached_MIs, data, classes_y)
    if verbose < 2:
        # the loop below with ``_score_prospective_pairs_part1`` and the ledger call inlined: the same decisions in the same order, without a 17-argument call and three getattr per pair
        # (5.9 s of the 100000 x 1000 fit's main thread for 508000 pairs, the GPU idle)
        if _prepass:
            _score_pairs_from_prepass(
                self,
                _prepass,
                _pair_mm_bias,
                _pair_maxt_floor,
                _usability_verdict,
                cached_MIs,
                data,
                classes_y,
                _pair_resident,
                vars_usage_counter,
                prospective_pairs,
                cols,
                num_fs_steps,
                _prevalence_failed_synergy,
            )
        else:
            _score_pairs_main_loop(
                self,
                _sorted_pairs,
                checked_pairs,
                numeric_vars_to_consider,
                cached_MIs,
                _pair_mm_bias,
                _pair_maxt_floor,
                _gate_cache,
                _usability_verdict,
                data,
                classes_y,
                _pair_resident,
                vars_usage_counter,
                prospective_pairs,
                cols,
                num_fs_steps,
                _prevalence_failed_synergy,
            )
        self._pair_perm_admit_cache = None
        return
    _score_pairs_verbose_loop(
        self,
        _sorted_pairs,
        checked_pairs,
        numeric_vars_to_consider,
        cached_MIs,
        _pair_mm_bias,
        _pair_maxt_floor,
        _gate_cache,
        _usability_verdict,
        data,
        classes_y,
        _pair_resident,
        verbose,
        vars_usage_counter,
        prospective_pairs,
        cols,
        num_fs_steps,
        _prevalence_failed_synergy,
    )
    self._pair_perm_admit_cache = None  # the verdicts belong to this call only
