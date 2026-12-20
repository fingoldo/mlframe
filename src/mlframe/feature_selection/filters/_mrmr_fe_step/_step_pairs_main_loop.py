"""The admit / reject loop of the pair scoring step (carved out of ``_step_pairs_rank`` for its size; re-exported there).

``_score_pairs_main_loop`` is the inlined loop the step runs at ``verbose < 2``, ``_score_pairs_from_prepass`` its form over the prepass verdicts,
``_score_pairs_main_loop_arrays`` the array form kept off (slower in the fit), and ``_pair_perm_null_admission`` the permutation-null admission
both the loops and ``_score_prospective_pairs_part1`` consult.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np

from mlframe.utils.env_flags import env_int
from mlframe.utils.log_throttle import log_throttle

from .._fe_rejection_ledger import record_pair_rejection as _record_pair_rejection
from ._step_pairs_prevalence import _resident_cand

logger = logging.getLogger(__name__)


def _rejection_recorder(self: Any, records: Any, cap: int, step: int, cols: list) -> Any:
    """``reject(pair, gate, observed, threshold, reason)``: ``record_pair_rejection`` with the list below its cap appended to directly (the cap marker and the list's creation stay with it)."""
    from .._fe_rejection_ledger import PairRejection

    from .._fe_pair_rejection_sink import active_pair_rejection_sink

    new_record = tuple.__new__
    sink = active_pair_rejection_sink(self)
    if sink is not None:  # the screen keeps counts and the nearest misses, not every pair
        return sink.recorder(step, cols)

    def reject(pair: Any, gate: str, observed: Any, threshold: Any, reason: str) -> None:
        """Record one rejection of ``pair``."""
        if records is not None and len(records) < cap:
            records.append(new_record(PairRejection, (pair, gate, observed, threshold, reason, step, cols)))
        else:
            _record_pair_rejection(self, pair, gate, observed, threshold, reason, step, cols)

    return reject


def _score_pairs_main_loop(
    self: Any,
    sorted_pairs: dict,
    checked_pairs: set,
    numeric_vars: set,
    cached_MIs: dict,
    pair_mm_bias: dict,
    pair_maxt_floor: Any,
    gate_cache: dict,
    usability_verdict: dict,
    data: np.ndarray,
    classes_y: np.ndarray,
    pair_resident: Any,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: list[str],
    num_fs_steps: int,
    prevalence_failed_synergy: Any,
) -> None:
    """The main loop of ``_score_prospective_pairs_part2`` for ``verbose < 2`` with ``_score_prospective_pairs_part1`` and ``record_pair_rejection`` inlined: every pair takes the branch the
    loop and ``_score_prospective_pairs_part1`` give it, the admitted pairs enter ``prospective_pairs`` in the same order with the same usage counts, and the rejections are recorded in the same
    order with the same values. The settings read per pair there are read once here (they do not change during the loop)."""
    from .._fe_rejection_ledger import FE_REJECTION_LEDGER_CAP

    step = int(num_fs_steps)
    usability_on = bool(getattr(self, "fe_pair_usability_admission_enable", True))
    perm_on = bool(getattr(self, "fe_pair_perm_null_admission_enable", False))
    rescue_on = bool(getattr(self, "fe_synergy_prevalence_rescue_enable", True))
    rescue_all = bool(getattr(self, "fe_prevalence_rescue_all_pairs", False))
    records = getattr(self, "_fe_rejection_records_", None)
    cap_cfg = getattr(self, "fe_rejection_ledger_cap", None)
    cap = int(FE_REJECTION_LEDGER_CAP if cap_cfg is None else cap_cfg)
    mm_get = pair_mm_bias.get
    gate_get = gate_cache.get
    verdict_get = usability_verdict.get

    reject = _rejection_recorder(self, records, cap, step, cols)

    for pair, pair_mi in sorted_pairs.items():
        if len(pair) != 2 or pair in checked_pairs:
            continue
        a, b = pair
        if a not in numeric_vars or b not in numeric_vars:
            continue
        ind_sum = cached_MIs[(a,)] + cached_MIs[(b,)]
        if ind_sum <= 0:
            floor_cmp = pair_mi - mm_get(tuple(sorted(pair)), 0.0)
            if pair_mi > 0 and floor_cmp >= pair_maxt_floor:
                prospective_pairs[(pair, pair_mi)] = vars_usage_counter[a] + vars_usage_counter[b]
                vars_usage_counter[a] += 1
                vars_usage_counter[b] += 1
            else:
                reject(pair, "order2_maxt_floor", floor_cmp, pair_maxt_floor, "xor_zero_marginal_below_maxt" if pair_mi > 0 else "xor_zero_pair_mi")
            continue
        gate_state = gate_get(pair)
        if gate_state is None:
            log_throttle(
                logger,
                "fe_pair_gate_cache_miss",
                logging.WARNING,
                "MRMR FE: no pre-pass gate state for pair %s (the pre-pass and scoring filter chains disagree); skipping it",
                pair,
            )
            continue
        passes_prevalence, passes_maxt, is_synergy, prev_thresh, floor_cmp = gate_state
        admit_perm = False
        if perm_on and (not passes_prevalence) and passes_maxt:
            admit_perm = _pair_perm_null_admission(self, passes_prevalence, passes_maxt, pair, cached_MIs, data, classes_y, pair_resident, 0, False)
        admit_usability = False
        if (not (passes_prevalence and passes_maxt)) and pair_mi > 0 and usability_on:
            admit_usability = verdict_get(pair, False)
        if (passes_prevalence and passes_maxt) or admit_perm or admit_usability:
            prospective_pairs[(pair, pair_mi)] = vars_usage_counter[a] + vars_usage_counter[b]
            vars_usage_counter[a] += 1
            vars_usage_counter[b] += 1
        elif not passes_prevalence:
            reject(pair, "marginal_pair_mi_prescreen", pair_mi, ind_sum * prev_thresh, "synergy_prevalence" if is_synergy else "prevalence_ratio")
            if (True if is_synergy else rescue_all) and passes_maxt and rescue_on:
                prevalence_failed_synergy[tuple(pair)] = float(pair_mi)
        else:
            cleared = bool(floor_cmp >= pair_maxt_floor)
            reject(
                pair,
                "pair_partner_test" if cleared else "order2_maxt_floor",
                floor_cmp,
                pair_maxt_floor,
                "weaker_operand_not_standing_out" if cleared else "below_maxt_floor",
            )


def _score_pairs_from_prepass(
    self: Any,
    prepass: dict,
    pair_mm_bias: dict,
    pair_maxt_floor: Any,
    usability_verdict: dict,
    cached_MIs: dict,
    data: np.ndarray,
    classes_y: np.ndarray,
    pair_resident: Any,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: list[str],
    num_fs_steps: int,
    prevalence_failed_synergy: Any,
) -> None:
    """:func:`_score_pairs_main_loop` over the pre-pass's own walk: the eligible pairs come with their pair MI, their sum of operand MIs and their gate state in scan order, and the pairs with a
    zero sum of operand MIs with their scan positions, so the per-pair filter (length, checked set, numeric operands), the two marginal-MI lookups and the gate-cache lookup the loop repeated
    are gone. The two kinds are merged by scan position: the same decisions in the same order, the same usage counts, records and prevalence-failed entries."""
    # bench-attempt-rejected (100000 x 1000 fit, 347000 eligible + 160000 zero-marginal pairs): a mask form took 2.48 s in the fit against this
    #   loop's 2.01 s, and tied with it (1.5 s each) on a synthetic walk of the same size. It decided the branches over the gate arrays resolve_pair_gates_batch
    #   computes before zipping them to tuples, walked only the admitted pairs, and built the rejection rows in one pass merged by scan position. The floor is
    #   the ~500000 PairRejection records the ledger keeps (cap 500000): one Python tuple each, in either form. With the bounded sink (the default) the records are
    #   gone, and the array form (_step_pairs_prepass_arrays) runs instead of this loop; the loop serves the every-pair ledger and the permutation admission.
    from .._fe_rejection_ledger import FE_REJECTION_LEDGER_CAP

    from .._fe_pair_rejection_sink import active_pair_rejection_sink

    perm_on = bool(getattr(self, "fe_pair_perm_null_admission_enable", False))
    sink = active_pair_rejection_sink(self)
    if sink is not None and not perm_on:
        # the bounded sink keeps about a thousand rows of the half million rejections: the decisions as masks and the rejections as columns (_step_pairs_prepass_arrays)
        from ._step_pairs_prepass_arrays import score_pairs_from_prepass_arrays

        score_pairs_from_prepass_arrays(
            self,
            sink,
            prepass,
            pair_mm_bias,
            pair_maxt_floor,
            usability_verdict,
            vars_usage_counter,
            prospective_pairs,
            cols,
            num_fs_steps,
            prevalence_failed_synergy,
        )
        return
    step = int(num_fs_steps)
    usability_on = bool(getattr(self, "fe_pair_usability_admission_enable", True))
    rescue_on = bool(getattr(self, "fe_synergy_prevalence_rescue_enable", True))
    rescue_all = bool(getattr(self, "fe_prevalence_rescue_all_pairs", False))
    records = getattr(self, "_fe_rejection_records_", None)
    cap_cfg = getattr(self, "fe_rejection_ledger_cap", None)
    cap = int(FE_REJECTION_LEDGER_CAP if cap_cfg is None else cap_cfg)
    mm_get = pair_mm_bias.get
    verdict_get = usability_verdict.get

    reject = _rejection_recorder(self, records, cap, step, cols)

    def admit(pair: Any, pair_mi: Any) -> None:
        """Enter ``pair`` with its usage count and count its operands' use."""
        a, b = pair
        prospective_pairs[(pair, pair_mi)] = vars_usage_counter[a] + vars_usage_counter[b]
        vars_usage_counter[a] += 1
        vars_usage_counter[b] += 1

    def zero_marginal(pair: Any, pair_mi: Any) -> None:
        """The loop's branch for a pair whose operands carry no marginal MI."""
        floor_cmp = pair_mi - mm_get(tuple(sorted(pair)), 0.0)
        if pair_mi > 0 and floor_cmp >= pair_maxt_floor:
            admit(pair, pair_mi)
        else:
            reject(pair, "order2_maxt_floor", floor_cmp, pair_maxt_floor, "xor_zero_marginal_below_maxt" if pair_mi > 0 else "xor_zero_pair_mi")

    zero = prepass["zero"]
    zi, zn = 0, len(zero)
    for pos, pair, pair_mi, ind_sum, gate_state in zip(prepass["pos"], prepass["eligible"], prepass["pmi"], prepass["ies"], prepass["gates"]):
        while zi < zn and zero[zi][0] < pos:
            zero_marginal(zero[zi][1], zero[zi][2])
            zi += 1
        passes_prevalence, passes_maxt, is_synergy, prev_thresh, floor_cmp = gate_state
        if passes_prevalence and passes_maxt:
            admit(pair, pair_mi)
            continue
        if (
            perm_on
            and (not passes_prevalence)
            and passes_maxt
            and _pair_perm_null_admission(self, passes_prevalence, passes_maxt, pair, cached_MIs, data, classes_y, pair_resident, 0, False)
        ):
            admit(pair, pair_mi)
            continue
        if pair_mi > 0 and usability_on and verdict_get(pair, False):
            admit(pair, pair_mi)
        elif not passes_prevalence:
            reject(pair, "marginal_pair_mi_prescreen", pair_mi, ind_sum * prev_thresh, "synergy_prevalence" if is_synergy else "prevalence_ratio")
            if (True if is_synergy else rescue_all) and passes_maxt and rescue_on:
                prevalence_failed_synergy[tuple(pair)] = float(pair_mi)
        else:
            cleared = bool(floor_cmp >= pair_maxt_floor)
            reject(
                pair,
                "pair_partner_test" if cleared else "order2_maxt_floor",
                floor_cmp,
                pair_maxt_floor,
                "weaker_operand_not_standing_out" if cleared else "below_maxt_floor",
            )
    while zi < zn:
        zero_marginal(zero[zi][1], zero[zi][2])
        zi += 1


def _score_pairs_main_loop_arrays(
    self: Any,
    sorted_pairs: dict,
    checked_pairs: set,
    numeric_vars: set,
    cached_MIs: dict,
    pair_mm_bias: dict,
    pair_maxt_floor: Any,
    gate_cache: dict,
    usability_verdict: dict,
    data: np.ndarray,
    classes_y: np.ndarray,
    pair_resident: Any,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: list[str],
    num_fs_steps: int,
    prevalence_failed_synergy: Any,
) -> None:
    """:func:`_score_pairs_main_loop` in array form: the eligible pairs are filtered with numpy, the gate states and usability verdicts read with one comprehension each, every pair's branch
    decided with masks, and only the admitted pairs walked in order (their usage counts depend on the earlier admissions); the rejection records are built in one pass in scan order. The same
    admissions in the same order with the same counts, the same records in the same order and the same prevalence-failed entries. The permutation-null admission is asked for the same pairs in the same order (its batched verdicts make it a lookup).

    Not the default: in the 100000 x 1000 fit (508000 pairs, the permutation admission on) it took 3.52 s against the loop's 2.42 s. The per-pair work that remains (the gate and verdict
    lookups, the record tuples) is the same Python in either form, and the array form adds the filter arrays, the position lists and a second pass. Kept, with its equivalence tests, as the
    starting point of a form that reads the gate states as arrays from the pre-pass."""
    eligible = _eligible_pairs_arrays(sorted_pairs, checked_pairs, numeric_vars)
    if eligible is None:
        return
    pairs, pmis, nums = eligible
    singles = {v: cached_MIs[(v,)] for v in nums}
    ind = [singles[a] + singles[b] for a, b in pairs]  # the loop's own sum of the two marginal MIs (same objects, same order of addition)
    admitted, rejects = _classify_pairs_arrays(
        self, pairs, pmis, ind, pair_mm_bias, pair_maxt_floor, gate_cache, usability_verdict, cached_MIs, data, classes_y, pair_resident, prevalence_failed_synergy
    )
    for pos in admitted:
        pair = pairs[pos]
        a, b = pair
        prospective_pairs[(pair, pmis[pos])] = vars_usage_counter[a] + vars_usage_counter[b]
        vars_usage_counter[a] += 1
        vars_usage_counter[b] += 1
    if rejects:
        _write_pair_rejections(self, rejects, int(num_fs_steps), cols)


def _eligible_pairs_arrays(sorted_pairs: dict, checked_pairs: set, numeric_vars: set) -> "tuple[list, list, list] | None":
    """``(pairs, pair MIs, numeric vars)`` of the two-operand keys of ``sorted_pairs`` (in its order) whose operands are both numeric and that are not checked yet, filtered
    with numpy; ``None`` when there is none."""
    keys = list(sorted_pairs)
    if not keys:
        return None
    vals_all = list(sorted_pairs.values())
    lens = np.fromiter(map(len, keys), dtype=np.int64, count=len(keys))
    pick = np.flatnonzero(lens == 2).tolist()
    if not pick:
        return None
    keys2 = [keys[i] for i in pick] if len(pick) != len(keys) else keys
    vals2 = [vals_all[i] for i in pick] if len(pick) != len(keys) else vals_all
    nums = sorted(int(v) for v in numeric_vars)
    if not nums:
        return None
    arr = np.fromiter(itertools.chain.from_iterable(keys2), dtype=np.int64, count=2 * len(keys2)).reshape(-1, 2)
    top = max(nums) + 1
    lut = np.zeros(top, dtype=bool)
    lut[nums] = True
    inside = (arr[:, 0] >= 0) & (arr[:, 1] >= 0) & (arr[:, 0] < top) & (arr[:, 1] < top)
    safe = np.where(inside[:, None], arr, 0)
    keep = inside & lut[safe[:, 0]] & lut[safe[:, 1]]
    if checked_pairs:
        keep &= ~np.fromiter((k in checked_pairs for k in keys2), dtype=bool, count=len(keys2))
    idx = np.flatnonzero(keep).tolist()
    if not idx:
        return None
    return [keys2[i] for i in idx], [vals2[i] for i in idx], nums


def _classify_pairs_arrays(
    self: Any,
    pairs: list,
    pmis: list,
    ind: list,
    pair_mm_bias: dict,
    pair_maxt_floor: Any,
    gate_cache: dict,
    usability_verdict: dict,
    cached_MIs: dict,
    data: np.ndarray,
    classes_y: np.ndarray,
    pair_resident: Any,
    prevalence_failed_synergy: Any,
) -> "tuple[list, list]":
    """``(admitted positions, rejections)`` of the eligible pairs in scan order, each rejection ``(pair, gate, observed, threshold, reason)``; the prevalence-failed pairs the rescue
    may take are written to ``prevalence_failed_synergy``."""
    perm_on = bool(getattr(self, "fe_pair_perm_null_admission_enable", False))
    usability_on = bool(getattr(self, "fe_pair_usability_admission_enable", True))
    rescue_on = bool(getattr(self, "fe_synergy_prevalence_rescue_enable", True))
    rescue_all = bool(getattr(self, "fe_prevalence_rescue_all_pairs", False))
    mm_get = pair_mm_bias.get
    gate_get = gate_cache.get
    verdict_get = usability_verdict.get
    admitted: list = []  # positions into ``pairs``
    rejects: list = []  # (pair, gate, observed, threshold, reason) in scan order
    for pos, (pair, pair_mi, ind_sum) in enumerate(zip(pairs, pmis, ind)):
        if ind_sum <= 0:
            floor_cmp = pair_mi - mm_get(tuple(sorted(pair)), 0.0)
            if pair_mi > 0 and floor_cmp >= pair_maxt_floor:
                admitted.append(pos)
            else:
                rejects.append((pair, "order2_maxt_floor", floor_cmp, pair_maxt_floor, "xor_zero_marginal_below_maxt" if pair_mi > 0 else "xor_zero_pair_mi"))
            continue
        gate_state = gate_get(pair)
        if gate_state is None:
            log_throttle(
                logger,
                "fe_pair_gate_cache_miss",
                logging.WARNING,
                "MRMR FE: no pre-pass gate state for pair %s (the pre-pass and scoring filter chains disagree); skipping it",
                pair,
            )
            continue
        passes_prevalence, passes_maxt, is_synergy, prev_thresh, floor_cmp = gate_state
        if passes_prevalence and passes_maxt:
            admitted.append(pos)
        elif (
            perm_on
            and (not passes_prevalence)
            and passes_maxt
            and _pair_perm_null_admission(self, passes_prevalence, passes_maxt, pair, cached_MIs, data, classes_y, pair_resident, 0, False)
        ):
            admitted.append(pos)
        elif pair_mi > 0 and usability_on and verdict_get(pair, False):
            admitted.append(pos)
        elif not passes_prevalence:
            rejects.append((pair, "marginal_pair_mi_prescreen", pair_mi, ind_sum * prev_thresh, "synergy_prevalence" if is_synergy else "prevalence_ratio"))
            if (True if is_synergy else rescue_all) and passes_maxt and rescue_on:
                prevalence_failed_synergy[tuple(pair)] = float(pair_mi)
        else:
            cleared = bool(floor_cmp >= pair_maxt_floor)
            rejects.append(
                (
                    pair,
                    "pair_partner_test" if cleared else "order2_maxt_floor",
                    floor_cmp,
                    pair_maxt_floor,
                    "weaker_operand_not_standing_out" if cleared else "below_maxt_floor",
                )
            )
    return admitted, rejects


def _write_pair_rejections(self: Any, rejects: list, step: int, cols: list) -> None:
    """Append the rejections to the ledger in order: up to the cap as records, the rest through the ledger call (which places the cap marker and counts the drops)."""
    from .._fe_pair_rejection_sink import active_pair_rejection_sink
    from .._fe_rejection_ledger import FE_REJECTION_LEDGER_CAP, PairRejection

    sink = active_pair_rejection_sink(self)
    if sink is not None:  # the screen keeps counts and the nearest misses, not every pair
        new_record = tuple.__new__
        sink.extend([new_record(PairRejection, (p, g, o, t, r, step, cols)) for p, g, o, t, r in rejects])
        return
    records = getattr(self, "_fe_rejection_records_", None)
    cap_cfg = getattr(self, "fe_rejection_ledger_cap", None)
    cap = int(FE_REJECTION_LEDGER_CAP if cap_cfg is None else cap_cfg)
    room = max(0, cap - len(records)) if records is not None else 0
    if room and records is not None:
        new_record = tuple.__new__
        records.extend([new_record(PairRejection, (p, g, o, t, r, step, cols)) for p, g, o, t, r in rejects[:room]])
    for p, g, o, t, r in rejects[room:]:  # past the cap (or no list): the ledger call places the cap marker and counts the drops
        _record_pair_rejection(self, p, g, o, t, r, step, cols)


def _pair_perm_null_admission(self, _passes_prevalence, _passes_maxt, raw_vars_pair, cached_MIs, data, classes_y, _pair_resident, verbose, _admit_via_perm):
    """Admit pairs that fail prevalence but pass max-T through the permutation null."""
    if (not _passes_prevalence) and _passes_maxt and bool(getattr(self, "fe_pair_perm_null_admission_enable", False)):
        batched = getattr(self, "_pair_perm_admit_cache", None)
        if batched and raw_vars_pair in batched:
            return bool(batched[raw_vars_pair])
        try:
            from mlframe.feature_selection.filters._fe_cmi_redundancy_gate import _conditional_perm_null
            from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_from_binned

            _ia, _ib = int(raw_vars_pair[0]), int(raw_vars_pair[1])
            if cached_MIs[(_ia,)] >= cached_MIs[(_ib,)]:
                _anchor_i, _cand_i = _ia, _ib
            else:
                _anchor_i, _cand_i = _ib, _ia
            _anchor_mi = float(cached_MIs[(_anchor_i,)])
            _cand_codes = np.ascontiguousarray(data[:, _cand_i], dtype=np.int64)
            _anchor_codes = np.ascontiguousarray(data[:, _anchor_i], dtype=np.int64)
            _y_codes = np.ascontiguousarray(classes_y, dtype=np.int64)
            # Same scoring-subsample cap as the bootstrap block above: this data-driven prevalence
            # admission's observed CMI + permutation null are a wide-margin decision, subsample-safe.
            _pn_max2 = env_int("MLFRAME_PAIR_NULL_MAX_ROWS", 250000, minimum=0)
            _pn_n2 = int(_cand_codes.shape[0])
            if _pn_max2 > 0 and _pn_n2 > _pn_max2:
                _pn_st2 = int(_pn_n2 // _pn_max2)
                if _pn_st2 > 1:
                    _cand_codes = np.ascontiguousarray(_cand_codes[::_pn_st2])
                    _anchor_codes = np.ascontiguousarray(_anchor_codes[::_pn_st2])
                    _y_codes = np.ascontiguousarray(_y_codes[::_pn_st2])
            # RESIDENT candidate (scored x) -> no re-upload; anchor stays host z.
            _cand_dev = _resident_cand(_cand_codes) if _pair_resident else _cand_codes
            _cmi_obs = float(_cmi_from_binned(_cand_dev, _y_codes, _anchor_codes))
            _floor, _null_mean = _conditional_perm_null(
                _cand_dev,
                _y_codes,
                _anchor_codes,
                seed=int(getattr(self, "random_seed", 0) or 0) + 7919 * _ia + _ib,
            )
            _excess_frac = float(getattr(self, "fe_pair_perm_null_excess_frac", 0.05))
            if _cmi_obs > _floor and (_cmi_obs - _null_mean) >= _excess_frac * max(_anchor_mi, 1e-9):
                _admit_via_perm = True
                if verbose >= 2:
                    logger.info(
                        "Factors pair %s ADMITTED via conditional-permutation null " "(CMI(%d|%d)=%.4f > floor %.4f, excess %.4f) -- data-driven prevalence.",
                        raw_vars_pair,
                        _cand_i,
                        _anchor_i,
                        _cmi_obs,
                        _floor,
                        _cmi_obs - _null_mean,
                    )
        except Exception as e:
            logger.warning("permutation-based admission check failed, not admitting via permutation: %s", e)
            _admit_via_perm = False
    return _admit_via_perm


# The scoring step's own logger name, so the per-pair lines of verbose fits keep the logger they were written to before the move.
_rank_logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


def _score_pairs_verbose_loop(
    self: Any,
    _sorted_pairs: Any,
    checked_pairs: Any,
    numeric_vars_to_consider: Any,
    cached_MIs: Any,
    _pair_mm_bias: Any,
    _pair_maxt_floor: Any,
    _gate_cache: Any,
    _usability_verdict: Any,
    data: Any,
    classes_y: Any,
    _pair_resident: Any,
    verbose: Any,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: Any,
    num_fs_steps: Any,
    _prevalence_failed_synergy: Any,
) -> None:
    """The scoring loop of ``verbose >= 2``: the decisions of ``_score_pairs_main_loop`` with the per-pair log lines."""
    for raw_vars_pair, pair_mi in _sorted_pairs.items():
        if len(raw_vars_pair) == 2:
            if raw_vars_pair in checked_pairs:
                continue
            if raw_vars_pair[0] in numeric_vars_to_consider and raw_vars_pair[1] in numeric_vars_to_consider:
                ind_elems_mi_sum = cached_MIs[(raw_vars_pair[0],)] + cached_MIs[(raw_vars_pair[1],)]
                # Guard against ZeroDivisionError: when both individual features have zero MI with target (canonical 3-way XOR case: MI(x_i, y) = 0 for all i but the joint signal
                # exists), any positive pair_mi qualifies as infinite uplift - keep the pair.
                # MM-DEBIAS (IRON RULE): the maxT floor was computed on the Miller-Madow-debiased joint-MI scale (per-pair bias subtracted inside the null kernel), so subtract
                # the SAME per-pair joint-MI bias from the observed ``pair_mi`` before the ``>= floor`` comparison - consistent debias on both sides keeps the outer best-of-pool
                # guard at full strength even though the prevalence ratio bar downstream was lowered. No-op (0.0) when MM is off or the pool is below the floor's min-pairs
                # self-gate.
                _mm_pair_bias = _pair_mm_bias.get(tuple(sorted(raw_vars_pair)), 0.0)
                _pair_mi_floor_cmp = pair_mi - _mm_pair_bias
                if ind_elems_mi_sum <= 0:
                    # ORDER-2 maxT floor (computed once above): a zero-individual-MI pair enters via the canonical XOR branch on ANY positive joint MI, so on a wide noise matrix a
                    # noise pair whose joint MI is merely the best chance hit slips through. Require the joint MI to clear the pool's permutation-null max before keeping it; genuine
                    # pure-synergy (XOR / sign product) joint MI is FAR above the chance ceiling, so it survives. No-op when floor==0.0.
                    if pair_mi > 0 and _pair_mi_floor_cmp >= _pair_maxt_floor:
                        if verbose >= 2:
                            _rank_logger.info(
                                "Factors pair %s has zero individual MI but pair_mi=%.4f -- canonical hidden-pair case (e.g. XOR), keeping for FE",
                                raw_vars_pair,
                                pair_mi,
                            )
                        prospective_pairs[(raw_vars_pair, pair_mi)] = vars_usage_counter[raw_vars_pair[0]] + vars_usage_counter[raw_vars_pair[1]]
                        for var in raw_vars_pair:
                            vars_usage_counter[var] += 1
                    else:
                        # REJECTION LEDGER (additive): a zero-individual-MI (XOR-branch) pair was dropped because its MM-debiased joint MI did not clear the order-2 max-T permutation
                        # null floor. Record observed=joint MI vs threshold=floor.
                        _record_pair_rejection(
                            self,
                            raw_vars_pair,
                            "order2_maxt_floor",
                            _pair_mi_floor_cmp,
                            _pair_maxt_floor,
                            ("xor_zero_marginal_below_maxt" if pair_mi > 0 else "xor_zero_pair_mi"),
                            int(num_fs_steps),
                            cols,
                        )
                    continue
                # Prevalence + order-2 maxT gate state (synergy debiasing, asymmetric-synergy CMI relaxation, MM-debias floor comparison - see ``_resolve_pair_prevalence_gate``'s
                # docstring above for the full rationale) is resolved ONCE for every pair in the usability-admission pre-pass above and cached here - not recomputed inline, so
                # this lookup is the SAME computation the pre-pass already paid for, just relocated earlier. The pre-pass mirrors this loop's filter chain; if the two ever drift,
                # skip the pair visibly rather than abort the fit.
                _gate_state = _gate_cache.get(raw_vars_pair)
                if _gate_state is None:
                    log_throttle(
                        _rank_logger,
                        "fe_pair_gate_cache_miss",
                        logging.WARNING,
                        "MRMR FE: no pre-pass gate state for pair %s (the pre-pass and scoring filter chains disagree); skipping it",
                        raw_vars_pair,
                    )
                    continue
                _pair_mi_floor_cmp, var = _score_prospective_pairs_part1(
                    _gate_state,
                    self,
                    raw_vars_pair,
                    cached_MIs,
                    data,
                    classes_y,
                    _pair_resident,
                    verbose,
                    pair_mi,
                    _usability_verdict,
                    ind_elems_mi_sum,
                    vars_usage_counter,
                    prospective_pairs,
                    cols,
                    num_fs_steps,
                    _prevalence_failed_synergy,
                    _pair_maxt_floor,
                )


def _record_rejected_pair(
    self: Any,
    raw_vars_pair: Any,
    pair_mi: Any,
    ind_elems_mi_sum: Any,
    _passes_prevalence: Any,
    _passes_maxt: Any,
    _is_synergy_pair: Any,
    _prev_thresh: Any,
    _pair_mi_floor_cmp: Any,
    _pair_maxt_floor: Any,
    num_fs_steps: Any,
    cols: Any,
    _prevalence_failed_synergy: Any,
) -> None:
    """Ledger entry of a pair the gates rejected, and its hand-off to the synergy rescue when it qualifies."""
    # REJECTION LEDGER (additive): the pair failed the marginal pair-MI prevalence pre-screen and/or the order-2 max-T null floor. Attribute to whichever leg failed
    # (prevalence first - it is the primary screen the session diagnoses).
    if not _passes_prevalence:
        # observed = joint MI; threshold = marginal-sum * prevalence bar.
        _record_pair_rejection(
            self,
            raw_vars_pair,
            "marginal_pair_mi_prescreen",
            pair_mi,
            ind_elems_mi_sum * _prev_thresh,
            ("synergy_prevalence" if _is_synergy_pair else "prevalence_ratio"),
            int(num_fs_steps),
            cols,
        )
        # SECOND-CHANCE RESCUE (see ``_prevalence_failed_synergy`` above):
        # a SYNERGY pair that cleared the order-2 maxT floor but only missed the stricter raw-MI synergy ratio is handed to the auto-escalation, where a leak-safe
        # held-out ALS pair-warp test (not the raw-MI ratio) re-decides. Gated on ``fe_synergy_prevalence_rescue_enable`` (default on); only synergy pairs
        # (selected-selected prevalence misses are genuinely additive and stay out), only when the joint MI cleared the maxT null (a pure-chance noise pair never reaches
        # escalation).
        # PAIRNESS-ROUTED RESCUE: synergy pairs always route here (existing behaviour). With ``fe_prevalence_rescue_all_pairs`` ON, a SELECTED-SELECTED pair that cleared
        # the maxT floor ALSO routes here, so the escalation's held-out ALS pairness test (which separates a genuine multiplicative interaction from an additive
        # cross-mix) re-decides it.
        _route_to_rescue = (
            (True if _is_synergy_pair else bool(getattr(self, "fe_prevalence_rescue_all_pairs", False)))
            and _passes_maxt
            and bool(getattr(self, "fe_synergy_prevalence_rescue_enable", True))
        )
        if _route_to_rescue:
            _prevalence_failed_synergy[tuple(raw_vars_pair)] = float(pair_mi)
    else:
        # prevalence passed but the MM-debiased joint MI missed the max-T floor.
        _cleared_floor = bool(
            _pair_mi_floor_cmp >= _pair_maxt_floor
        )  # the joint MI cleared the floor: the partner test dropped the pair, and the ledger names that gate
        _record_pair_rejection(
            self,
            raw_vars_pair,
            "pair_partner_test" if _cleared_floor else "order2_maxt_floor",
            _pair_mi_floor_cmp,
            _pair_maxt_floor,
            "weaker_operand_not_standing_out" if _cleared_floor else "below_maxt_floor",
            int(num_fs_steps),
            cols,
        )


def _score_prospective_pairs_part1(
    _gate_state: Any,
    self: Any,
    raw_vars_pair: Any,
    cached_MIs: dict,
    data: np.ndarray,
    classes_y: np.ndarray,
    _pair_resident: Any,
    verbose: int,
    pair_mi: Any,
    _usability_verdict: Any,
    ind_elems_mi_sum: Any,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: list[str],
    num_fs_steps: int,
    _prevalence_failed_synergy: Any,
    _pair_maxt_floor: Any,
) -> tuple[Any, ...]:
    """Extracted block of ``score_prospective_pairs`` (part 1); returns the names the caller still uses."""
    var: Any = None
    _passes_prevalence, _passes_maxt, _is_synergy_pair, _prev_thresh, _pair_mi_floor_cmp = _gate_state
    # DATA-DRIVEN PREVALENCE (EXPERIMENTAL, default OFF pending the 3-model RMSE A/B/C): the HARDCODED ratio bar over the MM-debiased joint MI under-admits an
    # ASYMMETRIC interaction whose one operand has a strong marginal (the joint's analytic bias subtraction exceeds the marginals', dropping the ratio below the bar
    # even when the OTHER operand adds genuine
    # conditional signal - F2's (c,d): MM-ratio ~1.03 < 1.05 yet CMI(d;y|c)
    # clears its within-stratum permutation null by +0.085, while noise (c,e) sits ON the null). When the ratio bar fails but the pair cleared the maxT floor,
    # re-decide with a CONDITIONAL-PERMUTATION NULL (cancels the finite-sample bias by construction). CAVEAT under measurement: CMI cannot separate a multiplicative
    # interaction (c,d) from an additive cross-mix (a,c) - both show CMI>0 - so this over-admits cross-mix; whether the resulting fused features HELP or HURT
    # downstream is being decided by RMSE, not assumed. ``fe_pair_perm_null_admission_enable`` (default False).
    _admit_via_perm = False
    _admit_via_perm = _pair_perm_null_admission(
        self, _passes_prevalence, _passes_maxt, raw_vars_pair, cached_MIs, data, classes_y, _pair_resident, verbose, _admit_via_perm
    )
    # bench-attempt-rejected : the cheap proxy below (2-operand joint OLS R^2 of the
    # CONTINUOUS y on the BINNED operand codes) does NOT recover with_outliers at any threshold
    # (0.05/0.15/0.3 all leave the selection byte-identical to OFF). The signal is too diluted:
    # y = a**2/b + f/5 + log(c)*sin(d), so a 2-var LINEAR fit on binned a,b captures only the linear
    # projection of ONE nonlinear third of y -> R^2 stays below any useful bar. The true
    # distinguisher (the materialised form div(sqr(a),b) vs y, |corr| 0.986) lives DOWNSTREAM of
    # this admission gate; a residual-target fit (y minus the already-captured c/d half) or actual form materialisation is required, not an operand proxy. Kept
    # default-OFF + wired (reject = not-default, never deleted) so the next attempt builds on it instead of re-trying the proxy. USABILITY ADMISSION
    # (tail-concentrated ratio credit, default ON). Under heavy operand outliers a genuine ratio (a**2/b) is TAIL-CONCENTRATED: its rank-MI collapses (bulk Spearman
    # ~0, signal only in the 5% tail) so it fails BOTH prevalence and maxT, and the rank-CMI perm path is gated behind maxT too - yet it carries strong LINEAR
    # usability the rank gates never see. Unlike the prior binned-code OLS proxy (bench note above, which failed because binning CLIPS the outlier tail that carries
    # the a**2 magnitude), this scores the pair
    # on the RAW CONTINUOUS operands (outliers intact) via the max |Pearson corr(continuous y)|
    # over a small scale/sign-robust bivariate form dictionary - the header-validated distinguisher (div(sqr(a),b) reads 0.986 vs y while the spurious rank-MI winner
    # reads 0.371). Fires ONLY when the rank-MI gates did not BOTH pass (can only ADD pairs the rank path dropped, never remove) AND the best PAIR form beats the best
    # SINGLE-operand form by a pairness margin, so a cross-mix / noise pair where ONE operand dominates (no genuine pairness) is rejected - this protects the 'e'
    # noise operand and the canonical fixtures WITHOUT touching the rank-MI decision on any pair the rank path admitted (the 4 passing profiles never enter this
    # branch:
    # their (a,b) pair clears the rank gates). A false admit only PROPOSES; the full downstream FE
    # winner-selection + escalation |corr| re-test + redundancy gates still decide the final form.
    # Best-effort: any error leaves the strict rank-MI rejection in place (canonical never loosened on failure). Toggle ``fe_pair_usability_admission_enable``
    # (default True; set False for the legacy rank-MI-only, byte-identical admission).
    #
    # BUG FOUND AND FIXED: `_admit_via_usability` was computed below (via `_pair_is_tail_concentrated_rankaware`, ~85k calls, one of the largest hotspots in a
    # 100k-row production profile) but its result was NEVER consulted in the accept condition - it read `(_passes_prevalence and _passes_maxt) or _admit_via_perm`,
    # missing `or _admit_via_usability` entirely (grepped the whole file: no reassignment of `_passes_prevalence`/`_passes_maxt` inside this block, no other reader of
    # the variable, no test anywhere references `fe_pair_usability_admission_enable` by name - this bug had zero test coverage). Wiring it in (below) was verified NOT
    # to change the canonical `ratio_sqr/with_outliers` fixture this block's own comments target (identical selected-feature lists with and without, at both n=10000
    # and n=30000) - that fixture's (a,b) recovery comes from the SEPARATE first-sweep prevalence-relaxation prescan (this file's dominant-pair rank-aware scan,
    # above), which already relaxes the bar for the whole sweep whenever the POOL's dominant pair is tail-concentrated. This per-pair block's real, currently-untested
    # value is the case the prescan structurally cannot reach: a NON-dominant pair in the scan pool that is individually tail-concentrated while the pool's dominant
    # pair is not, so no global relaxation ever fires for it - exactly the gap the two-test check above cannot exercise (both fixtures happen to have their
    # tail-concentrated pair already be the dominant one). Fixed rather than removed.
    # RANK-AWARE (not the loose |corr| check): admit via usability ONLY when the pair is linearly
    # usable AND its RANK association has COLLAPSED (the tail-concentration signature). A genuinely usable ratio that also tracks y in rank (naturally-heavy-tailed /
    # balanced data) is NOT admitted here - the rank-MI gates already judge it, so canonical + the 4 passing profiles stay byte-identical. Computed via the batched
    # pre-pass above (``_usability_verdict``, keyed by ``raw_vars_pair``) instead of an inline per-pair call - a pair absent from the dict (trigger condition false,
    # an operand failed to resolve, or the whole batch failed) defaults to False here exactly as the original inline try/except's failure mode did.
    _admit_via_usability = False
    if (not (_passes_prevalence and _passes_maxt)) and pair_mi > 0 and bool(getattr(self, "fe_pair_usability_admission_enable", True)):
        _admit_via_usability = _usability_verdict.get(raw_vars_pair, False)
        if _admit_via_usability and verbose >= 2:
            _rank_logger.info(
                "Factors pair %s ADMITTED via usability (rank-collapsed tail-concentrated " "linear signal) despite rank-MI rejection.",
                raw_vars_pair,
            )
    if (_passes_prevalence and _passes_maxt) or _admit_via_perm or _admit_via_usability:
        uplift = pair_mi / ind_elems_mi_sum if ind_elems_mi_sum > 0 else float("inf")
        if verbose >= 2 and not _admit_via_perm:
            _rank_logger.info(
                "Factors pair %s will be considered for Feature Engineering, %.4f->%.4f, rat=%.2f",
                raw_vars_pair,
                ind_elems_mi_sum,
                pair_mi,
                uplift,
            )
        prospective_pairs[(raw_vars_pair, pair_mi)] = vars_usage_counter[raw_vars_pair[0]] + vars_usage_counter[raw_vars_pair[1]]
        for var in raw_vars_pair:
            vars_usage_counter[var] += 1
    else:
        _record_rejected_pair(
            self,
            raw_vars_pair,
            pair_mi,
            ind_elems_mi_sum,
            _passes_prevalence,
            _passes_maxt,
            _is_synergy_pair,
            _prev_thresh,
            _pair_mi_floor_cmp,
            _pair_maxt_floor,
            num_fs_steps,
            cols,
            _prevalence_failed_synergy,
        )
    return _pair_mi_floor_cmp, var
