"""The prevalence / order-2 maxT gate of every candidate pair in one array pass.

``_resolve_pair_prevalence_gate`` resolves the gate of ONE pair with scalar Python, and the usability pre-pass of ``score_prospective_pairs`` called it once per pair: about 500000 calls at 1000 columns,
the largest single block of that function's host time. Almost all of a pair's gate is arithmetic on its joint MI, the MI of its two operands and a few per-fit constants, so it is evaluated here for
all pairs at once with the same double operations; the few pairs that need more (an asymmetric synergy pair with no pre-computed verdict, the family-wise partner test of a pair whose operand clears
the floor alone) go through the scalar code unchanged. ``_resolve_pair_prevalence_gate`` stays as the reference and the fallback.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


@fe_timed("stage:pair_gates_batch")
def _synergy_prevalence(
    pairs: "list[tuple]", a: np.ndarray, b: np.ndarray, prev: np.ndarray, base: float, synergy_added_idx: Any, synergy_prev_resolved: float, relax_verdicts: Any
) -> "tuple[np.ndarray, list[int]]":
    """``(is_synergy_pair, scalar_idx)``: marks the pairs with a bootstrap (synergy-added) operand and raises their prevalence threshold in ``prev`` (in place); a pair with exactly one
    such operand takes its pre-computed relaxation verdict, or is listed in ``scalar_idx`` for the scalar code when it has none."""
    width = int(max(a.max(), b.max(), max(synergy_added_idx))) + 1
    syn = np.zeros(width, dtype=bool)
    syn[np.fromiter(synergy_added_idx, dtype=np.int64)] = True
    b0, b1 = syn[a], syn[b]
    is_syn = b0 | b1
    prev[is_syn] = max(base, synergy_prev_resolved)
    scalar_idx: "list[int]" = []
    for i in np.flatnonzero(b0 != b1):
        if relax_verdicts is not None and pairs[i] in relax_verdicts:
            if relax_verdicts[pairs[i]]:
                prev[i] = base
        else:
            scalar_idx.append(int(i))
    return is_syn, scalar_idx


def _pair_bias(pairs: "list[tuple]", a: np.ndarray, b: np.ndarray, pair_mm_bias: Any) -> np.ndarray:
    """The Miller-Madow joint-MI bias of every pair (zero without a bias map); a ``PairBiasMap`` answers every pair with one gather."""
    # Intentional float64: pair-gate statistics (ratios of MI sums)
    bias = np.zeros(len(pairs), dtype=np.float64)
    if pair_mm_bias:
        dense = pair_mm_bias.lookup(a, b) if hasattr(pair_mm_bias, "lookup") else None
        if dense is not None:
            return np.asarray(dense)
        for pos, p in enumerate(pairs):
            bias[pos] = pair_mm_bias.get(tuple(sorted(p)), 0.0)
    return bias


def _conditional_partner_test(
    pairs: "list[tuple]", a: np.ndarray, b: np.ndarray, s0: np.ndarray, s1: np.ndarray, passes_prev: np.ndarray, passes_maxt: np.ndarray, maxt_floor: float, conditional_gate: Any
) -> None:
    """The family-wise partner test of the pairs that clear both gates and have an operand above the floor: ``passes_maxt`` takes the conditional verdict (in place); a failed
    test keeps the floor verdict, as in the scalar code."""
    tested = np.flatnonzero(passes_prev & passes_maxt & (np.maximum(s0, s1) >= maxt_floor))
    if tested.size and hasattr(conditional_gate, "prefetch"):  # every strong operand's null in one device pass, before the per-pair verdicts read them
        conditional_gate.prefetch(np.where(s0[tested] >= s1[tested], a[tested], b[tested]).tolist())
    for i in tested:
        strong, weak = (0, 1) if s0[i] >= s1[i] else (1, 0)
        try:
            passes_maxt[i] = bool(conditional_gate.clears(pairs[i][weak], pairs[i][strong]))
        except Exception as e:  # nosec B110 - best-effort path, the floor verdict stands (as in the scalar code)
            logger.debug("family-wise partner test failed, keeping the floor verdict: %s", e)


def resolve_pair_gates_batch(
    pairs: "list[tuple]", pair_mis: "list", ind_sums: "list", singles: "tuple[list, list]", *, scalar_resolve: Any, self: Any, data: Any, classes_y: Any, _pair_resident: Any, _pair_mm_bias: dict,
    _pair_maxt_floor: float, _synergy_added_idx: Any, fe_min_pair_mi_prevalence: float, _synergy_prev_resolved: float, _prevalence_debias_auto: bool, col_codes_cache: dict, conditional_gate: Any,
    relax_verdicts: Any,
    arrays_out: "dict | None" = None,
) -> "list[tuple]":
    """``[(passes_prevalence, passes_maxt, is_synergy_pair, prev_thresh, floor_cmp)]`` for ``pairs``, the tuple ``_resolve_pair_prevalence_gate`` returns for each.

    ``pair_mis`` / ``ind_sums`` / ``singles`` are the pairs' joint MI, the sum of their operands' MI (as the caller formed it) and the operands' own MI. ``scalar_resolve`` is
    ``_resolve_pair_prevalence_gate``; it handles the pairs this pass does not: a pair with exactly one bootstrap operand and no pre-computed relaxation verdict, and every pair when the MI values are not double
    (the array arithmetic would then round differently from the scalar code).

    ``arrays_out``: a dict that receives ``"gate_arrays"``, the five columns of the result as arrays (the scalar pairs' values included), when the array pass ran.
    """
    n = len(pairs)
    if n == 0:
        return []
    mi = np.asarray(pair_mis)
    ies = np.asarray(ind_sums)
    s0 = np.asarray(singles[0])
    s1 = np.asarray(singles[1])
    common = dict(
        self=self, data=data, classes_y=classes_y, _pair_resident=_pair_resident, _pair_mm_bias=_pair_mm_bias, _pair_maxt_floor=_pair_maxt_floor, _synergy_added_idx=_synergy_added_idx,
        fe_min_pair_mi_prevalence=fe_min_pair_mi_prevalence, _synergy_prev_resolved=_synergy_prev_resolved, _prevalence_debias_auto=_prevalence_debias_auto, _col_codes_cache=col_codes_cache,
        conditional_gate=conditional_gate, relax_verdicts=relax_verdicts,
    )

    def _scalar(i: int) -> tuple:
        """The reference result for pair ``i``."""
        result: tuple = scalar_resolve(pairs[i], pair_mis[i], ind_sums[i], single_mis=(singles[0][i], singles[1][i]), **common)
        return result

    # Intentional float64: pair-gate statistics (ratios of MI sums)
    if mi.dtype != np.float64 or ies.dtype != np.float64 or s0.dtype != np.float64 or s1.dtype != np.float64:
        return [_scalar(i) for i in range(n)]
    from ._step_pairs_prevalence import _pair_array_of

    ab = _pair_array_of(pairs)  # the array the eligible-pair filter carries with its list, else one parse of the tuples
    a = np.ascontiguousarray(ab[:, 0])
    b = np.ascontiguousarray(ab[:, 1])
    base = fe_min_pair_mi_prevalence
    # Intentional float64: pair-gate statistics (ratios of MI sums)
    prev = np.full(n, base, dtype=np.float64)
    is_syn = np.zeros(n, dtype=bool)
    scalar_idx: "list[int]" = []
    if _synergy_added_idx:
        is_syn, scalar_idx = _synergy_prevalence(pairs, a, b, prev, base, _synergy_added_idx, _synergy_prev_resolved, relax_verdicts)
    bias = _pair_bias(pairs, a, b, _pair_mm_bias)
    floor_cmp = mi - bias
    obs = floor_cmp if _prevalence_debias_auto else mi
    passes_prev = obs > ies * prev
    passes_maxt = floor_cmp >= _pair_maxt_floor
    if conditional_gate is not None and _pair_maxt_floor > 0.0:
        _conditional_partner_test(pairs, a, b, s0, s1, passes_prev, passes_maxt, _pair_maxt_floor, conditional_gate)
    out = list(zip(passes_prev.tolist(), passes_maxt.tolist(), is_syn.tolist(), prev.tolist(), floor_cmp.tolist()))
    for si in scalar_idx:
        out[si] = _scalar(si)
        if arrays_out is not None:
            passes_prev[si], passes_maxt[si], is_syn[si], prev[si], floor_cmp[si] = out[si]
    if arrays_out is not None:
        arrays_out["gate_arrays"] = (passes_prev, passes_maxt, is_syn, prev, floor_cmp)
    return out
