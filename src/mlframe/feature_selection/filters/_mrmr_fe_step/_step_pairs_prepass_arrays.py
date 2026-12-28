"""The pre-pass walk of the pair scoring in array form, for a screen whose rejections go to the bounded sink (``_fe_pair_rejection_sink``).

:func:`._step_pairs_main_loop._score_pairs_from_prepass` decides each pair in Python and hands every rejection to the sink as a record: 505000 calls and tuples at 100000 x 1000 (0.93 s of
its 2.29 s under the profiler), of which the sink keeps about a thousand. Here the branches are decided with masks over the pre-pass's gate arrays, only the admitted pairs are walked
(their usage counts depend on the earlier admissions, so in scan order), the prevalence-rescue entries are written in scan order, and the rejections reach the sink as columns
(:meth:`PairRejectionSink.extend_columns`), which builds records for the rows it keeps. The same admissions with the same counts, the same rescue entries in the same order, and the
same sink counts and kept rows. The permutation-null admission asks a per-pair question in scan order, so with it on the loop runs instead.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

#: The gates and reasons of the pair screen's rejections, by code.
GATES = ("marginal_pair_mi_prescreen", "pair_partner_test", "order2_maxt_floor")
REASONS = ("synergy_prevalence", "prevalence_ratio", "weaker_operand_not_standing_out", "below_maxt_floor", "xor_zero_marginal_below_maxt", "xor_zero_pair_mi")


def _gate_arrays(prepass: dict) -> "tuple[np.ndarray, ...]":
    """``(passes_prevalence, passes_maxt, is_synergy, prev_thresh, floor_cmp)`` of the eligible pairs: the pre-pass's arrays when it kept them, else read from its gate tuples."""
    arrays = prepass.get("gate_arrays")
    if arrays is not None:
        return tuple(arrays)
    gates = prepass["gates"]
    n = len(gates)
    cols = list(zip(*gates)) if n else [(), (), (), (), ()]
    return (
        np.fromiter(map(bool, cols[0]), dtype=bool, count=n),
        np.fromiter(map(bool, cols[1]), dtype=bool, count=n),
        np.fromiter(map(bool, cols[2]), dtype=bool, count=n),
        np.asarray(cols[3], dtype=np.float64).reshape(n),  # Intentional float64: pair-gate statistics (ratios of MI sums)
        np.asarray(cols[4], dtype=np.float64).reshape(n),  # Intentional float64: pair-gate statistics (ratios of MI sums)
    )


def _zero_bias(zero_pairs: list, pair_mm_bias: Any) -> np.ndarray:
    """The Miller-Madow bias ``pair_mm_bias.get(tuple(sorted(pair)), 0.0)`` of each zero-marginal pair (one gather when the map answers arrays)."""
    from ._pair_gate_batch import _pair_bias

    n = len(zero_pairs)
    try:
        ab = np.fromiter(itertools.chain.from_iterable(zero_pairs), dtype=np.int64, count=2 * n).reshape(n, 2)
    except (TypeError, ValueError):
        ab = np.zeros((n, 2), dtype=np.int64)  # operands that are no integers: _pair_bias then asks the map pair by pair
        if hasattr(pair_mm_bias, "lookup"):
            # Intentional float64: pair-gate statistics (ratios of MI sums)
            return np.asarray([pair_mm_bias.get(tuple(sorted(p)), 0.0) for p in zero_pairs], dtype=np.float64)
    return _pair_bias(zero_pairs, np.ascontiguousarray(ab[:, 0]), np.ascontiguousarray(ab[:, 1]), pair_mm_bias)


def score_pairs_from_prepass_arrays(
    self: Any,
    sink: Any,
    prepass: dict,
    pair_mm_bias: dict,
    pair_maxt_floor: Any,
    usability_verdict: dict,
    vars_usage_counter: Any,
    prospective_pairs: Any,
    cols: list,
    num_fs_steps: int,
    prevalence_failed_synergy: Any,
) -> None:
    """The decisions of ``_score_pairs_from_prepass`` with the permutation admission off and the rejections going to ``sink``; see the module docstring."""
    step = int(num_fs_steps)
    usability_on = bool(getattr(self, "fe_pair_usability_admission_enable", True))
    rescue_on = bool(getattr(self, "fe_synergy_prevalence_rescue_enable", True))
    rescue_all = bool(getattr(self, "fe_prevalence_rescue_all_pairs", False))
    eligible, pmi_l, ies_l, pos_l, zero = prepass["eligible"], prepass["pmi"], prepass["ies"], prepass["pos"], prepass["zero"]
    n = len(eligible)
    floor = float(pair_maxt_floor)
    # Intentional float64: pair-gate statistics (ratios of MI sums), as the loop's Python floats
    pmi = np.asarray(pmi_l, dtype=np.float64).reshape(n)
    # Intentional float64: pair-gate statistics (ratios of MI sums), as the loop's Python floats
    ies = np.asarray(ies_l, dtype=np.float64).reshape(n)
    pos = np.asarray(pos_l, dtype=np.int64).reshape(n)
    pp, pm, syn, prev, fc = _gate_arrays(prepass)
    admit = pp & pm
    if usability_on and usability_verdict and n:
        cand = ~admit & (pmi > 0)
        k = int(np.count_nonzero(cand))
        if k:
            verdicts = np.fromiter(map(bool, map(usability_verdict.get, itertools.compress(eligible, cand.tolist()))), dtype=bool, count=k)
            admit[np.flatnonzero(cand)[verdicts]] = True
    rej_prev = ~admit & ~pp
    rej_maxt = ~admit & pp
    if rescue_on:
        rescue = rej_prev & pm & (syn | rescue_all)
        for i in np.flatnonzero(rescue).tolist():
            prevalence_failed_synergy[tuple(eligible[i])] = float(pmi_l[i])

    zn = len(zero)
    z_pos = np.fromiter((z[0] for z in zero), dtype=np.int64, count=zn)
    z_pairs = [z[1] for z in zero]
    # Intentional float64: pair-gate statistics (ratios of MI sums), as the loop's Python floats
    z_mi = np.fromiter((z[2] for z in zero), dtype=np.float64, count=zn)
    z_cmp = z_mi - _zero_bias(z_pairs, pair_mm_bias) if zn else z_mi
    z_admit = (z_mi > 0) & (z_cmp >= floor)

    # admissions in scan order (a pair's usage count is that of its operands before it)
    a_main, a_zero = np.flatnonzero(admit), np.flatnonzero(z_admit)
    a_pos = np.concatenate((pos[a_main], z_pos[a_zero]))
    a_ref = np.concatenate((a_main, -1 - a_zero))
    for r in a_ref[np.argsort(a_pos, kind="stable")].tolist():
        pair, pair_mi = (eligible[r], pmi_l[r]) if r >= 0 else (zero[-1 - r][1], zero[-1 - r][2])
        a, b = pair
        prospective_pairs[(pair, pair_mi)] = vars_usage_counter[a] + vars_usage_counter[b]
        vars_usage_counter[a] += 1
        vars_usage_counter[b] += 1

    # rejections in scan order, as columns
    r_prev, r_maxt, r_zero = np.flatnonzero(rej_prev), np.flatnonzero(rej_maxt), np.flatnonzero(~z_admit)
    cleared = fc[r_maxt] >= floor
    gate = np.concatenate((np.zeros(r_prev.size, dtype=np.int8), np.where(cleared, 1, 2).astype(np.int8), np.full(r_zero.size, 2, dtype=np.int8)))
    reason = np.concatenate(
        (np.where(syn[r_prev], 0, 1).astype(np.int8), np.where(cleared, 2, 3).astype(np.int8), np.where(z_mi[r_zero] > 0, 4, 5).astype(np.int8))
    )
    observed = np.concatenate((pmi[r_prev], fc[r_maxt], z_cmp[r_zero]))
    # Intentional float64: pair-gate statistics (ratios of MI sums), as the loop's Python floats
    threshold = np.concatenate((ies[r_prev] * prev[r_prev], np.full(r_maxt.size + r_zero.size, floor, dtype=np.float64)))
    r_pos = np.concatenate((pos[r_prev], pos[r_maxt], z_pos[r_zero]))
    order = np.argsort(r_pos, kind="stable")
    refs = np.concatenate((r_prev, r_maxt, -1 - r_zero))[order]

    class _Pairs:
        """``pairs[i]`` of the i-th rejection in scan order (a view: only the kept rows are asked)."""

        __slots__ = ()

        def __getitem__(self, i: int) -> Any:
            r = int(refs[i])
            return eligible[r] if r >= 0 else zero[-1 - r][1]

    sink.extend_columns(_Pairs(), gate[order], reason[order], (GATES, REASONS), observed[order], threshold[order], step, cols)
