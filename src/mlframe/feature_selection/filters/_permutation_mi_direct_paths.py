"""Analytic large-n null fast path of ``mi_direct`` and its fused single-variable relevance kernel.

Re-exported from ``permutation`` so existing ``from ...permutation import X`` call sites keep working.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from .info_theory import (
    merge_vars, compute_relevance_score, use_su_normalization, use_mi_miller_madow, use_mi_chao_shen,
)

logger = logging.getLogger(__name__)


from ._numba_utils import (
    _relevance_mi_1var_fused,
)


def _mi_direct_analytic_null(
    factors_data: np.ndarray,
    x: tuple,
    y: tuple,
    factors_nbins: np.ndarray,
    dtype: type,
    classes_y: Optional[np.ndarray],
    freqs_y: Optional[np.ndarray],
    return_null_mean: bool,
) -> tuple[Optional[tuple], Optional[np.ndarray], Optional[np.ndarray]]:
    """Analytic large-n null for ``mi_direct``: returns ``(result_or_None, classes_y, freqs_y)``.

    ``result`` is the finished 2- or 4-tuple when the analytic path applies, else ``None`` (caller falls through to the permutation path). ``classes_y``/``freqs_y`` are
    returned because this step may have merged ``y`` and the caller reuses them."""
    try:
        from ._analytic_mi_null import (
            analytic_mi_null, analytic_null_enabled, analytic_null_min_n, analytic_null_applicable,
        )

        # The analytic-null fast path returned RAW plug-in
        # MI unconditionally (compute_relevance_score(False, ...), no use_mm/use_cs) while the sub-threshold
        # permutation path below always applies the active mi_correction - a silent formula discontinuity
        # in the reported relevance value exactly at the analytic_null_min_n() threshold whenever
        # mi_correction='miller_madow'/'chao_shen' is active. Fall through to the exact permutation path
        # (unchanged) when either correction is active, matching the existing SU/sparsity fall-through pattern.
        _analytic_ok = (
            analytic_null_enabled()
            and int(factors_data.shape[0]) >= analytic_null_min_n()
            and not use_su_normalization()
            and not use_mi_miller_madow()
            and not use_mi_chao_shen()
        )
    except Exception as e:
        log_throttle(logger, "mi_direct.analytic_null_probe", logging.WARNING, "analytic-null availability check failed, defaulting to False: %s", e)
        _analytic_ok = False
    if _analytic_ok:
        if classes_y is None:
            classes_y, freqs_y, _ = merge_vars(
                factors_data=factors_data, vars_indices=y,
                var_is_nominal=None, factors_nbins=factors_nbins, dtype=dtype,
            )
        assert freqs_y is not None  # the None branch above always sets classes_y/freqs_y together
        _n_rows = int(factors_data.shape[0])
        _by = int(freqs_y.shape[0])
        # FUSED single-var fast path (wasted-per-call-work audit): the analytic branch
        # needs only the MI scalar + the occupied-x-bin count - it DISCARDS the length-n classes_x
        # that merge_vars(x) builds. For the single-variable relevance x (every MRMR/FE caller passes
        # x=(var,) / x=[0]), ``_relevance_mi_1var_fused`` builds the joint histogram + MI + bx in ONE
        # O(n) pass, skipping the separate merge_vars(x) accumulate (+ remap) pass entirely.
        # Bit-identical to the legacy merge_vars + compute_relevance_score(False, ...) below (proven
        # in test_mi_direct_fused_1var_relevance). Mirrors the joint_freqs_2var DCD win.
        if len(x) == 1:
            _ix = int(x[0])
            _nb_x = int(factors_nbins[_ix])
            if int(classes_y.shape[0]) != _n_rows:
                # the kernel walks the rows of ``factors_data`` and reads the target at the same index: a shorter target is read past its end (garbage labels, a corrupted heap)
                import traceback

                raise ValueError(f"mi_direct: {_n_rows} rows of factors_data against {int(classes_y.shape[0])} target classes (column {_ix}); called from: " + " < ".join(f"{f.name}:{f.lineno}@{f.filename.rsplit(chr(92), 1)[-1]}" for f in traceback.extract_stack()[-9:-1]))
            _ax_mi, _ax_bx = _relevance_mi_1var_fused(factors_data, _ix, _nb_x, classes_y, freqs_y)
            if _ax_bx < 0:
                # a code beyond the declared bin count (or a class label beyond the target's): the MI does not depend on the declared count, so the histogram is widened to the column's own range
                _col_lo, _col_hi = int(factors_data[:, _ix].min()), int(factors_data[:, _ix].max())
                _y_lo, _y_hi = int(np.min(classes_y)), int(np.max(classes_y))
                if _col_lo < 0 or _y_lo < 0 or _y_hi >= int(freqs_y.shape[0]):
                    raise ValueError(f"mi_direct: codes of column {_ix} span [{_col_lo}, {_col_hi}] (declared bins {_nb_x}), target classes [{_y_lo}, {_y_hi}] for {int(freqs_y.shape[0])} frequencies")
                log_throttle(logger, "mi_direct.code_beyond_bins", logging.WARNING, "mi_direct: column %d holds codes up to %d but declares %d bins (the kernel saw value %s, code %d); the histogram is widened", _ix, _col_hi, _nb_x, _ax_mi, _ax_bx)
                _ax_mi, _ax_bx = _relevance_mi_1var_fused(factors_data, _ix, _col_hi + 1, classes_y, freqs_y)
                if _ax_bx < 0:
                    raise ValueError(f"mi_direct: the fused relevance of column {_ix} still reports value {_ax_mi} out of range (code {_ax_bx}) with {_col_hi + 1} bins, target classes [{_y_lo}, {_y_hi}] for {int(freqs_y.shape[0])} frequencies, dtypes {factors_data.dtype}/{classes_y.dtype}")
            if analytic_null_applicable(_n_rows, _ax_bx, _by):
                _ax_nm, _ax_p = analytic_mi_null(_ax_mi, _n_rows, _ax_bx, _by)
                if return_null_mean:
                    return (_ax_mi, 1.0 - _ax_p, _ax_nm, _ax_p), classes_y, freqs_y
                return (_ax_mi, 1.0 - _ax_p), classes_y, freqs_y
            # Sparse cells -> analytic null unreliable; FALL THROUGH to the permutation path below
            # (which rebuilds merge_vars(x); rare high-cardinality case, not the dense hot path).
        else:
            _ax_classes, _ax_freqs, _ = merge_vars(
                factors_data=factors_data, vars_indices=x,
                var_is_nominal=None, factors_nbins=factors_nbins, dtype=dtype,
            )
            # Occupancy safe-condition: the chi-square / Miller-Madow approximation is only trustworthy
            # when the contingency cells are not sparse (a high-cardinality x can have sparse cells even at
            # large n). When sparse, FALL THROUGH to the sparsity-correct permutation path below.
            if analytic_null_applicable(int(_ax_classes.shape[0]), int(_ax_freqs.shape[0]), _by):
                _ax_mi = compute_relevance_score(False, _ax_classes, _ax_freqs, classes_y, freqs_y, dtype=dtype)
                _ax_nm, _ax_p = analytic_mi_null(
                    _ax_mi, int(_ax_classes.shape[0]), int(_ax_freqs.shape[0]), _by,
                )
                if return_null_mean:
                    return (_ax_mi, 1.0 - _ax_p, _ax_nm, _ax_p), classes_y, freqs_y
                return (_ax_mi, 1.0 - _ax_p), classes_y, freqs_y
    return None, classes_y, freqs_y
