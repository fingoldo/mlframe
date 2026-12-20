"""Relevance MI of a round's single-column candidates, computed together on the device and written to ``cached_MIs``.

``score_candidates_serial`` scored its candidates one by one; for a single column ``evaluate_candidate`` calls ``mi_direct`` (a fused njit histogram over the whole column, then the analytic
null) on the calling thread while the device stood idle (about 0.7 to 1.0 s of the 100000 x 500 fit). Here the observed MI and occupied-bin count of all those columns come from
``resident_observed_mi_and_bins`` in one pass and the value ``evaluate_candidate`` would store is formed with the same rule (the analytic null; the null mean is subtracted only for a
non-significant candidate). A candidate the analytic null does not cover (sparse cells, a code beyond the declared bins) is left to ``evaluate_candidate``. The prefill applies only where
``mi_direct``'s analytic branch would have run: no group-aware relevance, no SU / Miller-Madow / Chao-Shen correction, the host path (``use_gpu`` False).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["prefill_relevance_mis"]


def prefill_relevance_mis(feasible_candidates: list, factors_data: np.ndarray, factors_nbins: np.ndarray, classes_y: Any, freqs_y: Any, cached_MIs: Any, cached_confident_MIs: Any, use_gpu: bool) -> int:
    """Store in ``cached_MIs`` the relevance gain of every single-column candidate it can; returns how many were stored (0 when the prefill does not apply or the device fails)."""
    try:
        from ._analytic_mi_null import analytic_mi_null, analytic_null_applicable, analytic_null_enabled, analytic_null_min_n
        from ._relevance_prefill_ktc import use_device_relevance_prefill
        from .evaluation import mrmr_null_signif_alpha
        from .info_theory import use_mi_chao_shen, use_mi_miller_madow, use_su_normalization
        from .info_theory.shared import get_group_mi

        n = int(factors_data.shape[0])
        if use_gpu or classes_y is None or freqs_y is None or get_group_mi() is not None:
            return 0
        if not (analytic_null_enabled() and n >= analytic_null_min_n()) or use_su_normalization() or use_mi_miller_madow() or use_mi_chao_shen():
            return 0
        # the candidates not cached yet picked by C-level maps (a comprehension over all of them ran 2 million steps over the 206 rounds of a 100000 x 10000 fit, 1.9 ms a round,
        # nearly all on cached candidates), then the single-column ones outside the confident cache among those few, in the same order
        from itertools import compress
        from operator import itemgetter, not_

        xs = list(map(itemgetter(1), feasible_candidates))
        fresh = list(compress(xs, map(not_, map(cached_MIs.__contains__, xs))))
        todo = [X for X in fresh if len(X) == 1 and X not in cached_confident_MIs]
        if len(todo) < 2 or not use_device_relevance_prefill(n, len(todo)):
            return 0
        cols = np.fromiter((int(X[0]) for X in todo), dtype=np.int64, count=len(todo))
        if cols.max() >= factors_data.shape[1]:
            return 0
        import cupy as cp

        from ._feature_engineering_pairs._pairs_analytic_gpu import resident_observed_mi_and_bins

        from ._fast_host_ops import take_columns

        codes = take_columns(factors_data, cols)  # the parallel gather: ``factors_data[:, cols]`` of 3000 int8 code columns at 100000 rows took 11.5 s
        dev = cp.asarray(codes)
        observed, bins = resident_observed_mi_and_bins(dev, np.asarray(classes_y), int(freqs_y.shape[0]), int(factors_nbins[cols].max()))
        by = int(freqs_y.shape[0])
        alpha = mrmr_null_signif_alpha()
        stored = 0
        for X, mi_x, bx in zip(todo, observed.tolist(), bins.tolist()):
            if bx < 0 or not analytic_null_applicable(n, int(bx), by):
                continue
            null_mean, p_value = analytic_mi_null(float(mi_x), n, int(bx), by)
            gain = float(mi_x)
            if p_value >= alpha:
                gain = max(0.0, gain - float(null_mean))
            cached_MIs[X] = gain
            stored += 1
        return stored
    except Exception as exc:  # evaluate_candidate scores whatever was not stored
        logger.warning("relevance MI prefill failed (%s: %s); the candidates are scored one by one", type(exc).__name__, exc)
        return 0
