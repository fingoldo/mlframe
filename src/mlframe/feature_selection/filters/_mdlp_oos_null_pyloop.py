"""The held-out-validated null MI of :func:`_mdlp_oos_honest_njit.honest_validated_null_columns`, as a Python loop over permutations and columns.

The cut search of each (permutation, continuous column) is asked from a provider, so the search can run on the CPU (the production njit path,
:func:`cpu_cuts`) or on a device chosen by the kernel tuning cache. Everything after the cut points (the codes and the MI) is the same njit code as
production, so with the CPU provider the output equals ``honest_validated_null_columns`` bit for bit (the same seeds, the same calls in the same order).
"""

from __future__ import annotations

from typing import Callable, Any

import numpy as np
from numba import njit

from ._mdlp_oos_honest_njit import (
    _codes_from_column_cuts,
    _mi_codes,
    _n_unique_codes,
    _presort_columns,
    oos_mdlp_cuts_presorted_njit,
)
import logging

logger = logging.getLogger(__name__)


@njit(cache=True, nogil=True)
def _seed_numba(s):
    """Seed numba's generator (the holdout draw of the cut search)."""
    np.random.seed(s)


def cpu_cuts(xj: Any, yr_p: Any, order_row: Any, n_classes_total: Any, min_split: Any, max_depth: Any, tol: Any, val_min: Any, holdout_frac: Any, seed: Any) -> Any:
    """The production cut search of one column: numba's generator seeded with ``seed``, then the presorted search (CPU)."""
    _seed_numba(seed)
    return oos_mdlp_cuts_presorted_njit(xj, yr_p, order_row, n_classes_total, min_split, max_depth, tol, val_min, holdout_frac)


def honest_null_columns_pyloop(raw_cont: Any, is_cont: Any, fixed_codes: Any, fixed_nbins: Any, y_raw: Any, y_codes: Any, n_classes_total: Any, perms: Any, min_split: Any, max_depth: Any, tol: Any,
                               val_min: Any, holdout_frac: Any, seed: Any, q_fallback: Any, q_fallback_len: Any, q_refine: Any, q_refine_len: Any, eval_rows: Any, col_slot: Any, nan_cont: Any,
                               cuts_provider: Callable = cpu_cuts) -> Any:
    """``(plain, corrected)`` of shape ``(perms.shape[0], k)``, as :func:`honest_validated_null_columns`; the cut search of each continuous column
    is ``cuts_provider(xj, yr_p, order_row, n_classes_total, min_split, max_depth, tol, val_min, holdout_frac, seed)``."""
    n_perm_rows = perms.shape[0]
    k = is_cont.shape[0]
    slot_has_nan = np.zeros(nan_cont.shape[1], dtype=np.bool_)
    for s_ in range(nan_cont.shape[1]):
        slot_has_nan[s_] = bool(nan_cont[:, s_].any())
    plain = np.zeros((n_perm_rows, k), dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    corrected = np.zeros((n_perm_rows, k), dtype=np.float64)
    order = _presort_columns(raw_cont)
    m = eval_rows.shape[0]
    for b in range(n_perm_rows):
        rp = perms[b]
        yc_p = np.asarray(y_codes)[rp].astype(np.int64)
        yr_p = np.asarray(y_raw)[rp].astype(np.int64)
        ys = yc_p[eval_rows].astype(np.int64)
        ny = int(ys.max()) + 1 if m else 0
        ky_eff = float(np.unique(ys).size)
        for j in range(k):
            if is_cont[j]:
                slot = int(col_slot[j])
                cuts = cuts_provider(raw_cont[:, slot], yr_p, order[slot], n_classes_total, min_split, max_depth, tol, val_min, holdout_frac,
                                     seed + b * 1000003 + j)
                xs = np.empty(m, dtype=np.int64)
                n_x = _codes_from_column_cuts(raw_cont[:, slot], np.asarray(cuts, dtype=np.float64), nan_cont[:, slot], bool(slot_has_nan[slot]),  # Intentional float64: the statistic runs in double precision, as the host reference
                                              q_fallback[j, : q_fallback_len[j]], q_refine[j, : q_refine_len[j]], eval_rows, xs)
            else:
                fs = int(col_slot[j])
                n_x = int(fixed_nbins[j])
                xs = np.asarray(fixed_codes)[eval_rows, fs].astype(np.int64)
            mi = _mi_codes(xs, n_x, ys, ny)
            kx_eff = float(_n_unique_codes(xs))
            plain[b, j] = mi
            corrected[b, j] = mi - (kx_eff - 1.0) * (ky_eff - 1.0) / (2.0 * m)
    return plain, corrected


def device_cuts(xj: Any, yr_p: Any, order_row: Any, n_classes_total: Any, min_split: Any, max_depth: Any, tol: Any, val_min: Any, holdout_frac: Any, seed: Any) -> Any:
    """The cut search of one column on the device: the same seeded draw as :func:`cpu_cuts` (numba's generator seeded with ``seed``), the presorted
    de-duplication on the host, then the device search on the distinct pairs with that holdout. Falls back to :func:`cpu_cuts` without a usable device."""
    from ._mdlp_oos_honest_njit import holdout_perm_njit, oos_dedupe_presorted_njit
    from ._mdlp_oos_honest_twin_gpu import oos_mdlp_cuts_dev_hold

    _seed_numba(seed)
    xd, yd = oos_dedupe_presorted_njit(xj, yr_p, order_row)
    if xd.shape[0] == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    perm, n_hold = holdout_perm_njit(int(xd.shape[0]), holdout_frac)
    out = oos_mdlp_cuts_dev_hold(xd, yd, perm[:n_hold], n_classes_total, min_split, max_depth, tol, val_min)
    if out is None:
        return cpu_cuts(xj, yr_p, order_row, n_classes_total, min_split, max_depth, tol, val_min, holdout_frac, seed)
    return out


def cuts_provider_for(n_rows: int) -> Any:
    """The cut-search provider of a column of ``n_rows`` rows as the kernel tuning cache decides: :func:`device_cuts` where the cache says the device
    wins the per-column cut search, else :func:`cpu_cuts` (also when no entry exists or the cache cannot answer)."""
    from ._mdlp_oos_cuts_ktc import DEVICE_FALLBACK_ROWS, _SPEC

    if _SPEC is None:
        return device_cuts if int(n_rows) >= DEVICE_FALLBACK_ROWS else cpu_cuts
    try:
        return device_cuts if str(_SPEC.choose(n_samples=int(n_rows))) == "device" else cpu_cuts
    except Exception as exc:
        logger.debug("cuts_provider_for: %s: %s; the host path serves", type(exc).__name__, exc)
        return device_cuts if int(n_rows) >= DEVICE_FALLBACK_ROWS else cpu_cuts
