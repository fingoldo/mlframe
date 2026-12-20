"""Device twin of the (pair, degree) cell enumeration + MI of the diff-basis FE (``_orthogonal_diff_basis_fe``).

The host path takes the pairs one at a time: the mean-filled difference of the two sources, the basis fit of that difference (two medians of the heavy-tail
check), the cells of every degree, then one batched MI over all the stacked cells. Here a block of pairs is differenced on the device from the frame store,
the basis fit of every difference is one batched pass (:func:`_basis_fit_device.fit_apply_device`, the params the host fit records), the cells of all
degrees come from one Clenshaw launch and the plug-in MI is computed on the device. Only the MI and the params return; the few winning cells are
rebuilt on the host as the recipe replays them (:class:`DiffReplayValues`).
"""

from __future__ import annotations

import logging
from typing import Any
from collections.abc import Sequence

import numpy as np

from mlframe.feature_selection.filters._fast_host_ops import stack_columns
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


class DiffReplayValues:
    """``cand_values``-like sequence over device-scored cells: element ``j`` is the replay of cell ``j`` from its recorded params (only the winners are asked for)."""

    def __init__(self, X: Any, cand_meta: list, basis: str) -> None:
        self._X = X
        self._meta = cand_meta
        self._basis = basis

    def __getitem__(self, j: int) -> np.ndarray:
        """Host values of cell ``j``: the double-precision mean-filled difference of its sources mapped with the recorded params, as ``_apply_orth_diff_basis`` replays it."""
        from ._orthogonal_shared import fit_axis_column
        from ._orthogonal_univariate_fe import _evaluate_basis_column

        col_a, col_b, deg, params = self._meta[j]
        diff = fit_axis_column(self._X, col_a) - fit_axis_column(self._X, col_b)
        return np.asarray(_evaluate_basis_column(diff, self._basis, int(deg), preprocess_params=params))

    def __len__(self) -> int:
        return len(self._meta)


@oom_resilient
def diff_basis_cells_on_device(
    X: Any, pairs: "Sequence[tuple[str, str]]", degrees: tuple, basis: str, y_arr: np.ndarray, nbins: int
) -> "tuple[list, list, np.ndarray] | None":
    """``(cand_cols, cand_meta, eng_mi)`` of every usable (pair, degree) cell in the host order (pair, then degree), ``cand_meta`` rows ``(col_a, col_b, degree, params)``,
    or ``None`` when the device path does not apply (no device, the host chosen for this size, a basis without a device fit)."""
    try:
        import cupy as cp

        from ._basis_cells_ktc import use_device_cells
        from ._basis_fit_device import PREPROCESS_FAMILY, fit_apply_device
        from ._cell_validity_gpu import cell_validity_gpu
        from ._device_blocks import first_block, run_column_blocks
        from ._fe_gpu_batch._devices import crit_float_dtype
        from ._fe_resident_operands import resident_operand
        from ._gpu_resident_basis import _clenshaw_basis_block_gpu
        from ._gpu_resident_fe import fe_gpu_resident_basis_mi_enabled
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
        from ._orthogonal_adaptive_degree_device import _mean_filled_columns, _stored_finite_block
        from ._orthogonal_diff_basis_fe import _diff_col_name
        from .hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
    except Exception as exc:
        log_throttle(logger, "diff_basis_device_imports", logging.DEBUG, "diff-basis device path unavailable (%s: %s)", type(exc).__name__, exc)
        return None
    n = len(X)
    pairs = [(str(a), str(b)) for a, b in pairs]
    if not pairs or n < 30 or basis not in PREPROCESS_FAMILY or not fe_gpu_resident_basis_mi_enabled() or not use_device_cells(n, operands=(X,)):
        return None
    degrees = tuple(int(d) for d in degrees)
    try:
        dt = crit_float_dtype()
        robust = bool(_robust_axis_enabled())
        y_int = np.ascontiguousarray(y_arr, dtype=np.int64).ravel()
        y_gpu = resident_operand(y_int, "diff_basis_y_int", dtype=np.int64)
        y_min, n_classes = int(y_int.min()), int(y_int.max()) - int(y_int.min()) + 1
        nd = len(degrees)

        def block_cells(lo: int, hi: int) -> list:
            """``(pair, degree position, params, MI)`` of the usable cells of the pairs ``lo:hi`` (pairs numbered as in ``pairs``)."""
            part = pairs[lo:hi]
            srcs = sorted({c for pair in part for c in pair})
            at = {c: i for i, c in enumerate(srcs)}
            S = _stored_finite_block(cp, X, srcs, dt)
            if S is None:
                S = cp.asarray(stack_columns(_mean_filled_columns(X, srcs, dt)), dtype=dt)
            ia = cp.asarray(np.asarray([at[a] for a, _ in part], dtype=np.int64))
            ib = cp.asarray(np.asarray([at[b] for _, b in part], dtype=np.int64))
            D = S[:, ia] - S[:, ib]
            del S
            # a constant difference (identical sources after the fill) carries no signal: the host skips the pair before fitting it
            # Intentional float64: column std is a double accumulator for the constant test
            live = np.flatnonzero(cp.asnumpy(D.std(axis=0, dtype=cp.float64)) > 1e-12)
            if live.size == 0:
                return []
            if live.size < len(part):
                D = D[:, cp.asarray(live)]
            Z, params = fit_apply_device(cp, cp.ascontiguousarray(D), [basis] * int(live.size), robust, dt)
            del D
            cand = _clenshaw_basis_block_gpu(cp, Z, basis, list(degrees))  # (n, live * nd), degree-major
            del Z
            usable, _mean = cell_validity_gpu(cp, cand)
            keep = np.flatnonzero(usable)
            if keep.size == 0:
                return []
            mi = np.asarray(
                _plugin_mi_classif_batch_cuda_resident(
                    cand if keep.size == cand.shape[1] else cand[:, cp.asarray(keep)], y_gpu, int(nbins), y_min=y_min, n_classes=n_classes, relax_binning=True
                ),
                dtype=np.float64,  # Intentional float64: MI statistic vector
            )
            m = int(live.size)
            return [(lo + int(live[int(c) % m]), int(c) // m, params[int(c) % m], float(mi[pos])) for pos, c in enumerate(keep)]

        multiple = 2 * nd + 6
        pieces = run_column_blocks(cp, len(pairs), first_block(cp, n, len(pairs), max(np.dtype(dt).itemsize, 4), multiple), block_cells)
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(
            logger, "diff_basis_device_failed", logging.WARNING, "device diff-basis cells failed (%s: %s); using the host path", type(exc).__name__, exc
        )
        return None
    found = sorted((c for p in pieces for c in p), key=lambda r: r[:2])  # host order: pair, then degree
    cand_cols = [_diff_col_name(pairs[p][0], pairs[p][1], basis, degrees[k]) for p, k, _pp, _mi in found]
    cand_meta = [(pairs[p][0], pairs[p][1], degrees[k], dict(pp)) for p, k, pp, _mi in found]
    eng_mi = np.array([r[3] for r in found], dtype=np.float64)  # Intentional float64: MI statistic vector
    return cand_cols, cand_meta, eng_mi
