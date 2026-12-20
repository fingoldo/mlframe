"""The host preparation of the batched Fourier detector (guards, seeded split and row cap, core span) done for all columns at once on the device.

``detect_fourier_freqs_batch_gpu`` prepared each column on the host pool: a cast, a finiteness pass, the constant-column test, two boolean-mask gathers, the row cap and a two-quantile
core span (``np.quantile``) per column, about 1.1 ms each, holding the interpreter lock against the other stage threads while the device waited (232 columns at 100000 x 1000: GPU-idle
samples worth about 0.85 s). Here the columns of one row count and target are cast on the host into one block, uploaded once, and the device does the finiteness test, the range of the
constant-column test, the split and cap gathers and the sort for the core span; the host reads back two numbers and four order statistics per column. The split columns stay on the device
for the detector, which no longer uploads them.

Same members as the host path: the gathers and the order statistics are exact, the constant-column test is settled by the exact range as ``fe_std_below`` settles it (a column whose range
does not settle it takes ``fe_std_below`` itself), and the core span repeats ``np.quantile``'s linear interpolation on the same order statistics with the same operations.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from .._fe_frame_ops import fe_std_below
from ._fourier_core_cycles import CORE_Q_HI, CORE_Q_LO
from ._fourier_detect_gpu_resident import _seeded_split_masks, _seeded_subsample_idx, _target_side_of_split

#: The range above which ``fe_std_below`` answers False without the standard deviation (``1e6 * tol`` at its default ``tol``).
_RANGE_SETTLES = 1e6 * 1e-12


def _core_span_from_order_stats(lo_pair: np.ndarray, hi_pair: np.ndarray, n: int) -> np.ndarray:
    """``hi - lo`` of ``np.quantile(z, [CORE_Q_LO, CORE_Q_HI])`` per column from the sorted values at the two neighbouring positions of each quantile (``(C, 2)`` each, the column dtype): the
    virtual index, its floor, the weight and the interpolation of numpy's ``linear`` method, operation for operation."""
    q = np.asarray([CORE_Q_LO, CORE_Q_HI])
    virtual = (n - 1) * q
    previous = np.floor(virtual)
    gamma = np.asanyarray(virtual - previous)
    out = np.empty((lo_pair.shape[0], 2), dtype=np.result_type(lo_pair.dtype, gamma.dtype))
    for k, pair in enumerate((lo_pair, hi_pair)):
        # the weight stays a one-element array, as in np.quantile: a float scalar times a float32 array would stay float32 under numpy's value-based casting
        a, b, t = pair[:, 0], pair[:, 1], gamma[k : k + 1]
        diff_b_a = np.subtract(b, a)
        lerp = np.asanyarray(np.add(a, diff_b_a * t))
        if bool(t[0] >= 0.5):
            lerp = np.subtract(b, diff_b_a * (1 - t))
        out[:, k] = lerp
    return np.asarray(out[:, 1] - out[:, 0])


def _quantile_positions(n: int) -> "tuple[int, int, int, int]":
    """The sorted positions numpy reads for the two core quantiles of ``n`` values: floor and floor + 1 of each virtual index (the last position when the index reaches it)."""
    pos = []
    for q in (CORE_Q_LO, CORE_Q_HI):
        v = (n - 1) * q
        p = int(np.floor(v))
        if v >= n - 1:
            pos.extend([n - 1, n - 1])
        else:
            pos.extend([p, p + 1])
    return pos[0], pos[1], pos[2], pos[3]


def prepare_members_device(cp: Any, jobs: "Sequence[tuple]", *, min_rows: int, fourier_detect_max_n: int) -> "list[tuple | None]":
    """``[(j, grid, z_tr, z_va, y_tr, y_va, span) or None]`` in job order, as the host ``_prepare`` of ``detect_fourier_freqs_batch_gpu`` gives them, with ``z_tr`` / ``z_va`` device rows.

    Raises on a device failure (the caller then prepares on the host)."""
    from .._device_blocks import first_block, run_column_blocks
    from .._device_sort_safe import device_sort

    crit = np.dtype(_crit_np_dtype())
    cap = int(fourier_detect_max_n)
    out: "list[tuple | None]" = [None] * len(jobs)
    kinds: "dict[tuple, list[int]]" = {}
    targets: dict = {}
    for j, (z01, y, f_grid) in enumerate(jobs):
        n = int(np.size(z01))
        if n != int(np.size(y)) or n < int(min_rows):
            continue
        grid = [float(f) for f in f_grid if float(f) > 0.0]
        key = (n, id(y))
        if key not in targets:
            targets[key] = _target_side_of_split(y, n, cap)
        if targets[key] is None or not grid:
            continue
        kinds.setdefault(key, []).append(j)
    for (n, yid), members in kinds.items():
        train_mask, val_mask = _seeded_split_masks(n)
        tr_idx, va_idx = np.flatnonzero(train_mask), np.flatnonzero(val_mask)
        if tr_idx.size < 16 or va_idx.size < 8:
            continue
        if cap > 0 and tr_idx.size > cap:
            sub_tr, sub_va = _seeded_subsample_idx(tr_idx.size, cap, va_idx.size, max(8, cap // 2))
            tr_idx = tr_idx[sub_tr]
            if sub_va is not None:
                va_idx = va_idx[sub_va]
        tr_dev, va_dev = cp.asarray(tr_idx), cp.asarray(va_idx)
        positions = cp.asarray(np.asarray(_quantile_positions(n), dtype=np.int64))
        y_tr, y_va = targets[(n, yid)]

        def block(lo: int, hi: int, _members=members, _n=n, _tr=tr_dev, _va=va_dev, _pos=positions, _y=(y_tr, y_va)) -> None:
            """Prepare the members ``lo:hi`` of this kind."""
            ids = _members[lo:hi]
            host = np.empty((len(ids), _n), dtype=crit)
            for r, j in enumerate(ids):
                # the assignment casts to the column dtype; the host path casts to double first, which rounds the same for every float and every integer below 2**53
                host[r] = np.asarray(jobs[j][0]).ravel()
            Z = cp.asarray(host)
            finite = cp.isfinite(Z).all(axis=1)
            stats = cp.asnumpy(cp.stack([finite.astype(Z.dtype), Z.min(axis=1), Z.max(axis=1)]))
            order_stats = cp.asnumpy(device_sort(Z, axis=1)[:, _pos])
            z_tr, z_va = Z[:, _tr], Z[:, _va]
            spans = _core_span_from_order_stats(order_stats[:, :2], order_stats[:, 2:], _n)
            for r, j in enumerate(ids):
                if not stats[0, r]:
                    continue
                if not float(stats[2, r]) - float(stats[1, r]) > _RANGE_SETTLES and fe_std_below(host[r]):
                    continue
                grid = [float(f) for f in jobs[j][2] if float(f) > 0.0]
                out[j] = (j, grid, z_tr[r], z_va[r], _y[0], _y[1], float(spans[r]))

        run_column_blocks(cp, len(members), first_block(cp, n, len(members), crit.itemsize, 8), block)
    return out


__all__ = ["prepare_members_device"]
