"""Device twin of the k-fold OOF MI scorer's fold step (``_orthogonal_three_gate_mi_fe.score_features_by_kfold_oof_mi``).

Per fold and column: equi-frequency edges at ``linspace(0, 1, nbins + 1)[1:-1]`` from the TRAIN rows (numpy's linear quantile, the radix select's values),
the TEST rows binned against them (``searchsorted(side="right")``; the host deduplicates the edges, which only renumbers bins, so the partition and every
entropy and observed support are the same), and the Miller-Madow MI of ``_mi_from_binned_xy`` with ``clip_zero=False``: ``H(X) + H(Y) - H(X, Y) -
(k_x k_y - k_x - k_y + 1) / (2 n)`` with the observed supports of the held-out fold. Only the summation order differs from the host (round-off).
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections.abc import Iterator
from typing import Any, Optional

import numpy as np
from mlframe.utils.log_throttle import log_throttle

from ._fe_frame_device_store import upload_block
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


def _sweep_kfold() -> list:
    """Host-vs-device sweep of the k-fold OOF MI scorer for its kernel-tuning entry."""
    from ._orthogonal_three_gate_mi_fe import score_features_by_kfold_oof_mi
    from ._scorer_device_dispatch import sweep_scorer, synthetic_scorer_frame

    return sweep_scorer(lambda inp: score_features_by_kfold_oof_mi(*inp)["engineered_mi_oof"].to_numpy(), synthetic_scorer_frame)


def kfold_oof_mi_device_enabled(n_rows: int, n_cols: int) -> bool:
    """Whether the folds run on the device: a usable GPU, ``MLFRAME_KFOLD_OOF_MI_DEVICE`` not ``0`` and this scorer's own tuned choice for this size."""
    if os.environ.get("MLFRAME_KFOLD_OOF_MI_DEVICE", "1").strip() == "0":
        return False
    try:
        from ._gpu_policy import cuda_available_for_run

        if not cuda_available_for_run():
            return False
        from ._scorer_device_dispatch import scorer_device_choice

        return scorer_device_choice("kfold_oof_mi", int(n_rows), int(n_cols), sweep=_sweep_kfold)
    except Exception as exc:
        log_throttle(logger, "_kfold_oof_mi_gpu.except_40", logging.WARNING, "k-fold OOF MI device check failed (%s); host", exc)
        return False


_HELD = threading.local()


def _held_matrices() -> dict:
    """The matrices ``held_on_device`` has on the device for this thread, by ``id`` of the host array."""
    held = getattr(_HELD, "arrays", None)
    return held if held is not None else {}


@contextlib.contextmanager
def held_on_device(*arrays: np.ndarray) -> Iterator[None]:
    """Upload each host matrix of ``arrays`` once for the folds run inside the block, and release it on exit.

    The folds of one matrix used to upload their two row slices each, k times the matrix in all. The copy lives only as long as the folds: a long-lived cache (the resident-operand table) held 120 MB of a
    pool limited to half a gigabyte and starved the allocations that followed. A matrix is held only when the pool has room for four times its size (the copy, the fold's two slices and temporaries);
    one that does not fit keeps the per-fold upload."""
    held: dict = {}
    try:
        import cupy as cp

        from ._fe_gpu_vram import pool_room_bytes

        for a in arrays:
            room = pool_room_bytes(cp) - 4 * sum(int(h.nbytes) for h in held.values())
            if a.size and a.ndim == 2 and id(a) not in held and 4 * int(a.nbytes) <= room:
                held[id(a)] = upload_block(cp, a, 0, int(a.shape[1]))  # the frame store's columns when ``a`` is a registered frame matrix
    except Exception as exc:  # best-effort: no device or no room, every fold uploads its own slices (same values)
        log_throttle(logger, "_kfold_oof_mi_gpu.held_on_device", logging.INFO, "k-fold OOF MI: the matrix is not held on the device (%s: %s)", type(exc).__name__, exc)
        held.clear()
    _HELD.arrays = held
    try:
        yield
    finally:
        _HELD.arrays = None
        held.clear()


@oom_resilient
def fold_mi_device(arr: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, y_test_bin: np.ndarray, nbins: int) -> Optional[np.ndarray]:
    """``(n_cols,)`` OOF MI of every column of ``arr`` for one fold (the host ``_one_fold`` values up to round-off), or ``None`` on any device fault."""
    try:
        import cupy as cp

        from ._fe_batched_mi_cmi import _batched_joint_counts2
        from ._gpu_resident_discretize import _searchsorted_codes
        from ._gpu_resident_select import radix_quantiles_grouped

        n_cols = int(arr.shape[1])
        if n_cols == 0:
            return np.zeros(0, dtype=np.float64)  # Intentional float64: score statistic output contract
        from ._fe_gpu_vram import fe_gpu_has_vram_cushion

        # Admission before the copy: the fold's two row slices (and about as much again in temporaries) must fit the VRAM cushion,
        # otherwise the host runs the fold. Checked first so a fold too large for the card is never copied to it.
        fold_bytes = int(arr.itemsize) * n_cols * (len(train_idx) + len(test_idx))
        if not fe_gpu_has_vram_cushion(2 * fold_bytes):
            return None
        held = _held_matrices().get(id(arr))
        if held is not None:  # the folds of this matrix run inside ``held_on_device``: its rows are gathered on the device
            tr = held[cp.asarray(np.ascontiguousarray(train_idx))]
            te = held[cp.asarray(np.ascontiguousarray(test_idx))]
        else:
            tr = cp.asarray(np.ascontiguousarray(arr[train_idx, :]))
            te = cp.asarray(np.ascontiguousarray(arr[test_idx, :]))
        qs = np.linspace(0.0, 1.0, int(nbins) + 1)[1:-1]
        if qs.size == 0:
            return None
        edges = radix_quantiles_grouped(tr, qs)  # (nbins - 1, K) double, numpy's linear quantile of the train rows
        del tr
        if edges is None:
            return None
        codes = _searchsorted_codes(te, edges).astype(cp.int64)  # (n_test, K), side="right"
        del te
        yb = cp.asarray(np.ascontiguousarray(y_test_bin, dtype=np.int64))
        ky = int(y_test_bin.max()) + 1 if y_test_bin.size else 1
        kx = int(nbins)
        n = float(len(test_idx))
        counts = _batched_joint_counts2(codes, yb, kx, ky).astype(cp.float64).reshape(n_cols, kx, ky)  # Intentional float64: entropy accumulators

        def _h(c: Any, axis: "tuple[int, ...]") -> "tuple[Any, Any]":
            """Plug-in entropy (nats) and observed support of the counts summed over everything but ``axis``-complement."""
            p = c / n
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = cp.where(c > 0, p * cp.log(cp.where(c > 0, p, 1.0)), 0.0)
            return -terms.sum(axis=axis), (c > 0).sum(axis=axis)

        cx = counts.sum(axis=2)
        h_x, k_x = _h(cx, (1,))
        h_xy, _ = _h(counts, (1, 2))
        cy = counts[0].sum(axis=0)
        h_y, k_y = _h(cy, (0,))
        k_x = k_x.astype(cp.float64)  # Intentional float64: Miller-Madow support term
        k_y = float(k_y)
        mi = h_x + float(h_y) - h_xy
        ok = (k_x > 0) & (k_y > 0)
        bias = (k_x * k_y - k_x - k_y + 1.0) / (2.0 * n)
        mi = cp.where(ok, mi - bias, mi)
        return np.asarray(cp.asnumpy(mi), dtype=np.float64)  # Intentional float64: score statistic output contract
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "_kfold_oof_mi_gpu.except_93", logging.WARNING, "k-fold OOF MI fold on the device failed (%s: %s); host", type(exc).__name__, exc)
        return None


from pyutilz.performance.kernel_tuning.registry import kernel_tuner as _kernel_tuner

from ._scorer_device_dispatch import remember_scorer_spec as _remember_scorer_spec
from ._scorer_device_dispatch import scorer_spec_kwargs as _scorer_spec_kwargs

_remember_scorer_spec("kfold_oof_mi", _kernel_tuner(**_scorer_spec_kwargs("kfold_oof_mi", _sweep_kfold)))
