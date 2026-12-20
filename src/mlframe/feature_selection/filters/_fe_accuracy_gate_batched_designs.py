"""Batched held-out uplift of engineered columns over MULTI-column base designs (the conditional pass of the accuracy gate).

The second pass of the engineered accuracy gate probes each Fourier / chirp column against its raw source PLUS that source's surviving
base siblings, one ``measure_feature_uplift`` call per column on the host (10 folds of a 5000-row subsample each). Those probes share what
the first pass's batch shares: one seeded draw of the rows and one set of folds built from ``y`` alone; only the design differs, now
``k`` columns wide instead of one. The fused fold kernel takes any width up to ``MAX_K``, so the candidates are grouped by base width and
each group runs as one batch: the base designs once per distinct (source, siblings), the augmented designs ``k + 1`` wide.

A candidate the batch cannot decide (a non-finite value on the drawn rows, a base too wide for the kernel, a fit that did not converge)
comes back ``nan`` and the caller probes it on the host as before. The bar is the gate's selection: the same kept and dropped columns as the
per-column probe (``tests/feature_selection/fe/test_accuracy_gate_batched_designs.py``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Optional

import numpy as np
from mlframe._finite import all_finite

from ._fe_accuracy_gate_batched import _device_block_designs, _fold_assignment, _fold_auc_device, _fold_auc_launch, _fold_resident, batched_enabled
from ._fe_usability_signal import _crit_np_dtype

logger = logging.getLogger(__name__)


def shared_probe_folds(y: np.ndarray, rows: np.ndarray, *, seed: int, n_splits: int = 10) -> "Optional[tuple[np.ndarray, list]]":
    """``(y_enc, folds)`` of the per-candidate probe on the drawn ``rows`` of a binary ``y``, or ``None`` when the batch does not apply.

    The folds depend on ``y`` and ``seed`` only (``_probe_splits`` reads the design for its row count), so every candidate of the gate
    sees these same folds; a fold whose training rows hold one class is skipped, as the host probe skips it.
    """
    from ._fe_accuracy_gate import _newton_probe_enabled, _probe_splits, infer_classification

    if not batched_enabled() or not _newton_probe_enabled():
        return None
    y_arr = np.asarray(y).ravel()
    if y_arr.size == 0 or not infer_classification(y_arr):
        return None
    y_sub = y_arr[np.asarray(rows)]
    if y_sub.size < 40 or np.unique(y_sub).size != 2:  # a multiclass probe scores the hit rate of a scikit-learn fit, which the batch does not reproduce
        return None
    probe = _probe_splits(np.zeros((y_sub.size, 1)), y_sub, classification=True, n_splits=int(n_splits), seed=int(seed), groups=None)
    if probe is None:
        return None
    split_iter, y_enc, binary, _n = probe
    if not binary:
        return None
    folds = [(tr, va) for tr, va in split_iter if np.unique(y_enc[tr]).size >= 2]
    return (y_enc, folds) if folds else None


def batched_uplift_designs(
    base_designs: Sequence[Sequence[np.ndarray]], eng_cols: Sequence[np.ndarray], y_enc: np.ndarray, *, folds: Sequence[tuple], base_of: Sequence[int], lam: float = 1.0
) -> "Optional[np.ndarray]":
    """``(n_candidates,)`` mean held-out AUC uplift of each engineered column over its base design, ``nan`` where the batch does not decide, ``None`` on a device fault.

    ``base_designs[b]`` is the list of ``(n,)`` columns of distinct base design ``b`` and ``base_of[i]`` the design of candidate ``i``; a
    design shared by several candidates is fitted once. Candidates are batched per base width; a base of ``MAX_K`` columns or more leaves
    its candidates ``nan`` (the augmented design would not fit the kernel).
    """
    if not eng_cols:
        return np.empty(0)
    try:
        import cupy as cp

        from ._gpu_policy import cuda_available_for_run
        from ._fe_accuracy_gate_kernel import MAX_K, MAX_VA

        if not cuda_available_for_run():
            return None
        real = np.dtype(_crit_np_dtype())
        n = int(np.asarray(y_enc).ravel().shape[0])
        fold_of, eval_folds = _fold_assignment(n, folds)
        if max(int(np.count_nonzero(fold_of == f)) for f in range(len(folds))) > MAX_VA:
            return None  # a held-out fold the block cannot reduce in shared memory
        fold_resident = _fold_resident(cp, np.ascontiguousarray(np.asarray(y_enc).ravel(), dtype=real), fold_of, eval_folds, real)
        uplift = np.full(len(eng_cols), np.nan)  # Intentional float64: the uplift is a mean of double AUC differences
        widths = sorted({len(base_designs[b]) for b in set(base_of)})
        for k in widths:
            if k + 1 > MAX_K:
                continue
            used = sorted({b for b in base_of if len(base_designs[b]) == k})
            row_of = {b: r for r, b in enumerate(used)}
            bases = np.ascontiguousarray(np.stack([np.stack([np.asarray(c, dtype=real).ravel() for c in base_designs[b]]) for b in used]))  # (m, k, n) feature-major
            base_auc = _fold_auc_device(cp, bases, fold_resident, eval_folds, lam)
            del bases
            cands = [i for i in range(len(eng_cols)) if len(base_designs[base_of[i]]) == k]
            block = min(len(cands), _device_block_designs(cp, n, k + 1, real.itemsize))
            out_buf = cp.empty((block, int(eval_folds.shape[0])), dtype=cp.float64)  # Intentional float64: the kernel's {ACC} output
            for start in range(0, len(cands), block):
                idx = cands[start : start + block]
                aug = np.empty((len(idx), k + 1, n), dtype=real)
                for row, i in enumerate(idx):
                    for j, c in enumerate(base_designs[base_of[i]]):
                        aug[row, j, :] = np.asarray(c, dtype=real).ravel()
                    aug[row, k, :] = np.asarray(eng_cols[i], dtype=real).ravel()
                aug_auc = _fold_auc_launch(cp, aug, fold_resident, eval_folds, lam, out_buf)
                delta = aug_auc - base_auc[np.asarray([row_of[base_of[i]] for i in idx], dtype=np.int64)]
                uplift[np.asarray(idx, dtype=np.int64)] = np.mean(delta, axis=1)  # NaN on any fold makes the candidate NaN, so the host probes it
        return uplift
    except Exception as exc:  # any device fault: the caller keeps the per-candidate host probe
        logger.warning("batched conditional accuracy-gate probe not used (%s: %s); the per-candidate host probe decides", type(exc).__name__, exc)
        return None


def batched_conditional_uplifts(
    base_designs: Sequence[Sequence[np.ndarray]], eng_cols: Sequence[np.ndarray], base_of: Sequence[int], y: np.ndarray, rows: np.ndarray, *, seed: int
) -> "Optional[np.ndarray]":
    """Uplift of each candidate over its base design on the drawn ``rows`` (columns already cut to them), ``nan`` where the per-candidate probe
    must decide, or ``None`` when the batch does not apply. A candidate whose base or engineered values are not all finite on the rows is left
    ``nan``: the host probe drops those rows for that candidate alone, which gives it rows of its own."""
    shared = shared_probe_folds(y, rows, seed=seed)
    if shared is None:
        return None
    y_enc, folds = shared
    crit = _crit_np_dtype()
    designs = [[np.asarray(c, dtype=crit).ravel() for c in d] for d in base_designs]
    engs = [np.asarray(e, dtype=crit).ravel() for e in eng_cols]
    finite_design = [all(all_finite(c) for c in d) for d in designs]
    covered = [i for i in range(len(engs)) if finite_design[base_of[i]] and all_finite(engs[i])]
    out = np.full(len(engs), np.nan)  # Intentional float64: the uplift is a mean of double AUC differences
    if not covered:
        return out
    got = batched_uplift_designs(
        designs, [engs[i] for i in covered], y_enc.astype(np.float64), folds=folds, base_of=[base_of[i] for i in covered]  # Intentional float64: double labels for the Newton solve
    )
    if got is None:
        return None
    out[np.asarray(covered, dtype=np.int64)] = got
    return out


__all__ = ["batched_conditional_uplifts", "batched_uplift_designs", "shared_probe_folds"]
