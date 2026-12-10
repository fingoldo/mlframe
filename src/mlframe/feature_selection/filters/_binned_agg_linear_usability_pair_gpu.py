"""Device form of the per-pair state and the observed candidate gains of ``_binned_agg_linear_usability.linear_usability_keeps``.

The host form standardises the sampled rows of every source column and candidate, sorts them by fold and runs a pass over the rows per fold for the
Gram tables, the per-(fold, cell) sums and the cross sums of each candidate; with the candidates on the device each of them was first copied back.
Here the rows stay on the device: the design ``Z = [1, standardised sources, class indicators]`` in fold order, one ``Z_f' Z_f`` product per fold, one
weighted ``bincount`` per column of ``Z`` for the cell sums, and for ALL candidates of the pair together one ``C_f Z_f`` product per fold, the squares
and the per-cell means. Only the small per-fold and per-cell tables come back; the solves of ``_prepare_from_grams`` and ``_gains_from_sums`` stay on
the host and are shared with the host form.

The row subsample and the fold assignment are drawn on the host with the pair's own generator in the order of the host form, so the folds are the
same; the sums are reduced in a different order, so the gains agree with the host form to rounding (about 1e-12 relative), not bit for bit.

Opt-in (``MLFRAME_BINAGG_USABILITY_PAIR_DEVICE=1``), not the default. Measured 2026-12-10, GTX 1050 Ti, 100000 rows, 4 candidates, 50 cells: 19 ms per pair
against 31 ms for the host form when run alone. Inside ``fit_transfers.py 100000 1000``, however, ``_keep_linearly_usable`` went from 1.49 s to 2.67 s: the pairs run on
a thread pool, where the host form's compiled passes release the interpreter lock and scale over the threads, while the about 90 cupy calls per pair here hold it and
run one pair at a time. A fused kernel with the host prelude (fold permutation, ``unique``, ``dense_codes``) moved off the lock would be needed to win there.
The fit now runs the pairs through ``_binned_agg_linear_usability_batch_gpu``, which shares every launch over a chunk of pairs (1.71 -> 0.51 s for
``_keep_linearly_usable`` in that fit); this one-pair form stays the reference of a single pair.
"""

from __future__ import annotations

import os
import zlib
from typing import Any

import numpy as np

from ._binned_agg_linear_usability import _MAX_CLASSES, _MAX_ROWS, _MIN_ROWS, _N_FOLDS, _gains_from_sums, _prepare_from_grams
from ._cuda_probe import cuda_ok as _cuda
from ._fe_usability_signal import _crit_np_dtype


def pair_device_enabled() -> bool:
    """Whether ``linear_usability_keeps`` builds the pair state on the device (``MLFRAME_BINAGG_USABILITY_PAIR_DEVICE=1``) instead of the host form (the default)."""
    return os.environ.get("MLFRAME_BINAGG_USABILITY_PAIR_DEVICE", "").strip() == "1"


def _standardise_rows(cp: Any, block: Any) -> Any:
    """Each row of ``block`` (double) centred and scaled by the mean and standard deviation of its finite entries; non-finite entries and constant rows become 0
    (the device form of ``_standardised``)."""
    finite = cp.isfinite(block)
    count = finite.sum(axis=1, keepdims=True)
    safe = cp.where(finite, block, 0.0)
    mean = safe.sum(axis=1, keepdims=True) / cp.maximum(count, 1)
    dev = cp.where(finite, block - mean, 0.0)
    std = cp.sqrt((dev * dev).sum(axis=1, keepdims=True) / cp.maximum(count, 1))
    return cp.where((std > 0.0) & finite, dev / cp.where(std > 0.0, std, 1.0), 0.0)


def observed_gains_dev(X: Any, srcs: Any, cands: dict, y_cls: Any, cell_ids: Any, pair_key: str) -> "dict | None":
    """The pair state and the per-fold observed gains of every candidate, computed on the device.

    Returns ``None`` when the device form does not apply (no device, a host candidate, candidates of different lengths or not as long as ``y``), so the
    caller keeps the host form; ``{"state": None}`` when the pair cannot be checked (too few rows, classes or cells, as in ``_pair_state``). Otherwise
    ``{"state", "names", "per_fold", "means"}``: the state as ``_pair_state`` returns it (``prep`` without the row arrays), the names of the
    non-constant candidates, their ``(D, folds)`` gains and ``(D, cells)`` per-cell means of the standardised candidate.
    """
    values = list(cands.values())
    if not values or not all(hasattr(v, "get") and v.ndim == 1 for v in values):
        return None
    try:
        import cupy as cp
        import cupyx
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    y_all = np.asarray(y_cls).ravel()
    n = y_all.shape[0]
    if any(int(v.shape[0]) != n for v in values):
        return None
    rng = np.random.default_rng(zlib.crc32(pair_key.encode("utf-8")))
    rows = np.sort(rng.choice(n, size=_MAX_ROWS, replace=False)) if n > _MAX_ROWS else None
    m = n if rows is None else rows.size
    y_rows = y_all if rows is None else y_all[rows]
    classes = np.unique(y_rows)
    if m < _MIN_ROWS or classes.size < 2 or classes.size > _MAX_CLASSES:
        return {"state": None}
    from ._internals import dense_codes

    cell_rows = np.asarray(cell_ids).ravel()
    cells = dense_codes(cell_rows if rows is None else cell_rows[rows])
    n_cells = int(cells.max()) + 1
    if n_cells < 3:
        return {"state": None}
    folds = np.empty(m, dtype=np.int64)
    folds[rng.permutation(m)] = np.arange(m) % _N_FOLDS
    crit = _crit_np_dtype()
    rows_dev = None if rows is None else cp.asarray(rows)

    # the fold order: stable sort of the small fold ids (cub radix sort), the permutation of the host's stable_argsort_codes
    folds_dev = cp.asarray(folds)
    order = cp.argsort(folds_dev)
    counts = np.bincount(folds, minlength=_N_FOLDS)
    starts = np.concatenate([[0], np.cumsum(counts)])

    src_host = np.stack([np.asarray(X[c].to_numpy(), dtype=crit) if rows is None else np.asarray(X[c].to_numpy(), dtype=crit)[rows] for c in srcs])
    src = _standardise_rows(cp, cp.asarray(src_host).astype(cp.float64))  # Intentional float64: design columns of the normal equations
    p = 1 + src.shape[0]
    k = int(classes.size)
    y_dev = cp.asarray(y_rows)
    Z = cp.empty((m, p + k), dtype=cp.float64)  # Intentional float64: design and class indicators of the normal equations
    Z[:, 0] = 1.0
    Z[:, 1:p] = src.T
    Z[:, p:] = (y_dev[:, None] == cp.asarray(classes)[None, :]).astype(cp.float64)  # Intentional float64: class indicators
    Z = Z[order]

    block = cp.stack([v.reshape(-1) for v in values])
    if rows_dev is not None:
        block = block[:, rows_dev]
    C = _standardise_rows(cp, block.astype(crit, copy=False).astype(cp.float64))[:, order]  # Intentional float64: candidates enter the gains at double precision

    n_f = _N_FOLDS
    G = cp.empty((n_f, p + k, p + k), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    CZ = cp.empty((n_f, C.shape[0], p + k), dtype=cp.float64)
    cc = cp.empty((n_f, C.shape[0]), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    colsum = cp.empty((n_f, k), dtype=cp.float64)
    for f in range(n_f):
        lo, hi = int(starts[f]), int(starts[f + 1])
        Zf = Z[lo:hi]
        Cf = C[:, lo:hi]
        G[f] = Zf.T @ Zf
        CZ[f] = Cf @ Zf
        cc[f] = (Cf * Cf).sum(axis=1)
        colsum[f] = Zf[:, p:].sum(axis=0)

    cells_s = cp.asarray(cells)[order]
    key = cp.asarray(np.repeat(np.arange(n_f), counts)) * n_cells + cells_s
    cnt = cp.bincount(key, minlength=n_f * n_cells).astype(cp.float64)  # Intentional float64: double-precision accumulator
    cell_sums = cp.zeros((n_f * n_cells, p + k), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    cupyx.scatter_add(cell_sums, key, Z)
    per_cell = cp.zeros((C.shape[0], n_cells), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    cupyx.scatter_add(per_cell, (slice(None), cells_s), C)
    cell_counts = cp.maximum(cp.bincount(cells_s, minlength=n_cells), 1)
    nonconst = cp.any(C != 0.0, axis=1)

    G_h, CZ_h, cc_h, colsum_h, cnt_h, cs_h, means_h, keep_h = (a.get() for a in (G, CZ, cc, colsum, cnt, cell_sums, per_cell / cell_counts[None, :], nonconst))
    gram = np.ascontiguousarray(G_h[:, :p, :p])
    rhs = np.ascontiguousarray(G_h[:, :p, p:])
    yy = np.trace(G_h[:, p:, p:], axis1=1, axis2=2)
    sst = yy - (colsum_h * colsum_h).sum(axis=1) / np.maximum(counts, 1)
    sst = np.where(counts > 0, np.maximum(sst, 0.0), 0.0)
    prep = {"order": None, "base": np.empty((0, p)), "Y": np.empty((0, k)), "starts": starts[:-1], **_prepare_from_grams(gram, rhs, yy, sst)}
    sums = {"count": cnt_h.reshape(n_f, n_cells).astype(crit), "base": cs_h[:, :p].reshape(n_f, n_cells, p), "Y": cs_h[:, p:].reshape(n_f, n_cells, k)}
    state = {"rows": rows if rows is not None else np.arange(n), "prep": prep, "cells_s": cells_s.get(), "n_cells": n_cells, "sums": sums}
    names = [name for name, keep in zip(cands, keep_h) if keep]
    if not names:
        return {"state": state, "names": [], "per_fold": np.empty((0, n_f)), "means": np.empty((0, n_cells))}
    u = np.transpose(CZ_h[:, keep_h, :p], (1, 0, 2))
    cy = np.transpose(CZ_h[:, keep_h, p:], (1, 0, 2))
    per_fold = _gains_from_sums(prep, u, cc_h[:, keep_h].T, cy)
    return {"state": state, "names": names, "per_fold": per_fold, "means": means_h[keep_h]}


__all__ = ["observed_gains_dev", "pair_device_enabled"]
