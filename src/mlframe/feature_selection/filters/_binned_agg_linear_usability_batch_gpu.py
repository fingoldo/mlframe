"""Device form of the observed gains of many (group, agg) pairs of ``_binned_agg_linear_usability.linear_usability_keeps`` in one pass.

The host form builds the state of each pair on the edge-jobs pool: it standardises the sampled rows of the sources and candidates, sorts them by fold and runs
compiled passes over the rows for the fold Gram tables, the per-(fold, cell) sums and the cross sums of every candidate (35 ms a pair at 100000 rows, the pool
scaling to about two threads inside a fit). The one-pair device form (``_binned_agg_linear_usability_pair_gpu``) lost inside the fit because its about 90 cupy
calls per pair hold the interpreter lock. Here the pairs of a chunk share every launch: the design ``Z = [1, standardised sources, class indicators]`` of all
pairs is one ``(pairs, rows, columns)`` array in fold order, each fold's Gram tables and candidate cross sums are one batched product, the cell sums one
``scatter_add`` with per-pair offsets; about 40 launches and 8 small reads for the whole chunk. Only the per-fold and per-cell tables come back, and the solves
of ``_prepare_from_grams`` and ``_gains_from_sums`` stay on the host, shared with the host form.

The row subsample and the fold assignment are drawn on the host with each pair's own generator in the order of the host form, so the folds are the same; the
rows of a fold are summed in another order, so the gains agree with the host form to rounding (about 1e-12 relative). The class indicators are those of the
classes of the whole target: a class absent from a pair's rows is a zero column that the host slices off before the solves.

The pairs of a chunk must have the same number of source columns; a chunk is closed when its device candidates reach ``_CHUNK_BYTES`` or its design would, so
the full-length candidate columns of only one chunk are held at a time (at ten million rows a pair's candidates are 40 MB each).
"""

from __future__ import annotations

import zlib
from typing import Any, Iterable, Iterator

import numpy as np

from ._binned_agg_linear_usability import _MAX_CLASSES, _MAX_ROWS, _MIN_ROWS, _N_FOLDS, _gains_from_sums, _prepare_from_grams
from ._cuda_probe import cuda_ok as _cuda
from ._fe_usability_signal import _crit_np_dtype

_CHUNK_BYTES = 512 * 1024 * 1024  # device bytes of a chunk's full-length candidates and its double design and candidate rows


def _standardise_rows_device(cp: Any, block: Any) -> Any:
    """Each row (last axis) of ``block`` (double) centred and scaled by the mean and standard deviation of its finite entries; non-finite entries and constant
    rows become 0 (the device form of ``_standardised``, over any leading axes)."""
    finite = cp.isfinite(block)
    count = cp.maximum(finite.sum(axis=-1, keepdims=True), 1)
    safe = cp.where(finite, block, 0.0)
    mean = safe.sum(axis=-1, keepdims=True) / count
    dev = cp.where(finite, block - mean, 0.0)
    std = cp.sqrt((dev * dev).sum(axis=-1, keepdims=True) / count)
    return cp.where((std > 0.0) & finite, dev / cp.where(std > 0.0, std, 1.0), 0.0)


def _prelude(task: tuple, y_codes: np.ndarray, n: int, cells_memo: dict) -> "dict | None":
    """The host draws of one pair, as ``_pair_state`` makes them: the sampled rows, the classes present, the dense cells and the fold order of the rows.

    ``None`` when the pair cannot be checked (too few rows, classes or cells). Without a row subsample the dense cells of a group column are shared by its
    pairs, so ``cells_memo`` keeps them by the identity of the group's cell array (which it also holds, so the identity is not reused)."""
    cell_ids, pair_key = task[3], task[4]
    rng = np.random.default_rng(zlib.crc32(pair_key.encode("utf-8")))
    rows = np.sort(rng.choice(n, size=_MAX_ROWS, replace=False)) if n > _MAX_ROWS else None
    m = n if rows is None else rows.size
    present = np.bincount(y_codes if rows is None else y_codes[rows], minlength=int(y_codes.max()) + 1 if y_codes.size else 1) > 0
    n_cls = int(present.sum())
    if m < _MIN_ROWS or n_cls < 2 or n_cls > _MAX_CLASSES:
        return None
    from ._internals import dense_codes

    if rows is None and id(cell_ids) in cells_memo:
        cells = cells_memo[id(cell_ids)][1]
    else:
        cell_rows = np.asarray(cell_ids).ravel()
        cells = dense_codes(cell_rows if rows is None else cell_rows[rows])
        if rows is None:
            cells_memo[id(cell_ids)] = (cell_ids, cells)
    n_cells = int(cells.max()) + 1
    if n_cells < 3:
        return None
    perm = rng.permutation(m)  # folds[perm] = arange(m) % _N_FOLDS in the host form: the rows of fold f are perm[f::_N_FOLDS]
    order = np.concatenate([perm[f::_N_FOLDS] for f in range(_N_FOLDS)])
    return {"rows": rows, "order": order, "cls": np.flatnonzero(present), "cells": cells, "n_cells": n_cells}


def _chunk_tables(cp: Any, cupyx: Any, X: Any, tasks: list, pre: list, y_codes: np.ndarray, n_classes: int, n: int, src_cache: dict) -> list:
    """The per-pair device tables of one chunk (pairs of the same source count), read back to the host."""
    crit = _crit_np_dtype()
    P = len(tasks)
    m = n if pre[0]["rows"] is None else pre[0]["rows"].size
    n_src = len(tasks[0][1])
    p = 1 + n_src
    a = p + n_classes
    counts = np.array([len(range(f, m, _N_FOLDS)) for f in range(_N_FOLDS)])
    starts = np.concatenate([[0], np.cumsum(counts)])

    # global row of every position of every pair in fold order
    pos = np.empty((P, m), dtype=np.int32)
    for q, st in enumerate(pre):
        pos[q] = st["order"] if st["rows"] is None else st["rows"][st["order"]]
    pos_dev = cp.asarray(pos)

    # the source columns, each uploaded once per call and shared by the pairs that use it
    for name in {c for t in tasks for c in t[1]}:
        if name not in src_cache:
            src_cache[name] = cp.asarray(np.asarray(X[name].to_numpy(), dtype=crit))
    src_ids = sorted({c for t in tasks for c in t[1]})
    src_mat = cp.stack([src_cache[c] for c in src_ids])
    sel = cp.asarray(np.array([[src_ids.index(c) for c in t[1]] for t in tasks], dtype=np.int32))
    src = _standardise_rows_device(
        # Intentional float64: candidates enter the normal equations in double, as in the host form
        cp, src_mat[sel[:, :, None], pos_dev[:, None, :]].astype(cp.float64)
    )  # (P, n_src, m) Intentional float64: design columns of the normal equations
    Z = cp.empty((P, m, a), dtype=cp.float64)  # Intentional float64: design and class indicators of the normal equations
    Z[:, :, 0] = 1.0
    Z[:, :, 1:p] = src.transpose(0, 2, 1)
    del src
    y_dev = cp.asarray(y_codes.astype(np.int32, copy=False))[pos_dev]
    Z[:, :, p:] = (y_dev[:, :, None] == cp.arange(n_classes, dtype=cp.int32)[None, None, :]).astype(cp.float64)  # Intentional float64: class indicators
    del y_dev

    d_max = max(len(t[2]) for t in tasks)
    C = cp.zeros((P, d_max, m), dtype=cp.float64)  # Intentional float64: candidates enter the gains at double precision
    # every candidate of the chunk in one stack, gathered at its pair's rows and standardised in one pass, then scattered to its (pair, slot); the chunk budget holds the
    # full-length candidates (``_CHUNK_BYTES``), and ``_device_ok`` admits only non-empty pairs of length-n device candidates
    d_of = np.array([len(t[2]) for t in tasks], dtype=np.int64)
    owner = np.repeat(np.arange(P, dtype=np.int64), d_of)
    slot = np.arange(int(d_of.sum()), dtype=np.int64) - np.repeat(np.cumsum(d_of) - d_of, d_of)
    owner_dev, slot_dev = cp.asarray(owner), cp.asarray(slot)
    flat = cp.stack([cp.asarray(v).reshape(-1) for t in tasks for v in t[2].values()])
    block = flat[cp.arange(flat.shape[0])[:, None], pos_dev[owner_dev]]
    del flat
    # Intentional float64: candidates enter the normal equations in double, as in the host form
    C[owner_dev, slot_dev] = _standardise_rows_device(cp, block.astype(crit, copy=False).astype(cp.float64))
    del block
    nonconst = cp.any(C != 0.0, axis=-1)

    G = cp.empty((P, _N_FOLDS, a, a), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    CZ = cp.empty((P, _N_FOLDS, d_max, a), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    cc = cp.empty((P, _N_FOLDS, d_max), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    for f in range(_N_FOLDS):
        lo, hi = int(starts[f]), int(starts[f + 1])
        Zf = Z[:, lo:hi]
        Cf = C[:, :, lo:hi]
        G[:, f] = cp.matmul(Zf.transpose(0, 2, 1), Zf)
        CZ[:, f] = cp.matmul(Cf, Zf)
        cc[:, f] = (Cf * Cf).sum(axis=-1)

    # per-(pair, fold, cell) counts and design sums, per-(pair, candidate, cell) candidate sums: one scatter each, with per-pair offsets
    n_cells = np.array([st["n_cells"] for st in pre])
    cell_off = np.concatenate([[0], np.cumsum(_N_FOLDS * n_cells)])
    cand_off = np.concatenate([[0], np.cumsum(d_max * n_cells)])
    cells_pos = np.empty((P, m), dtype=np.int32)
    for q, st in enumerate(pre):
        cells_pos[q] = st["cells"][st["order"]]
    cells_dev = cp.asarray(cells_pos)
    fold_of = cp.asarray(np.repeat(np.arange(_N_FOLDS, dtype=np.int32), counts))
    nc_dev = cp.asarray(n_cells.astype(np.int32))[:, None]
    key = cp.asarray(cell_off[:-1].astype(np.int64))[:, None] + fold_of[None, :] * nc_dev + cells_dev
    total = int(cell_off[-1])
    cnt = cp.bincount(key.ravel(), minlength=total).astype(cp.float64)  # Intentional float64: double-precision accumulator
    cell_sums = cp.zeros((total, a), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    cupyx.scatter_add(cell_sums, key.ravel(), Z.reshape(-1, a))
    del Z, key
    ckey = cp.asarray(cand_off[:-1].astype(np.int64))[:, None, None] + cp.arange(d_max, dtype=cp.int64)[None, :, None] * nc_dev[:, :, None] + cells_dev[:, None, :]
    per_cell = cp.zeros(int(cand_off[-1]), dtype=cp.float64)  # Intentional float64: double-precision accumulator
    cupyx.scatter_add(per_cell, ckey.ravel(), C.ravel())
    del C, ckey

    G_h, CZ_h, cc_h, cnt_h, cs_h, pc_h, nc_h = (arr.get() for arr in (G, CZ, cc, cnt, cell_sums, per_cell, nonconst))
    out = []
    for q, (t, st) in enumerate(zip(tasks, pre)):
        k_cols = p + st["cls"]
        nc_q = st["n_cells"]
        g_q = G_h[q]
        cnt_q = cnt_h[cell_off[q] : cell_off[q + 1]].reshape(_N_FOLDS, nc_q)
        cs_q = cs_h[cell_off[q] : cell_off[q + 1]].reshape(_N_FOLDS, nc_q, a)
        cell_counts = np.maximum(cnt_q.sum(axis=0), 1.0)
        means = pc_h[cand_off[q] : cand_off[q + 1]].reshape(d_max, nc_q) / cell_counts[None, :]
        colsum = cs_q[:, :, k_cols].sum(axis=1)
        gram = np.ascontiguousarray(g_q[:, :p, :p])
        rhs = np.ascontiguousarray(g_q[:, :p][:, :, k_cols])
        yy = np.einsum("fjj->f", g_q[:, k_cols][:, :, k_cols])
        sst = yy - (colsum * colsum).sum(axis=1) / np.maximum(counts, 1)
        sst = np.where(counts > 0, np.maximum(sst, 0.0), 0.0)
        prep = {"order": None, "base": np.empty((0, p)), "Y": np.empty((0, k_cols.size)), "starts": starts[:-1], **_prepare_from_grams(gram, rhs, yy, sst)}
        sums = {"count": cnt_q.astype(crit), "base": np.ascontiguousarray(cs_q[:, :, :p]), "Y": np.ascontiguousarray(cs_q[:, :, k_cols])}
        state = {"rows": st["rows"] if st["rows"] is not None else np.arange(n), "prep": prep, "n_cells": nc_q, "sums": sums}
        d_q = len(t[2])
        keep = nc_h[q, :d_q]
        names = [name for name, kp in zip(t[2], keep) if kp]
        if not names:
            out.append({"state": state, "names": [], "per_fold": np.empty((0, _N_FOLDS)), "means": np.empty((0, nc_q))})
            continue
        idx = np.flatnonzero(keep)
        u = np.transpose(CZ_h[q][:, idx, :p], (1, 0, 2))
        cy = np.transpose(CZ_h[q][:, idx][:, :, k_cols], (1, 0, 2))
        per_fold = _gains_from_sums(prep, u, cc_h[q][:, idx].T, cy)
        out.append({"state": state, "names": names, "per_fold": per_fold, "means": means[idx]})
    return out


def _device_ok(task: tuple, n: int) -> bool:
    """Whether a pair's candidates are all one-dimensional device arrays as long as ``y`` (otherwise it keeps the host form)."""
    values = list(task[2].values())
    return bool(values) and all(hasattr(v, "get") and v.ndim == 1 and int(v.shape[0]) == n for v in values)


def _chunk_budget(cp: Any) -> int:
    """The bytes of one chunk of pairs: the room the calling thread's pool can still hand out, capped by the fixed budget. Inside a stage slot that room is a few hundred MB, below the
    fixed budget, and a chunk sized to the fixed budget ran out of the slot's limit and sent all its pairs to the host form."""
    from ._device_budget import fit_bytes, room_bytes

    try:
        return max(1, min(_CHUNK_BYTES, fit_bytes(room_bytes(cp))))
    except Exception as exc:  # the room cannot be read: the fixed budget, the out-of-memory halving of the caller still applies
        from ._binned_agg_linear_usability import logger

        logger.warning("binned-agg usability: device room unreadable (%s); fixed chunk budget", exc)
        return _CHUNK_BYTES


def observed_gains_batches(X: Any, tasks: Iterable, y_cls: Any) -> Iterator:
    """Yield ``(task, dev)`` for every task ``(names, srcs, codes, cell_ids, pair_key)`` in order.

    ``dev`` is ``None`` for a pair that keeps the host form (no device, a host candidate, a device fault), ``{"state": None}`` for a pair that cannot be
    checked, and otherwise the ``observed_gains_dev`` result: the pair state, the names of the non-constant candidates, their per-fold gains and per-cell
    means. The tasks are read lazily, a chunk at a time.
    """
    try:
        import cupy as cp
        import cupyx
    except ImportError:
        cp = None
    if cp is None or not _cuda(cp):
        for t in tasks:
            yield t, None
        return
    y_all = np.asarray(y_cls).ravel()
    n = y_all.shape[0]
    _, y_codes = np.unique(y_all, return_inverse=True)
    y_codes = y_codes.ravel()
    n_classes = int(y_codes.max()) + 1 if y_codes.size else 1
    m = min(n, _MAX_ROWS)
    src_cache: dict = {}
    cells_memo: dict = {}
    chunk: list = []
    chunk_bytes = 0
    budget = _chunk_budget(cp)

    def _tables_halving(live: list) -> dict:
        """``{id(task): tables}`` of the pairs ``live``; a set that runs out of device memory drops the cached source columns and runs as two halves (the tables of a pair do not
        depend on the other pairs of its chunk), down to one pair."""
        try:
            res = _chunk_tables(cp, cupyx, X, [t for t, _ in live], [st for _, st in live], y_codes, n_classes, n, src_cache)
            return {id(t): r for (t, _), r in zip(live, res)}
        except cp.cuda.memory.OutOfMemoryError:
            if len(live) < 2:
                raise
            src_cache.clear()
            from ._fe_gpu_vram import current_memory_pool

            current_memory_pool(cp).free_all_blocks()
            half = len(live) // 2
            out = _tables_halving(live[:half])
            out.update(_tables_halving(live[half:]))
            return out

    def _flush():
        """The results of the open chunk, in task order (``None`` for every pair after a device fault)."""
        if not chunk:
            return []
        live = [(t, st) for t, st in chunk if st is not None]
        tables: dict = {}
        if live:
            try:
                tables = _tables_halving(live)
            except Exception as exc:  # a device fault (an out-of-memory of a single pair included) keeps the host form for the chunk
                from ._binned_agg_linear_usability import logger

                logger.warning("binned-agg usability: batched device pair state failed (%s); host form for %d pairs", exc, len(live))
                return [(t, None) for t, _ in chunk]
        return [(t, tables[id(t)] if st is not None else {"state": None}) for t, st in chunk]

    for t in tasks:
        if not _device_ok(t, n):
            yield from _flush()
            chunk, chunk_bytes = [], 0
            yield t, None
            continue
        if chunk and len(t[1]) != len(chunk[0][0][1]):
            yield from _flush()
            chunk, chunk_bytes = [], 0
        st = _prelude(t, y_codes, n, cells_memo)
        cost = sum(int(v.nbytes) for v in t[2].values()) + 8 * m * (1 + len(t[1]) + n_classes + len(t[2]))
        if chunk and chunk_bytes + cost > budget:
            yield from _flush()
            chunk, chunk_bytes = [], 0
        chunk.append((t, st))
        chunk_bytes += cost
    yield from _flush()


__all__ = ["observed_gains_batches"]
