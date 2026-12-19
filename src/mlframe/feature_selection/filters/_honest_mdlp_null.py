"""Honest permutation null for supervised (MDLP) binning.

Supervised binning fits its cut points on the target, so the plug-in MI of a column against the same target is biased upward even for pure
noise. A permutation null that permutes the target but keeps the cut points fitted on the real target cannot see that bias. This module
builds the null the way it must be built: for every permuted target the cut points are refitted with the same binning routine the fit uses,
and the MI is evaluated against that same permuted target. The result is the maximum over the candidate columns for each permutation.

With a spec the permutations run in a numba prange kernel; otherwise the production categorisation is re-run per permutation.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from mlframe._numba_parallel_guard import parallel_kernel_entry
from ._mdlp_honest_bycol_njit import seeded_permutation
from ._numba_utils import corrected_mi_best
from ._parity_fe import _mi_codes_njit

logger = logging.getLogger(__name__)


def _honest_perm_best(honest_codes_fn, factors_data, factors_nbins, y_codes, cols, n, row_perm, eval_rows=None):
    """Maximum corrected plug-in MI over the pool for one row permutation (see :func:`honest_fdr_floor`).

    ``row_perm`` permutes every row (the codes are refitted on the whole permuted target); the MI is evaluated on ``eval_rows`` (the
    screen's subsample) when given, exactly as the observed codes were fitted on the whole target and scored on the subsample.
    """

    codes_p, nb_p = honest_codes_fn(row_perm)
    rows = np.arange(n, dtype=np.int64) if eval_rows is None else np.asarray(eval_rows, dtype=np.int64)  # the kernel reads the codes at these rows: no copy of the frame per permutation
    n = len(rows)
    yc_p = np.ascontiguousarray(y_codes[row_perm][rows])
    counts = np.bincount(yc_p)  # a sort of the labels to count the occupied classes is the dearest line of a permutation at 100k rows
    ny = counts.shape[0]
    ky_eff = float(np.count_nonzero(counts))
    # Supervised bins (columns below ``codes_p.shape[1]``) are the ones re-binned on the permuted target above; columns added after binning (engineered features) are binned without the target,
    # so their observed codes are valid under permutation of the target: the fixed codes are the correct null for them.
    with parallel_kernel_entry():
        return float(
            corrected_mi_best(
                np.asarray(codes_p), np.asarray(nb_p, dtype=np.int64), np.asarray(factors_data), np.asarray(factors_nbins, dtype=np.int64), np.asarray(cols, dtype=np.int64), yc_p, ny, ky_eff, n, rows,
            )
        )


# Raw columns whose per-permutation null is cached on the spec for the rest of the fit: 999 permutations x 2048 columns x 2 matrices x 8 bytes
# is ~33 MB. The screen floor and the empty-support fallback draw the same permutations (seed 0 by default), so the second call reuses the
# first call's cut searches instead of repeating them.
_NULL_CACHE_MAX_COLS = 2048


_HONEST_ANALYTIC_MIN_N = 15_000


def _honest_analytic_min_n(get_min_n, lowered) -> int:
    """Row floor of the analytic root test for the honest null: the chi-square asymptotic is validated tight from ~20k rows (see ``_analytic_mi_null``) and measured identical to the permutation-decided root on the honest null from 15k (6% of pairs differ, by up to 5e-4 MI, at 10k), so the 15k-25k band no longer runs the host permutation kernel; an explicit env override still wins."""
    with lowered(_HONEST_ANALYTIC_MIN_N):
        return int(get_min_n())


def _device_honest_null_enabled() -> bool:
    """The device root-split pipeline is used when a GPU is usable; ``MLFRAME_HONEST_NULL_DEVICE=0`` or ``MLFRAME_FE_GPU_STRICT=0`` keeps the host kernel."""
    import os

    if os.environ.get("MLFRAME_HONEST_NULL_DEVICE", "1").strip().lower() not in ("1", "true", "on", "yes"):
        return False
    if os.environ.get("MLFRAME_FE_GPU_STRICT", "").strip().lower() in ("0", "false", "off", "no"):
        return False  # the documented explicit CPU pin of every FE dispatch
    try:
        from ._gpu_policy import gpu_globally_disabled

        if gpu_globally_disabled():
            return False
        import cupy as cp

        has_device: bool = cp.cuda.runtime.getDeviceCount() > 0
        return has_device
    except Exception as e:
        logger.warning("CUDA device probe for the honest MDLP null failed (%s: %s); using the CPU null path", type(e).__name__, e)
        return False


_PERM_LABELS_CACHE_MAX_BYTES = 256 * 1024 * 1024  # per spec: the permuted-label matrices of one (seed, rows, permutations) draw; larger draws are regenerated each call


def _labels_cache_cap() -> int:
    """Bytes of permuted labels a spec keeps between calls. The fixed budget only: a kept matrix stays live through every later stage (500 MB at 500000 rows was in the fit's peak, and a quarter or a
    sixteenth of the free memory made the cap, and so the peak, depend on what else the machine ran), the null is asked for twice per fit, and a redraw costs 2.7 s per 1000 permutations at 500000 rows.
    """
    return _PERM_LABELS_CACHE_MAX_BYTES


def _permuted_labels_cached(spec: dict, y_raw: np.ndarray, y_codes: np.ndarray, rng, n: int, n_permutations: int, seed_key: int):
    """``permuted_labels`` of the seeded permutation stream, kept on the spec: the screen asks for the null of one column after another with the same seed, rows and permutation count,
    and every call drew the same ``n_permutations`` shuffles of ``n`` rows again (3483 draws, 1.5 s of a 20000-row fit, for 200 distinct ones)."""
    from ._mdlp_honest_bycol_njit import permuted_labels_seeded

    def draw():
        """The permuted label matrices of a fresh draw from ``rng``: one seed is taken from it and the shuffles are generated in parallel from that seed."""
        return permuted_labels_seeded(y_raw, y_codes, n_permutations, int(rng.integers(0, 2**31 - 1)))

    # one byte per label per permutation when the codes are the raw labels (one shared matrix), two otherwise; the cap is a fixed budget, widened to a quarter of the free memory (at most 2 GiB)
    # so that a million-row draw (about 1 GB) is kept for the next call instead of redrawn
    draw_bytes = n_permutations * n * (1 if np.array_equal(y_raw, y_codes) else 2)
    cap = _labels_cache_cap()
    if draw_bytes > cap:
        log_throttle(
            logger, "honest_null_perm_labels_cache_too_large", logging.INFO,
            "honest null: the permuted-label matrices (%d permutations x %d rows, %.0f MB) exceed the %.0f MB cache cap; they are redrawn on every call",
            n_permutations, n, draw_bytes / 2**20, cap / 2**20,
        )
        return draw()
    # The stream of one seed is a prefix-stable sequence: the first k of a longer draw are the k permutations a shorter draw would make, so one entry serves every count up to its own.
    key = (seed_key, n, y_raw.dtype.str, hash(y_raw.tobytes()), hash(y_codes.tobytes()))
    cache = spec.setdefault("_perm_labels", {})
    hit = cache.get(key)
    if hit is None or hit[0].shape[0] < n_permutations:
        cache.clear()  # one stream at a time: the keys differ only across seeds, never within one fit
        hit = cache[key] = draw()
    return hit[0][:n_permutations], hit[1][:n_permutations]


#: Host bytes one block of columns of the honest null may hold (its raw values, NaN flags and codes, and the sort order and tie flags the device pass makes of them).
_NULL_COLUMNS_BLOCK_BYTES = 192 * 1024 * 1024


def _bycol_null_block(args: Any, nan_cont: np.ndarray):
    """``(plain, corrected)`` of one block of permutations: the device path when it applies, else the column-parallel host kernel."""
    from ._mdlp_honest_bycol_njit import honest_null_columns_bycol

    from ._honest_null_ktc import honest_null_prefers_device

    if _device_honest_null_enabled() and honest_null_prefers_device(int(np.shape(args[0])[0])):
        from ._honest_null_device import honest_null_columns_device

        full_args: Any = (*args, nan_cont)
        on_device = honest_null_columns_device(*full_args)
        if on_device is not None:
            return on_device
    with parallel_kernel_entry():  # prange kernels, reached from the column-block pool
        return honest_null_columns_bycol(*args, nan_cont, os.environ.get("MLFRAME_HONEST_ROOT_PRECHECK", "1") != "0")


_PERM_LABELS_BLOCK_BYTES = 256 * 1024 * 1024  # one block of permuted labels when the whole draw is too large to keep


def _permuted_label_blocks(spec: dict, y_raw: np.ndarray, y_codes: np.ndarray, rng, n: int, n_permutations: int, seed_key: int):
    """The permuted labels of :func:`_permuted_labels_cached` as a list of ``(raw, codes)`` blocks of consecutive permutations.

    A draw that fits the cache is one block (the cached matrix). A larger draw (a million rows by 999 permutations is a gigabyte) is generated block by block from the same seed: permutation ``b`` is
    seeded ``base + b``, so the blocks laid one after the other are the matrix a single draw makes, and only one block is alive at a time (the caller consumes the generator lazily).
    """
    from ._mdlp_honest_bycol_njit import permuted_labels_seeded

    per_label = 1 if np.array_equal(y_raw, y_codes) else 2
    draw_bytes = int(n_permutations) * n * per_label
    cap = _labels_cache_cap()
    if draw_bytes <= cap:
        yield _permuted_labels_cached(spec, y_raw, y_codes, rng, n, n_permutations, seed_key)
        return
    base = int(rng.integers(0, 2**31 - 1))
    step = max(1, _PERM_LABELS_BLOCK_BYTES // max(1, n * per_label))
    starts = list(range(0, int(n_permutations), step))

    def draw(start: int):
        """The labels of the permutations ``start`` onward (one block)."""
        return permuted_labels_seeded(y_raw, y_codes, min(step, int(n_permutations) - start), base + start)

    # the next block is drawn on the host while the caller scores the current one on the device (4.7 s of host draws against a device that sat idle at 2000000 rows); two blocks are alive at most
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="perm_labels") as pool:
        pending: Any = pool.submit(draw, starts[0])
        for i in range(len(starts)):
            block = pending.result()
            pending = pool.submit(draw, starts[i + 1]) if i + 1 < len(starts) else None
            yield block


def _column_blocks_pipelined(run_block: Callable[[int], Any], starts: "list[int]") -> list:
    """``[run_block(s) for s in starts]``, two blocks in flight: a block's host stages (the column gathers, the redo of the accepted pairs) run while the other's device stages (the presort, the
    acceptance scan) do, instead of the device idling through every block's host part. The blocks are independent (their own columns, the shared labels read only), so the results, taken in
    order, are the sequential ones. ``MLFRAME_HONEST_BLOCK_PIPELINE=0`` runs them one after another."""
    if len(starts) < 2 or os.environ.get("MLFRAME_HONEST_BLOCK_PIPELINE", "1").strip() == "0":
        return [run_block(s) for s in starts]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="honest_block") as pool:
        return list(pool.map(run_block, starts))


def _njit_null_columns(spec: dict, factors_data: np.ndarray, factors_nbins, y_idx: int, cols, n_permutations: int, seed_key: int, eval_rows=None):
    """Per-permutation null MI of ``cols`` (no cache): ``(plain, corrected)`` each ``(n_permutations, len(cols))``, from ``honest_null_columns``.

    A column's null depends on that column, the labels and the permutation stream only, and the stream is a function of ``seed_key``, so the columns go in blocks that fit a host budget and the
    blocks' results are laid side by side: the values are the ones a single call gives. A block holds about 20 bytes per row and column (the raw values, the NaN flag, the codes, the int32 sort
    order and the tie flags); at a million rows the 100 columns of a fit were 2 GB at once."""
    cols = list(cols)
    n = int(factors_data.shape[0])
    per_column = n * (int(spec["raw"].dtype.itemsize) + 1 + 2 + 4 + 1)
    width = max(1, _NULL_COLUMNS_BLOCK_BYTES // max(1, per_column))
    if len(cols) <= width:
        return _njit_null_columns_block(spec, factors_data, factors_nbins, y_idx, cols, n_permutations, seed_key, eval_rows)
    if spec.get("method") == "oos":
        parts = [_njit_null_columns_block(spec, factors_data, factors_nbins, y_idx, cols[start : start + width], n_permutations, seed_key, eval_rows) for start in range(0, len(cols), width)]
        return np.concatenate([p[0] for p in parts], axis=1), np.concatenate([p[1] for p in parts], axis=1)
    # Permutation blocks outside, column blocks inside: a draw above the label cache is generated block by block, and every column block of a permutation block reads the same labels
    # (drawing them for each column block again was 10 draws of a gigabyte per call at 2000000 rows by 80 columns).
    y_codes = np.ascontiguousarray(np.asarray(factors_data[:, int(y_idx)]).astype(np.int64))
    rng = np.random.default_rng(seed_key)
    by_perm = []
    for blk in _permuted_label_blocks(spec, np.asarray(spec["y_enc"]), y_codes, rng, n, int(n_permutations), seed_key):

        def run_block(start: int, blk: Any = blk) -> Any:
            """The null columns of the column block at ``start`` under the label block ``blk``."""
            return _njit_null_columns_block(spec, factors_data, factors_nbins, y_idx, cols[start : start + width], n_permutations, seed_key, eval_rows, label_blocks=[blk])

        col_parts = _column_blocks_pipelined(run_block, list(range(0, len(cols), width)))
        by_perm.append((np.concatenate([p[0] for p in col_parts], axis=1), np.concatenate([p[1] for p in col_parts], axis=1)))
    if len(by_perm) == 1:
        return by_perm[0]
    return np.concatenate([p[0] for p in by_perm], axis=0), np.concatenate([p[1] for p in by_perm], axis=0)


def _block_raw_dtype(spec: dict, cont_cols: list) -> Any:
    """The dtype of the raw matrix of one block of columns: the spec's own, narrowed to float32 when the spec is double precision only because of a few columns and every continuous column of the block is float32 in
    value (``raw_f32_exact``). Widening a float32 value to double is exact, so the sort, the codes and the cut search read the same numbers from half the bytes.
    """
    dtype = spec["raw"].dtype
    exact = spec.get("raw_f32_exact")
    if dtype == np.float64 and exact is not None and cont_cols and all(bool(exact[c]) for c in cont_cols):  # Intentional float64: the spec's double-precision matrix is what is narrowed
        return np.dtype(np.float32)
    return dtype


def _spec_column(spec: dict, c: int, dtype: Any) -> np.ndarray:
    """Column ``c`` of the spec's raw matrix in ``dtype`` (a frame-backed matrix reads it from the frame in that dtype)."""
    raw = spec["raw"]
    if hasattr(raw, "column"):
        return np.asarray(raw.column(int(c), dtype))
    return np.asarray(raw[:, c], dtype=dtype)


def _njit_null_columns_block(spec: dict, factors_data: np.ndarray, factors_nbins, y_idx: int, cols, n_permutations: int, seed_key: int, eval_rows=None, label_blocks=None):
    """Per-permutation null MI of ``cols`` (no cache): ``(plain, corrected)`` each ``(n_permutations, len(cols))``, from ``honest_null_columns``.

    ``label_blocks``: the ``(raw, codes)`` permuted-label blocks to score, when the caller shares them between column blocks (the permutations then are those blocks').
    """
    from ._mdlp_oos_honest_njit import honest_validated_null_columns
    from ._analytic_mi_null import analytic_null_min_n, analytic_null_min_n_lowered, _min_expected_cell

    n = int(factors_data.shape[0])
    m = int(spec["raw"].shape[1])
    P = len(cols)
    is_cont = np.array([c < m and bool(spec["is_cont"][c]) for c in cols], dtype=np.bool_)
    fixed_nb = np.array([int(factors_nbins[c]) for c in cols], dtype=np.int64)
    # Compact layouts: the continuous columns' raw values (the spec's own dtype, the width the binning was fitted on) and the other columns'
    # codes (the narrowest integer that holds their bin counts) each hold only their own columns, mapped by ``col_slot``. Two full-width
    # (n, P) copies, float64 and int64, did not fit next to a 50000-row fit with a pool of ~1500 columns.
    cont_cols = [c for c, f in zip(cols, is_cont) if f]
    fixed_cols = [c for c, f in zip(cols, is_cont) if not f]
    raw_dtype = _block_raw_dtype(spec, cont_cols)
    raw_cont = np.empty((n, max(1, len(cont_cols))), dtype=raw_dtype)
    if cont_cols:
        from ._fe_frame_ops import fe_stack_columns

        fe_stack_columns([_spec_column(spec, c, raw_dtype) for c in cont_cols], raw_dtype, out=raw_cont)  # in row tiles: the column-by-column fill was 0.5 s for 170 columns of 100000 rows
    # Rows that were NaN before the median fill: they keep the column's NaN code instead of their filled value's bin.
    # both gathers take the block's columns out of a row-major (rows, all columns) matrix: one parallel tiled pass each instead of a strided walk per column (0.3 s of every block at 100000 rows)
    from ._fast_host_ops import take_columns

    nan_cont = np.zeros((n, max(1, len(cont_cols))), dtype=np.bool_)
    if spec.get("nan_mask") is not None and cont_cols:
        _mask = np.asarray(spec["nan_mask"], dtype=np.bool_)
        nan_cont = np.ascontiguousarray(take_columns(_mask.view(np.uint8), np.asarray(cont_cols, dtype=np.int64))).view(np.bool_)  # bytes: the parallel gather has no bool kernel
    code_dtype = np.min_scalar_type(int(fixed_nb.max(initial=1)))
    fixed = np.zeros((n, max(1, len(fixed_cols))), dtype=code_dtype)
    if fixed_cols:
        fixed = np.ascontiguousarray(take_columns(np.asarray(factors_data), np.asarray(fixed_cols, dtype=np.int64)).astype(code_dtype, copy=False))
    col_slot = np.empty(P, dtype=np.int64)
    n_c = n_f = 0
    for j, f in enumerate(is_cont):
        if f:
            col_slot[j] = n_c
            n_c += 1
        else:
            col_slot[j] = n_f
            n_f += 1
    q_fb_rows, q_rf_rows = [], []
    q_dtype = spec["q_fb"].dtype
    for j, c in enumerate(cols):
        if is_cont[j]:
            q_fb_rows.append(spec["q_fb"][c, : int(spec["q_fb_len"][c])])
            q_rf_rows.append(spec["q_rf"][c, : int(spec["q_rf_len"][c])])
        else:
            q_fb_rows.append(np.empty(0, dtype=q_dtype))
            q_rf_rows.append(np.empty(0, dtype=q_dtype))
    q_fb = np.zeros((P, max(1, max(r.size for r in q_fb_rows))), dtype=q_dtype)
    q_rf = np.zeros((P, max(1, max(r.size for r in q_rf_rows))), dtype=q_dtype)
    q_fb_len = np.array([r.size for r in q_fb_rows], dtype=np.int64)
    q_rf_len = np.array([r.size for r in q_rf_rows], dtype=np.int64)
    for j in range(P):
        q_fb[j, : q_fb_len[j]] = q_fb_rows[j]
        q_rf[j, : q_rf_len[j]] = q_rf_rows[j]
    y_codes = np.ascontiguousarray(np.asarray(factors_data[:, int(y_idx)]).astype(np.int64))
    rng = np.random.default_rng(seed_key)
    ev = np.arange(n, dtype=np.int64) if eval_rows is None else np.ascontiguousarray(np.asarray(eval_rows, dtype=np.int64))
    if spec.get("method") != "oos":
        # Column-parallel kernel: the permutations are applied to the labels one row at a time, so the (permutations, n) int64 permutation matrix is never built.
        y_raw = np.asarray(spec["y_enc"])
        static_head = (raw_cont, is_cont, fixed, fixed_nb)
        static_tail = (
            int(spec["n_classes_total"]),
            int(spec["min_split_size"]),
            int(spec["max_depth"]),
            float(spec["alpha"]),
            int(spec["n_permutations"]),
            int(spec["seed"]),
            _honest_analytic_min_n(analytic_null_min_n, analytic_null_min_n_lowered),
            float(_min_expected_cell()),
            q_fb,
            q_fb_len,
            q_rf,
            q_rf_len,
            ev,
            col_slot,
        )
        parts = [
            _bycol_null_block((*static_head, y_raw_perm, y_codes_perm, *static_tail), nan_cont)
            for y_raw_perm, y_codes_perm in (label_blocks if label_blocks is not None else _permuted_label_blocks(spec, y_raw, y_codes, rng, n, int(n_permutations), seed_key))
        ]
        if len(parts) == 1:
            return parts[0]
        return np.concatenate([p[0] for p in parts], axis=0), np.concatenate([p[1] for p in parts], axis=0)
    perms = np.stack([rng.permutation(n) for _ in range(int(n_permutations))]).astype(np.int64)
    if spec.get("method") == "oos":
        # the cut search runs on the device only where the kernel tuning cache says it wins; the njit prange kernel cannot call device code, so that case takes the Python loop
        from functools import partial

        from ._mdlp_oos_null_pyloop import cpu_cuts, cuts_provider_for, honest_null_columns_pyloop

        _provider = cuts_provider_for(int(n))
        _null_fn = honest_validated_null_columns if _provider is cpu_cuts else partial(honest_null_columns_pyloop, cuts_provider=_provider)
        _null_args = (
            raw_cont,
            is_cont,
            fixed,
            fixed_nb,
            spec["y_enc"],
            y_codes,
            int(spec["n_classes_total"]),
            perms,
            int(spec["min_split_size"]),
            int(spec["max_depth"]),
            float(spec["oos_tolerance"]),
            int(spec["val_min_split_size"]),
            float(spec["holdout_frac"]),
            int(seed_key),
            q_fb,
            q_fb_len,
            q_rf,
            q_rf_len,
            ev,
            col_slot,
            nan_cont,
        )
        from ._mdlp_oos_honest_null_ktc import fused_null_chosen

        if fused_null_chosen(int(n)):
            from ._mdlp_oos_honest_null_twin_gpu import honest_validated_null_columns_fused_dev

            fused = honest_validated_null_columns_fused_dev(*_null_args)  # the whole null in three launches; the host kernel and the Python loop stand when it does not answer
            if fused is not None:
                return fused[0], fused[1]
        return _null_fn(*_null_args)


def _njit_null_matrices(spec: dict, factors_data: np.ndarray, factors_nbins, y_idx: int, pool, n_permutations: int, seed, eval_rows=None):
    """``(plain, corrected)`` of shape ``(n_permutations, len(pool))``: the per-column null MI, with raw columns served from the spec cache.

    The cache is keyed by the seed and the evaluation rows and holds, per column, the LONGEST null computed so far: the permutations of one seed are a prefix-stable stream and a column's null does not depend on the other columns
    of the call (both checked bit for bit), so a request for fewer permutations than a stored entry (a candidate's 3 against the pool floor's hundreds) is served as a slice.
    """
    n_perm = int(n_permutations)
    seed_key = 0 if seed is None else int(seed)
    pool_idx = [int(c) for c in pool]
    m = int(spec["raw"].shape[1])
    cache = None
    if m <= _NULL_CACHE_MAX_COLS:
        # The evaluation rows are part of the key: the screen scores a subsample, the empty-support fallback the full data.
        eval_key = None if eval_rows is None else (len(eval_rows), hash(np.asarray(eval_rows, dtype=np.int64).tobytes()))
        cache = spec.setdefault("_null_columns", {}).setdefault((seed_key, eval_key), {})
    missing = [c for c in pool_idx if cache is None or c >= m or c not in cache or cache[c][0].shape[0] < n_perm]
    computed = {}
    if missing:
        plain_m, corr_m = _njit_null_columns(spec, factors_data, factors_nbins, y_idx, missing, n_perm, seed_key, eval_rows)
        for j, c in enumerate(missing):
            computed[c] = (plain_m[:, j], corr_m[:, j])
            if cache is not None and c < m:
                cache[c] = computed[c]
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    plain = np.empty((n_perm, len(pool_idx)), dtype=np.float64)
    corr = np.empty_like(plain)
    for j, c in enumerate(pool_idx):
        if c in computed:
            plain[:, j], corr[:, j] = computed[c]
        else:
            assert cache is not None  # a column missing from ``computed`` is served from the cache
            plain[:, j], corr[:, j] = cache[c][0][:n_perm], cache[c][1][:n_perm]
    return plain, corr


def _njit_fdr_floor(spec: dict, factors_data: np.ndarray, factors_nbins, y_idx: int, pool, n_permutations: int, quantile: float, seed, eval_rows=None) -> float:
    """Numba honest floor: per-permutation maximum of the corrected null MI over the pool (``max(0, max_j)``), then the ``quantile``."""
    _, corr = _njit_null_matrices(spec, factors_data, factors_nbins, y_idx, pool, n_permutations, seed, eval_rows)
    nulls = np.maximum(corr.max(axis=1), 0.0)
    return float(np.quantile(nulls, float(quantile), method="higher"))


def honest_plain_null_maxima(
    spec: dict, factors_data: np.ndarray, factors_nbins: np.ndarray, y_idx: int, pool: Sequence[int] | np.ndarray, n_permutations: int, seed: int | None
) -> np.ndarray:
    """Per-permutation maximum plain plug-in MI over ``pool`` under the honest null (numba chain), for the empty-support fallback."""
    plain, _ = _njit_null_matrices(spec, factors_data, factors_nbins, y_idx, pool, n_permutations, seed)
    capped: np.ndarray = np.maximum(plain.max(axis=1), 0.0)
    return capped


def honest_fdr_floor(
    honest_codes_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    factors_data: np.ndarray,
    factors_nbins: np.ndarray,
    y_idx: int,
    pool: Sequence[int] | np.ndarray,
    n_permutations: int,
    quantile: float,
    seed: int | None,
    eval_rows: np.ndarray | None = None,
) -> float:
    """Screen gain floor from the honest supervised null.

    Plain 'mdlp' binning: the numba chain (prange over permutations). Other strategies: the production categorisation is re-run on each
    permuted target, sequentially. The floor is the ``quantile`` of the per-permutation maxima of the Miller-Madow corrected plug-in MI
    over the pool (the same statistic the gate compares the observed gain against).

    ``factors_data`` holds every row the binning was fitted on; ``eval_rows`` (the screen's row subsample, or None for every row) selects the rows the MI is
    evaluated on. The permutation runs over every row, so the refitted cut points see a whole permuted target, as the observed cut points saw the whole target.
    """
    spec = getattr(honest_codes_fn, "spec", None)
    if spec is not None:
        return _njit_fdr_floor(spec, factors_data, factors_nbins, y_idx, pool, n_permutations, quantile, seed, eval_rows)
    y_codes = np.ascontiguousarray(factors_data[:, int(y_idx)]).astype(np.int64)
    n = int(factors_data.shape[0])
    cols = [int(c) for c in pool]
    rng = np.random.default_rng(0 if seed is None else int(seed))
    base_seed = int(rng.integers(0, 2**31 - 1))  # the stream of the batched null: permutation b is ``seeded_permutation(n, base_seed + b)``
    from ._honest_oj_fused import oj_fused_floor

    fused = oj_fused_floor(honest_codes_fn, factors_data, factors_nbins, y_idx, cols, int(n_permutations), float(quantile), base_seed, eval_rows)
    if fused is not None:
        return fused
    nulls = np.empty(int(n_permutations), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties

    def one(b: int) -> float:
        """The best null MI of permutation ``b`` (seeded ``base_seed + b``: the same value on any thread)."""
        return float(_honest_perm_best(honest_codes_fn, factors_data, factors_nbins, y_codes, cols, n, seeded_permutation(n, base_seed + b), eval_rows))

    import os

    if int(n_permutations) >= 4 and os.environ.get("MLFRAME_HONEST_FDR_POOL", "1").strip() != "0":
        # The permutations are independent (each re-bins the pool under its own seeded target; the binner and its plan cache are lock-protected), so they
        # run on the edge pool and fill the vector by index - the serial values. With binning_scheme=optimal_joint the serial loop was 53 of the 121 s of a
        # 30000-row all-families fit, one core busy.
        nulls[0] = one(0)  # on this thread first: compiles the kernels and fills the binner's plans once
        from ._edge_pool import map_on_edge_pool

        nulls[1:] = map_on_edge_pool(one, list(range(1, int(n_permutations))), min_items=2)
    else:
        for b in range(int(n_permutations)):
            nulls[b] = one(b)
    return float(np.quantile(nulls, float(quantile), method="higher"))


def _column_nfailed_pooled(column_codes: Callable, n: int, col: int, rows: np.ndarray, y_full: np.ndarray, observed: float, n_permutations: int, base_seed: int) -> "int | None":
    """The exceedance count of the per-column loop of :func:`honest_candidate_nfailed` with the permutations on the edge-jobs pool: each permutation is
    seeded ``base_seed + b`` and bins the column alone under its permuted target (``column_codes``; the binner's plan cache is lock-protected), so the
    count does not depend on the order or the thread. ``None`` (the serial loop runs) when the hook cannot bin the column alone or
    ``MLFRAME_HONEST_COLUMN_POOL=0``. At 1M-scale supervised binning (``optimal_joint``) the serial loop kept one core busy for minutes."""
    import os

    if os.environ.get("MLFRAME_HONEST_COLUMN_POOL", "1").strip() == "0" or n_permutations < 4:
        return None

    def one(b: int) -> "bool | None":
        """Whether permutation ``b`` reaches the observed MI, ``None`` when the column cannot be binned alone."""
        row_perm = seeded_permutation(n, base_seed + b)
        got = column_codes(row_perm, col)
        if got is None:
            return None
        x_p = np.ascontiguousarray(got[0][rows]).astype(np.int64)
        y_p = np.ascontiguousarray(y_full[row_perm][rows]).astype(np.int64)
        return bool(float(_mi_codes_njit(x_p, int(got[1]), y_p, int(y_p.max()) + 1)) >= observed)

    first = one(0)  # on this thread first: compiles the kernels once and tells whether the column can be binned alone
    if first is None:
        return None
    from ._edge_pool import map_on_edge_pool

    rest = map_on_edge_pool(one, list(range(1, n_permutations)), min_items=2)
    if any(r is None for r in rest):
        return None
    return int(first) + sum(int(bool(r)) for r in rest)


def honest_candidate_nfailed(
    honest_codes_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    full_factors: np.ndarray,
    factors_nbins: Sequence[int] | np.ndarray,
    y_idx: int,
    col: int,
    n_permutations: int,
    seed: int | None,
    eval_rows: np.ndarray | None = None,
) -> tuple[int, float] | None:
    """Exceedance count of one raw column's plug-in MI under the honest supervised null.

    The observed MI uses the codes the fit produced (cut points fitted on the whole target). Each permutation draws a whole-target row
    permutation, re-runs the production binning on the permuted target (``honest_codes_fn``), and scores the column against the permuted
    target over the same rows. Returns ``(nfailed, observed_mi)``: the number of permutations whose MI reaches the observed MI, out of
    ``n_permutations``. Returns ``None`` when ``col`` is not a column the honest codes cover (an engineered column appended after binning).
    The row permutations depend only on ``seed``, so the memoised codes are shared by every candidate of one fit.
    """
    n = int(full_factors.shape[0])
    y_full = np.ascontiguousarray(full_factors[:, int(y_idx)]).astype(np.int64)
    x_full = np.ascontiguousarray(full_factors[:, int(col)]).astype(np.int64)
    rows = np.arange(n) if eval_rows is None else np.asarray(eval_rows, dtype=np.int64)
    x_obs, y_obs = x_full[rows], y_full[rows]
    observed = float(_mi_codes_njit(x_obs, int(factors_nbins[int(col)]), y_obs, int(y_obs.max()) + 1))
    spec = getattr(honest_codes_fn, "spec", None)
    if spec is not None:
        # The batched null serves the column with the same permutations (default_rng(seed)) and the same codes: one kernel call per candidate
        # instead of one re-binning of the whole frame per permutation.
        if int(col) >= int(spec["raw"].shape[1]):
            return None
        # Through the per-column cache of the spec (the floor of the pool already filled it for the same permutations and rows): a hit costs nothing, a miss computes the column exactly as before and stores it.
        plain, _corr = _njit_null_matrices(spec, full_factors, factors_nbins, y_idx, [int(col)], int(n_permutations), seed, eval_rows)
        return int(np.count_nonzero(plain[:, 0] >= observed)), observed
    rng = np.random.default_rng(0 if seed is None else int(seed))
    base_seed = int(rng.integers(0, 2**31 - 1))
    from ._honest_oj_fused import fused_column_nfailed

    # optimal_joint / cv: the fused floor already scored every pool column under these permutations and rows; a pool column's count is a lookup
    kept = fused_column_nfailed(honest_codes_fn, int(col), observed, int(n_permutations), base_seed, n, rows)
    if kept is not None:
        return kept, observed
    column_codes = getattr(honest_codes_fn, "column", None)  # bins one column under a permuted target when the hook can (a candidate needs one column per permutation)
    if column_codes is not None:
        pooled = _column_nfailed_pooled(column_codes, n, int(col), rows, y_full, observed, int(n_permutations), base_seed)
        if pooled is not None:
            return pooled, observed
    nfailed = 0
    for b in range(int(n_permutations)):
        row_perm = seeded_permutation(n, base_seed + b)
        one = column_codes(row_perm, int(col)) if column_codes is not None else None
        if one is not None:
            x_p, nb_col = np.ascontiguousarray(one[0][rows]).astype(np.int64), one[1]
        else:
            codes_p, nb_p = honest_codes_fn(row_perm)
            if int(col) >= len(nb_p):
                return None
            x_p, nb_col = np.ascontiguousarray(np.asarray(codes_p)[rows, int(col)]).astype(np.int64), int(nb_p[int(col)])
        y_p = np.ascontiguousarray(y_full[row_perm][rows]).astype(np.int64)
        if float(_mi_codes_njit(x_p, int(nb_col), y_p, int(y_p.max()) + 1)) >= observed:
            nfailed += 1
    return nfailed, observed
