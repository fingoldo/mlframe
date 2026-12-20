"""Matrix-native GPU-resident univariate orth-basis build + MI scoring.

Carved out of ``_orthogonal_univariate_fe/__init__.py`` (2026-07-09 monolith split, LOC budget). Mirrors the host ``generate_univariate_basis_features`` +
``score_features_by_mi_uplift`` pipeline but builds the candidate matrix ON the device and scores its plug-in MI resident (no H2D for the engineered matrix).
Re-exported from the parent package facade so ``_gpu_build_and_score_univariate`` and ``_raise_if_vram_insufficient`` keep their original import path for
existing callers.
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fe_frame_ops import fe_column_values
import logging
from typing import Any

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters._fe_gpu_batch._devices import crit_float_dtype


from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES as _POLY_BASES
from ._orth_dedup import _dedup_collinear_source_cols
from ._orth_extra_basis_fe import _is_int_as_cat_axis
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)


def _candidate_operands(X: Any, cols: list, cols_auto: bool) -> "tuple[list, list]":
    """``(columns, operand arrays)`` of the source columns the build scores: finite, and (when the columns were chosen automatically) not integer-as-categorical axes; stops at the fit's deadline."""
    from .._fe_deadline import fe_deadline_passed
    from .._fe_usability_signal import _crit_np_dtype

    cand_cols: list = []
    cand_x: list = []
    for col in cols:
        if fe_deadline_passed():
            break
        x = np.asarray(fe_column_values(X, col), dtype=_crit_np_dtype())  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
        if (cols_auto and _is_int_as_cat_axis(x)) or not all_finite(x):
            continue
        cand_cols.append(col)
        cand_x.append(np.ascontiguousarray(x))
    return cand_cols, cand_x


def _vram_fits(n_rows: int, k_cols: int) -> bool:
    """Whether the whole resident build for ``k_cols`` columns fits the free VRAM share (``False`` sends the build to the column-block path)."""
    try:
        _raise_if_vram_insufficient(n_rows, k_cols)
    except RuntimeError as exc:
        log_throttle(logger, "orth_gpu_resident_vram_split", logging.INFO, "resident orthogonal build does not fit the free VRAM (%s); the column-block path runs", exc)
        return False
    return True


def _raise_if_vram_insufficient(n_rows: int, k_cols: int) -> None:
    """Raise ``RuntimeError`` when the resident (raw + engineered + scratch) matrices would not comfortably fit the current device's FREE VRAM, so the caller falls
    back to the host/CPU path BEFORE a monolithic multi-GB upload can exhaust cupy's pinned host buffer and poison the context. Reuses the FE VRAM governor's
    per-host fraction so the threshold matches the rest of the GPU FE path. A query failure is non-fatal (assume OK; the try/except OOM fallback remains the
    backstop). Multi-GPU: the ``_fe_gpu_batch`` executor already spreads candidate blocks across all visible devices with the same governor; this gate only guards
    the single-device resident builder's whole-matrix upload."""
    try:
        import cupy as cp

        from .._device_sort_safe import device_room

        free = device_room(cp)  # the room under the calling thread's pool limit (a concurrent stage owns a fraction of the card), not the device-wide free memory
    except Exception as e:
        logger.warning("_raise_if_vram_insufficient: VRAM query failed, assuming OK (the OOM try/except remains the backstop): %s", e)
        return
    try:
        from .._gpu_resident_fe import _gpu_k_chunk_vram_fraction

        frac = _gpu_k_chunk_vram_fraction(int(n_rows))
    except Exception as e:
        logger.warning("_raise_if_vram_insufficient: VRAM-fraction lookup failed, using the 0.5 fallback fraction: %s", e)
        frac = 0.5
    # raw (n x k) + engineered (n x k*degrees, ~2 degrees) + MI scratch; ~4x the raw matrix is a safe floor estimate.
    needed = int(n_rows) * max(1, int(k_cols)) * 8 * 4
    budget = int(free * float(frac))
    if needed > budget:
        raise RuntimeError(
            f"resident univariate FE needs ~{needed / 2**30:.1f}GB VRAM but only ~{budget / 2**30:.1f}GB "
            f"(free {free / 2**30:.1f}GB x {frac:.2f}) is available; routing to the host/CPU FE path."
        )


class _LazyEngMatrix:
    """The engineered columns of a blocked build: scores were kept, the matrix was not. ``host_column(name)`` uploads the winner's source column and re-evaluates it on the device (a column's
    values do not depend on what else is in the call: own preprocess, own recurrence) and returns it on the host."""

    def __init__(self, cp: Any, sources: list, used_bases: list, degrees: list, robust_axis: bool, meta: list, names: list) -> None:
        self._cp, self._sources, self._bases, self._degrees, self._robust = cp, sources, used_bases, degrees, robust_axis
        self._index = {nm: i for i, nm in enumerate(names)}
        self._meta = meta

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is a column of the build."""
        return name in self._index

    def host_column(self, name: str) -> np.ndarray:
        """The host values of the engineered column ``name``."""
        from .._gpu_resident_fe import _gpu_evaluate_basis_matrix

        ci, b, d = self._meta[self._index[name]]
        cand, _meta = _gpu_evaluate_basis_matrix(self._cp, _upload_block(self._cp, self._sources, ci, ci + 1), [b], [int(d)], robust_axis=self._robust)
        return np.asarray(self._cp.asnumpy(cand[:, 0]))


def _build_and_score_in_blocks(cp: Any, sources: list, used_bases: list, used_src: list, degrees: list, ra: bool, y_gpu: Any, nbins: int, ymin: int, ncls: int, code: dict) -> tuple:
    """``(lazy matrix, names, scores)`` of the build done over blocks of the host source columns ``sources``: each block is uploaded (the next one while this one is worked), its candidate
    matrix is built, scored resident together with the block's raw columns (the uplift baselines), and dropped; the device never holds the whole source matrix nor the
    ``rows x (columns x bases x degrees)`` candidate matrix. Per-column MI is independent of the other columns in the call, so the scores equal the whole-matrix build's.
    """
    from mlframe.utils.array_shape import length_of

    from mlframe.feature_selection.filters.hermite_fe.shared import plugin_mi_classif_batch_cuda_resident as _plugin_mi_classif_batch_cuda_resident

    from .._device_blocks import first_block, run_column_blocks_ahead
    from .._gpu_resident_fe import _gpu_evaluate_basis_matrix

    n_used = len(used_bases)
    crit = crit_float_dtype()

    def block(lo: int, hi: int, blk: Any) -> "tuple[list, Any, Any] | None":
        """``(meta rows with global column numbers, engineered MI, raw MI)`` of the uploaded source columns ``lo:hi``."""
        eng, meta = _gpu_evaluate_basis_matrix(cp, blk, used_bases[lo:hi], degrees, robust_axis=ra)
        if eng is None:
            return None
        mi = np.asarray(_plugin_mi_classif_batch_cuda_resident(cp.concatenate((blk, eng.astype(crit, copy=False)), axis=1), y_gpu, nbins, y_min=ymin, n_classes=ncls))
        return [(lo + ci, b, d) for (ci, b, d) in meta], mi[hi - lo :], mi[: hi - lo]

    # a block holds its sources, the candidates (one per degree), their stacked copy with the sources for the one MI call, and scratch
    width = first_block(cp, length_of(sources[0]), n_used, int(np.dtype(crit).itemsize), 2 * (len(degrees) + 1) + 4)
    pieces = run_column_blocks_ahead(cp, n_used, width, lambda lo, hi: _upload_block(cp, sources, lo, hi), block)
    if any(p is None for p in pieces):
        return None, [], pd.DataFrame(columns=["engineered_col", "source_col", "baseline_mi", "engineered_mi", "uplift"])
    meta_all = [m for p in pieces for m in p[0]]
    eng_mi = np.concatenate([p[1] for p in pieces]) if pieces else np.empty(0)
    raw_mi_map = dict(zip(used_src, [float(v) for p in pieces for v in p[2]]))
    names = [f"{used_src[ci]}__{code.get(b, b)}{d}" for (ci, b, d) in meta_all]
    name_src = [used_src[ci] for (ci, _b, _d) in meta_all]
    scores = _uplift_scores_frame(names, name_src, raw_mi_map, eng_mi)
    return _LazyEngMatrix(cp, sources, used_bases, degrees, ra, meta_all, names), names, scores


def _uplift_scores_frame(names: list, name_src: list, raw_mi_map: dict, eng_mi: Any) -> pd.DataFrame:
    """Uplift-ranked scores frame of the engineered columns against their source baselines."""
    rows = []
    for j, nm in enumerate(names):
        src = name_src[j]
        base = float(raw_mi_map.get(src, 0.0))
        emi = float(eng_mi[j])
        rows.append({
            "engineered_col": nm, "source_col": src,
            "baseline_mi": base, "engineered_mi": emi, "uplift": relative_uplift(emi, base),
        })
    scores = pd.DataFrame(rows).sort_values("uplift", ascending=False).reset_index(drop=True)
    return scores


def _used_operand_matrix(_Mr: Any, used_idx: list, used_x: list, used_src: list, frame: Any = None) -> Any:
    """Operand matrix of the surviving columns: a device slice of the routing matrix when present, else assembled from per-column resident operands."""
    from .._fe_resident_operands import assemble_resident_matrix

    if _Mr is not None:
        M = _Mr if used_idx == list(range(_Mr.shape[1])) else _Mr[:, used_idx]
    else:
        # NOTE (wave-10 audit): ``used_idx`` indexes into ``cand_x``/``cand_cols`` (the host-skip-filtered candidate set), NOT into ``raw_mat``'s ``raw_cols`` ordering -
        # ``cand_cols`` drops non-finite / int-as-cat columns that ``raw_cols`` does not, so the two lists can diverge and a literal ``raw_mat[:, used_idx]`` reuse would
        # silently pick the WRONG columns whenever any column was dropped. What IS always true is that every ``used_src[j]`` name is the SAME raw column
        # ``X[used_src[j]]`` verbatim that ``raw_mat`` (when built) sources from - so instead of an index-based reuse, assemble THIS matrix from its own per-column
        # resident operands keyed by NAME (``used_src``), at the SAME dtype (float64) ``_Mr`` uses for its own per-column uploads (matching the ``_Mr is not None`` branch
        # above so both take the same downstream dtype). ``raw_mat``'s OWN per-column uploads are at ``_rm_dt`` (``_crit_np_dtype()``, float32 by DEFAULT under
        # ``MLFRAME_CRIT_DTYPE_RELAXED``, float64 only when that is disabled) - so this content-hits ``raw_mat``'s cached columns whenever ``_rm_dt`` happens to be
        # float64 (the non-default strict mode), and ALWAYS content-hits ``_Mr``'s cached columns (same float64 dtype) or ANY other same-fit caller later requesting the
        # same column at float64 - without ever re-uploading the whole (n, n_used) matrix as one un-deduped blob (the prior behaviour here).
        M = assemble_resident_matrix(
            None, used_src, ("orth_used_M", tuple(used_src)), dtype=crit_float_dtype(), columns=used_x, frame=frame,
        )
    return M


def _upload_block(cp: Any, columns: list, lo: int, hi: int) -> Any:
    """The host columns ``lo:hi`` as one ``(rows, hi - lo)`` device matrix in the precision-critical dtype (the values the per-column resident operands hold)."""
    from .._fast_host_ops import stack_columns

    return cp.asarray(stack_columns([np.asarray(c, dtype=crit_float_dtype()) for c in columns[lo:hi]]))


def _gpu_route_candidate_bases(
    cp: Any, cand_x: list, cand_cols: list, basis: str, y: Any, _ya: np.ndarray, degrees: Any, ra: bool, frame: Any = None, blocked: bool = False,
) -> tuple:
    """Opt-in GPU routing of every candidate column's basis; returns ``(gpu_routed, resident_matrix)`` (both None when routing is off, inapplicable or failed).

    ``blocked``: the candidate matrix does not fit the device; the columns are routed block by block and no resident matrix is returned."""
    from .._fe_resident_operands import resident_operand, assemble_resident_matrix
    from . import evaluable_bases
    from .._gpu_resident_fe import fe_gpu_routing_enabled, _gpu_route_bases_batched

    # GPU ROUTING (opt-in, default OFF): decide every candidate column's basis on the device at once, mirroring the per-column host basis_route_by_signal. Falls back
    # to the host router per column on any GPU failure or where the device router returned None (degenerate). The top-level guards (y usable, n>=30) match
    # basis_route_by_signal's host fallback conditions, applied once since y/n are shared.
    _gpu_routed = None
    _Mr = None  # resident (n, n_cand) operand matrix uploaded ONCE for routing, reused for the basis-MI build
    from .._gpu_resident_basis import device_bases

    # The device router scores only the bases with a Clenshaw twin; while a candidate has none the host router decides (it scores every candidate).
    _all_on_device = all(b in device_bases() for b in evaluable_bases())
    if basis == "auto" and y is not None and _all_on_device and fe_gpu_routing_enabled():
        _yc = np.asarray(_ya, dtype=crit_float_dtype()).ravel()
        if _yc.size == cand_x[0].size and cand_x[0].size >= 30 and all_finite(_yc) and float(np.std(_yc)) >= 1e-12:
            try:
                # _Mr is the candidate-column matrix - each column is a RAW X base column (cand_x[j] = X[cand_cols[j]] verbatim). DEVICE-ASSEMBLE it from the per-column resident
                # operands so it never crosses H2D as a whole (n, n_cand) blob: each raw column is already resident under the shared ("xbasis_op", col) role, so stacking the
                # resident columns content-hits the cache. Column j is the raw column verbatim -> same bytes -> selection-equivalent; a name/shape mismatch or cupy fault falls
                # back to the whole-matrix upload.
                if not blocked:
                    _Mr = assemble_resident_matrix(
                        None, cand_cols, ("orth_Mr", tuple(cand_cols)), dtype=crit_float_dtype(), columns=cand_x, frame=frame,
                    )
                # _yc is the FIT-CONSTANT routing target, re-uploaded per orth-family call (a fresh cp.asarray each time). Route through the content-keyed resident cache so it
                # uploads ONCE per fit and every later orth call reuses the resident copy. Read-only f64 -> selection-equivalent.
                _yc_gpu = resident_operand(_yc, "orth_route_y", dtype=crit_float_dtype())
                from .._device_blocks import first_block, run_column_blocks

                _bases = list(evaluable_bases())
                _degs = tuple(degrees)
                _n_cand = len(cand_x)
                _per_col = len(_bases) * max(1, len(_degs)) + 4
                if blocked:
                    # The whole candidate matrix does not fit the device: each block of columns is uploaded (the next one while this one is routed) and dropped after routing.
                    from .._device_blocks import run_column_blocks_ahead

                    def _route_loaded(lo: int, hi: int, blk: Any) -> list:
                        """The routed bases of the uploaded candidate columns ``lo:hi``."""
                        return list(_gpu_route_bases_batched(cp, blk, _yc_gpu, _bases, _degs, robust_axis=ra))

                    _width = first_block(cp, int(cand_x[0].size), _n_cand, int(np.dtype(crit_float_dtype()).itemsize), _per_col + 1)
                    _gpu_routed = [b for piece in run_column_blocks_ahead(cp, _n_cand, _width, lambda lo, hi: _upload_block(cp, cand_x, lo, hi), _route_loaded) for b in piece]
                    return _gpu_routed, None
                assert _Mr is not None
                _mr_res = _Mr

                def _route_block(lo: int, hi: int) -> list:
                    """The routed bases of the candidate columns ``lo:hi`` (routing is per column, so blocks join into the one-pass answer)."""
                    return list(_gpu_route_bases_batched(cp, _mr_res[:, lo:hi], _yc_gpu, _bases, _degs, robust_axis=ra))

                _gpu_routed = [b for piece in run_column_blocks(cp, _n_cand, first_block(cp, int(_mr_res.shape[0]), _n_cand, int(_mr_res.dtype.itemsize), _per_col), _route_block) for b in piece]
            except Exception as e:
                log_throttle(logger, "orth_gpu_batched_routing_failed", logging.WARNING, "GPU-resident batched basis routing failed: %s", e)
                _gpu_routed = None
                _Mr = None
    return _gpu_routed, _Mr


def _gpu_build_and_score_univariate(X, cols, degrees, basis, y, nbins):
    """MATRIX-NATIVE (Piece 3, gated): build the univariate orth-basis candidate matrix ON the device (_gpu_evaluate_basis_column) and score its plug-in MI RESIDENT
    (_plugin_mi_classif_batch_cuda_resident, no H2D) - mirroring generate_univariate_basis_features + score_features_by_mi_uplift. Routing/dedup/ skip rules match
    the host builder exactly (only the per-(col,basis,degree) eval + the MI move to the GPU). Returns ``(eng_matrix_cupy, names, scores_df)`` or ``(None, [],
    empty_scores)`` when no candidate. Raises on GPU failure so the caller falls back to the host path (never a correctness regression)."""
    import cupy as cp
    from mlframe.feature_selection.filters.hermite_fe.shared import plugin_mi_classif_batch_cuda_resident as _plugin_mi_classif_batch_cuda_resident
    from mlframe.feature_selection.filters.hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
    # Lazy import (avoids a circular import: the parent package's ``__init__`` imports THIS module).
    from . import _BASIS_CODE, basis_route_by_moments, basis_route_by_signal

    _cols_auto = cols is None
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cols = _dedup_collinear_source_cols(X, list(cols), corr_threshold=0.999)
    # Proactive free-VRAM gate. This builder assembles the resident raw + engineered (n_rows x k) matrices on the device; on a large frame that is several GB staged
    # through cupy's pinned HOST buffer. If the host itself is out of RAM (paging) the pinned alloc fails, poisons the CUDA context, and every subsequent per-column
    # op OOMs. Estimate the device footprint and BAIL EARLY (RuntimeError -> the caller's documented host fallback, which now degrades each basis eval to CPU) when it
    # will not comfortably fit free VRAM, so we never trigger the poisoning allocation.
    _n_rows = len(X)
    _k_num = sum(1 for c in cols if pd.api.types.is_numeric_dtype(X[c]))
    _blocked = not _vram_fits(_n_rows, _k_num)  # the whole candidate matrix does not fit: columns go through the device in blocks and only the scores are kept
    _empty = pd.DataFrame(columns=["engineered_col", "source_col", "baseline_mi", "engineered_mi", "uplift"])
    ra = _robust_axis_enabled()
    _ya = np.asarray(y)
    from .._orthogonal_shared import coerce_y_classif

    y_arr = coerce_y_classif(_ya)
    # y is a FIT-CONSTANT re-uploaded on every orth-family call (univariate-decide / pair-cross / triplet / quadruplet / meta-scorer / adaptive-arity each re-run this
    # builder over the SAME X/y). Route through the resident operand cache so it is uploaded ONCE per fit (selection-equivalent: same int64 labels).
    from .._fe_resident_operands import resident_code_operand, assemble_resident_matrix
    y_gpu = resident_code_operand(y_arr, "orth_uni_y")
    # y min/max is a fit-constant -> compute ONCE and reuse for both the raw-MI and the eng-MI resident
    # calls below, instead of each recomputing it (cp.min/max + scalar D2H). Bit-identical (y is invariant).
    _ymm = cp.asnumpy(cp.stack((cp.min(y_gpu), cp.max(y_gpu))))
    _ymin = int(_ymm[0]); _ncls = int(_ymm[1]) - _ymin + 1
    # Baseline RAW-column MI (resident), for the uplift denominator. Built here but SCORED BELOW in ONE resident MI call stacked with eng_mat - per-column MI is
    # independent, so the values are identical to two separate calls while issuing one launch set instead of two (raw_mi feeds raw_mi_map at the rows loop, which runs
    # after eng_mat exists, so deferring the score is safe).
    raw_cols = [c for c in cols if pd.api.types.is_numeric_dtype(X[c])]
    raw_mi_map: dict = {}
    raw_mat = None
    if raw_cols and not _blocked:  # a blocked build scores each source's baseline with its block (the whole raw matrix would not fit either)
        # raw_mat is the base raw feature-column matrix, a FIT-CONSTANT re-built+re-uploaded per orth-family call over the SAME X. DEVICE-ASSEMBLE it from its per-column
        # resident operands: each raw column is already uploaded once by the basis builders, so stacking the resident columns content-hits the cache and the whole (n, k)
        # matrix never crosses H2D (vs the prior single whole-matrix upload, a distinct blob that never deduped). Column j is X[raw_cols[j]] verbatim -> same bytes ->
        # selection-equivalent.
        from .._fe_usability_signal import _crit_np_dtype
        _rm_dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
        raw_mat = assemble_resident_matrix(
            X[raw_cols].to_numpy(dtype=_rm_dt), raw_cols, ("orth_raw_mat", tuple(raw_cols)), dtype=_rm_dt, frame=X,
        )
    code = _BASIS_CODE
    # Routing + skips run on the HOST (cheap njit / moment fingerprint), mirroring the host builder;
    # only the heavy per-(col,basis,degree) eval + the MI move to the GPU - and the eval is BATCHED.
    # First pass: apply the cheap host skip rules to pick candidate columns + their operand arrays.
    cand_cols, cand_x = _candidate_operands(X, cols, _cols_auto)
    if not cand_x:
        return None, [], _empty
    from .._gpu_resident_fe import _gpu_evaluate_basis_matrix
    _gpu_routed, _Mr = _gpu_route_candidate_bases(cp, cand_x, cand_cols, basis, y, _ya, degrees, ra, frame=X, blocked=_blocked)
    used_x: list = []
    used_bases: list = []
    used_src: list = []
    used_idx: list = []  # index into cand_x of each survivor, so a resident _Mr can be reused by slice
    for _i, col in enumerate(cand_cols):
        x = cand_x[_i]
        if basis == "auto":
            if _gpu_routed is not None and _gpu_routed[_i] is not None:
                chosen = _gpu_routed[_i]
            else:
                chosen = basis_route_by_signal(x, _ya, degrees=degrees) if y is not None else basis_route_by_moments(x)
        else:
            chosen = basis
        if chosen not in _POLY_BASES:
            continue
        used_x.append(x)
        used_bases.append(chosen)
        used_src.append(col)
        used_idx.append(_i)
    if not used_x:
        return None, [], _empty
    # ONE H2D of the (n, n_used) operand matrix, then ONE vectorised preprocess+Clenshaw per (basis, robust) group/degree. When GPU routing already uploaded the
    # candidate matrix, REUSE it (device slice, no second H2D) - in residency mode the operands are already on the GPU; re-uploading would be a redundant copy.
    if _blocked:
        return _build_and_score_in_blocks(cp, used_x, used_bases, used_src, list(degrees), ra, y_gpu, nbins, _ymin, _ncls, code)
    M = _used_operand_matrix(_Mr, used_idx, used_x, used_src, frame=X)
    eng_mat, meta = _gpu_evaluate_basis_matrix(cp, M, used_bases, list(degrees), robust_axis=ra)
    if eng_mat is None:
        return None, [], _empty
    names = [f"{used_src[_ci]}__{code.get(_b, _b)}{_d}" for (_ci, _b, _d) in meta]
    # D1: the TRUE source per emitted name is ``used_src[_ci]`` - carry it directly rather than re-parsing the name via ``split("__", 1)[0]`` (which mis-stems a
    # one-hot source ``"city__NY"`` and collapses the uplift denominator to the 1e-12 floor).
    name_src = [used_src[_ci] for (_ci, _b, _d) in meta]
    # ONE resident MI over [raw_mat | eng_mat] stacked - per-column independent, so raw_mi/eng_mi are
    # bit-identical to two separate calls, with one launch set instead of two. Both are already device-
    # resident, so this stays H2D-free (do NOT route through the host-input batcher, which would round-trip).
    if raw_mat is not None:
        _stacked = cp.concatenate((raw_mat, eng_mat.astype(crit_float_dtype(), copy=False)), axis=1)
        _all_mi = _plugin_mi_classif_batch_cuda_resident(_stacked, y_gpu, nbins, y_min=_ymin, n_classes=_ncls)
        _rk = int(raw_mat.shape[1])
        raw_mi_map = dict(zip(raw_cols, [float(v) for v in _all_mi[:_rk]]))
        eng_mi = _all_mi[_rk:]
    else:
        eng_mi = _plugin_mi_classif_batch_cuda_resident(eng_mat, y_gpu, nbins, y_min=_ymin, n_classes=_ncls)
    scores = _uplift_scores_frame(names, name_src, raw_mi_map, eng_mi)
    return eng_mat, names, scores
