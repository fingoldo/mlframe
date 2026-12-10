"""Resident-operand permutation-null MI for the pairwise-modular FE scan (the SF2 :311 H2D collapse, 2026-06-30).

``_pairwise_modular_fe._perm_null_hi`` is the dominant repetition of the modular scan: for the per-combiner best
modulus it builds the residue ``r = c mod k`` ONCE on the host, then loops ``n_perm`` (=12) times scoring
``_mi(r, y[perm_i])``. Each ``_mi`` reshapes its single residue column to ``(n, 1)`` and - under
``MLFRAME_FE_GPU_STRICT`` - routes through the resident plug-in MI, ``cp.asarray``-uploading that ``(n, 1)``
host residue FRESH on every one of the 12 calls at ``_orth_mi_backends.py:311`` (the SF2 share of a 300k STRICT
F2 byte-audit: ~43 MB / 22x single-column residue uploads, the perm-null being the bulk).

BIT-IDENTITY (the code-reorder identity). The host STRICT ``_mi`` rank path bins ``r`` into integer codes ONCE
(``rank_bin_codes_batch_gpu_resident``; ``r`` is the SAME across all 12 perms, so the codes are identical every
perm) and then computes ``MI(codes_r; y[perm_i])`` via ``binned_mi_from_codes_gpu``. MI is invariant under a
JOINT reindex of both variables, so ``MI(codes_r; y[perm]) == MI(codes_r[inv_perm]; y)`` where ``inv_perm`` is
the inverse of ``perm``. Reordering the INTEGER CODES is a pure index gather with NO re-binning, so it has none
of the tie-break ambiguity that reordering the float RESIDUE before binning would (the residue is heavily tied
-- only ``k`` distinct values - so binning ``r[inv_perm]`` would NOT equal ``codes_r[inv_perm]``). Therefore we
bin ``r`` ONCE on the device, gather ``codes_r[inv_perm_i]`` into a single ``(n, n_perm)`` code matrix, and
score it against the SAME resident y in ONE ``binned_mi_from_codes_gpu`` launch - byte-identical to the host
per-perm rank loop, with the 12 uploads collapsed to one (small int) code-matrix transient. The permutations are
the SAME seeded host ``rng.permutation`` arrays (passed in), drawn in the SAME loop order.

GATE: ``fe_gpu_device_born_modular_enabled`` (DEFAULT ON under STRICT, opt-out
``MLFRAME_FE_GPU_DEVICE_BORN_MODULAR=0``). Bit-identity holds for the RANK binner (the STRICT ``_mi`` path); the
EDGE binner is not reproduced here (it would require the plug-in's internal percentile-edge codes), so the
non-rank case returns ``None`` and the caller takes the EXACT host loop. On ANY cupy error / no cupy / non-strict
it returns ``None`` and the caller takes the EXACT host per-perm ``_mi`` loop (byte-identical default path
untouched). NEVER ``free_all_blocks``.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._y_encoding import encode_y_for_classif_mi
from mlframe.utils.array_shape import length_of
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["perm_null_residue_mis_resident", "residue_grid_mis_resident", "combiner_mi_resident", "combiner_bases_and_grids_resident"]


@oom_resilient
def combiner_mi_resident(
    c: np.ndarray,
    y: Any,
    *,
    nbins: int,
    rank_binning: bool,
    modulus: int = 0,
) -> Optional[float]:
    """DEVICE-BORN twin of the single-column ``_mi`` calls on an integer combiner: the per-combiner BASELINE
    ``_mi(c_arr; y)`` (``modulus=0``) and the escalate-stage ``_residue_mi`` ``MI(c mod m; y)`` (``modulus=m``).

    Uploads the integer combiner column ONCE via the resident-operand cache, computes the residue ``c % m`` on
    device when ``modulus > 0`` (exact integer cupy ``%``; ``modulus=0`` scores the raw combiner), and scores it
    through the SAME (rank, under STRICT) resident estimator ``_mi`` uses - so the baseline / residue MI is
    byte-identical to the host ``_mi`` (rank codes from the SAME column). Returns a Python float, OR ``None`` when
    STRICT-residency is off / cupy is unavailable / the binner is not the rank binner / any cupy fault - in which
    case the caller takes the EXACT host ``_mi`` (byte-identical default path untouched)."""
    try:
        from ._gpu_strict_fe import fe_gpu_device_born_modular_enabled

        if not fe_gpu_device_born_modular_enabled():
            return None
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "modular_resident.enabled_probe", logging.WARNING, "fe_gpu_device_born_modular_enabled() check failed (%s), using the host path", e)
        return None
    if not rank_binning:
        return None  # only the rank path (the STRICT ``_mi`` binner) is reproduced bit-identically here.
    try:
        import cupy as cp

        from ._fe_resident_operands import resident_operand
        from ._gpu_resident_rank_bin import plugin_mi_classif_batch_rank_cuda_resident

        cf = np.ascontiguousarray(np.asarray(c, dtype=np.int64)).ravel()
        cg = resident_operand(cf, ("modular_combiner", cf.shape[0]), dtype=np.int64)
        col = (cg % int(modulus)) if int(modulus) > 0 else cg
        Xd = col.astype(cp.float64)[:, None]  # Intentional float64: GPU operand upload; kernel contract is float64
        _yi = np.ascontiguousarray(encode_y_for_classif_mi(y))
        yd = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
        _ymin = int(_yi.min()) if _yi.size else 0
        _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
        mi = plugin_mi_classif_batch_rank_cuda_resident(Xd, yd, int(nbins), y_min=_ymin, n_classes=_ncls)
        if mi is None:
            return None
        return float(np.asarray(mi, dtype=np.float64)[0])  # Intentional float64: MI statistic scalar output
    except Exception as _exc:
        reraise_oom(_exc)
        log_throttle(logger, "modular_resident.combiner", logging.WARNING, "combiner_mi_resident: GPU path failed (%s), using the host path", _exc)
        return None


_BATCH_BYTES = 48 * 1024 * 1024  # residues held on the device per chunk of combiners


def _grid_block_one_call(cp, cg, mods_dev, groups, n_mods, n, yd, y_min, n_classes):
    """The ``(C, n_mods)`` grid MIs of one chunk of combiners from ONE fused MI call.

    Every effective-nbins group builds its residues and its interior edges as before; the edges of a group are padded with ``+inf`` up to the largest bin count, which
    no finite residue reaches, so the codes and the histograms of every column are the ones its own group gives. The columns of all groups are then scored together. ``None`` when
    the groups' edge or residue dtypes differ or the fused tile does not fit (the caller scores the groups one by one)."""
    from ._fe_batched_mi import binned_mi_from_values_gpu
    from ._hermite_fe_mi import _resident_mi_candidates, _shifted_y_cached

    C = int(cg.shape[0])
    maxB = max(groups)
    xs, edges, dtypes = [], [], set()
    for eff_nbins, idxs in groups.items():
        sel = cp.asarray(np.asarray(idxs, dtype=np.int64))
        residues = (cg[:, None, :] % mods_dev[sel][None, :, None]).astype(cp.float64).reshape(C * len(idxs), n)  # Intentional float64: GPU residue operand; kernel contract is float64
        Xc, xc_is_cm, xc_cm, interior = _resident_mi_candidates(residues, int(eff_nbins), keep_dtype=False, relax_binning=True, x_is_cm=True)
        # The percentile fallback (a group of 29 or more bins is past the radix kernel's cap) hands the matrix back as (rows, columns): the fused scorer reads every group as (columns, rows).
        xc_cm_matching = xc_cm if xc_cm is not None and tuple(xc_cm.shape) == (residues.shape[0], residues.shape[1]) else None
        Xc = Xc if xc_is_cm else (xc_cm_matching if xc_cm_matching is not None else cp.ascontiguousarray(Xc.T))
        xs.append(Xc)
        dtypes.add((str(Xc.dtype), str(interior.dtype)))
        pad_rows = maxB - int(eff_nbins)
        edges.append(cp.concatenate([interior, cp.full((pad_rows, interior.shape[1]), cp.inf, dtype=interior.dtype)], axis=0) if pad_rows else interior)
    if len(dtypes) != 1:
        return None
    yshift = _shifted_y_cached(yd, int(y_min)) if y_min else yd
    mi = binned_mi_from_values_gpu(None, cp.concatenate(edges, axis=1), yshift, int(maxB), int(n_classes), codes_trusted=True, x_cm=cp.concatenate(xs, axis=0))
    if mi is None:
        return None
    mi = np.asarray(mi, dtype=np.float64)  # Intentional float64: MI statistic output
    out = np.empty((C, n_mods), dtype=np.float64)  # Intentional float64: grid MI statistic output
    off = 0
    for idxs in groups.values():
        size = C * len(idxs)
        out[:, np.asarray(idxs)] = mi[off : off + size].reshape(C, len(idxs))
        off += size
    return out


def combiner_bases_and_grids_resident(
    combiners: Sequence[np.ndarray],
    y: Any,
    mods: Sequence[int],
    *,
    nbins: int,
    rank_binning: bool,
) -> "Optional[tuple[Optional[np.ndarray], np.ndarray]]":
    """The per-combiner scan statistics of EVERY combiner in ``combiners`` from a few launches instead of ``1 + (groups of moduli)`` per combiner: ``(bases, grids)``.

    ``grids[i, j]`` is ``MI(combiners[i] mod mods[j]; y)`` exactly as :func:`residue_grid_mis_resident` gives it for combiner ``i`` alone (each effective-nbins group of moduli is one resident plug-in call
    over the residues of a whole chunk of combiners: the plug-in MI is computed per column, so a column's value does not depend on the columns beside it), and ``bases[i]`` is the raw-combiner baseline of
    :func:`combiner_mi_resident` (``modulus=0``; ``None`` for the whole array when ``rank_binning`` is off, the caller then scores the baselines itself). ``None`` when the device-born modular path is off or
    any device step fails; the caller then scans combiner by combiner as before."""
    try:
        from ._gpu_strict_fe import fe_gpu_device_born_modular_enabled

        if not fe_gpu_device_born_modular_enabled():
            return None
    except Exception as e:
        log_throttle(logger, "modular_resident.enabled_probe_fail", logging.WARNING, "fe_gpu_device_born_modular_enabled() check failed (%s), per-combiner scan", e)
        return None
    mods = [int(k) for k in mods]
    if not combiners or not mods:
        return None
    try:
        import cupy as cp

        from ._fe_resident_operands import resident_operand
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
        from ._gpu_resident_rank_bin import plugin_mi_classif_batch_rank_cuda_resident

        n = int(length_of(combiners[0]))
        _yi = np.ascontiguousarray(encode_y_for_classif_mi(y))
        yd = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
        _ymin = int(_yi.min()) if _yi.size else 0
        _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
        groups: dict = {}
        for idx, k in enumerate(mods):
            groups.setdefault(max(int(nbins), k), []).append(idx)
        mods_dev = cp.asarray(np.asarray(mods, dtype=np.int64))
        width = max(1, _BATCH_BYTES // max(1, len(mods) * n * 8))
        grids = np.empty((len(combiners), len(mods)), dtype=np.float64)  # Intentional float64: grid MI statistic output
        bases = np.empty(len(combiners), dtype=np.float64) if rank_binning else None  # Intentional float64: baseline MI statistic output
        for a in range(0, len(combiners), width):
            chunk = combiners[a : a + width]
            host = np.ascontiguousarray(np.stack([np.asarray(c, dtype=np.int64).ravel() for c in chunk]))  # (C, n)
            cg = cp.asarray(host)
            if bases is not None:
                base_x = cp.ascontiguousarray(cg.astype(cp.float64).T)  # (n, C) float64: the rank binner reads columns  # Intentional float64: GPU operand; kernel contract is float64
                mi = plugin_mi_classif_batch_rank_cuda_resident(base_x, yd, int(nbins), y_min=_ymin, n_classes=_ncls)
                if mi is None:
                    return None
                bases[a : a + len(chunk)] = np.asarray(mi, dtype=np.float64)  # Intentional float64: MI statistic output
            block = _grid_block_one_call(cp, cg, mods_dev, groups, len(mods), n, yd, _ymin, _ncls)
            if block is not None:
                grids[a : a + len(chunk)] = block
                continue
            for eff_nbins, idxs in groups.items():  # fallback: the fused tile does not fit, one call per group of moduli
                sel = cp.asarray(np.asarray(idxs, dtype=np.int64))
                residues = (cg[:, None, :] % mods_dev[sel][None, :, None]).astype(cp.float64).reshape(len(chunk) * len(idxs), n)  # Intentional float64: GPU residue operand; kernel contract is float64
                mis = _plugin_mi_classif_batch_cuda_resident(residues, yd, int(eff_nbins), y_min=_ymin, n_classes=_ncls, relax_binning=True, x_is_cm=True)
                grids[a : a + len(chunk), np.asarray(idxs)] = np.asarray(mis, dtype=np.float64).reshape(len(chunk), len(idxs))  # Intentional float64: MI statistic output
        return bases, grids
    except Exception as _exc:
        log_throttle(logger, "modular_resident.combiner_bases_grids", logging.WARNING, "combiner_bases_and_grids_resident: GPU path failed (%s), per-combiner scan", _exc)
        return None


@oom_resilient
def residue_grid_mis_resident(
    c: np.ndarray,
    y: Any,
    mods: Sequence[int],
    *,
    nbins: int,
) -> Optional[np.ndarray]:
    """DEVICE-BORN twin of ``_residue_grid_mi``: ``MI(c mod k; y)`` for every k in ``mods``, building the
    residues ON the device from a single resident combiner column (collapsing the per-group residue-matrix upload
    at ``_orth_mi_backends.py:139`` - the dominant modular :311 H2D). The combiner ``c`` uploads ONCE via the
    resident-operand cache; ``c % k`` is exact integer arithmetic on device; each effective-nbins group
    (``max(nbins, k)``) is scored in one resident plug-in call (the SAME percentile-EDGE estimator the host
    ``_residue_grid_mi`` routes to under STRICT - the grid path leaves ``rank_binning`` False).

    Returns a host ``(len(mods),)`` double array in ``mods`` order, OR ``None`` when STRICT-residency is off /
    cupy is unavailable / any cupy fault - in which case the caller takes the EXACT host ``_residue_grid_mi``
    (byte-identical default path untouched). Selection-equivalent to the host grid: the device residue ``c % k``
    has the SAME integer values as ``np.mod(c, k)``, so the percentile-edge partition - and the per-column MI -
    matches the host edge path."""
    try:
        from ._gpu_strict_fe import fe_gpu_device_born_modular_enabled

        if not fe_gpu_device_born_modular_enabled():
            return None
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "modular_resident.enabled_probe", logging.WARNING, "fe_gpu_device_born_modular_enabled() check failed (%s), using the host path", e)
        return None
    mods = [int(k) for k in mods]
    if not mods:
        return np.empty((0,), dtype=np.float64)  # Intentional float64: empty MI statistic output
    try:
        import cupy as cp

        from ._fe_resident_operands import resident_operand
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident

        cf = np.ascontiguousarray(np.asarray(c, dtype=np.int64)).ravel()
        cg = resident_operand(cf, ("modular_combiner", cf.shape[0]), dtype=np.int64)
        _yi = np.ascontiguousarray(encode_y_for_classif_mi(y))
        yd = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
        _ymin = int(_yi.min()) if _yi.size else 0
        _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
        out = np.empty(len(mods), dtype=np.float64)  # Intentional float64: MI statistic output buffer
        # Group moduli by effective nbins exactly as the host does, so each group is one resident plug-in call.
        groups: dict[int, list[int]] = {}
        for idx, k in enumerate(mods):
            groups.setdefault(max(int(nbins), k), []).append(idx)
        # Every residue in one broadcast launch, as the (len(mods), n) column-major block the plug-in MI reads as it is: the residues are the same integers as ``cg % k`` per modulus,
        # and a group is a slice of rows, so there is no per-modulus mod / cast / stack / transpose.
        residues = (cg[None, :] % cp.asarray(np.asarray(mods, dtype=np.int64))[:, None]).astype(cp.float64)  # Intentional float64: GPU residue operand; kernel contract is float64
        for eff_nbins, idxs in groups.items():
            block = residues[idxs[0] : idxs[-1] + 1] if idxs == list(range(idxs[0], idxs[-1] + 1)) else residues[cp.asarray(idxs)]
            mis = _plugin_mi_classif_batch_cuda_resident(block, yd, int(eff_nbins), y_min=_ymin, n_classes=_ncls, relax_binning=True, x_is_cm=True)
            mis = np.asarray(mis, dtype=np.float64)  # Intentional float64: MI statistic output
            for j, idx in enumerate(idxs):
                out[idx] = float(mis[j])
        return out
    except Exception as _exc:
        reraise_oom(_exc)
        log_throttle(logger, "modular_resident.grid", logging.WARNING, "residue_grid_mis_resident: GPU path failed (%s), using the host path", _exc)
        return None


@oom_resilient
def perm_null_residue_mis_resident(
    r: np.ndarray,
    y: Any,
    perms: Sequence[np.ndarray],
    *,
    eff_nbins: int,
    rank_binning: bool,
) -> Optional[np.ndarray]:
    """Score ``MI(r; y[perm_i])`` for every permutation in ``perms`` in ONE resident plug-in call, via the
    code-reorder identity ``MI(codes_r; y[perm]) == MI(codes_r[inv_perm]; y)``.

    ``r`` is the host residue ``(c mod k)`` (double), ``perms`` a sequence of index permutations (the SAME
    seeded ``rng.permutation`` arrays the host loop uses, in the SAME order), ``eff_nbins`` the per-residue bin
    count (``max(nbins, k)``), ``rank_binning`` the STRICT gate-MI binner select. Returns a host ``(n_perm,)``
    double array of the per-perm residue MIs, OR ``None`` when STRICT-residency is off / cupy is unavailable /
    the binner is not the rank binner / any cupy fault - in which case the caller takes the EXACT host per-perm
    ``_mi`` loop (byte-identical default path)."""
    try:
        from ._gpu_strict_fe import fe_gpu_device_born_modular_enabled

        if not fe_gpu_device_born_modular_enabled():
            return None
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "modular_resident.enabled_probe", logging.WARNING, "fe_gpu_device_born_modular_enabled() check failed (%s), using the host path", e)
        return None
    if not rank_binning:
        # Only the RANK code path is reproduced bit-identically here (the STRICT ``_mi`` binner). The EDGE
        # binner's codes live inside the plug-in's percentile path -> defer to the host loop.
        return None
    perms = list(perms)
    if not perms:
        return np.empty((0,), dtype=np.float64)  # Intentional float64: empty MI statistic output
    try:
        import cupy as cp

        from ._fe_resident_operands import resident_operand
        from ._fe_batched_mi import binned_mi_from_codes_gpu
        from ._gpu_resident_rank_bin import rank_bin_codes_batch_gpu_resident

        rf = np.ascontiguousarray(np.asarray(r, dtype=np.float64)).ravel()  # Intentional float64: residue operand for the permutation statistic, compared at full precision
        n = rf.size
        n_perm = len(perms)
        nb = int(eff_nbins)
        # Cushion-check BEFORE allocating code_mat (the dominant (n, n_perm) int64 buffer below): without it, a
        # device pool already pinned at its limit (e.g. by the resident-operand cache) fails this call's
        # allocation on EVERY candidate with the SAME OutOfMemoryError, each attempt paying cupy's own
        # allocator work (measured 18.7-35.0 ms per failed attempt, D:/Temp/oom_cost.py) for a request that
        # cannot succeed until something else frees VRAM. One cheap memGetInfo here (CUDA.md section 5: check
        # the cushion before the attempt, do not retry a doomed allocation) skips straight to the host
        # fallback instead.
        from ._fe_gpu_vram import fe_gpu_has_vram_cushion

        if not fe_gpu_has_vram_cushion(n * n_perm * 8):
            log_throttle(logger, "modular_resident.perm_null_vram", logging.WARNING, "perm_null_residue_mis_resident: no VRAM cushion for the %d-byte code matrix, using the host path", n * n_perm * 8)
            return None
        # Bin the residue ONCE on device (rank codes), exactly as the host STRICT ``_mi`` rank path does (same r,
        # same binner -> identical codes). The residue rides the resident-operand cache (keyed on its content
        # fingerprint -> re-uploads when r changes; the WIN is the codes-matrix replaces 12 residue uploads).
        rg = resident_operand(rf, ("modular_perm_residue", nb), dtype=cp.float64)  # Intentional float64: GPU residue operand; kernel contract is float64
        codes_r = rank_bin_codes_batch_gpu_resident(rg[:, None], nb)
        if codes_r is None:
            return None
        codes_r = codes_r.astype(cp.int64, copy=False).ravel()
        # column i = codes_r[inv_perm_i], gathered on device into an (n, n_perm) int64 code matrix.
        # One (n,) index vector at a time, not an (n, n_perm) matrix. The matrix cost n * n_perm * 8 bytes on the HOST and again on the
        # device - 96 MB at n=1e6 and 960 MB at n=1e7, on a card this workload is documented to run with as little as 1.25 GB free - for a
        # path whose whole purpose is to avoid H2D traffic. Column by column the host holds one (n,) buffer and the device holds only the
        # result. int32 because the index is a row number: n < 2^31 everywhere this runs, and it halves both the traffic and the buffer.
        code_mat = cp.empty((n, n_perm), dtype=cp.int64)
        # The inverses are uploaded a few columns per transfer: as many as fit a 32 MB host buffer (all 12 at n = 40000, one per transfer from n = 700 000).
        step = max(1, min(n_perm, (32 << 20) // (4 * max(n, 1))))
        inv_blk = np.empty((step, n), dtype=np.int32)
        _arange_n = np.arange(n, dtype=np.int32)
        for i0 in range(0, n_perm, step):
            m = min(step, n_perm - i0)
            for t in range(m):
                # The inverse is a scatter, not an argsort: bit-identical for a duplicate-free permutation and O(n) rather than O(n log n).
                inv_blk[t, np.asarray(perms[i0 + t])] = _arange_n
            # The inverse blocks depend only on the permutations (the same for every candidate of this size), so they ride the content-keyed resident cache.
            code_mat[:, i0 : i0 + m] = codes_r[resident_operand(inv_blk[:m], ("modular_inv_perm", n), dtype=np.int32)].T
        # y rides the SAME resident "y_mi_classif" role the host STRICT MI path uses (uploaded once per fit).
        _yi = np.ascontiguousarray(encode_y_for_classif_mi(y))
        yd = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
        _ymin = int(_yi.min()) if _yi.size else 0
        if _ymin:
            yd = yd - _ymin
        _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
        # codes_trusted: code_mat is a permutation-gather of rank_bin_codes_batch_gpu_resident output (dense
        # 0..nb-1, range-preserving) and yd was shifted to dense 0-based above, so the in-range guard cannot
        # fire - skip its blocking min/max sync (FIX1).
        mis = binned_mi_from_codes_gpu(code_mat, yd, kx_per_col=[nb] * n_perm, ky=int(_ncls), codes_trusted=True)
        return np.asarray(mis, dtype=np.float64)  # Intentional float64: MI statistic output contract
    except Exception as _exc:
        reraise_oom(_exc)
        log_throttle(logger, "modular_resident.perm_null", logging.WARNING, "perm_null_residue_mis_resident: GPU path failed (%s), using the host path", _exc)
        return None
