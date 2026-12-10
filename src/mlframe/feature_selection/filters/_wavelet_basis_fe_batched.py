"""BATCHED, born-on-device GPU path for the wavelet leg-rank MI (replatform step 1, 2026-06-25).

WIRED (this docstring was stale): ``_wavelet_basis_fe.py``
already imports and calls ``select_wavelet_legs_batched`` from this module whenever
``_binnedmi_gpu_enabled()`` is true, and the underlying ``MLFRAME_FE_GPU_DEVICE_BORN_WAVELET`` flag this
routes through is DEFAULT ON in production. Originally built as a self-contained parallel implementation
so the batched device design could be validated against the per-leg CPU path
(``_wavelet_basis_fe._binned_mi`` / ``_select_wavelet_legs``) without touching/breaking the primary path
before wiring - see ``tests/feature_selection/fe/basis/test_wavelet_batched_mi_parity.py`` for the
selection-equivalence pin that gated that wiring.

WHY batched: the per-leg path calls ``_binned_mi`` ~5x per leg x dozens of legs x ``n_perm`` shuffles =
thousands of tiny calls, each a separate cp.unique (5-10 cub launches) + H2D -> 118k launches / 5.8k H2D
in one fit (nsys-measured, launch-bound). The batched primitive below scores ALL K code-columns against y
in ONE device workload: a single ``cp.bincount`` over the flat index ``k*(Kx*Ky) + cx*Ky + cy`` yields the
(K, Kx, Ky) joint histogram for every column at once -> MI(col_k; y) for all k with NO per-column launch
and ONE H2D of the (n, K) code matrix. This is the same "ONE batched workload" discipline as
``pooled_gain_floor_perms_cupy``.

MI is partition-based, so value-order codes are fine -> selection-equivalent to the CPU plug-in MI
(fp reduction order ~1e-15), per the FE-perf bar (selection, not bit-identity).
"""
from __future__ import annotations

import logging

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from mlframe.utils.log_throttle import log_throttle

from ._fe_env_switch import fused_switch_enabled
from ._fe_frame_ops import fe_std_below
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


def batched_binned_mi_gpu(code_cols: np.ndarray, y_codes: np.ndarray, kx_per_col: np.ndarray | None = None, ky: int = 0) -> np.ndarray:
    """Plug-in MI(col_k; y) in nats for EVERY column of ``code_cols`` in ONE device workload.

    Parameters
    ----------
    code_cols : (n, K) int array  - each column is a non-negative integer bin code (the leg/joint codes).
    y_codes   : (n,) int array  - non-negative class codes for the target.
    kx_per_col: optional (K,) ints - per-column cardinality; default = per-column max+1.
    ky        : optional int  - target cardinality; default = y_codes.max()+1.

    Returns a host (K,) double array of MI values. Uses ONE ``cp.bincount`` over the padded flat joint
    index (k, cx, cy) so there is no per-column kernel launch. Raises on cupy error (caller falls back).
    """
    import cupy as cp

    # Resident inputs stay resident: ``binned_mi_from_codes_gpu`` hands its device code matrix here when the (Kx, Ky) histogram does not fit shared memory,
    # and the unconditional ``np.ascontiguousarray`` raised "Implicit conversion to a NumPy array is not allowed" - which the caller turned into a silent
    # sklearn fallback (or, in the FE stages, into "continuing without ... columns").
    C = code_cols.astype(cp.int64, copy=False) if isinstance(code_cols, cp.ndarray) else cp.asarray(np.ascontiguousarray(code_cols).astype(np.int64))
    if C.ndim == 1:
        C = C[:, None]
    n, K = int(C.shape[0]), int(C.shape[1])
    y = y_codes.astype(cp.int64, copy=False).ravel() if isinstance(y_codes, cp.ndarray) else cp.asarray(np.ascontiguousarray(y_codes).astype(np.int64).ravel())
    Ky = int(ky) if ky > 0 else int(y.max()) + 1
    # Per-column cardinality -> a single padded Kx so the flat index layout is uniform across columns.
    if kx_per_col is not None:
        Kx = int(np.max(np.asarray(kx_per_col)))
    else:
        Kx = int(C.max()) + 1
    Kx = max(Kx, 1)
    inv_n = 1.0 / float(n)
    # flat = k*(Kx*Ky) + cx*Ky + cy ; ONE bincount -> (K, Kx, Ky) joint counts for all columns at once.
    col_off = (cp.arange(K, dtype=cp.int64) * (Kx * Ky))[None, :]  # (1, K)
    flat = C * Ky + y[:, None] + col_off  # (n, K)
    counts = cp.bincount(flat.ravel(), minlength=K * Kx * Ky).astype(cp.float64).reshape(K, Kx, Ky)  # Intentional float64: accumulator or output buffer; statistic at float64
    pij = counts * inv_n  # joint p(x,y) per column
    pi = pij.sum(axis=2)  # (K, Kx) p(x)
    pj = pij.sum(axis=1)  # (K, Ky) p(y)
    # MI = sum pij * log(pij / (pi*pj)) over occupied cells.
    denom = pi[:, :, None] * pj[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = cp.where((pij > 0) & (denom > 0), pij / denom, 1.0)
        mi = cp.sum(cp.where(pij > 0, pij * cp.log(ratio), 0.0), axis=(1, 2))
    return np.asarray(cp.asnumpy(cp.maximum(mi, 0.0)))


def _dense_leg_codes(leg_sub: np.ndarray) -> "tuple[np.ndarray, int]":
    """Densify a Haar-leg subset ({-1,0,+1}-valued) to bin codes. Since MI is partition-based, the exact
    code labels are irrelevant - only the partition matters - so map ``leg -> leg + 1`` ({0,1,2}) with a
    fixed cardinality 3 instead of ``searchsorted(unique(leg), leg)``. This drops the per-leg host
    ``np.unique`` sort + ``searchsorted`` (dozens of legs/fit); an absent value just leaves an empty bin
    that contributes 0 to MI, so the result is selection-equivalent to the value-rank coding _binned_mi
    uses (pinned by test_wavelet_batched_mi_parity)."""
    codes = (np.asarray(leg_sub) + 1).astype(np.int64)
    return codes, 3


def _dyadic_haar_leg_gpu(cp, z_g, j: int, k: int):
    """Device twin of ``_wavelet_basis_fe._dyadic_haar_leg``: closed-form Haar indicator ``psi_{j,k}(z)`` for
    ``z`` in [0, 1] - ``+1`` on the LEFT half ``[k/2^j, (k+0.5)/2^j)``, ``-1`` on the RIGHT half
    ``[(k+0.5)/2^j, (k+1)/2^j)``, ``0`` outside. Same dyadic-cell boolean masks on the SAME f64 ``z`` axis, so
    the leg ({-1, 0, +1}) is bit-identical to the host (the host computes the masks in f64 then casts the
    {-1,0,+1} values, which are exact in any float dtype -> same partition)."""
    width = 1.0 / (2 ** int(j))
    left = int(k) * width
    mid = left + width / 2.0
    right = left + width
    # cp.where (not boolean-mask assignment leg[mask]=v): a masked assignment forces a D2H sync on the mask's
    # nonzero count, whereas cp.where is elementwise (output size == input, no sync). Same {-1,0,+1} partition.
    return cp.where(
        (z_g >= left) & (z_g < mid), 1.0,
        cp.where((z_g >= mid) & (z_g < right), -1.0, 0.0),
    )


# Two-kernel leg builder; ``MLFRAME_FE_WAVELET_FUSED=0`` selects the per-leg cupy loop.
_FUSED_ENV = "MLFRAME_FE_WAVELET_FUSED"


def _fused_leg_matrices(cp, z_g, max_scale: int, min_half_rows: int, counts_host=None):
    """``(metas, tr_mat, va_mat)`` from the fused kernels (see :mod:`_wavelet_legs_fused_gpu`), or ``None`` when they do not apply; ``counts_host``: the support counts the caller read for this column."""
    from ._wavelet_legs_fused_gpu import leg_code_matrices

    return leg_code_matrices(cp, z_g, max_scale, min_half_rows, counts_host=counts_host)


def _per_leg_matrices(cp, z_g, max_scale: int, tr_mask, va_mask, min_half_rows: int, subset=None):
    """The per-leg cupy build of the train / validation code matrices: ``(metas, tr_mat, va_mat)`` (the reference the fused kernels are tested against).

    Integer index arrays, not boolean masks, select the rows: a boolean-mask gather re-syncs on the nonzero count for every leg, an integer gather has a known output size."""
    tr_g = cp.asarray(np.where(tr_mask)[0])
    va_g = cp.asarray(np.where(va_mask)[0])
    legs_all: list = []
    metas_all: list = []
    pos_all: list = []
    neg_all: list = []
    # ``subset`` (a list of (j, k)) builds only those legs, so a caller can bound the device memory by blocks of legs
    all_legs = subset if subset is not None else [(jj, kk) for jj in range(int(max_scale) + 1) for kk in range(2**jj)]
    for j, k in all_legs:
        leg = _dyadic_haar_leg_gpu(cp, z_g, j, k)
        legs_all.append(leg)
        metas_all.append((int(j), int(k)))
        pos_all.append((leg > 0).sum())
        neg_all.append((leg < 0).sum())
    metas: list = []
    tr_cols: list = []
    va_cols: list = []
    if metas_all:
        elig = cp.asnumpy((cp.stack(pos_all) >= min_half_rows) & (cp.stack(neg_all) >= min_half_rows))
        for _idx, (j, k) in enumerate(metas_all):
            if not elig[_idx]:
                continue
            codes = (legs_all[_idx] + 1.0).astype(cp.int64)
            metas.append((j, k))
            tr_cols.append(codes[tr_g])
            va_cols.append(codes[va_g])
    if not metas:
        return [], None, None
    return metas, cp.ascontiguousarray(cp.stack(tr_cols, axis=1)), cp.ascontiguousarray(cp.stack(va_cols, axis=1))


@oom_resilient
def _select_wavelet_legs_batched_device(x, y, lo, span, *, max_scale, max_legs, scale_sigma):
    """DEVICE-BORN twin of the host body of :func:`select_wavelet_legs_batched`: builds the dyadic-Haar leg
    code matrices ON the device from the single resident ``z`` column (``z = clip((x-lo)/span, 0, 1)``) and
    passes the RESIDENT cupy code matrices to ``binned_mi_from_codes_gpu`` (``isinstance cp.ndarray`` -> no
    upload), collapsing the ~180 MB host ``tr_mat`` / ``va_mat`` H2D at ``_fe_batched_mi.py:394``.

    Returns the SAME admitted ``(j, k)`` legs as the host path (selection-equivalent: the dyadic-Haar leg is a
    deterministic interval indicator, ``_dense_leg_codes`` is ``leg+1`` with cardinality 3, and MI is
    partition-based - the device leg / dense-code partition is bit-identical to the host). Returns ``None`` on
    any cupy failure / no-cupy so the caller falls back to the exact host (numpy + ``cp.asarray``) body."""
    try:
        import cupy as cp
    except ImportError as e:
        logger.debug("cupy import failed: %s", e)
        return None

    from ._wavelet_basis_fe import (
        _WAVELET_MIN_HALF_ROWS,
        _WAVELET_MIN_HELDOUT_MI,
        _WAVELET_MIN_ROWS,
        _bin_y_codes,
    )

    x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    y = np.asarray(y).ravel()
    n = x.size
    if n != y.size or n < _WAVELET_MIN_ROWS:
        return []
    if span <= 1e-12 or fe_std_below(x):
        return []
    idx = np.arange(n)
    va_mask = (idx % 3) == 0
    tr_mask = ~va_mask
    if int(tr_mask.sum()) < 64 or int(va_mask.sum()) < 32:
        return []

    try:
        from ._fe_resident_operands import resident_operand
        from ._fe_batched_mi import binned_mi_from_codes_gpu

        # z = clip((x-lo)/span, 0, 1) built on device from the resident x column (uploaded once per fit). The
        # train/val split is a deterministic row mask (idx % 3); slice the device legs by boolean masks built
        # once on the device. The y-codes are the SAME host _bin_y_codes the host path uses (small int labels).
        # Key on the ROLE only (NOT id(x) - the host x is re-derived per call as a fresh object, so an id-based
        # key would miss every time); the operand cache folds shape + content fingerprint into the key, so a
        # different column with the same role re-uploads while the SAME column hits.
        z_g = resident_operand(np.ascontiguousarray(x), "wavelet_x", dtype=cp.float64)  # Intentional float64: GPU operand upload; kernel contract is float64
        z_g = cp.clip((z_g - float(lo)) / float(span), 0.0, 1.0)
        yb_tr = _bin_y_codes(y[tr_mask])
        yb_va = _bin_y_codes(y[va_mask])
        ky_tr = int(np.asarray(yb_tr).max()) + 1
        ky_va = int(np.asarray(yb_va).max()) + 1
        all_legs = [(j, k) for j in range(int(max_scale) + 1) for k in range(2**j)]
        n_rows = int(tr_mask.sum()) + int(va_mask.sum())
        # The legs are built and scored in blocks of at most ``_DEVICE_LEG_BLOCK_BYTES`` (and a third of the pool's room) of int64 codes (train and held-out together). The fused
        # builder builds every leg in one pass, so it is used only when all of them fit one block; otherwise each block is built per leg.
        from ._device_sort_safe import device_room

        leg_limit = min(_DEVICE_LEG_BLOCK_BYTES, device_room(cp) // 3)  # a third of the room this stage's pool has now, at most the ceiling
        one_block = len(all_legs) * 8 * n_rows <= leg_limit
        block_legs = len(all_legs) if one_block else max(1, leg_limit // (8 * n_rows))

        def _score_codes(metas_b, tr_b, va_b):
            """``(metas, train MI, held-out MI)`` of one block of legs, or ``None`` when the block has no leg."""
            if not metas_b:
                return None
            kx_b = [3] * len(metas_b)
            # The codes are in range by construction (the legs are leg + 1 in {0, 1, 2}; the labels are ``_bin_y_codes``, non-negative with cardinality max + 1),
            # so the in-range guard, a pair of device reductions per call, is skipped (codes_trusted).
            mi_tr_b = np.asarray(binned_mi_from_codes_gpu(tr_b, np.asarray(yb_tr), kx_per_col=kx_b, ky=ky_tr, codes_trusted=True), dtype=np.float64)  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
            mi_va_b = np.asarray(binned_mi_from_codes_gpu(va_b, np.asarray(yb_va), kx_per_col=kx_b, ky=ky_va, codes_trusted=True), dtype=np.float64)
            return metas_b, mi_tr_b, mi_va_b

        def _score_leg_block(lo, hi):
            """One block of legs, built per leg (the fused builder builds every leg in one pass) and scored."""
            return _score_codes(*_per_leg_matrices(cp, z_g, int(max_scale), tr_mask, va_mask, _WAVELET_MIN_HALF_ROWS, subset=all_legs[lo:hi]))

        fused = _fused_leg_matrices(cp, z_g, int(max_scale), _WAVELET_MIN_HALF_ROWS) if one_block and fused_switch_enabled(_FUSED_ENV) else None
        if fused is not None:
            pieces = [_score_codes(*fused)]
            fused = None
        else:
            from ._device_blocks import run_column_blocks  # runs the blocks in order, and halves a block that runs out of device memory

            pieces = run_column_blocks(cp, len(all_legs), block_legs, _score_leg_block)
        pieces = [pc for pc in pieces if pc is not None]
        if not pieces:
            return []
        metas = [m for pc in pieces for m in pc[0]]
        mi_tr = np.concatenate([pc[1] for pc in pieces])
        mi_va = np.concatenate([pc[2] for pc in pieces])
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "_wavelet_basis_fe_batched.device_path", logging.WARNING, "_select_wavelet_legs_batched_device: device batched-MI path failed, caller falls back to the host leg selection: %s", e)
        return None

    return _admitted_legs(metas, mi_tr, mi_va, max_legs, scale_sigma, _WAVELET_MIN_HELDOUT_MI)


def _admitted_legs(metas: list, mi_tr: np.ndarray, mi_va: np.ndarray, max_legs: int, scale_sigma: float, min_heldout_mi: float) -> list:
    """The ``(j, k)`` legs of one column whose held-out MI clears the noise floor (median + ``scale_sigma`` x 1.4826 x MAD of the column's legs, at least ``min_heldout_mi``), the top ``max_legs`` by train MI."""
    heldout = np.asarray(mi_va, dtype=np.float64)  # Intentional float64: held-out MI statistic output
    if heldout.size >= 4:
        med = float(np.median(heldout))
        mad = float(np.median(np.abs(heldout - med)))
        floor = med + scale_sigma * 1.4826 * mad
    else:
        floor = 0.0
    floor = max(floor, min_heldout_mi)
    cand = [(float(mi_tr[i]), float(mi_va[i]), metas[i][0], metas[i][1]) for i in range(len(metas))]
    admitted = [c for c in cand if c[1] >= floor]
    if not admitted:
        return []
    admitted.sort(key=lambda c: c[0], reverse=True)
    return [(int(c[2]), int(c[3])) for c in admitted[: int(max_legs)]]


def _leg_axes(cp, items: list, n: int, resident_operand) -> list:
    """``[(position, device axis in [0, 1]), ...]`` of the columns of ``items`` that can be scored."""
    axes = []
    for pos, (x, lo, span) in items:
        x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
        if x.size != n or span <= 1e-12 or fe_std_below(x):
            continue
        z_g = resident_operand(np.ascontiguousarray(x), "wavelet_x", dtype=cp.float64)  # Intentional float64: GPU operand upload; kernel contract is float64
        axes.append((pos, cp.clip((z_g - float(lo)) / float(span), 0.0, 1.0)))
    return axes


def _collect_leg_blocks(cp, indexed: list, n: int, max_scale: int, block_cols: int, pending: list, flush, resident_operand) -> bool:
    """Build the leg code matrices of the columns in groups (the support counts of a group are read once), queue them on ``pending`` and ``flush`` a full block; ``False`` when a column declines the fused route."""
    from ._wavelet_basis_fe import _WAVELET_MIN_HALF_ROWS
    from ._wavelet_legs_fused_gpu import leg_support_counts_many

    group_cols = max(1, min(64, block_cols))  # columns whose support counts are read together (the axes are 8 bytes a row each)
    for g0 in range(0, len(indexed), group_cols):
        axes = _leg_axes(cp, indexed[g0 : g0 + group_cols], n, resident_operand)
        counts = leg_support_counts_many(cp, [z for _p, z in axes], max_scale) if axes else []
        if counts is None:
            return False
        for (pos, z_g), host_counts in zip(axes, counts):
            fused = _fused_leg_matrices(cp, z_g, max_scale, _WAVELET_MIN_HALF_ROWS, counts_host=host_counts)
            if fused is None:
                return False
            metas, tr_mat, va_mat = fused
            if not metas:
                continue
            pending.append((pos, metas, tr_mat, va_mat))
            if len(pending) >= block_cols:
                flush()
        del axes
    return True


def select_wavelet_legs_columns_device(xs: list, y: np.ndarray, los: list, spans: list, *, max_scale: int, max_legs: int, scale_sigma: float) -> "list | None":
    """:func:`_select_wavelet_legs_batched_device` for many columns of one frame: the admitted ``(j, k)`` legs of each column, or ``None`` when the batch does not apply (the device-born
    route is off, the fused leg builder is off or declines a column, or the device fails); the caller then selects column by column.

    Each column's leg codes are built on the device as in the per-column route; the codes of a block of columns are laid side by side and scored by ONE train and ONE held-out MI call
    for the block instead of two calls per column (200 MI calls for 100 columns), and the target is split and binned once. A leg's MI depends on its own code column only, so the
    values, and the admitted legs, are the per-column ones. A block holds at most ``_DEVICE_LEG_BLOCK_BYTES`` of int64 codes."""
    try:
        import cupy as cp

        from ._gpu_strict_fe import fe_gpu_device_born_wavelet_enabled

        if not fe_gpu_device_born_wavelet_enabled() or not fused_switch_enabled(_FUSED_ENV):
            return None
    except ImportError as e:  # no cupy on this host: the per-column host selection is the only route
        logger.debug("batched wavelet-leg selection unavailable: %s", e)
        return None
    from ._wavelet_basis_fe import _WAVELET_MIN_HELDOUT_MI, _WAVELET_MIN_ROWS, _bin_y_codes

    y = np.asarray(y).ravel()
    n = int(y.size)
    out: list = [[] for _ in xs]
    idx = np.arange(n)
    va_mask = (idx % 3) == 0
    tr_mask = ~va_mask
    if n < _WAVELET_MIN_ROWS or int(tr_mask.sum()) < 64 or int(va_mask.sum()) < 32:
        return out
    n_legs_max = 2 ** (int(max_scale) + 1) - 1
    if n_legs_max * 8 * n > _DEVICE_LEG_BLOCK_BYTES:
        return None  # one column's legs do not fit a block: the per-column route builds them leg by leg
    try:
        from ._fe_batched_mi import binned_mi_from_codes_gpu
        from ._fe_resident_operands import resident_operand

        yb_tr = np.asarray(_bin_y_codes(y[tr_mask]))
        yb_va = np.asarray(_bin_y_codes(y[va_mask]))
        ky_tr, ky_va = int(yb_tr.max()) + 1, int(yb_va.max()) + 1
        # a block is held twice while it is scored (the per-column code matrices and their side-by-side copy), inside the smaller of the block budget and a third of the room
        # this stage's device pool has left (the stage slots cap the pool: 456 MB in a three-lane fit of 100000 x 100)
        from ._device_sort_safe import device_room

        block_cols = max(1, min(_DEVICE_LEG_BLOCK_BYTES, device_room(cp) // 3) // (2 * n_legs_max * 8 * n))
        pending: list = []  # (column position, metas, train codes, held-out codes) of the block being filled

        def flush() -> None:
            """Score the pending block with one MI call per split and admit each column's legs."""
            if not pending:
                return
            widths = [len(p[1]) for p in pending]
            tr_all = pending[0][2] if len(pending) == 1 else cp.ascontiguousarray(cp.concatenate([p[2] for p in pending], axis=1))
            va_all = pending[0][3] if len(pending) == 1 else cp.ascontiguousarray(cp.concatenate([p[3] for p in pending], axis=1))
            kx = [3] * int(sum(widths))
            # codes in range by construction (leg + 1 in {0, 1, 2}; labels from ``_bin_y_codes``), as in the per-column route
            mi_tr = np.asarray(binned_mi_from_codes_gpu(tr_all, yb_tr, kx_per_col=kx, ky=ky_tr, codes_trusted=True), dtype=np.float64)  # Intentional float64: MI statistic output
            mi_va = np.asarray(binned_mi_from_codes_gpu(va_all, yb_va, kx_per_col=kx, ky=ky_va, codes_trusted=True), dtype=np.float64)  # Intentional float64: MI statistic output
            off = 0
            for (pos, metas, _tr, _va), w in zip(pending, widths):
                out[pos] = _admitted_legs(metas, mi_tr[off : off + w], mi_va[off : off + w], max_legs, scale_sigma, _WAVELET_MIN_HELDOUT_MI)
                off += w
            pending.clear()

        if not _collect_leg_blocks(cp, list(enumerate(zip(xs, los, spans))), n, int(max_scale), block_cols, pending, flush, resident_operand):
            return None
        flush()
    except Exception as e:
        log_throttle(logger, "wavelet_legs_columns.failed", logging.WARNING, "batched wavelet-leg selection failed (%s: %s); the columns are selected one by one", type(e).__name__, e)
        return None
    return out


_LEG_BLOCK_BYTES = 256 << 20  # bytes of int64 leg codes stacked at once per split (the stacked legs were unbounded before)
_DEVICE_LEG_BLOCK_BYTES = 256 << 20  # the device-born route's budget of int64 leg codes on the card, both splits together


def select_wavelet_legs_batched(x: np.ndarray, y: np.ndarray, lo: float, span: float, *, max_scale: int, max_legs: int, scale_sigma: float) -> list:
    """BATCHED born-on-device twin of ``_wavelet_basis_fe._select_wavelet_legs``: returns the SAME admitted
    ``(j, k)`` legs, but scores every candidate leg's train + held-out MI in TWO batched device workloads
    (one per split) instead of ~2 per-leg ``_binned_mi`` calls. Selection-equivalent (plug-in MI is
    partition-based). Reuses the primary module's leg builder + gate constants read-only (no mutation)."""
    # DEVICE-BORN route: under STRICT-residency the host-stacked tr_mat / va_mat code matrices are
    # the ~180 MB host->device upload at _fe_batched_mi.py:394 (cp.asarray of the host code stack). Build the
    # dyadic-Haar leg code matrices ON the device from the single resident z column and pass the RESIDENT cupy
    # code matrices to binned_mi_from_codes_gpu (isinstance cp.ndarray -> no upload). Selection-equivalent (the
    # leg is a deterministic interval indicator, _dense_leg_codes is leg+1 cardinality 3, MI is partition-based);
    # the held-out MI gate is NOT an uplift-ratio so no baseline-mismatch flip. ``None`` (no cupy / non-strict /
    # any GPU failure) -> exact host body below.
    try:
        from ._gpu_strict_fe import fe_gpu_device_born_wavelet_enabled
        if fe_gpu_device_born_wavelet_enabled():
            _dev = _select_wavelet_legs_batched_device(
                x, y, lo, span, max_scale=max_scale, max_legs=max_legs, scale_sigma=scale_sigma,
            )
            if _dev is not None:
                return list(_dev)
    except Exception as e:  # nosec B110 - best-effort path
        log_throttle(logger, "_wavelet_basis_fe_batched.resident", logging.WARNING, "resident wavelet-leg computation failed, falling back to the host path: %s", e)

    from ._wavelet_basis_fe import (
        _WAVELET_MIN_HALF_ROWS,
        _WAVELET_MIN_HELDOUT_MI,
        _WAVELET_MIN_ROWS,
        _bin_y_codes,
        _dyadic_haar_leg,
    )

    x = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    y = np.asarray(y).ravel()
    n = x.size
    if n != y.size or n < _WAVELET_MIN_ROWS:
        return []
    if span <= 1e-12 or float(np.std(x)) < 1e-12:
        return []
    z = np.clip((x - lo) / span, 0.0, 1.0)
    idx = np.arange(n)
    va = (idx % 3) == 0
    tr = ~va
    if int(tr.sum()) < 64 or int(va.sum()) < 32:
        return []
    yb_tr = _bin_y_codes(y[tr])
    yb_va = _bin_y_codes(y[va])

    metas: list[tuple] = []  # (j, k)
    tr_cols: list[np.ndarray] = []
    va_cols: list[np.ndarray] = []
    tr_kx: list[int] = []
    va_kx: list[int] = []
    for j in range(int(max_scale) + 1):
        for k in range(2**j):
            leg = _dyadic_haar_leg(z, j, k)
            if int(np.count_nonzero(leg > 0)) < _WAVELET_MIN_HALF_ROWS or int(np.count_nonzero(leg < 0)) < _WAVELET_MIN_HALF_ROWS:
                continue
            c_tr, k_tr = _dense_leg_codes(leg[tr])
            c_va, k_va = _dense_leg_codes(leg[va])
            metas.append((int(j), int(k)))
            tr_cols.append(c_tr)
            va_cols.append(c_va)
            tr_kx.append(k_tr)
            va_kx.append(k_va)
    if not metas:
        return []

    ky_tr = int(np.asarray(yb_tr).max()) + 1
    ky_va = int(np.asarray(yb_va).max()) + 1
    # Fused one-launch MI-from-codes (launch-reduction): replaces the cupy bincount+entropy chain per
    # call with a single RawKernel launch; selection-equivalent (same plug-in MI). Falls back internally
    # to ``batched_binned_mi_gpu`` if the shared-mem histogram tile would not fit.
    from ._fe_batched_mi import binned_mi_from_codes_gpu
    # The legs are stacked and scored in blocks: a leg's MI depends on that leg alone, so the blocks give the same
    # values as one stack, but the code matrices of all legs together (n x legs x 8 bytes per split) are not held at once.
    rows = max(len(yb_tr), len(yb_va), 1)
    block_legs = max(1, _LEG_BLOCK_BYTES // (8 * rows))

    def _score_leg_block(lo, hi):
        """``(train MI, held-out MI)`` of the legs ``lo`` to ``hi``, each split stacked into one code matrix."""
        tr_mat = np.stack(tr_cols[lo:hi], axis=1)  # (n_tr, block)
        va_mat = np.stack(va_cols[lo:hi], axis=1)  # (n_va, block)
        return (
            np.asarray(binned_mi_from_codes_gpu(tr_mat, np.asarray(yb_tr), kx_per_col=tr_kx[lo:hi], ky=ky_tr), dtype=np.float64),  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
            np.asarray(binned_mi_from_codes_gpu(va_mat, np.asarray(yb_va), kx_per_col=va_kx[lo:hi], ky=ky_va), dtype=np.float64),
        )

    import cupy as cp

    from ._device_blocks import run_column_blocks  # runs the blocks in order, and halves a block that runs out of device memory

    pieces = run_column_blocks(cp, len(metas), block_legs, _score_leg_block)
    mi_tr = np.concatenate([pc[0] for pc in pieces])
    mi_va = np.concatenate([pc[1] for pc in pieces])

    heldout = np.asarray(mi_va, dtype=np.float64)  # Intentional float64: held-out MI statistic output
    if heldout.size >= 4:
        med = float(np.median(heldout))
        mad = float(np.median(np.abs(heldout - med)))
        floor = med + scale_sigma * 1.4826 * mad
    else:
        floor = 0.0
    floor = max(floor, _WAVELET_MIN_HELDOUT_MI)
    cand = [(float(mi_tr[i]), float(mi_va[i]), metas[i][0], metas[i][1]) for i in range(len(metas))]
    admitted = [c for c in cand if c[1] >= floor]
    if not admitted:
        return []
    admitted.sort(key=lambda c: c[0], reverse=True)
    return [(int(c[2]), int(c[3])) for c in admitted[: int(max_legs)]]
