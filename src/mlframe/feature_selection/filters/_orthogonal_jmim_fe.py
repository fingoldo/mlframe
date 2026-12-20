"""Layer 72: Joint Mutual Information Maximisation (JMIM) redundancy-aware ranking for hybrid orth-poly FE.

Why this layer
--------------

Layers 21 / 65 / 66 / 67 / 71 all rank each engineered column by its MARGINAL dependence with the target (plug-in MI, KSG MI, copula MI, dCor, HSIC). Marginal
ranking is the right answer in isolation, but it fails on REDUNDANT candidates: when two engineered columns carry the same signal, both have a high marginal
score, both make the top-K, and the second is pure duplication. JMIM (Bennasar 2015) replaces the marginal MI by the
WORST-CASE joint MI against the already-selected support::

    J_JMIM(X_k) = min over X_j in S of  I((X_k, X_j); Y)

Intuition: ``I((X_k, X_j); Y)`` is large iff ``X_k`` brings INFORMATION
TO ``Y`` that ``X_j`` does not already carry; the minimum over ``S`` picks the WEAKEST link - a candidate scores well only if it is informative jointly with
EVERY already-selected feature. The min construction is the key property that distinguishes JMIM from the related JMI / DISR criteria (Brown 2012 unifies these
as special cases of conditional likelihood maximisation): JMIM enforces non-redundancy column-by-column rather than only on average, so a redundant candidate
cannot hide behind one good interaction.

Bennasar (2015), Section 4: JMIM is the empirical winner on 22 of 22 benchmark datasets vs marginal MI / mRMR / JMI / DISR / CMIM / CIFE under naive Bayes / SVM
/ k-NN downstream classifiers. The min formulation gives JMIM the best worst-case behaviour when the incoming candidate pool is heavy with mutually-redundant
features - exactly the regime FE engineering creates (Hermite_2 / Legendre_2 / Chebyshev_2 of the same x are pairwise highly redundant).

Reference: Bennasar, M., Hua, Y., Setchi, R. (2015). "Feature selection
using Joint Mutual Information Maximisation." *Expert Systems with Applications* 42(22):8520-8532.

Reuses ``_jmim_scorer.jmim_score``
----------------------------------

This module is a thin orchestration layer on top of the existing ``_jmim_scorer.jmim_score`` njit helper (Bennasar's 3-D joint histogram implementation). The
scorer alone exposes a per-candidate scalar; this module wraps it with:

* per-source baseline lookup (``MI(x_source; y)`` so ``uplift`` is comparable across raw / engineered columns),
* the same two-gate selection rule Layer 21 / 65 / 66 / 67 / 71 use (relative ``uplift`` floor + absolute MAD-noise floor),
* the same ``orth_univariate`` recipe builder so ``MRMR.transform`` can replay each appended column without re-running the JMIM ranking.

Layer 72 vs Layer 60 (CMI-greedy)
---------------------------------

Layer 60 already ranks generic MI-greedy transforms by
``CMI(candidate; y | support_joint)``. Layer 72 differs in three ways:

* Scope: Layer 60 is a separate FE constructor (operates on generic unary / binary transforms); Layer 72 plugs into the SAME engineered-column pool the
  orth-poly hybrid stages (21 / 65 / 66 / 67 / 71) use, so the JMIM ranking is directly comparable to its sibling marginal scorers on the same candidates.
* Score: CMI ``I(X; Y | Z)`` and JMIM ``min_j I(X, X_j; Y)`` are NOT
  the same quantity. CMI asks "what extra info does X carry given
  Z?"; JMIM asks "what is the smallest joint info X contributes with
  ANY already-picked feature?". The min construction makes JMIM
  more pessimistic on heavily-redundant candidate sets.
* Aggregation: CMI conditions on the joint of all support columns (cartesian-renumbered into one composite class); JMIM evaluates a separate pairwise joint MI
  against each selected column and takes
  the MIN. JMIM stays O(n * |S|) in evaluation cost; CMI is O(n *
  prod |bins_j|) on the joint dimension (renumbered, but worst-case
  growing in n).

Recipe replay
-------------

Each emitted column is backed by an ``orth_univariate`` recipe - the SAME kind Layer 21 uses - because the engineered VALUES are bit-equal to Layer 21; only the
SCORING (and therefore the selection) changes.

NOT wired into ``MRMR.fit`` by default - opt-in via ``fe_hybrid_orth_jmim_enable=True``.
"""
from __future__ import annotations

from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name, split_engineered_name

import logging
from typing import Optional
from collections.abc import Sequence

from typing import Any

import numpy as np
from mlframe._finite import all_finite

from ._fast_host_ops import c_contiguous
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from ._jmim_scorer import jmim_score
from ._numba_utils import _joint_mi_3d_njit
from ._mi_greedy_cmi_fe import quantile_bin_columns
from ._orthogonal_shared import coerce_y_classif, quantile_bin_batched as _quantile_bin_batched
from ._orthogonal_univariate_fe import (
    generate_univariate_basis_features,
)
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._lazy_host_codes import length_of
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from ._oom_retry import oom_resilient, reraise_oom
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "jmim_score",
    "score_features_by_jmim",
    "hybrid_orth_mi_jmim_fe",
    "hybrid_orth_mi_jmim_fe_with_recipes",
]

def _batched_code_columns(arr: np.ndarray, nbins: int) -> list[np.ndarray]:
    """One code vector per column of the all-finite ``arr`` from the batched quantile (uint8 when ``nbins`` <= 255, else int64): the binner jmim and tc share."""
    codes = _quantile_bin_batched(arr, nbins=int(nbins), dtype=np.uint8 if int(nbins) <= 255 else np.int64)
    return [np.ascontiguousarray(codes[:, j]) for j in range(codes.shape[1])]


def _register_binned(arr: np.ndarray, df: pd.DataFrame, raw: "pd.DataFrame | None", names: list) -> None:
    """Record the host matrix ``arr`` of ``df`` with the frame store: as the frame's own columns, or as the basis cells of ``raw``."""
    from ._fe_cells_device import register_cells
    from ._fe_frame_device_store import register_matrix

    if raw is None:
        register_matrix(arr, df, names)
    else:
        register_cells(arr, raw, names)


def _bin_columns(
    df: pd.DataFrame, nbins: int, raw: "pd.DataFrame | None" = None,
) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Quantile-bin every column of ``df``; return (bins, nbins_per_col, names).

    Each bin array is dense (uint8 when every column has at most 255 levels, else int64) in ``[0, k_j - 1]`` where ``k_j = max(bins_j) + 1`` (the dense observed
    cardinality, which is what ``_jmim_scorer._joint_mi_3d_njit`` expects as ``K_x`` / ``K_z``). Constant columns collapse to a single bin (``k_j = 1``) - the JMIM
    scorer then yields zero on that pair, which is the right "no signal" reading.

    ``raw``: the frame whose columns ``df`` expands (``df`` is its engineered cells); ``None`` when ``df`` holds the frame's own columns. The matrix handed to the batched binner is recorded with the frame store under
    that key, so the device coder reads its columns from the store (or builds the cells there) instead of uploading them.

    Layer 86 fast path: routes to :func:`_bin_columns_batched` when the DataFrame has 2+ all-finite numeric columns (the common case for engineered candidate
    pools) - batched ``np.quantile`` over the stacked 2-D array amortises the ``np.linspace`` / quantile-edge work that dominated the per-column ``_quantile_bin``
    loop (60% of total score_features_by_jmim runtime at p_eng=100, n=1000).
    """
    names = list(df.columns)
    if not names:
        return [], [], []
    arr = df.to_numpy()
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    # Convert to the crit float dtype for the batched quantile; downstream casts to int64.
    try:
        arr64 = c_contiguous(arr, dtype=_crit_np_dtype())
    except (TypeError, ValueError):
        arr64 = None
    from ._orthogonal_univariate_fe._orth_scoring_memo import cached_quantile_codes, quantile_code_dtype

    if arr64 is not None and all_finite(arr64):
        _register_binned(arr64, df, raw, names)
        # Codes per column from the fit-scoped memo shared with tc's binner (the same batched quantile, same nbins, same code dtype).
        code_cols = cached_quantile_codes(arr64, nbins=int(nbins), method="quantile", compute=lambda a: _batched_code_columns(a, int(nbins)))
        ks = [(int(c.max()) + 1) if c.shape[0] else 1 for c in code_cols]
        ks = [max(1, k) for k in ks]
        # The columns are kept at the narrowest width that holds their codes (an eighth of int64 when every column has at most 255 levels, which the quantile bins always do): the consumers cast a column to
        # int64 or uint8 at the point of use (``_candidate_score``, ``_jmim_scores_device``), so the values they see are the same; the int64 copies of 100000 x 572 columns held 590 MB (PLAN-10).
        _narrow = np.uint8 if ks and max(ks) <= 255 else np.int64
        bins = [np.ascontiguousarray(c, dtype=_narrow) for c in code_cols]
        return bins, ks, names
    # Fallback: per-column path preserves the NaN / Inf handling of ``_quantile_bin`` for mixed-finite data.
    bins = []
    ks = []
    _fallback = np.asarray(df[names].to_numpy())
    try:
        _codes = cached_quantile_codes(
            np.ascontiguousarray(_fallback, dtype=_crit_np_dtype()), nbins=int(nbins), method="quantile", compute=lambda a: quantile_bin_columns(a, int(nbins), dtype=quantile_code_dtype(int(nbins)))
        )
    except (TypeError, ValueError):
        _codes = quantile_bin_columns(_fallback, nbins)
    for b in _codes:
        b = b.astype(np.int64)
        k = int(b.max()) + 1 if b.size else 1
        bins.append(b)
        ks.append(max(1, k))
    return bins, ks, names

@oom_resilient
def _jmim_scores_device(eng_bins, eng_ks, y_bin, K_y: int, sel_bins, sel_ks):
    """``(K,)`` JMIM scores on the device: for every reference ``z`` the plug-in ``I((x, z); y) = H(x, z) + H(y) - H(x, z, y)`` of all candidates from the
    batched per-column joint entropies, clipped at 0 like ``_joint_mi_3d_njit``, and the minimum over the references (the host loop's early exit at 0 is
    the minimum of the clipped values). Equal to the host up to summation order. Whether a call uses it is the kernel-tuning cache's answer (``_jmim_ktc.use_device_jmim``), asked by the caller. Alone it only ties the
    host (2026-11-03, 100k rows x 40 references x 150 candidates, warm: host 2.68 s, device 2.59 s), but in a full fit the host kernel competes with the other FE
    stages for the cores: warm all-families 100k x 100 fits, one process, pairs in opposite orders, 79.7 / 103.5 s with it against 91.2 / 102.6 s without. ``None`` when not used (off, no GPU, the plug-in MI dispatcher's choice is the host, or a fault).
    """
    if not len(sel_bins) or not len(eng_bins):
        return None
    try:
        from ._gpu_policy import cuda_available_for_run

        n = int(np.size(y_bin))
        if not cuda_available_for_run():
            return None
        import cupy as cp

        from ._fe_batched_mi import _rows_entropy_and_k
        from ._fe_batched_mi_cmi import _batched_joint_counts2, _batched_joint_entropy_and_k2

        def _joint_h(Xd, b, kx, kb):
            """Per-column joint entropy of the codes ``Xd`` with ``b`` (fused kernel or count + reduce)."""
            r = _batched_joint_entropy_and_k2(Xd, b, kx, kb, 1.0 / n)
            if r is None:
                r = _rows_entropy_and_k(_batched_joint_counts2(Xd, b, kx, kb), 1.0 / n)
            return cp.asarray(r[0], dtype=cp.float64)  # Intentional float64: entropy statistic

        k = len(eng_bins)
        kx = int(max(int(v) for v in eng_ks))
        yd = cp.asarray(np.ascontiguousarray(y_bin, dtype=np.int64))
        cy = np.bincount(np.asarray(y_bin, dtype=np.int64), minlength=int(K_y)).astype(np.float64)  # Intentional float64: entropy statistic
        py = cy[cy > 0] / n
        h_y = float(-np.sum(py * np.log(py)))
        out = cp.full(k, cp.inf)
        from ._device_blocks import upload_codes_widened
        from ._device_sort_safe import device_room
        block = max(1, min(k, (device_room(cp) // 8) // max(1, n * (1 if kx <= 255 else 8))))
        # the references go up once, with their joint code with y, in chunks that fit beside a block of candidates: a chunk of references stays on the device while every block of candidates passes it (the candidate
        # blocks are bytes, so one more upload of them per chunk costs far less than one upload of every reference per block)
        n_refs = len(sel_bins)
        per_chunk = max(1, min(n_refs, (int(device_room(cp)) // 4) // max(1, 2 * n * 8)))  # share-ok: the chunk (z and y-joint codes, 16 bytes a row a reference) stays resident while every candidate block runs its CMI against it, and those temporaries are not itemised; a quarter of the room leaves them the rest
        held_x = None  # the candidate codes when they form ONE block: they go up once, not once per chunk of references
        for r0 in range(0, n_refs, per_chunk):
            r1 = min(n_refs, r0 + per_chunk)
            z_block = upload_codes_widened(cp, sel_bins[r0:r1], cp.int64)  # one copy for the chunk of references, over the bus as bytes when the codes fit and widened here
            yz_block = yd[None, :] * cp.asarray(np.asarray(sel_ks[r0:r1], dtype=np.int64))[:, None] + z_block  # the joint codes with y of the whole chunk in two launches, not two per reference
            refs_dev = [(z_block[i], yz_block[i]) for i in range(r1 - r0)]
            del yz_block
            for b0 in range(0, k, block):
                b1 = min(k, b0 + block)
                if held_x is not None:
                    Xd = held_x
                else:
                    # bytes when the codes fit (the histogram kernels read an eighth of the traffic per reference); the columns go up as rows and are transposed on the card, not in a host copy
                    Xd = cp.ascontiguousarray(cp.asarray(np.stack(eng_bins[b0:b1]).astype(np.uint8 if kx <= 255 else np.int64, copy=False)).T)
                    if block >= k and n_refs > per_chunk:
                        held_x = Xd
                kz_chunk = [int(v) for v in sel_ks[r0:r1]]
                if _fold_applies(n, kx * int(K_y) * max(kz_chunk)):
                    _fold_chunk(cp, Xd, [yz for _z, yz in refs_dev], kz_chunk, kx, int(K_y), n, h_y, out[b0:b1])
                else:
                    for (zd, yz), kz in zip(refs_dev, kz_chunk):
                        h_xz = _joint_h(Xd, zd, kx, kz)
                        h_xzy = _joint_h(Xd, yz, kx, int(K_y) * kz)
                        out[b0:b1] = cp.minimum(out[b0:b1], cp.maximum(h_xz + h_y - h_xzy, 0.0))
                del Xd
            del refs_dev
        del held_x
        return np.asarray(cp.asnumpy(out), dtype=np.float64)  # Intentional float64: score statistic
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "_orthogonal_jmim_fe.except_230", logging.WARNING, "device JMIM not used (%s: %s); host loop", type(exc).__name__, exc)
        return None


def _fold_applies(n: int, cells: int) -> bool:
    """Whether the one-launch fold (count + :mod:`_jmim_fold_gpu`) serves joints of ``cells`` cells: not where the fused one-block-per-column entropy kernel is the measured faster route for
    the ``(x, z, y)`` joint (large joints; ``MLFRAME_FE_GPU_FUSE_CMI_ENTROPY`` forces that kernel on or off), and the per-reference path then runs it."""
    import os

    mode = os.environ.get("MLFRAME_FE_GPU_FUSE_CMI_ENTROPY", "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return False
    if mode in ("0", "false", "no", "off"):
        return True
    from ._fe_cmi_fused_backend import fused_entropy_backend

    return fused_entropy_backend(n, cells) != "fused"


def _fold_chunk(cp: Any, Xd: Any, yz_refs: list, kz_refs: "list[int]", kx: int, k_y: int, n: int, h_y: float, out: Any) -> None:
    """Fold the references ``yz_refs`` (their joint codes with y, ``y * kz + z``) into ``out`` (the candidates' running JMIM minimum) in place: each group of references that fits a quarter
    of the free device memory is counted into one zeroed buffer (one zero fill, one histogram launch per reference) and scored by one :func:`_jmim_fold_gpu.fold_refs` launch."""
    from ._device_sort_safe import device_room
    from ._fe_batched_mi_cmi import _batched_joint_counts2
    from ._jmim_fold_gpu import fold_refs

    columns = int(Xd.shape[1])
    stride = columns * kx * k_y * max(kz_refs)
    ref_block = max(1, min(len(yz_refs), (int(device_room(cp)) // 4) // max(1, stride * 4)))  # every reference unless the device is short of memory
    for g0 in range(0, len(yz_refs), ref_block):
        g1 = min(len(yz_refs), g0 + ref_block)
        counts = cp.zeros((g1 - g0, stride), dtype=cp.int32)
        for i in range(g0, g1):
            kb = k_y * kz_refs[i]
            _batched_joint_counts2(Xd, yz_refs[i], kx, kb, out=counts[i - g0, : columns * kx * kb])  # launch-ok: one histogram per reference into the group's buffer
        fold_refs(cp, counts, np.asarray(kz_refs[g0:g1]), kx, k_y, n, h_y, out)
        del counts


def _jmim_min_score(x_c: np.ndarray, K_x: int, y_bin_c: np.ndarray, K_y: int, sel_bins_c: list, sel_ks_arr: list, has_support: bool) -> float:
    """JMIM score of one binned candidate: the minimum joint MI ``I((x, z); y)`` over the support members (``I(x; y)`` when there is none)."""
    if not has_support:
        score = float(_joint_mi_3d_njit(
            x_c, np.zeros(x_c.size, dtype=np.int64), y_bin_c,
            K_x, 1, K_y,
        ))
    else:
        best = np.inf
        for k, z_c in enumerate(sel_bins_c):
            K_z = int(sel_ks_arr[k])
            mi = float(_joint_mi_3d_njit(
                x_c, z_c, y_bin_c, K_x, K_z, K_y,
            ))
            if mi < best:
                best = mi
            if best <= 0.0:
                # MI floors at zero in the njit kernel; once a zero is observed the min cannot drop further - early exit.
                best = 0.0
                break
        score = float(best) if best != np.inf else 0.0
    return score


def _jmim_scores_host(eng_bins, eng_ks, y_bin_c, K_y: int, sel_bins_c, sel_ks_arr, has_support: bool) -> list:
    """JMIM scores of the candidates on the host: the njit kernel releases the GIL, so the candidates run side by side on the edge-jobs threads."""
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    def _candidate_score(j: int) -> float:
        """JMIM score of engineered column ``j``."""
        return _jmim_min_score(np.ascontiguousarray(eng_bins[j], dtype=np.int64), int(eng_ks[j]), y_bin_c, K_y, sel_bins_c, sel_ks_arr, has_support)

    jobs = _resolve_edge_jobs(None, len(eng_bins))
    if jobs > 1 and len(eng_bins) > 3:
        _candidate_score(0)  # compiles the kernel on this thread before the workers start
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return list(pool.map(_candidate_score, range(len(eng_bins))))
    return [_candidate_score(j) for j in range(len(eng_bins))]


def _jmim_reference_bins(raw_X: pd.DataFrame, engineered_X: pd.DataFrame, current_support: Optional[pd.DataFrame], n_bins: int) -> tuple[list, list]:
    """Bin the JMIM reference set ``S`` (``current_support``, or ``raw_X`` when absent / misaligned); returns ``(bin_codes, cardinalities)``."""
    # Build the reference set ``S`` for the JMIM min. Default to raw_X when no explicit current_support is provided.
    use_support = current_support
    if use_support is None or not isinstance(use_support, pd.DataFrame) or use_support.shape[1] == 0:
        use_support = raw_X
    if len(use_support) != len(engineered_X):
        # Defensive: a misaligned support is treated as empty (falls back to the first-round case in jmim_score, which returns I(X_cand; y)).
        logger.warning(
            "score_features_by_jmim: current_support length %d does not " "match engineered_X length %d; falling back to raw_X as " "redundancy reference.",
            len(use_support),
            len(engineered_X),
        )
        use_support = raw_X
    sel_bins, sel_ks, _ = _bin_columns(use_support, nbins=int(n_bins))
    return sel_bins, sel_ks


def _jmim_check_aligned(raw_X: pd.DataFrame, engineered_X: pd.DataFrame, y: Any) -> None:
    """Raise unless ``raw_X``, ``engineered_X`` and ``y`` share their row count (:func:`score_features_by_jmim` aligns them by position)."""
    if len(raw_X) != len(engineered_X):
        raise ValueError(
            f"score_features_by_jmim: raw_X has {len(raw_X)} rows but " f"engineered_X has {len(engineered_X)}; positional row " f"alignment required."
        )
    if len(raw_X) != length_of(y):
        raise ValueError(f"score_features_by_jmim: raw_X has {len(raw_X)} rows but " f"y has {length_of(y)}; positional row alignment " f"required.")


def score_features_by_jmim(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    current_support: Optional[pd.DataFrame] = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """JMIM score for each engineered column (Bennasar 2015).

    For every engineered column ``X_k`` returns

        J_JMIM(X_k) = min over X_j in S of  I((X_k, X_j); Y)

    where ``S`` is the union of ``raw_X`` (the per-source MI baseline pool, also providing the redundancy reference) and any extra ``current_support`` the caller
    passes.

    Parameters
    ----------
    raw_X : DataFrame
        Original source columns. Used for two purposes: (1) the per-source baseline ``MI(source; y)`` so ``uplift`` is comparable across the engineered ranking, (2) by
        default the redundancy reference set ``S`` when ``current_support`` is None.
    engineered_X : DataFrame
        Output of :func:`generate_univariate_basis_features`. Column names must carry the ``"{source}__{basis_code}{degree}"`` suffix so the per-source baseline can be
        looked up.
    y : array-like (n,)
        Target. Must be discrete (binary or multiclass int codes); for continuous y bin via ``pd.qcut`` first.
    current_support : Optional[DataFrame]
        Extra reference columns added to ``S`` for the redundancy min. When None or empty, ``S`` defaults to ``raw_X`` (the natural choice when no MRMR support has been
        picked yet - ranking candidates against the raw inputs is the "first-round" JMIM).
    n_bins : int
        Equi-frequency bin count per column. Same default as the sibling layers (10).

    Returns
    -------
    DataFrame with columns ``[engineered_col, source_col, baseline_mi, engineered_mi, uplift]`` sorted by ``uplift`` descending. Column names use ``baseline_mi`` /
    ``engineered_mi`` for downstream consistency with Layers 21 / 65 / 66 / 67 / 71; the engineered VALUES are JMIM (not marginal MI) but the ranking semantics are
    identical (higher = better).
    """
    _jmim_check_aligned(raw_X, engineered_X, y)
    if engineered_X.empty:
        return pd.DataFrame(columns=["engineered_col", "source_col", "baseline_mi", "engineered_mi", "uplift"])

    # Per-source baseline marginal MI - used to populate the ``uplift`` column so the JMIM ranking is comparable across columns with very different source-marginal
    # magnitudes.
    y_int = coerce_y_classif(y)
    from ._orthogonal_univariate_fe._orth_scoring_memo import shared_raw_mi_baseline

    raw_mi_map = shared_raw_mi_baseline(list(raw_X.columns), raw_X.to_numpy(dtype=_crit_np_dtype()), y_int, nbins=int(n_bins))  # shared with tc / cmim in one fit

    sel_bins, sel_ks = _jmim_reference_bins(raw_X, engineered_X, current_support, n_bins)

    # y bin support: jmim_score expects integer-encoded y.
    _, y_bin = np.unique(y_int, return_inverse=True)
    y_bin = y_bin.astype(np.int64)
    K_y = int(y_bin.max()) + 1 if y_bin.size else 1
    K_y = max(1, K_y)

    eng_bins, eng_ks, eng_names = _bin_columns(
        engineered_X, nbins=int(n_bins), raw=raw_X,
    )

    # Layer 86 optimization: pre-coerce y_bin to int64 ONCE and re-use across all (cand, support) pairs. The reference ``jmim_score`` path calls
    # ``x.astype(np.int64)`` / ``y.astype(np.int64)`` / ``col_j.astype(np.int64)`` PER CALL, which forces ``p_eng *
    # (|S| + 2)`` redundant int64 copies of arrays that are already
    # int64. We hoist all coercions before the candidate loop and call the njit kernel ``_joint_mi_3d_njit`` directly so each per-pair call is a tight C-level
    # invocation with zero per-call boxing.
    y_bin_c = np.ascontiguousarray(y_bin, dtype=np.int64)
    sel_bins_c = [np.ascontiguousarray(b, dtype=np.int64) for b in sel_bins]
    sel_ks_arr = list(sel_ks)
    has_support = bool(sel_bins_c)

    from ._jmim_ktc import use_device_jmim

    _dev = None
    if has_support and use_device_jmim(int(y_bin_c.size), len(eng_bins)):
        _dev = _jmim_scores_device(eng_bins, eng_ks, y_bin_c, K_y, sel_bins_c, sel_ks_arr)
    scores = [float(v) for v in _dev] if _dev is not None else _jmim_scores_host(eng_bins, eng_ks, y_bin_c, K_y, sel_bins_c, sel_ks_arr, has_support)

    rows: list[dict] = []
    for j, eng_name in enumerate(eng_names):
        source = source_of_engineered_name(eng_name)
        baseline = float(raw_mi_map.get(source, 0.0))
        # Bennasar 2015 JMIM scores the candidate against EVERY support member - the min-construction is the redundancy filter. Critically, we include the candidate's own
        # raw source in the support pool (when present): an engineered ``He_2(x_dup_a)`` column whose source ``x_dup_a`` is a near-copy of an already-selected ``x1``
        # collapses ``I((He_2(x_dup_a), x_dup_a); Y)`` to roughly ``I(x_dup_a; Y)``, which the min then pins below ``I((He_2(x2), x1); Y)`` - the redundancy suppression
        # mechanism the paper describes.
        score = scores[j]
        uplift = relative_uplift(score, baseline)
        rows.append({
            "engineered_col": eng_name,
            "source_col": source,
            "baseline_mi": baseline,
            "engineered_mi": score,
            "uplift": uplift,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        # Sort by the RAW JMIM score (``engineered_mi``) rather than the uplift ratio. JMIM is a joint-MI score with the universal "higher = more new information given
        # any support member" semantics; the per-source baseline uplift Layer 21 reports is there for downstream gate calibration only - a near-zero baseline_mi on a
        # noise source would make uplift explode while the raw JMIM score is moderate, which is precisely the wrong ranking signal for Bennasar's criterion. The Bennasar
        # 2015 paper ranks by the JMIM value itself; we follow that convention here.
        df = df.sort_values(
            "engineered_mi", ascending=False,
        ).reset_index(drop=True)
    return df

def hybrid_orth_mi_jmim_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    current_support: Optional[pd.DataFrame] = None,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 0.95,
    min_abs_mi_frac: float = 0.05,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """JMIM variant of :func:`hybrid_orth_mi_fe`.

    Replaces the plug-in marginal MI estimator with the Bennasar 2015 Joint MI Maximisation criterion - each engineered column is scored by the WORST-CASE joint MI
    against the already-selected support (defaulting to ``raw_X`` when ``current_support`` is empty), and the two-gate selection (relative ``uplift`` + absolute
    MAD-noise floor) admits the top-K winners.

    Parameters
    ----------
    current_support : Optional[DataFrame]
        Reference set ``S`` for the JMIM redundancy min. When None, ``raw_X`` (i.e. the source columns of the engineered candidates) is used. Pass the live MRMR support
        DataFrame to enforce non-redundancy against the actually-picked features.
    cols : Optional[Sequence[str]]
        Source columns to expand. Defaults to every numeric column in ``X``.
    degrees / basis / top_k / min_uplift / min_abs_mi_frac : see
        :func:`hybrid_orth_mi_fe`.
    n_bins : int
        Equi-frequency bins per column (default 10, same as Layer 21).

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with the JMIM-ranked top-K winners appended.
        scores : the full ranking DataFrame (winners + rejects).
    """
    engineered = generate_univariate_basis_features(
        X, cols=cols, degrees=degrees, basis=basis, y=y,
    )
    empty_cols = [
        "engineered_col", "source_col",
        "baseline_mi", "engineered_mi", "uplift",
    ]
    if engineered.empty:
        return X, pd.DataFrame(columns=empty_cols)

    raw_X = X[[c for c in (cols or X.columns) if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]]
    scores = score_features_by_jmim(
        raw_X, engineered, y,
        current_support=current_support,
        n_bins=int(n_bins),
    )
    if scores.empty:
        return X, scores
    # JMIM-natural absolute floor. Layer 21 / 65 / 66 / 67 / 71 gate on the ``uplift = engineered_mi / baseline_mi`` ratio; that semantics is wrong for JMIM
    # because (a) a noise source with near-zero ``baseline_mi`` would post a huge uplift even though its raw JMIM score is small, and (b) JMIM scores are
    # MIN-constructed so they collapse below the marginal-MI baseline on redundant candidates - the uplift ratio would penalise the very candidates JMIM ranks
    # correctly. We gate exclusively on a fraction-of-best-JMIM-score floor, parameterised by ``min_abs_mi_frac`` (kept under the same ctor name for cross-layer
    # parity). The ``min_uplift`` param is consumed at the input but has no effect under JMIM semantics; it is preserved in the signature so callers can swap scorers
    # without rewriting their kwargs.
    eng_mis = scores["engineered_mi"].to_numpy()
    max_jmim = float(eng_mis.max()) if eng_mis.size else 0.0
    abs_floor = float(min_abs_mi_frac) * max(0.0, max_jmim)
    qualified = scores[scores["engineered_mi"] >= abs_floor]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores

@fe_timed("orth_mi_jmim")
def hybrid_orth_mi_jmim_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    current_support: Optional[pd.DataFrame] = None,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 0.95,
    min_abs_mi_frac: float = 0.05,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_jmim_fe` plus a list of ``orth_univariate`` recipes - one per appended column - so ``MRMR.transform`` can recompute each
    engineered column on test data without re-running the JMIM ranking.

    Recipes are byte-identical to Layer 21 because the engineered VALUES are byte-identical - only the SCORING (and therefore the selection) differs.
    """
    from .engineered_recipes import build_orth_univariate_recipe
    from ._orthogonal_univariate_fe import _evaluate_basis_column

    X_aug, scores = hybrid_orth_mi_jmim_fe(
        X, y,
        current_support=current_support,
        cols=cols, degrees=degrees, basis=basis,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        n_bins=int(n_bins),
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    recipes = []
    code_to_basis = CODE_TO_BASIS
    for name in appended:
        if "__" not in name:
            continue
        src, suffix = split_engineered_name(name)
        chosen_basis = None
        chosen_degree = None
        for code in BASIS_NAME_CODES:
            if suffix.startswith(code):
                rest = suffix[len(code) :]
                if rest.isdigit():
                    chosen_basis = code_to_basis[code]
                    chosen_degree = int(rest)
                    break
        if chosen_basis is None or chosen_degree is None:
            log_throttle(
                logger,
                "orth_jmim_fe_cannot_parse_basis_degree",
                logging.WARNING,
                "hybrid_orth_mi_jmim_fe_with_recipes: cannot parse " "basis/degree from column name %r; skipping recipe build.",
                name,
            )
            continue
        _pp = None
        try:
            _col_full = np.asarray(X[src].to_numpy(), dtype=np.float64)  # Intentional float64: the params the replay applies must be the ones the fit-time values used (float64 basis axis)
            _, _pp = _evaluate_basis_column(_col_full, chosen_basis, int(chosen_degree), return_params=True)
        except Exception as exc:
            # Was a bare except with zero logging, silently reverting this column to the pre-B-17 refit-at-replay behaviour on any exception (including a genuine programming
            # bug), with no diagnostic trace.
            log_throttle(logger, "orthogonal_jmim_fe.hot_loop_warning", logging.WARNING, "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r", exc)
            _pp = None
        recipes.append(build_orth_univariate_recipe(
            name=name, src_name=src,
            basis=chosen_basis, degree=chosen_degree,
            preprocess_params=_pp,
        ))
    return X_aug, scores, recipes
