"""Per-column scorer AUTO-SELECTION for hybrid orth-poly FE.

Runs all dependence scorers (plug-in / KSG / copula / dCor / HSIC) on every engineered column under a small bootstrap budget and picks the per-column scorer
with the highest lower confidence bound (``mean - 1.96 * std``), using its score for cross-column ranking + selection. The per-column dispatch matches each
engineered column to its best estimator without requiring the user to specify which family of signal they expect.

The ensemble-of-scorers rank-fusion path lives in the parent module ``_orthogonal_scorer_auto_fe`` and reuses the ``_score_*`` scorers here.
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name, split_engineered_name

import functools
import logging
from collections.abc import Sequence
from typing import Any, Callable, Optional

import numpy as np
from mlframe._finite import all_finite

from mlframe._numba_parallel_guard import parallel_kernel_entry
from ._fe_usability_signal import _crit_np_dtype

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from ._orthogonal_univariate_fe import generate_univariate_basis_features
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from ._oom_retry import oom_resilient, reraise_oom
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "SCORER_NAMES",
    "select_best_scorer_per_column",
    "score_features_by_auto_scorer_uplift",
    "hybrid_orth_mi_auto_scorer_fe",
    "hybrid_orth_mi_auto_scorer_fe_with_recipes",
]

# Canonical scorer identifiers used in the auto-selection table. HSIC joined the pool as kernel-based dependence with the same iff-independence guarantee dCor
# offers but at a bandwidth-tuned length scale - complementary to dCor on sharp local non-linearities and high-frequency oscillation. Adding HSIC is
# back-compat: callers that pinned the legacy 4-tuple via ``fe_hybrid_orth_ensemble_scorers`` keep the old behaviour; the auto pool picks HSIC when its bootstrap
# LCB dominates the other four.
SCORER_NAMES = ("plug_in", "ksg", "copula", "dcor", "hsic", "xi", "tail_dep")

def _score_plug_in(x: np.ndarray, y: np.ndarray, *, nbins: int = 10) -> float:
    """Plug-in quantile-binned MI(x; y) - the Layer 21 scorer.

    Routes through ``_mi_classif_batch`` on a single column. Returns 0.0 on degenerate inputs (constant column / empty y); this is the same convention the Layer 21
    batch path uses.
    """
    from ._orthogonal_univariate_fe import _mi_classif_batch

    arr = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    if arr.size < 2:
        return 0.0
    if not np.isfinite(arr).any():
        return 0.0
    y_arr = np.asarray(y).ravel()
    if not np.issubdtype(y_arr.dtype, np.integer):
        # Was a bare `y_arr.astype(np.int64)` - TRUNCATES, does not densify - the exact B-18 bug class, reintroduced because this function was carved into this sibling
        # file BEFORE the later fix pass for that class, which patched the parent module but never followed the split here. A fractional low-cardinality y (e.g. [0.1,
        # 0.2, ...]) perfectly separated by x truncates to all-0.0 -> MI=0.0 instead of the correct densified MI. _mi_classif_batch's sklearn fallback handles float y via
        # class binning; the numba dispatch needs int64 y. Densify via np.unique(return_inverse=True) if all unique values fit (small-cardinality classif target),
        # matching every sibling scorer file's _coerce_y_int64 convention.
        uniq = np.unique(y_arr[np.isfinite(y_arr)] if y_arr.dtype.kind in "fc" else y_arr)
        if uniq.size <= 32:
            _, y_arr = np.unique(y_arr, return_inverse=True)
            y_arr = y_arr.astype(np.int64)
    out = _mi_classif_batch(
        arr.reshape(-1, 1), y_arr, nbins=int(nbins),
    )
    return float(out[0])

def _score_ksg(x: np.ndarray, y: np.ndarray, *, n_neighbors: int = 3, random_state: int = 0) -> float:
    """KSG / k-NN MI(x; y) - Layer 65's Kraskov estimator.

    Delegates to the ``_ksg_mi_batch`` helper in the Layer 65 module so the discrete-vs-continuous y routing stays consistent.
    """
    from ._orthogonal_ksg_mi_fe import _ksg_mi_batch

    arr = np.asarray(x, dtype=_crit_np_dtype()).ravel()
    if arr.size < 2:
        return 0.0
    out = _ksg_mi_batch(
        arr.reshape(-1, 1), np.asarray(y).ravel(),
        n_neighbors=int(n_neighbors), random_state=int(random_state),
    )
    return float(out[0])

def _score_copula(x: np.ndarray, y: np.ndarray, *, n_bins: int = 20) -> float:
    """Copula MI(rank(x); rank(y)) - Layer 66 rank-uniform MI."""
    from ._orthogonal_copula_mi_fe import copula_mi

    return float(copula_mi(
        np.asarray(x).ravel(), np.asarray(y).ravel(), n_bins=int(n_bins),
    ))

def _score_dcor(x: np.ndarray, y: np.ndarray, *, n_sample: int = 500, random_state: int = 0) -> float:
    """Szekely-Rizzo distance correlation - Layer 67's non-MI dependence."""
    from ._orthogonal_dcor_fe import distance_correlation

    return float(distance_correlation(
        np.asarray(x).ravel(), np.asarray(y).ravel(),
        n_sample=int(n_sample), random_state=int(random_state),
    ))

def _score_hsic(x: np.ndarray, y: np.ndarray, *, n_sample: int = 500, random_state: int = 0) -> float:
    """HSIC - Layer 71's kernel-based non-MI dependence (RBF, median heuristic)."""
    from ._orthogonal_hsic_fe import hsic

    return float(hsic(
        np.asarray(x).ravel(), np.asarray(y).ravel(),
        kernel="rbf", n_sample=int(n_sample),
        random_state=int(random_state),
    ))

def _score_xi(x: np.ndarray, y: np.ndarray, *, random_state: int = 0) -> float:
    """Chatterjee's Xi rank correlation - Layer 72's sort-then-walk dependence measure, distinct from every distance/kernel/binning scorer above (catches
    high-frequency oscillatory signal a fixed-scale scorer averages away)."""
    from ._orthogonal_xi_fe import xi_correlation

    return float(xi_correlation(
        np.asarray(x).ravel(), np.asarray(y).ravel(), random_state=int(random_state),
    ))

def _score_tail_dep(x: np.ndarray, y: np.ndarray, *, q: float = 0.95, n_perm: int = 50, random_state: int = 0) -> float:
    """Tail-dependence coefficient - Layer 73's co-exceedance-rate scorer, distinct from every scorer above (catches a column co-dependent with y ONLY in their joint
    extreme tail, diluted to a middling value by the full-distribution copula-MI average). Takes the max of the upper and lower tail-dependence coefficients since
    the extreme co-movement's sign is not known a priori."""
    from ._orthogonal_tail_dependence_fe import tail_dependence_score

    x_arr = np.asarray(x).ravel()
    y_arr = np.asarray(y).ravel()
    upper = tail_dependence_score(x_arr, y_arr, q=q, tail="upper", n_perm=n_perm, random_state=random_state)
    lower = tail_dependence_score(x_arr, y_arr, q=q, tail="lower", n_perm=n_perm, random_state=random_state)
    return float(max(upper, lower))

def _dispatch_scorer(name, x_vec, y_vec, seed, *, nbins, n_neighbors, copula_n_bins, dcor_n_sample):
    """Dispatch to the named dependence scorer (plug_in/ksg/copula/dcor/hsic/xi/tail_dep) with the caller's shared hyperparameters."""
    if name == "plug_in":
        return _score_plug_in(x_vec, y_vec, nbins=int(nbins))
    if name == "ksg":
        return _score_ksg(x_vec, y_vec, n_neighbors=int(n_neighbors), random_state=int(seed))
    if name == "copula":
        return _score_copula(x_vec, y_vec, n_bins=int(copula_n_bins))
    if name == "dcor":
        return _score_dcor(x_vec, y_vec, n_sample=int(dcor_n_sample), random_state=int(seed))
    if name == "hsic":
        return _score_hsic(x_vec, y_vec, n_sample=int(dcor_n_sample), random_state=int(seed))
    if name == "xi":
        return _score_xi(x_vec, y_vec, random_state=int(seed))
    if name == "tail_dep":
        return _score_tail_dep(x_vec, y_vec, random_state=int(seed))
    raise ValueError(f"unknown scorer name: {name!r}")

def _compute_lcb(values: np.ndarray) -> float:
    """LCB = mean - 1.96 * std (95 % lower confidence bound).

    Returns the mean alone when only one sample is available (std is undefined). Floored at 0.0 because every backing scorer is a non-negative dependence measure -
    a negative LCB only means the bootstrap variance dominates the mean, in which case 0 is the right "no detectable signal" reading.
    """
    arr = np.asarray(values, dtype=_crit_np_dtype()).ravel()
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return max(0.0, float(arr[0]))
    mean = float(np.mean(arr))
    # Use ddof=1 (sample std) so the LCB is unbiased for the bootstrap variance estimate, matching Layer 62's bootstrap-LCB convention.
    std = float(np.std(arr, ddof=1))
    return max(0.0, mean - 1.96 * std)

def _lcb_rows(values: np.ndarray) -> np.ndarray:
    """:func:`_compute_lcb` of every row of the ``(columns, n_boot)`` matrix ``values``, bit for bit (numpy reduces each contiguous row as it reduces a 1-D array, and ``max(0.0, v)`` is
    ``v if v > 0.0 else 0.0``, a NaN included): one pair of reductions for a whole table instead of two calls per (column, scorer)."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=_crit_np_dtype()))
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.zeros(arr.shape[0] if arr.ndim else 0)
    if arr.shape[1] == 1:
        lcb = arr[:, 0].astype(np.float64)  # Intentional float64: the scalar path compares a Python float
    else:
        lcb = arr.mean(axis=1).astype(np.float64) - 1.96 * arr.std(axis=1, ddof=1).astype(np.float64)  # Intentional float64: the scalar path subtracts Python floats
    out: np.ndarray = np.where(lcb > 0.0, lcb, 0.0)
    return out


def _bootstrap_subsample_indices(
    n: int, n_boot: int, random_state: int,
) -> list:
    """Build ``n_boot`` deterministic row-index sets for the bootstrap.

    Each set is a uniform random subsample WITHOUT replacement of size ``max(50, n // 2)`` - subsampling-without-replacement is the "m-out-of-n bootstrap" (Politis
    & Romano 1994) and is the standard choice for variance estimation when the underlying scorer is itself biased on small samples (KSG / dCor both are).

    Returns a list of length ``n_boot`` of 1-D ``np.ndarray[int64]`` row indices; deterministic given ``random_state`` so the LCB table replays bit-equal.
    """
    rng = np.random.default_rng(int(random_state))
    sub_n = max(50, n // 2)
    if sub_n >= n:
        # Tiny-fixture fallback: the bootstrap collapses to ``n_boot`` identical full-population draws - LCB equals the mean, which is still a valid (if conservative)
        # ordering criterion.
        return [np.arange(n, dtype=np.int64) for _ in range(int(n_boot))]
    out = []
    for _ in range(int(n_boot)):
        idx = rng.choice(n, size=sub_n, replace=False)
        idx.sort()
        out.append(idx.astype(np.int64))
    return out

_AUTO_SCORER_COLUMNS = [
    "engineered_col",
    "source_col",
    "best_scorer",
    "lcb",
    "baseline_lcb",
    "uplift",
    "lcb_per_scorer",
    "lcb_norm_per_scorer",
]


def bound_scorer_dispatch(*, nbins: Any, n_neighbors: Any, copula_n_bins: Any, dcor_n_sample: Any) -> Any:
    """``_dispatch_scorer`` with this call's shared hyperparameters bound; the result is called ``(name, x_vec, y_vec, seed)``."""
    return functools.partial(_dispatch_scorer, nbins=nbins, n_neighbors=n_neighbors, copula_n_bins=copula_n_bins, dcor_n_sample=dcor_n_sample)


def _bootstrap_lcb_per_scorer(x_full: np.ndarray, y_arr: np.ndarray, boot_idx: list, random_state: int, scorer_call: Callable, pre: "dict | None" = None) -> dict:
    """Bootstrap LCB of every scorer in ``SCORER_NAMES`` for one column: ``{scorer: lcb}``.

    ``pre`` maps a scorer name to this column's per-bootstrap values when those were computed for all columns together (:func:`_batched_bootstrap_values`).
    """
    per_scorer = {}
    pending = [s for s in SCORER_NAMES if not (pre is not None and s in pre)]
    # Intentional float64: bootstrap accumulator kept f64 (exact resample statistics)
    values = {s: np.empty(len(boot_idx), dtype=np.float64) for s in pending}
    for b, idx in enumerate(boot_idx):
        if not pending:
            break
        # the resample is gathered once per bootstrap draw and shared by the scorers, in the criterion dtype the batched path reads it in (a double column scored in double here and in
        # float32 there gave dCor values 2e-7 apart, enough to flip a tied multiclass selection between the two paths)
        xb, yb = np.asarray(x_full[idx], dtype=_crit_np_dtype()), y_arr[idx]
        for s in pending:
            values[s][b] = scorer_call(s, xb, yb, int(random_state) + b)
    for s in SCORER_NAMES:
        per_scorer[s] = _compute_lcb(values[s] if s in values else (pre or {})[s])
    return per_scorer


@oom_resilient
def _device_block(block: np.ndarray) -> "object | None":
    """The resample's columns as one ``(k, n)`` block on the device, built once for every scorer that takes a resident block (xi, copula MI, tail dependence), or ``None`` when none of them is routed to the device for this row count.

    The ``(n, k)`` block is uploaded in row chunks, each transposed on the device by the coalesced tiled kernel into its slice of the ``(k, n)`` block (``upload_to_cm``): transposing it on the host cost 14 ms at
    30000 rows and 134 ms at 100000 for each scorer that did it, and uploading it whole held two copies, which a 240 MB block at 1000 columns did not fit.
    """
    if block.dtype != np.float32 or not all_finite(block):
        return None
    if not _device_block_wanted(int(block.shape[0])):
        return None
    try:
        import cupy as cp

        from ._gpu_resident_select_kernels import upload_to_cm

        device_block: object = upload_to_cm(cp, block)
        return device_block
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "orth_auto_scorer.device_block", logging.WARNING, "resample upload failed (%s: %s); the scorers use the host", type(exc).__name__, exc)
        return None


def _device_block_wanted(n_rows: int) -> bool:
    """Whether a scorer that reads the resample as one resident ``(k, n)`` block (xi, copula MI, tail dependence, KSG) is routed to the device for ``n_rows`` rows."""
    from ._ksg_cd_gpu import use_device as ksg_on
    from ._orthogonal_copula_gpu import use_device as copula_on
    from ._orthogonal_xi_gpu import use_device as xi_on
    from ._tail_dependence_gpu import use_device as tail_on

    return bool(xi_on(n_rows) or copula_on(n_rows) or tail_on(n_rows) or ksg_on(n_rows))


@oom_resilient
def _gathered_device_block(columns: list, tags: "list | None", idx: np.ndarray) -> "object | None":
    """The ``(k, len(idx))`` block of the resample ``idx`` of ``columns`` cut on the device from the columns the frame store already holds (looked up by ``tags``; nothing is uploaded and nothing is stored), or ``None``
    when ``tags`` is missing, the store lacks a column or the device is not wanted: the caller then uploads the host block."""
    if tags is None or not columns or not _device_block_wanted(len(idx)):
        return None
    try:
        import cupy as cp

        from ._fe_frame_device_store import frame_columns

        dt = _crit_np_dtype()
        if np.dtype(dt) != np.float32:
            return None
        stored = frame_columns(columns, dt, tags, lookup_only=True)
        if stored is None:
            return None
        idx_d = cp.asarray(np.ascontiguousarray(idx, dtype=np.int64))
        out = cp.empty((len(stored), len(idx)), dtype=cp.float32)
        from ._device_blocks import gather_rows

        gather_rows(cp, stored, idx_d, out)
        gathered: object = out
        return gathered
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "orth_auto_scorer.gathered_block", logging.WARNING, "device cut of the resample failed (%s: %s); the host block is uploaded", type(exc).__name__, exc)
        return None


def _device_resample_slots(k: int, rows: int) -> Any:
    """A semaphore that lets as many resamples hold their device block at once as the calling pool's room carries (the block, its row-sorted copy and the scorers' temporaries: six blocks a resample); a null context when the device is not wanted."""
    import contextlib
    import threading

    if k <= 0 or rows <= 0 or not _device_block_wanted(rows):
        return contextlib.nullcontext()
    try:
        import cupy as cp

        from ._device_sort_safe import device_room

        return threading.Semaphore(max(1, int(device_room(cp)) // max(1, 6 * k * rows * 4)))
    except Exception as exc:
        logger.debug("device resample slots not bounded (%s: %s)", type(exc).__name__, exc)
        return contextlib.nullcontext()


def _upload_columns_once(columns: list) -> "object | None":
    """The ``(k, n)`` device matrix of whole ``columns`` (criterion float32), or ``None`` when the device is not wanted, the dtype is not float32 or the upload fails (the resamples are then gathered on the host)."""
    if not columns or not _device_block_wanted(len(columns[0])) or np.dtype(_crit_np_dtype()) != np.float32:
        return None
    try:
        import cupy as cp

        from ._device_budget import fits

        if not fits(cp, 3 * len(columns) * len(columns[0]) * 4):  # the upload stays beside the resample blocks (their number is bounded by the slots) and the scorer temporaries: a third of the room at most
            return None
        out = cp.empty((len(columns), len(columns[0])), dtype=cp.float32)
        step = max(1, (64 << 20) // max(1, len(columns[0]) * 4))  # columns a host staging block carries: one upload per block instead of one per column
        for j0 in range(0, len(columns), step):
            block = columns[j0 : j0 + step]
            stage = np.empty((len(block), len(columns[0])), dtype=np.float32)
            for j, c in enumerate(block):
                stage[j] = c
            out[j0 : j0 + len(block)] = cp.asarray(stage)
        uploaded: object = out
        return uploaded
    except Exception as exc:
        log_throttle(logger, "orth_auto_scorer.upload_once", logging.WARNING, "uploading the candidate columns failed (%s: %s); the resamples are gathered on the host", type(exc).__name__, exc)
        return None


@oom_resilient
def _cut_uploaded(uploaded: Any, idx: np.ndarray) -> "object | None":
    """The ``(k, len(idx))`` resample cut from the uploaded ``(k, n)`` columns on the device, or ``None`` on a fault."""
    try:
        import cupy as cp

        cut: object = cp.take(uploaded, cp.asarray(np.ascontiguousarray(idx, dtype=np.int64)), axis=1)
        return cut
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "orth_auto_scorer.cut_uploaded", logging.WARNING, "cutting the resample on the device failed (%s: %s); it is gathered on the host", type(exc).__name__, exc)
        return None


#: Device bytes of one transposed chunk of :func:`_host_block_of_device` (2 to 32 MB measured at 167 x 100000, 533 x 30000 and 1000 x 20000: 8 MB and up are within 2 ms of the best).
_READBACK_CHUNK_BYTES = 8 << 20


@oom_resilient
def _host_block_of_device(dev: Any) -> "np.ndarray | None":
    """The ``(n, k)`` C-order host copy of the ``(k, n)`` resident resample block; ``None`` on a fault.

    The block is read back in chunks of its sample axis, each transposed on the device into ``_READBACK_CHUNK_BYTES`` and copied into its contiguous rows of the host copy: no second device copy of the whole block
    beside the concurrent resamples, and no strided host write (row slices read as they are and transposed on the host took 56 ms at 167 x 100000 float32, these chunks 27 ms)."""
    try:
        import cupy as cp

        k, n = int(dev.shape[0]), int(dev.shape[1])
        host = np.empty((n, k), dtype=np.dtype(dev.dtype.name))
        step = max(1, _READBACK_CHUNK_BYTES // max(1, k * int(host.dtype.itemsize)))
        for r in range(0, n, step):
            cp.ascontiguousarray(dev[:, r : r + step].T).get(out=host[r : r + step])
        return host
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "orth_auto_scorer.host_block_of_device", logging.WARNING, "reading the resample block back failed (%s: %s); the host block is gathered", type(exc).__name__, exc)
        return None


@oom_resilient
def _plug_in_operand(block: np.ndarray, dev: "object | None") -> Any:
    """The matrix the plug-in MI of a resample reads: the ``(n, k)`` copy of the resident ``(k, n)`` block ``dev`` when the strict-resident MI takes this shape (the host block is not uploaded a second time), else the host ``block``."""
    if dev is None:
        return block
    try:
        import cupy as cp

        from ._fe_gpu_strict import fe_gpu_strict_enabled

        if not fe_gpu_strict_enabled(n=int(block.shape[0]), p=int(block.shape[1])):
            return block
        return cp.ascontiguousarray(dev.T)  # type: ignore[attr-defined]
    except Exception as exc:  # no device or a fault: the host block is scored as before
        reraise_oom(exc)
        log_throttle(logger, "orth_auto_scorer.plug_in_operand", logging.WARNING, "resident plug-in operand unavailable (%s: %s); the host block is scored", type(exc).__name__, exc)
        return block


_BOOTSTRAP_KERNELS_WARM = False  # set after the first batched bootstrap of the process has compiled the njit kernels
_BATCHED_BOOTSTRAP_SCORERS = ("plug_in", "ksg", "copula", "dcor", "hsic", "xi", "tail_dep")


def _batched_bootstrap_values(columns: list, y_arr: np.ndarray, boot_idx: list, random_state: int, hyper: dict, tags: "list | None" = None) -> "dict | None":
    """``{scorer: (len(columns), len(boot_idx)) values}`` of the column-separable scorers, one batched call per bootstrap resample.

    Each value equals the per-column scorer call on that column and resample: the batch kernels are the ones the per-column calls route to (plug-in, copula, xi, dCor, HSIC), and the KSG batch draws
    each column's noise from its own seed. All-finite columns are batched; ``None`` leaves everything to the per-column path. A continuous target is batched too, for the scorers whose batch kernels take
    float labels (copula, xi, dCor, HSIC, tail dependence) and, for a target with many distinct values, the continuous-target KSG; the plug-in scorer needs integer labels, so it is left out of the
    result and each column computes it on its own.
    """
    from ._hermite_fe_mi import column_mi_memo_disabled
    from ._orthogonal_copula_mi_fe import _copula_mi_batch
    from ._orthogonal_dcor_fe import _dcor_batch
    from ._orthogonal_hsic_fe import _hsic_batch
    from ._orthogonal_ksg_mi_fe import _is_discrete_target
    from ._orthogonal_univariate_fe import _mi_classif_batch
    from ._orthogonal_tail_dependence_fe import tail_dependence_columns
    from ._orthogonal_xi_fe import xi_correlation_batch
    from ._ksg_cd_fast import ksg_mi_discrete_target_columns
    from mlframe.utils.host_block_budget import host_block_budget

    if not columns:
        return None
    labels_are_integer = bool(np.issubdtype(np.asarray(y_arr).dtype, np.integer))
    dt = _crit_np_dtype()
    if not all(all_finite(c) for c in columns):
        return None
    ksg_ok = labels_are_integer and _is_discrete_target(y_arr)
    ksg_continuous = (not labels_are_integer) and not _is_discrete_target(y_arr)  # a float target with many values: the Kraskov kernel for a continuous target
    # Intentional float64: the scorer values are kept as double precision vectors (ranking ties)
    out = {s: np.empty((len(columns), len(boot_idx)), dtype=np.float64) for s in _BATCHED_BOOTSTRAP_SCORERS if (s != "ksg" or ksg_ok or ksg_continuous) and (s != "plug_in" or labels_are_integer)}
    uploaded = _upload_columns_once(columns) if tags is None else None  # columns the store does not hold (engineered ones): uploaded once, every resample is cut from them on the device

    device_slots = _device_resample_slots(len(columns), len(boot_idx[0]) if len(boot_idx) else 0)

    def one_resample(b: int) -> None:
        """All batched scorers of resample ``b`` for every column, written into column ``b`` of the result; the resamples that run together share the host block budget (``utils.host_block_budget``)."""
        # the block and the float64 working copies of the scorers (KSG, copula, xi, dCor, HSIC) are about four blocks; 8 workers at 3000 columns x 30000 rows held 8 x 1.4 GB at once
        est = len(columns) * len(boot_idx[b]) * int(np.dtype(dt).itemsize) * 4
        with host_block_budget().reserve(est), device_slots:
            _one_resample_body(b)

    def _one_resample_body(b: int) -> None:
        """The scorers of resample ``b`` (see ``one_resample``)."""
        idx = boot_idx[b]
        yb = y_arr[idx]
        seed = int(random_state) + b
        dev = _gathered_device_block(columns, tags, idx)
        if dev is None and uploaded is not None:
            dev = _cut_uploaded(uploaded, idx)
        block = _host_block_of_device(dev) if dev is not None else None
        if block is None:
            block = stack_columns([np.asarray(c[idx], dtype=dt) for c in columns])
            dev = _device_block(block) if dev is None else dev
        # Only the plug-in and KSG batches reach numba ``parallel=True`` kernels, which must be entered by one thread at a time (see ``mlframe._numba_parallel_guard``); the copula, xi, dCor and HSIC
        # batches are numpy / scipy / serial njit and overlap across the pool threads.
        if labels_are_integer:
            with parallel_kernel_entry(), column_mi_memo_disabled():
                # Intentional float64: MI batch scores kept as a double precision accumulator vector (ranking ties)
                out["plug_in"][:, b] = np.asarray(_mi_classif_batch(_plug_in_operand(block, dev), yb, nbins=int(hyper["nbins"])), dtype=np.float64)
        # The KSG batch is the longest of the guarded kernels (one thread at a time), so every resample reaches it first and the numpy / scipy scorers below overlap with the guarded queue of the other
        # resamples (it used to come last, after the unguarded work, and the queue started late).
        if ksg_ok:
            with parallel_kernel_entry():
                out["ksg"][:, b] = ksg_mi_discrete_target_columns(block, yb, n_neighbors=int(hyper["n_neighbors"]), random_state=seed, device_block=dev)
        elif ksg_continuous:
            from ._ksg_cc_fast import ksg_mi_continuous_target_columns

            with parallel_kernel_entry():
                out["ksg"][:, b] = ksg_mi_continuous_target_columns(block, yb, n_neighbors=int(hyper["n_neighbors"]), random_state=seed)
        # Intentional float64: copula MI batch scores kept as a double precision accumulator vector
        out["copula"][:, b] = np.asarray(_copula_mi_batch(block, yb, n_bins=int(hyper["copula_n_bins"]), device_block=dev), dtype=np.float64)
        out["xi"][:, b] = xi_correlation_batch(block, yb, random_state=seed, device_block=dev)
        # dCor and HSIC cut their row subsample from the resident block when they run on the device (no host gather, no upload of it)
        out["dcor"][:, b] = _dcor_batch(block, yb, n_sample=int(hyper["dcor_n_sample"]), random_state=seed, device_block=dev)
        out["hsic"][:, b] = _hsic_batch(block, yb, n_sample=int(hyper["dcor_n_sample"]), random_state=seed, device_block=dev)
        out["tail_dep"][:, b] = tail_dependence_columns(None if dev is not None else np.ascontiguousarray(block.T), yb, device_block=dev)  # the (k, n) block is built once on the device when any scorer uses it

    # The resamples are independent (own seed, own output column), so they run on the pool; the first runs on this thread so the njit kernels compile once.
    from ._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(hyper.get("n_jobs"), len(boot_idx))
    global _BOOTSTRAP_KERNELS_WARM
    first = 0 if _BOOTSTRAP_KERNELS_WARM else 1  # once the kernels are compiled in this process every resample goes to the pool (resample 0 no longer runs alone before it)
    if first:
        one_resample(0)
        _BOOTSTRAP_KERNELS_WARM = True
    if jobs > 1 and len(boot_idx) > first + 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(one_resample, range(first, len(boot_idx))))
    else:
        for b in range(first, len(boot_idx)):
            one_resample(b)
    return out


#: Host bytes of one column block of a resample (the ``(n, k)`` block of its columns in the criterion dtype); the batched scorers see at most this many columns at a time.
_BOOTSTRAP_BLOCK_BYTES = 64 * 1024 * 1024


def _batched_bootstrap_values_in_column_blocks(columns: list, y_arr: np.ndarray, boot_idx: list, random_state: int, hyper: dict, tags: "list | None" = None) -> "dict | None":
    """:func:`_batched_bootstrap_values` over column blocks sized by ``_BOOTSTRAP_BLOCK_BYTES``: the scorers are column-separable (each column's value depends on that column, the resample and its seed
    only), so the blocks laid side by side are the values of one call, and the host and the device never hold more than one block of each resample (a 1000-column frame of a million rows was a 4 GB block).
    """
    if not columns:
        return None
    itemsize = int(np.dtype(_crit_np_dtype()).itemsize)
    width = max(1, _BOOTSTRAP_BLOCK_BYTES // max(1, len(boot_idx[0]) * itemsize)) if len(boot_idx) else len(columns)
    if len(columns) <= width:
        return _batched_bootstrap_values(columns, y_arr, boot_idx, random_state, hyper, tags)
    parts = []
    for a in range(0, len(columns), width):
        part = _batched_bootstrap_values(columns[a : a + width], y_arr, boot_idx, random_state, hyper, None if tags is None else tags[a : a + width])
        if part is None:
            return None
        parts.append(part)
    return {s: np.concatenate([p[s] for p in parts], axis=0) for s in parts[0]}


def _guarded_bootstrap_lcb(x, y_arr: np.ndarray, boot_idx: list, random_state: int, scorer_call: Callable, pre: "dict | None"):
    """``_bootstrap_lcb_per_scorer`` for one column from a pool thread: its scorers reach numba ``parallel=True`` kernels, entered one thread at a time."""
    with parallel_kernel_entry():
        return _bootstrap_lcb_per_scorer(x, y_arr, boot_idx, random_state, scorer_call, pre)


def _bootstrap_lcb_tables(columns: list, y_arr: np.ndarray, boot_idx: list, random_state: int, scorer_call: Callable, n_jobs: "int | None", hyper: "dict | None" = None, tags: "list | None" = None) -> list:
    """``_bootstrap_lcb_per_scorer`` of every column vector in ``columns``, in order.

    The columns are independent and every bootstrap seed is ``random_state + b``, so the tables do not depend on the order or the thread they are computed on: they are
    bit-identical to the serial loop (3 of the 7 scorers release the GIL in numba kernels; 24 columns of 20000 rows, 2.4 s -> 1.5 s with 4 threads). The first column runs on this thread
    before the pool exists, so the njit kernels are compiled once, not by several threads at once (the macOS abort ``_adaptive_nbins`` documents); without compiled kernels the run stays serial.
    """
    import numba

    from ._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(n_jobs, len(columns))
    precomputed: list = [None] * len(columns)
    if hyper is not None:
        # The batched scorers need all-finite columns: the finite columns are batched together and only a column with a missing value takes the per-column path (a single NaN column used to send every column there).
        finite_idx = [i for i, c in enumerate(columns) if all_finite(c)]
        batched = _batched_bootstrap_values_in_column_blocks([columns[i] for i in finite_idx], y_arr, boot_idx, random_state, hyper, None if tags is None else [tags[i] for i in finite_idx]) if finite_idx else None
        if batched is not None:
            for pos, i in enumerate(finite_idx):
                precomputed[i] = {s: v[pos] for s, v in batched.items()}
            if all(s in batched for s in SCORER_NAMES):
                # every scorer of the batched columns is known: their tables are two row reductions per scorer, not a pool pass of seven scalar LCBs per column
                lcbs = {s: _lcb_rows(batched[s]) for s in SCORER_NAMES}
                tables: list = [None] * len(columns)
                for pos, i in enumerate(finite_idx):
                    tables[i] = {s: float(lcbs[s][pos]) for s in SCORER_NAMES}
                rest_idx = [i for i in range(len(columns)) if tables[i] is None]
                for i, t in zip(rest_idx, _bootstrap_lcb_tables([columns[i] for i in rest_idx], y_arr, boot_idx, random_state, scorer_call, n_jobs) if rest_idx else []):
                    tables[i] = t
                return tables
    if jobs <= 1 or len(columns) < 2 or numba.config.DISABLE_JIT:
        return [_bootstrap_lcb_per_scorer(x, y_arr, boot_idx, random_state, scorer_call, pre) for x, pre in zip(columns, precomputed)]
    from concurrent.futures import ThreadPoolExecutor

    first = _bootstrap_lcb_per_scorer(columns[0], y_arr, boot_idx, random_state, scorer_call, precomputed[0])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rest = list(pool.map(lambda xp: _guarded_bootstrap_lcb(xp[0], y_arr, boot_idx, random_state, scorer_call, xp[1]), zip(columns[1:], precomputed[1:])))
    return [first, *rest]


def _per_scorer_headroom_scales(source_lcb: dict, raw_cols: list) -> tuple:
    """Per-scorer ``(max, scale)`` dicts over the raw source columns' LCBs, used to normalise engineered LCBs."""
    # Per-scorer normalisation constant: each scorer is on a different natural scale (plug-in MI in nats, KSG MI in nats but with k-NN bias correction, copula MI in
    # nats on rank-uniform pairs, dCor on [0, 1]). Comparing raw LCBs across scorers systematically favours whichever scorer has the larger natural support (dCor's
    # [0, 1] dominates plug-in MI capped near H(Y)). We normalise each scorer's LCB by the MAX LCB it achieves on the raw_X source columns under the same bootstrap -
    # this is the per-scorer "headroom" against the strongest raw signal available, which is the right ratio to compare cross-scorer. Equivalent to asking "how close
    # did this scorer get to the strongest raw-signal LCB it could possibly hit" rather than "which scorer's natural support is largest".
    per_scorer_max = {}
    for s in SCORER_NAMES:
        max_s = max(
            (source_lcb[src].get(s, 0.0) for src in raw_cols),
            default=0.0,
        )
        per_scorer_max[s] = float(max(max_s, 1e-12))
    # Per-scorer self-referential scale for the headroom denominator below. Each scorer's natural magnitude differs by orders (HSIC's RKHS
    # statistic vs nat-scale MI), so the floor on the denominator MUST live on the scorer's OWN scale, never a global cross-scorer ceiling.
    # We take the larger of the scorer's raw-pool max and the median of its raw-pool LCBs; a scorer whose entire raw pool is its noise floor
    # then has a denominator that tracks that noise floor rather than a near-zero value that would inflate any engineered LCB into a win.
    per_scorer_scale = {}
    for s in SCORER_NAMES:
        raw_vals = [float(source_lcb[src].get(s, 0.0)) for src in raw_cols]
        med_s = float(np.median(raw_vals)) if raw_vals else 0.0
        per_scorer_scale[s] = float(max(per_scorer_max[s], med_s, 1e-12))
    return per_scorer_max, per_scorer_scale


def select_best_scorer_per_column(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_boot: int = 5,
    random_state: int = 0,
    nbins: int = 10,
    n_neighbors: int = 3,
    copula_n_bins: int = 20,
    dcor_n_sample: int = 500,
    n_jobs: "int | None" = None,
) -> pd.DataFrame:
    """Per-column AUTO-SELECTION of the best dependence scorer via bootstrap LCB.

    For each engineered column ``E``:

    * For each scorer ``s`` in ``{plug_in, ksg, copula, dcor}``:
        * Compute ``s(E_sub; y_sub)`` on each of ``n_boot`` subsamples;
        * LCB(s, E) = ``mean - 1.96 * std`` over the bootstrap.
    * Best scorer for ``E`` = ``argmax_s LCB(s, E)``.
    * Best LCB for ``E`` = the chosen scorer's LCB.
    * Uplift for ``E`` = ``LCB(E) / LCB(source(E))`` under the SAME best-scorer choice (so the uplift is comparable across scorers - see Layer 62 for the
      bootstrap-LCB justification).

    Parameters
    ----------
    raw_X : DataFrame
        Original source columns (used to compute the per-source baseline under each scorer). Positionally aligned with ``y``.
    engineered_X : DataFrame
        Output of :func:`generate_univariate_basis_features`. Column names must carry the ``"{source}__{basis_code}{degree}"`` suffix so the baseline can be looked up
        by source.
    y : array-like (n,)
        Target. Discrete or continuous - each scorer handles its own routing.
    n_boot : int
        Number of bootstrap (m-out-of-n) subsamples per scorer per column. Five is the recommended floor: smaller and the variance estimate is too noisy for the LCB to
        discriminate scorers; larger and the cost climbs ~linearly without proportionate accuracy gain at typical SNR.
    random_state : int
        Deterministic bootstrap seed.

    Returns
    -------
    DataFrame with one row per engineered column and columns ``[engineered_col, source_col, best_scorer, lcb, baseline_lcb, uplift, lcb_per_scorer]``.
    ``lcb_per_scorer`` is a dict mapping each scorer name to its LCB on the engineered column (useful for diagnostics
    + downstream cross-scorer audit).
    """
    if len(raw_X) != len(engineered_X):
        raise ValueError(
            f"select_best_scorer_per_column: raw_X has {len(raw_X)} rows " f"but engineered_X has {len(engineered_X)}; positional row " f"alignment required."
        )
    y_arr = np.asarray(y).ravel()
    if len(raw_X) != len(y_arr):
        raise ValueError(f"select_best_scorer_per_column: raw_X has {len(raw_X)} rows " f"but y has {len(y_arr)}; positional row alignment required.")
    if engineered_X.empty:
        return pd.DataFrame(columns=_AUTO_SCORER_COLUMNS)
    # bench-attempt-rejected: skipping scorers for a column that one scorer already decides. The winner is the argmax over ALL scorers of the headroom over each scorer's own raw maximum,
    # so every scorer's value enters every column's choice; a partial skip changes the selected scorer and the uplift (the per-resample cost is spread evenly, 0.3-0.5 s per scorer at 100k).
    n = len(raw_X)
    boot_idx = _bootstrap_subsample_indices(
        n, int(n_boot), int(random_state),
    )

    raw_cols = list(raw_X.columns)
    eng_cols = list(engineered_X.columns)

    _scorer_call = bound_scorer_dispatch(nbins=nbins, n_neighbors=n_neighbors, copula_n_bins=copula_n_bins, dcor_n_sample=dcor_n_sample)

    _batch_hyper = {"nbins": nbins, "n_neighbors": n_neighbors, "copula_n_bins": copula_n_bins, "dcor_n_sample": dcor_n_sample, "n_jobs": n_jobs}
    # Per-source baseline: { source_col: { scorer: lcb } }. Computed ONCE per source - many engineered columns share the same source.
    from ._fe_frame_device_store import frame_tags

    source_tables = _bootstrap_lcb_tables([raw_X[src].to_numpy(dtype=_crit_np_dtype()) for src in raw_cols], y_arr, boot_idx, random_state, _scorer_call, n_jobs, _batch_hyper, frame_tags(raw_X, raw_cols))  # the frame store holds the raw columns of the fit: a resample is cut from them on the device
    source_lcb = dict(zip(raw_cols, source_tables))

    per_scorer_max, per_scorer_scale = _per_scorer_headroom_scales(source_lcb, raw_cols)

    eng_tables = _bootstrap_lcb_tables([engineered_X[eng_name].to_numpy(dtype=_crit_np_dtype()) for eng_name in eng_cols], y_arr, boot_idx, random_state, _scorer_call, n_jobs, _batch_hyper)
    rows = []
    for eng_name, per_scorer in zip(eng_cols, eng_tables):
        src = source_of_engineered_name(eng_name)
        # Normalised score = per-scorer HEADROOM over its own raw baseline, on its own scale: ``(engineered_lcb - raw_max) / scale``. This is
        # dimensionless and self-calibrating, so the winner is the scorer that demonstrates the most REAL additional signal beyond the strongest
        # raw signal IT could detect - not the scorer with the largest natural scale, nor a scorer whose tiny raw ceiling would let any engineered
        # value inflate into a degenerate ratio. A scorer whose engineered LCB merely matches its own noise floor scores ~0 and cannot win a column;
        # a scorer that genuinely lifts above its own raw baseline (HSIC on a non-monotone signal) scores high and can win where it is strongest.
        per_scorer_norm = {s: (per_scorer[s] - per_scorer_max[s]) / per_scorer_scale[s] for s in SCORER_NAMES}
        best_scorer = max(
            SCORER_NAMES, key=lambda s: per_scorer_norm[s],
        )
        best_lcb = float(per_scorer[best_scorer])
        baseline_lcb = float(source_lcb.get(src, {}).get(best_scorer, 0.0))
        uplift = relative_uplift(best_lcb, baseline_lcb)
        rows.append(
            {
                "engineered_col": eng_name,
                "source_col": src,
                "best_scorer": best_scorer,
                "lcb": best_lcb,
                "baseline_lcb": baseline_lcb,
                "uplift": uplift,
                "lcb_per_scorer": dict(per_scorer),
                "lcb_norm_per_scorer": dict(per_scorer_norm),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("uplift", ascending=False).reset_index(drop=True)
    return df

def score_features_by_auto_scorer_uplift(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_boot: int = 5,
    random_state: int = 0,
    nbins: int = 10,
    n_neighbors: int = 3,
    copula_n_bins: int = 20,
    dcor_n_sample: int = 500,
) -> pd.DataFrame:
    """Score engineered columns under the per-column best-scorer choice.

    Thin alias of :func:`select_best_scorer_per_column` that re-emits the table under the column names downstream gates expect: the LCB + uplift columns are renamed
    to ``engineered_mi`` / ``baseline_mi`` so Layer 21 / 65 / 66 / 67 reuse the same selection helpers. The values are dependence-measure LCBs (not MI in nats), but
    the ranking semantics are identical (higher = better).

    Returns
    -------
    DataFrame with columns ``[engineered_col, source_col, baseline_mi, engineered_mi, uplift, best_scorer, lcb_per_scorer]`` sorted by ``uplift`` descending.
    """
    raw_table = select_best_scorer_per_column(
        raw_X, engineered_X, y,
        n_boot=int(n_boot), random_state=int(random_state),
        nbins=int(nbins), n_neighbors=int(n_neighbors),
        copula_n_bins=int(copula_n_bins), dcor_n_sample=int(dcor_n_sample),
    )
    if raw_table.empty:
        return pd.DataFrame(
            columns=[
                "engineered_col",
                "source_col",
                "baseline_mi",
                "engineered_mi",
                "uplift",
                "best_scorer",
                "lcb_per_scorer",
                "lcb_norm_per_scorer",
            ]
        )
    out = raw_table.rename(
        columns={
            "lcb": "engineered_mi",
            "baseline_lcb": "baseline_mi",
        }
    )
    return out[
        [
            "engineered_col",
            "source_col",
            "baseline_mi",
            "engineered_mi",
            "uplift",
            "best_scorer",
            "lcb_per_scorer",
            "lcb_norm_per_scorer",
        ]
    ]


def _abs_mi_floor(raw_baselines: np.ndarray, eng_mis: np.ndarray, min_abs_mi_frac: float) -> float:
    """The absolute engineered-MI floor of rows on ONE scorer's scale: the largest of ``min_abs_mi_frac`` x the best raw baseline and the
    median + 3.5 MAD noise floors of the baselines and of the engineered values (each only with at least four rows)."""
    max_raw_baseline = float(raw_baselines.max()) if raw_baselines.size else 0.0
    legacy_floor = float(min_abs_mi_frac) * max(0.0, max_raw_baseline)
    noise_floor = 0.0
    if raw_baselines.size >= 4:
        med = float(np.median(raw_baselines))
        noise_floor = med + 3.5 * 1.4826 * float(np.median(np.abs(raw_baselines - med)))
    eng_noise_floor = 0.0
    if eng_mis.size >= 4:
        med_e = float(np.median(eng_mis))
        eng_noise_floor = med_e + 3.5 * 1.4826 * float(np.median(np.abs(eng_mis - med_e)))
    return max(legacy_floor, noise_floor, eng_noise_floor)


def hybrid_orth_mi_auto_scorer_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    n_boot: int = 5,
    random_state: int = 0,
    nbins: int = 10,
    n_neighbors: int = 3,
    copula_n_bins: int = 20,
    dcor_n_sample: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Auto-scorer variant of :func:`hybrid_orth_mi_fe`.

    Generates the orth-poly basis expansion, runs the per-column AUTO-scorer selection (bootstrap LCB across {plug-in, KSG, copula, dCor}), then applies the same
    two-gate selection as Layer 21 / 65 / 66 / 67:
    (1) uplift >= ``min_uplift``, (2) engineered_mi >=
    ``min_abs_mi_frac * max(raw_baseline_mi)`` plus the MAD-noise floor, then top-K by uplift.

    The auto-scorer win: heterogeneous frames (some smooth columns, some heavy-tailed, some non-monotone) get the RIGHT scorer per column without the user having to
    know which signal family lives where.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with the auto-scorer-ranked top-K winners.
        scores : the full ranking DataFrame (winners + rejects) carrying
                 the ``best_scorer`` column for downstream audit.
    """
    engineered = generate_univariate_basis_features(
        X, cols=cols, degrees=degrees, basis=basis, y=y,
    )
    if engineered.empty:
        return X, pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi", "engineered_mi",
            "uplift", "best_scorer", "lcb_per_scorer",
            "lcb_norm_per_scorer",
        ])
    raw_X = X[[
        c for c in (cols or X.columns)
        if c in X.columns and pd.api.types.is_numeric_dtype(X[c])
    ]]
    scores = score_features_by_auto_scorer_uplift(
        raw_X, engineered, y,
        n_boot=int(n_boot), random_state=int(random_state),
        nbins=int(nbins), n_neighbors=int(n_neighbors),
        copula_n_bins=int(copula_n_bins), dcor_n_sample=int(dcor_n_sample),
    )
    if scores.empty:
        return X, scores
    # Two-gate selection identical to Layers 65 / 66 / 67 for cross-layer parity. Every row is scored by ITS column's chosen scorer, and the scorers' scales differ
    # (KSG MI in nats, dCor in [0, 1], HSIC near 0.05), so the absolute floors are taken within each scorer's rows, the same-scale comparison a single-scorer layer
    # makes. One pooled floor over mixed scales rejected every candidate of a small pool (a dCor of 0.25 lifts the MAD floor over an HSIC of 0.04): a 3-column frame
    # with a squared signal emitted nothing under basis='auto', and under basis='hermite' lost the true x1__He2 to the floor its own x1__He3 dCor raised.
    abs_floor = pd.Series(0.0, index=scores.index)
    for rows in scores.groupby("best_scorer", dropna=False).groups.values():
        abs_floor.loc[rows] = _abs_mi_floor(scores.loc[rows, "baseline_mi"].to_numpy(), scores.loc[rows, "engineered_mi"].to_numpy(), float(min_abs_mi_frac))
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor.to_numpy())]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X
    return X_aug, scores

@fe_timed("orth_mi_auto_scorer")
def hybrid_orth_mi_auto_scorer_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    n_boot: int = 5,
    random_state: int = 0,
    nbins: int = 10,
    n_neighbors: int = 3,
    copula_n_bins: int = 20,
    dcor_n_sample: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_auto_scorer_fe` plus a list of ``orth_univariate`` recipes - one per appended column - so ``MRMR.transform`` can recompute each
    engineered column on test data without re-running the auto-scorer selection.

    Recipes are byte-identical to Layer 21 because the engineered VALUES are byte-identical - only the SCORING (and therefore the selection) differs.
    """
    from .engineered_recipes import build_orth_univariate_recipe
    from ._orthogonal_univariate_fe import _evaluate_basis_column

    X_aug, scores = hybrid_orth_mi_auto_scorer_fe(
        X, y,
        cols=cols, degrees=degrees, basis=basis,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        n_boot=int(n_boot), random_state=int(random_state),
        nbins=int(nbins), n_neighbors=int(n_neighbors),
        copula_n_bins=int(copula_n_bins), dcor_n_sample=int(dcor_n_sample),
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
                "orth_auto_scorer_fe_cannot_parse_basis_degree",
                logging.WARNING,
                "hybrid_orth_mi_auto_scorer_fe_with_recipes: cannot parse " "basis/degree from column name %r; skipping recipe build.",
                name,
            )
            continue
        # Freeze the fit-time basis-preprocess params (the B-17 fix, applied to the parent module's ensemble builder but never followed into this carved-out sibling) so
        # MRMR.transform() on a row-sliced/distribution-shifted test frame replays the fit-time z-score/min-max axis instead of silently refitting it.
        _pp = None
        try:
            _col_full = np.asarray(X[src].to_numpy(), dtype=np.float64)  # Intentional float64: the params the replay applies must be the ones the fit-time values used (float64 basis axis)
            _, _pp = _evaluate_basis_column(_col_full, chosen_basis, int(chosen_degree), return_params=True)
        except Exception as exc:
            log_throttle(logger, "orth_auto_scorer_fe.hot_loop_warning", logging.WARNING, "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r", exc)
            _pp = None
        recipes.append(build_orth_univariate_recipe(
            name=name, src_name=src,
            basis=chosen_basis, degree=chosen_degree,
            preprocess_params=_pp,
        ))
    return X_aug, scores, recipes
