"""Helpers carved out of ``_mi_greedy_cmi_fe_steps`` to keep that module under its size budget."""
from __future__ import annotations

import logging

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

try:
    from numba.core import types as _nb_types
    from numba.typed import Dict as _NbDict
    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - numba is a hard dep in practice
    _NUMBA_AVAILABLE = False
    _nb_types = None
    _NbDict = None


from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

# GPU quantile-bin crossover (synchronized micro-bench of _quantile_bin_gpu incl. code D2H, GTX 1050 Ti, nbins=10): a single host column round-tripped to the
# device for equi-frequency binning (H2D + cp.percentile sort + cp.searchsorted + code D2H) only beats the host introselect-partition np.quantile path well above
# the launch/transfer floor - n=20k CPU 0.92ms vs GPU 1.67ms; n=35k near-tie 1.53 vs 1.71ms; n=100k GPU 2.10 vs CPU 4.12ms = 2x; n=300k GPU 3.06 vs CPU 14.1ms =
# 4.6x. The gate is set at 50k (clear of the 35k near-tie) so every routed call is a decisive win; the small (3k/20k) gate-redundancy columns stay on the host,
# where the fixed ~1.7ms device round-trip overhead loses to numpy.
_GPU_QBIN_MIN_ROWS = 50_000


logger = logging.getLogger(__name__)


logger = logging.getLogger(__name__)


def _qbin_float_dtype():
    """Float dtype for the ``qbin_x`` candidate-column upload the device quantile binners do: the criterion dtype, the same one the host ``_quantile_bin`` narrows its column to.

    The two binners must see the same values. The host path casts to the criterion dtype before taking the quantile edges; a device path that uploaded double (the old default, selected by the
    separate ``MLFRAME_FE_VRAM_F32`` flag) placed its edges on different order statistics and moved a few rows of a tied column into the neighbouring bin. One dtype for both binners also keeps
    identical candidate content deduplicated in the resident-operand cache.
    """
    from ._fe_gpu_batch._devices import crit_float_dtype

    return crit_float_dtype()


def _sync_free_qbin_codes(cp, xd, nbins: int):
    """Equi-frequency bin codes for a resident 1-D column WITHOUT any device->host sync.

    Replaces the ``cp.unique(cp.percentile(...))`` edge-dedup (which syncs to size its output) + the ``int(edges.size) <= 2`` degenerate check (a second sync) with
    a branchless device-only construction that is partition- AND cardinality-equivalent to the host ``np.unique(np.quantile(a,qs))[1:-1]`` binning for EVERY column
    shape (verified across continuous / low-card / mass-point / binary / two-value / constant columns).

    numpy takes ``unique(edges)[1:-1]`` - i.e. it drops duplicate edges, the global-min edge, and the global-max edge, EXCEPT the degenerate 2-distinct-value case
    keeps one interior split (2 bins). The device twin marks for exclusion (-> +inf, pushed past the data by the sort so ``searchsorted`` ignores it):
    every entry equal to the min value, every adjacent duplicate, and every entry equal to the max value ONLY when an interior distinct value exists
    (``has_interior``) - so a 2-distinct column keeps its single split while a 3+-distinct column merges its top two bins exactly as ``unique[1:-1]`` does. All ops
    are elementwise / reductions returning device scalars, so nothing crosses the bus; the caller returns the codes resident or does the one bulk (n,) result copy.
    """
    # Percentile edges via an explicit sort + linear interpolation (numpy's default 'linear' method) rather than cp.percentile, which does an internal host read (int
    # index) that syncs. Sort is O(n log n) - the same order cp.percentile pays internally - but stays fully device-side. n is a host shape read (no sync).
    #
    # bench-attempt-rejected (2026-07-03): replacing this full cp.sort with cp.partition(xd, kth) at only the nbins+1 quantile ranks - kth = floor/ceil of qs*(n-1),
    # buildable ENTIRELY host-side from n + the fixed qs linspace, so partition needs NO device read and STAYS sync-free (unlike a prior attempt that read
    # cp.asnumpy(ranks)). Rejected because it is not a meaningful win: cupy's partition is a bitonic partial sort whose cost is governed by the LARGEST kth, and the
    # top interior quantile edge sits at rank ~0.9*(n-1), so partition does near-full-sort work anyway (a prior micro-bench measured cp.partition only MARGINALLY
    # faster than cp.sort). The content-keyed code cache below (resident_qbin_codes) removes the sort ENTIRELY on the ~half of calls that re-bin an already-seen
    # column - a strictly larger, sync-free, bit-identical win than shaving a partial-sort constant off every call. Keep the simple full sort here.
    n = int(xd.size)
    xs = device_sort(xd.ravel())
    from ._qbin_codes_fused_gpu import qbin_codes_fused

    fused = qbin_codes_fused(cp, xd.ravel(), xs, int(nbins))  # the edges in one block and the search in one launch: the same codes as the cupy chain below, which stays for other dtypes
    if fused is not None:
        return fused
    qs = cp.linspace(0.0, 100.0, int(nbins) + 1)
    pos = qs / 100.0 * (n - 1)
    lo = cp.floor(pos).astype(cp.int64)
    hi = cp.minimum(lo + 1, n - 1)
    frac = pos - lo
    # numpy's interpolation form: exact when xs[lo] == xs[hi]. a*(1-f) + b*f rounds a tied value one ULP off (-0.9 -> -0.9000000000000001),
    # and searchsorted(side="right") then moves that value's whole mass into the neighbouring bin.
    # numpy's symmetric lerp: weights from the nearer order statistic, so an edge that coincides with a value in the last bit coincides on the device too
    diff = xs[hi] - xs[lo]
    e = cp.where(frac >= 0.5, xs[hi] - diff * (1 - frac), xs[lo] + diff * frac)  # sorted ascending, nbins+1 edges
    dup = cp.empty(e.shape, dtype=bool)
    dup[0] = False
    dup[1:] = e[1:] == e[:-1]
    emin = e[0]
    emax = e[-1]
    has_interior = cp.any((e > emin) & (e < emax))  # 0-dim device bool - no sync
    excl = (e == emin) | dup | (has_interior & (e == emax))
    e2 = device_sort(cp.where(excl, cp.inf, e), in_place=True)  # excluded edges -> +inf, sorted to the tail
    # numpy compares the (float32) values with the (float64) edges in float64; searchsorted on a float32 column would round the edges and move a value that sits on one into the next bin
    return cp.searchsorted(e2, xd.astype(e2.dtype, copy=False), side="right").astype(cp.int64, copy=False)


@oom_resilient
def _quantile_bin_gpu(a: np.ndarray, nbins: int):
    """Device equi-frequency bin of an all-finite 1-D float column -> host int64 codes, selection-equivalent to the numpy ``_quantile_bin`` fast path. Returns ``None``
    on any failure so the caller transparently keeps the numpy path. NEVER frees the cupy memory pool. Codes can 1-off the numpy codes at <~1e-5 of rows where
    cp.percentile and np.quantile round a boundary differently - below the bin resolution, MI/cardinality selection-equivalent (the acceptance bar).

    Device 1-D twin of the numpy fast path: ``cp.percentile`` (on the RAVELLED array - cp.percentile(X,axis=0) returns WRONG edges for an (n,1) column, the known
    cupy single-column bug guarded in ``_gpu_resident_discretize_codes``) + ``cp.unique`` edge-dedup + ``cp.searchsorted`` on the deduped interior edges. The
    unique-dedup is load-bearing on low-cardinality / mass-point columns: skipping it (or hitting the (n,1) percentile bug) splits a tied bin and breaks the
    occupied-bin partition the redundancy gate keys on. This mirrors the numpy ``np.unique(np.quantile(a,qs))`` + ``searchsorted(edges[1:-1], a, 'right')`` exactly
    (cp.percentile uses [0,100] vs np.quantile's [0,1] - same linear-interpolation edges)."""
    try:

        from ._fe_resident_operands import resident_qbin_codes_host
        # The same candidate column is re-binned across greedy steps with identical content (H2D audit of a 1M
        # strict-resident fit: 42 calls / 20 distinct). resident_qbin_codes content-caches BOTH the float upload (via resident_operand) AND the codes, so a repeat bin of
        # identical content skips the re-upload AND the O(n log n) sort (the cub DeviceMergeSort hotspot); bit-identical (same values -> same edges -> same codes).
        # Distinct columns compute once (genuine data). sync-free device dedup (was cp.unique + size check, two D2H syncs); only the bulk (n,) result copies.
        return resident_qbin_codes_host(a, nbins, _qbin_float_dtype(), _sync_free_qbin_codes)  # int16 over the bus, host-cached by content
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "cmi_fe_binning.qbin_gpu_failed", logging.WARNING, "GPU _quantile_bin failed (%s: %s); binning this column on the host", type(exc).__name__, exc)
        return None


@oom_resilient
def _quantile_bin_gpu_resident(a: np.ndarray, nbins: int):
    """DEVICE-RESIDENT equi-frequency bin of an all-finite 1-D float column -> RESIDENT cupy int64 codes.

    Identical partition to :func:`_quantile_bin_gpu` (same content-keyed ``qbin_x`` float upload, same ravelled ``cp.percentile`` + ``cp.unique`` edge-dedup +
    ``cp.searchsorted``), but returns the codes RESIDENT on the device instead of ``cp.asnumpy``-ing them. This is the device-born candidate-code foundation for the
    CMI-redundancy gate: a candidate is binned ONCE here and its resident int64 codes are handed straight to the resident-input branches of
    ``_cmi_from_binned_cupy`` / ``batched_cmi_gpu`` / ``conditional_perm_null_gpu``, so the derived candidate codes never re-cross H2D (the ``cmi_cand_x`` /
    ``card_cand_x`` / ``permnull_cand_x`` re-uploads the host-code path incurred). Returns ``None`` on any cupy failure so the caller keeps the host
    ``_quantile_bin`` path (which yields a host int64 array the existing content-keyed cache then uploads). NEVER frees the cupy memory pool. Selection-equivalent
    to the host binning (documented in ``_quantile_bin``)."""
    try:

        from ._fe_resident_operands import resident_qbin_codes
        # Fully sync-free: codes stay RESIDENT, no cp.unique / size D2H (the whole point of the resident path).
        # resident_qbin_codes content-caches the codes so a repeat bin skips the sort entirely (bit-identical).
        return resident_qbin_codes(a, nbins, _qbin_float_dtype(), _sync_free_qbin_codes)
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "cmi_fe_binning.qbin_gpu_resident_failed", logging.WARNING, "GPU-resident _quantile_bin failed (%s: %s); binning this column on the host", type(exc).__name__, exc)
        return None


def _quantile_bin_device(xd, nbins: int):
    """Equi-frequency codes of a column ALREADY on the device (finite values) -> resident int64 codes, with no host round trip. Same binner and float
    dtype as :func:`_quantile_bin_gpu_resident`, minus its host-content cache (there is no host array to key on)."""
    import cupy as cp

    return _sync_free_qbin_codes(cp, xd.astype(_qbin_float_dtype(), copy=False).ravel(), int(nbins))


# Rows from which ``_quantile_bin(host_only=True)`` still uses the device binner under the strict-resident path (see its docstring).
_HOST_ONLY_DEVICE_MIN_N = 200_000


def _quantile_bin(col: np.ndarray, nbins: int, *, host_only: bool = False) -> np.ndarray:
    """Equi-frequency bin a 1-D float column into ``nbins`` integer classes.

    Constant or near-constant columns degenerate to a single class (0). NaN / Inf are mapped to bin 0 (caller is expected to scrub upstream; we keep the fallback
    for safety).

    ``host_only=True`` keeps the binning on the CPU even under the strict-resident path. It is for a host column whose codes are consumed on the host:
    the device binner would upload the column and copy the codes straight back, two transfers for a result that never needed the device.
    Above ``_HOST_ONLY_DEVICE_MIN_N`` rows the device binner wins anyway (the host quantile + searchsorted of a 1M-row column cost 0.4-0.6 s against two
    transfers of a few ms), so ``host_only`` only applies to the columns where the round trip is the larger cost.

    By design, a low-cardinality column can collapse to a single (or two) bin even when it is informative: ``np.unique(np.quantile(...))`` dedupes the
    equi-frequency edges, so a column with few distinct values yields ``edges.size <= 2`` and reads MI ~= 0 here. This is the price of monotone-invariance
    (the binning depends only on rank order, not raw spacing) and is intentional, NOT a bug - the marginal-MI path (Layer 26) sees such columns through its
    own binning, and the CMI-greedy step is meant to score CONDITIONAL gain on top of that. Do not "fix" this by switching to value-width bins; that would
    break the rank-invariance the CMI numbers rely on (see the bench-attempt-rejected note below for why rank-based rebinning was rejected too).
    """
    # bench-attempt-rejected (2026-06-01): replacing np.quantile value-edge binning with a numba argsort rank-based equi-frequency binner was BOTH slower (0.60x:
    # 1222ms vs 730ms / 411 calls - numpy np.quantile uses introselect partition, not a full sort, and beats numba argsort) AND
    # NOT MI-equivalent here: on tied/discrete columns rank-binning splits ties across bins, shifting MI(X;y) ~2x (disc: 5.8e-5 -> 1.1e-4) and thus the CMI-greedy
    # selection. The "binning-tie-invariance" note at _orthogonal_univariate_fe.py:451 applies only to that hermite MI kernel, NOT to this CMI-greedy path. Keep the
    # value-edge np.quantile binning.
    a = np.asarray(col, dtype=_crit_np_dtype())
    qs = np.linspace(0.0, 1.0, nbins + 1)
    # Fast path: an all-finite column (the production nan-filled case) skips the boolean-mask materialisation + the ``a[finite_mask]`` gather copy and bins ``a`` in
    # place. Bit-identical (when every value is finite, finite == a and finite_mask selects every row). ~1.3x at the CMI-greedy call volume.
    if all_finite(a):
        # GPU path (STRICT-resident): the n-sized equi-frequency binning of the gate-redundancy / subsumption / additive-fusion continuous columns is 6x on-device at
        # n=300k (synchronized bench). NO size gate under STRICT (user contract): strict mode is 100% GPU residency of data and kernels - a size crossover is exactly the
        # KTC-style host dispatch strict forbids, so EVERY finite column bins on the device (the small-column device round-trip overhead is the accepted residency price;
        # the _GPU_QBIN_MIN_ROWS crossover note below documents its wall cost). The no-CUDA / non-strict default keeps the byte-identical numpy path.
        try:
            from ._gpu_strict_fe import fe_gpu_strict_resident_enabled
            _gpu_on = fe_gpu_strict_resident_enabled()
        except Exception as e:
            log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
            _gpu_on = False
        if _gpu_on and (not host_only or a.size >= _HOST_ONLY_DEVICE_MIN_N):
            _g = _quantile_bin_gpu(a, nbins)
            if _g is not None:
                return np.asarray(_g)
        from ._fast_host_quantile import finite_quantile

        edges = np.unique(finite_quantile(a, qs))  # multi-core order statistics for a large column, the values np.quantile gives
        out = np.zeros(a.size, dtype=np.int64)
        if edges.size <= 2:
            if edges.size == 2:
                out[:] = (a >= edges[1]).astype(np.int64)
            return out
        from ._fast_host_ops import searchsorted_right

        return searchsorted_right(edges[1:-1], a).astype(np.int64, copy=False)

    finite_mask = np.isfinite(a)
    out = np.zeros(a.size, dtype=np.int64)
    if not finite_mask.any():
        return out
    finite = a[finite_mask]
    # Quantile edges; drop dupes so constant-tail columns don't crash.
    edges = np.unique(np.quantile(finite, qs))
    if edges.size <= 2:
        # All finite values identical (or just two unique values) -> nothing to bin against; return a 2-bin indicator if there are two values, else all-zero.
        if edges.size == 2:
            out[finite_mask] = (a[finite_mask] >= edges[1]).astype(np.int64)
        return out
    # ``np.searchsorted(edges[1:-1], a)`` gives bin indices in [0, nbins-1] robust to the equi-frequency-edges path (rightmost edge dropped).
    inner = edges[1:-1]
    bins_finite = np.searchsorted(inner, finite, side="right")
    out[finite_mask] = bins_finite.astype(np.int64)
    return out


from ._numba_utils_shared import _FAC_ARRAY_CAP, _factorize_dense_njit  # noqa: F401  -- hosted in _numba_utils_shared for the cross-module njit invariant


def _sync_free_qbin_codes_matrix(cp, X, nbins: int):
    """Equi-frequency bin codes of every column of a resident ``(n, k)`` matrix, equal column for column to :func:`_sync_free_qbin_codes`.

    One sort along axis 0 and one broadcast comparison replace ``k`` separate binnings. ``searchsorted(side="right")`` of a value equals the number of edges
    that are ``<=`` it, and the excluded edges are ``+inf`` (never ``<=`` a finite value), so the count is taken over all ``nbins + 1`` edges. The column
    is compared in the dtype of ``X`` (the criterion dtype of :func:`_qbin_float_dtype`, the one the single-column binner casts to); nothing is widened to double precision. Columns are processed in blocks to bound the
    ``(n, block, nbins + 1)`` boolean temporary.
    """
    n, k = int(X.shape[0]), int(X.shape[1])
    qs = cp.linspace(0.0, 100.0, int(nbins) + 1)
    pos = qs / 100.0 * (n - 1)
    lo = cp.floor(pos).astype(cp.int64)
    hi = cp.minimum(lo + 1, n - 1)
    frac = pos - lo
    xs = cp.sort(X, axis=0)  # (n, k): every column sorted in one launch
    diff = xs[hi] - xs[lo]  # (nbins + 1, k)
    e = cp.where(frac[:, None] >= 0.5, xs[hi] - diff * (1 - frac)[:, None], xs[lo] + diff * frac[:, None])
    dup = cp.zeros(e.shape, dtype=bool)
    dup[1:] = e[1:] == e[:-1]
    emin = e[0:1]
    emax = e[-1:]
    has_interior = cp.any((e > emin) & (e < emax), axis=0)  # (k,)
    excl = (e == emin) | dup | (has_interior[None, :] & (e == emax))
    e2 = cp.sort(cp.where(excl, cp.inf, e), axis=0).T  # (k, nbins + 1), each row ascending with the +inf tail
    out = cp.empty((k, n), dtype=cp.int64)
    block = max(1, min(k, (1 << 27) // max(1, n * (nbins + 1))))
    for c0 in range(0, k, block):
        c1 = min(k, c0 + block)
        vals = X[:, c0:c1].astype(e2.dtype, copy=False).T  # (b, n)
        out[c0:c1] = (e2[c0:c1, None, :] <= vals[:, :, None]).sum(axis=2)
    return out.T
