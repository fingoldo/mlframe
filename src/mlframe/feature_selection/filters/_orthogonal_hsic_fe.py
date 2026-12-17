"""Layer 71: Hilbert-Schmidt Independence Criterion (HSIC) kernel-based dependence ranking for hybrid orth-poly FE.

Why this layer
--------------

Layers 21 / 65 / 66 are MI estimators; Layer 67 is the Szekely-Rizzo distance correlation (also distance-based). Layer 71 adds a fourth dependence family - the
Gretton-Bousquet-Smola-Schoelkopf (2005) Hilbert-Schmidt Independence Criterion. HSIC measures dependence by the Hilbert-Schmidt norm of the cross-covariance
OPERATOR between RKHS embeddings of ``X`` and ``Y``. With a CHARACTERISTIC kernel (the
Gaussian RBF) the headline guarantee holds:

    HSIC(X, Y) = 0  iff  X is independent of Y.

This is the same universal iff-independence guarantee dCor offers, but arrived at via a totally different construction: rather than centred distance matrices,
HSIC operates on centred RBF Gram matrices.

HSIC vs dCor
------------

* Both are zero iff X is independent of Y - in finite samples they rank dependencies differently. dCor's distance matrices have an O(1) scale (every pairwise
  distance contributes); RBF Gram matrices
  concentrate on near-neighbours through ``exp(-||xi - xj||^2 / 2 sigma^2)``
  and the bandwidth sigma picks the effective scale.
* HSIC is bandwidth-tunable: the MEDIAN HEURISTIC sets sigma to the median pairwise distance - the standard choice (Gretton 2005) - and is the kernel-method
  analogue of dCor's parameter-free construction.
* HSIC tends to be tighter than dCor when the signal lives at a SCALE smaller than the typical pairwise distance (sharp local thresholds, oscillatory dependence
  with high frequency); dCor tends to dominate on smooth large-scale dependence.

The two estimators are COMPLEMENTARY - the L68 / L69 auto/ensemble pools take advantage of this by letting the per-column auto-selector pick whichever scorer
wins on a given column.

Bias / consistency
------------------

We expose two estimators:

* HSIC_b ("biased"): ``trace(K_x H K_y H) / (n - 1)^2`` where ``H = I - ones / n`` is the centring projector. Always non-negative, O(n) bias but converges to
  the true HSIC at rate ``1 / sqrt(n)``.
* HSIC_u ("unbiased"): the Song / Smola 2012 U-statistic correction - guaranteed unbiased but can be slightly negative on independent pairs (Monte-Carlo
  cancellation). The cross-column ranking uses ``max(HSIC_u, 0)`` so the downstream uplift gate stays well-defined.

We default to the BIASED estimator because its variance is lower and the cross-column ranking does not need unbiasedness - only monotone sensitivity to
dependence strength.

Cost / sample-size constraint
-----------------------------

HSIC is constructed from the FULL ``n x n`` Gram matrices. Naive cost is ``O(n^2)`` time and memory; ``n = 500`` fits in 2 MB per matrix and runs in under 50 ms
on a modern laptop. Beyond ``n = 500`` the per-feature cost dominates; this module caps the working sample at ``n_sample = 500`` via deterministic random
subsampling - the HSIC estimator is asymptotically consistent and 500 samples are enough for the dependence test to discriminate signal from noise at the
typical SNR seen by Layer 21's downstream gates. The same cost constant as Layer 67.

Layer 71 vs Layers 65 / 66 / 67
-------------------------------

* Layer 65 (KSG): MI estimator, distance-based, good on smooth signals.
* Layer 66 (copula MI): MI estimator, rank-based, good on heavy-tailed marginals.
* Layer 67 (dCor): NON-MI dependence, distance-based, zero iff independent on ANY relationship.
* Layer 71 (this, HSIC): NON-MI dependence, KERNEL-based, zero iff independent on ANY relationship with a CHARACTERISTIC kernel.

The four are COMPLEMENTARY - a user can opt into all four and take the union of winners as a robust shortlist, or use the Layer 68 / 69 auto-selector / ensemble
to pick per column.

Recipe replay
-------------

Each emitted column is backed by an ``orth_univariate`` recipe - the SAME kind Layer 21 uses - because the engineered VALUES are bit-equal to Layer 21; only the
SCORING (and therefore the selection) changes.

NOT wired into ``MRMR.fit`` by default - opt-in via ``fe_hybrid_orth_hsic_enable=True``.
"""
from __future__ import annotations

from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name, split_engineered_name

from typing import cast
import logging
from typing import Optional, Sequence

import math

import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry
import pandas as pd

from ._orthogonal_univariate_fe import generate_univariate_basis_features
from ._orthogonal_dcor_fe import _subsample_indices
import threading
from collections import OrderedDict

# _hsic_y_side_prep memo: (estimator, n_total, n_sample, random_state, sampled y bytes) -> prep tuple; a few targets per fit
_Y_SIDE_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()
_Y_SIDE_LOCK = threading.Lock()
_Y_SIDE_MAX = 8
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._lazy_host_codes import length_of
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

# Below this baseline a source is treated as no-signal: the uplift ratio is suppressed (it would otherwise explode) and an absolute MI floor is required instead -
# the same guard JMIM applies (Layer 21/65+).
_BASELINE_EPS = 1e-6
_ABS_MI_FLOOR = 1e-3

__all__ = [
    "hsic",
    "median_heuristic_sigma",
    "score_features_by_hsic_uplift",
    "hybrid_orth_mi_hsic_fe",
    "hybrid_orth_mi_hsic_fe_with_recipes",
]

@njit(cache=True, nogil=True)
def _kth_smallest(a, k):
    """The ``k``-th smallest value of ``a`` (0-based) by iterative quickselect with a median-of-three pivot; ``a`` is reordered in place. Equal to ``np.sort(a)[k]``."""
    lo = 0
    hi = a.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) // 2
        x, y, z = a[lo], a[mid], a[hi]
        pivot = y if (x <= y <= z or z <= y <= x) else (x if (y <= x <= z or z <= x <= y) else z)
        i = lo
        j = hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                tmp = a[i]
                a[i] = a[j]
                a[j] = tmp
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            return a[k]
    return a[k]


@njit(cache=True, nogil=True)
def _pairs_within(xs: np.ndarray, d: float) -> int:
    """Number of pairs ``i < j`` of the ascending ``xs`` whose difference ``xs[j] - xs[i]`` (in the dtype of ``xs``) is at most ``d``, by one two-pointer pass.

    Rounding is monotone, so the first index past the window only moves forward as ``i`` grows."""
    m = xs.shape[0]
    j = 0
    total = 0
    for i in range(m):
        while j < m and xs[j] - xs[i] <= d:
            j += 1
        total += j - 1 - i
    return total


@njit(cache=True, nogil=True)
def _kth_pair_distance(xs: np.ndarray, k: int):
    """The ``k``-th (0-based) smallest ``xs[j] - xs[i]`` over ``i < j`` of the ascending ``xs``: the bisection finds the smallest distance ``d`` that leaves more than ``k`` pairs within it, and the largest
    pair distance not above it is that value exactly (every distance is a value of the dtype of ``xs``, so the bisection ends between two neighbouring ones)."""
    m = xs.shape[0]
    if _pairs_within(xs, 0.0) > k:
        return xs[0] - xs[0]
    lo = 0.0
    hi = float(xs[m - 1] - xs[0])
    for _ in range(200):
        mid = lo + (hi - lo) * 0.5
        if mid <= lo or mid >= hi:
            break
        if _pairs_within(xs, mid) > k:
            hi = mid
        else:
            lo = mid
    best = xs[0] - xs[0]
    j = 0
    for i in range(m):
        while j < m and xs[j] - xs[i] <= hi:
            j += 1
        if j - 1 > i:
            diff = xs[j - 1] - xs[i]
            if diff > best:
                best = diff
    return best  # in the dtype of ``xs``, like the values the quickselect returns


@njit(cache=True, nogil=True)
def _median_pairwise_distance(arr: np.ndarray) -> float:
    """Median of ``|arr[i] - arr[j]|`` over ``i < j`` of a finite column, from its sorted copy: the rank selection by bisection on the distance (``_kth_pair_distance``) gives the values the quickselect of
    ``_median_pairwise_distance_select`` returns, in O(m log m) instead of O(m^2)."""
    n = arr.shape[0]
    for t in range(n):
        if not np.isfinite(arr[t]):
            return float(_median_pairwise_distance_select(arr))
    xs = np.sort(arr)
    m = n * (n - 1) // 2
    mid = m // 2
    upper = _kth_pair_distance(xs, mid)
    if m % 2 == 1:
        return float(upper)
    lower = _kth_pair_distance(xs, mid - 1)
    return float(0.5 * (lower + upper))


@njit(cache=True, nogil=True)
def _median_pairwise_distance_select(arr: np.ndarray) -> float:
    """Median of ``|arr[i] - arr[j]|`` over ``i < j``: the same multiset the dense upper-triangle gather builds, without the n x n matrix and the index arrays.

    The median is selected, not sorted out: one quickselect for the middle element and, for an even count, the largest of the values left of it (all of them are at most the middle one).
    """
    n = arr.shape[0]
    vals = np.empty(n * (n - 1) // 2, dtype=arr.dtype)
    k = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            vals[k] = abs(arr[i] - arr[j])
            k += 1
    m = vals.shape[0]
    mid = m // 2
    upper = _kth_smallest(vals, mid)
    if m % 2 == 1:
        return float(upper)
    lower = vals[0]
    for t in range(1, mid):
        if vals[t] > lower:
            lower = vals[t]
    return float(0.5 * (lower + upper))


@njit(cache=True, parallel=True, nogil=True)
def hsic_column_sigmas(xs_rows: np.ndarray) -> np.ndarray:
    """The median pairwise distance of every row of ``xs_rows``: the bandwidths ``_hsic_biased_columns_njit`` computes inside its loop, for the device kernel."""
    out = np.empty(xs_rows.shape[0])
    for j in prange(xs_rows.shape[0]):
        out[j] = _median_pairwise_distance(xs_rows[j])
    return out


@njit(cache=True, parallel=True, nogil=True)
def _hsic_biased_columns_njit(xs_rows: np.ndarray, lc: np.ndarray, denom: float, out: np.ndarray) -> None:
    """``out[j]`` = biased HSIC of row ``j`` of ``xs_rows`` ``(k, m)`` against the y-side CENTRED Gram matrix ``lc`` ``(m, m)``.

    ``trace(H K H Lc) = sum(K * Lc)`` when ``Lc`` is already centred (its row and column sums vanish), so the x-side Gram matrix is never centred, and only its upper triangle is evaluated (``K`` is
    symmetric with a unit diagonal). One parallel task per column; the bandwidth is the median pairwise distance of the column, ``1`` for a constant one."""
    kk = xs_rows.shape[0]
    m = xs_rows.shape[1]
    diag = 0.0
    for a in range(m):
        diag += lc[a, a]
    for j in prange(kk):
        xs = xs_rows[j]
        sx = _median_pairwise_distance(xs)
        s = sx if sx > 0.0 else 1.0
        inv_two_s2 = 1.0 / (2.0 * s * s)
        tot = 0.0
        for a in range(m - 1):
            xa = xs[a]
            acc = 0.0
            for b in range(a + 1, m):
                d = xa - xs[b]
                acc += math.exp(-d * d * inv_two_s2) * lc[a, b]
            tot += acc
        val = (diag + 2.0 * tot) / denom
        if val < 0.0 and val > -1e-12:
            val = 0.0
        out[j] = val


def median_heuristic_sigma(z: np.ndarray) -> float:
    """Median pairwise-distance bandwidth (Gretton 2005).

    For a 1-D array ``z``, returns the median of ``|z_i - z_j|`` over
    all upper-triangular pairs (``i < j``). When ``n <= 1`` or every pairwise distance is zero (constant column), returns ``1.0`` as a neutral fallback so the
    downstream RBF Gram matrix stays well-defined (``exp(0) = 1`` on every entry; the resulting HSIC is 0, which is the right "no signal" reading for a constant
    column).
    """
    arr = np.asarray(z, dtype=np.float64).ravel()  # Intentional float64: Gram sums and bandwidths in double, a float32 cast quantises columns with a large offset
    n = arr.shape[0]
    if n < 2:
        return 1.0
    # Use the upper triangle of the absolute-difference matrix; this is the standard median-heuristic definition (every UNORDERED pair
    # contributes once - the diagonal is dropped because |z_i - z_i| = 0
    # is uninformative and would pull the median down).
    med = float(_median_pairwise_distance(np.ascontiguousarray(arr)))
    if med <= 0.0:
        # All values identical -> no scale information; neutral 1.0.
        return 1.0
    return med

def _rbf_gram(z: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian RBF Gram matrix ``K_ij = exp(-||z_i - z_j||^2 / 2 sigma^2)``.

    Sigma is interpreted as the BANDWIDTH (the same convention sklearn and Gretton use); the variance scaling is ``2 * sigma^2`` in the exponent.
    """
    arr = np.asarray(z, dtype=np.float64).ravel()  # Intentional float64: Gram sums and bandwidths in double, a float32 cast quantises columns with a large offset
    diff = arr[:, None] - arr[None, :]
    sq = diff * diff
    s = float(sigma) if float(sigma) > 0.0 else 1.0
    return cast("np.ndarray", np.exp(-sq / (2.0 * s * s)))

def hsic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kernel: str = "rbf",
    sigma: Optional[float] = None,
    sigma_y: Optional[float] = None,
    n_sample: int = 500,
    random_state: int = 0,
    estimator: str = "biased",
) -> float:
    """Hilbert-Schmidt Independence Criterion between two 1-D arrays.

    HSIC(X, Y) = ``trace(K_x H K_y H) / (n - 1)^2`` (biased estimator) where ``K_x`` / ``K_y`` are the Gaussian RBF Gram matrices and ``H = I - ones(n, n) / n`` is
    the centring projector. With a characteristic kernel (RBF), HSIC = 0 iff X is independent of Y (Gretton-Bousquet-Smola-Schoelkopf 2005).

    Parameters
    ----------
    x, y : array-like (n,)
        Any numeric arrays of identical length.
    kernel : str
        Only ``"rbf"`` is supported (the only characteristic kernel in common use for HSIC ranking on 1-D signals). The parameter is kept for future extension (linear /
        polynomial kernels are non-characteristic and would lose the iff guarantee).
    sigma : Optional[float]
        RBF bandwidth on ``x``. When None, the median heuristic (Gretton 2005) is used: sigma = median pairwise distance of the subsampled ``x``.
    sigma_y : Optional[float]
        RBF bandwidth on ``y``. When None, the median heuristic is used on the subsampled ``y``. Separate from ``sigma`` because on classification targets the y-side
        bandwidth would otherwise collapse to zero when integer classes coincide.
    n_sample : int
        Cap on the working sample size. Naive HSIC is ``O(n^2)`` memory; ``n_sample = 500`` keeps the per-pair Gram matrices at 2 MB each (policy float dtype). When ``n
        > n_sample`` a deterministic random subsample is drawn.
    random_state : int
        Seed for the deterministic subsample. Ignored when ``n <= n_sample``.
    estimator : {"biased", "unbiased"}
        Choice of HSIC estimator. ``"biased"`` (default) is the ``trace(K_x H K_y H) / (n - 1)^2`` plug-in - non-negative, lower variance, the standard ranking
        estimator. ``"unbiased"`` is the Song / Smola 2012 U-statistic with the diagonal-dropped / row-sum correction - guaranteed unbiased but can be slightly negative
        on independent pairs due to Monte-Carlo cancellation.
    """
    if kernel != "rbf":
        raise ValueError(
            f"hsic: only kernel='rbf' is supported, got kernel={kernel!r}. "
            f"Linear / polynomial kernels are non-characteristic and would "
            f"lose the HSIC == 0 iff independent guarantee."
        )
    if estimator not in ("biased", "unbiased"):
        raise ValueError(f"hsic: estimator must be 'biased' or 'unbiased', got " f"{estimator!r}")
    x_arr = np.asarray(x, dtype=np.float64).ravel()  # Intentional float64: Gram sums and bandwidths in double, a float32 cast quantises columns with a large offset
    y_arr = np.asarray(y, dtype=np.float64).ravel()  # Intentional float64: Gram sums and bandwidths in double, a float32 cast quantises columns with a large offset
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"hsic: x has {x_arr.shape[0]} rows, y has {y_arr.shape[0]}; " f"row alignment required.")
    n_total = x_arr.shape[0]
    if n_total < 4:
        # The unbiased estimator's denominator ``n * (n - 3)`` is undefined below n=4; biased is technically defined but the variance is too high to be useful. Return 0
        # (no signal).
        return 0.0
    idx = _subsample_indices(n_total, int(n_sample), int(random_state))
    xs = x_arr[idx]
    ys = y_arr[idx]
    n = xs.shape[0]
    if n < 4:
        return 0.0
    sx = float(sigma) if sigma is not None else median_heuristic_sigma(xs)
    sy = float(sigma_y) if sigma_y is not None else median_heuristic_sigma(ys)
    K = _rbf_gram(xs, sx)
    L = _rbf_gram(ys, sy)
    if estimator == "biased":
        # H K_y H -> centre K_y; same effect as centring K_x. Use the row / column / grand-mean explicit form (avoids forming H).
        K_row = K.mean(axis=1, keepdims=True)
        K_col = K.mean(axis=0, keepdims=True)
        K_all = K.mean()
        Kc = K - K_row - K_col + K_all
        L_row = L.mean(axis=1, keepdims=True)
        L_col = L.mean(axis=0, keepdims=True)
        L_all = L.mean()
        Lc = L - L_row - L_col + L_all
        # trace(Kc Lc) = sum_ij Kc_ij Lc_ji = sum_ij Kc_ij Lc_ij since both are symmetric.
        val = float(np.sum(Kc * Lc)) / float((n - 1) * (n - 1))
        if not np.isfinite(val):
            return 0.0
        # Numerical floor: tiny negative roundoff on near-independent pairs; the biased estimator is non-negative in exact arith.
        if val < 0.0 and val > -1e-12:
            val = 0.0
        return val
    # Unbiased (Song / Smola 2012): drop diagonal, correct row sums.
    # Formula:
    # HSIC_u = (1 / n(n-3)) * [
    #     trace(K_tilde L_tilde)
    #     + (sum K_tilde) (sum L_tilde) / ((n-1)(n-2))
    #     - (2 / (n - 2)) sum_i (K_tilde 1)_i (L_tilde 1)_i
    # ] where K_tilde = K with diagonal zeroed.
    K_t = K.copy()
    np.fill_diagonal(K_t, 0.0)
    L_t = L.copy()
    np.fill_diagonal(L_t, 0.0)
    tr = float(np.sum(K_t * L_t))
    sum_K = float(K_t.sum())
    sum_L = float(L_t.sum())
    row_sum_K = K_t.sum(axis=1)
    row_sum_L = L_t.sum(axis=1)
    cross = float(np.dot(row_sum_K, row_sum_L))
    nn = float(n)
    denom = nn * (nn - 3.0)
    val = (tr + sum_K * sum_L / ((nn - 1.0) * (nn - 2.0)) - (2.0 / (nn - 2.0)) * cross) / denom
    return float(val) if np.isfinite(val) else 0.0

def _hsic_y_side_prep(
    y: np.ndarray, n_total: int, *, n_sample: int, random_state: int, estimator: str,
) -> Optional[tuple]:
    """Compute the y-ONLY dependence primitive :func:`_hsic_batch` needs (subsample index set + the y-side centred/diagonal-dropped Gram-matrix terms), factored out so
    a caller scoring BOTH a raw-baseline batch and an engineered-matrix batch against the SAME ``(y, n_sample, random_state)`` can build it once and thread it into
    both ``_hsic_batch`` calls via the ``y_side`` param, instead of each call rebuilding the identical y-side Gram matrix. Returns ``None`` on the degenerate n<4
    case (caller falls back to ``_hsic_batch``'s own zero-fill short-circuit).

    The result depends only on the sampled targets, so it is memoised by their bytes (with the estimator and the draw parameters): the fit scores many matrices
    against one ``y`` (18 builds of the same 500 x 500 Gram matrix, 0.4 s of host work in a 100000 x 1000 fit). The memoised arrays are shared by every caller and
    must not be modified (they stay writeable: a read-only array is another numba type, so the host kernel would compile a second specialisation).
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()  # Intentional float64: Gram sums and bandwidths in double, a float32 cast quantises columns with a large offset
    if n_total < 4:
        return None
    idx = _subsample_indices(n_total, int(n_sample), int(random_state))
    ys = y_arr[idx]
    n = ys.shape[0]
    if n < 4:
        return None
    key = (str(estimator), int(n_total), int(n_sample), int(random_state), ys.tobytes())
    with _Y_SIDE_LOCK:
        hit = _Y_SIDE_MEMO.get(key)
        if hit is not None:
            _Y_SIDE_MEMO.move_to_end(key)
            return hit
    prep = _hsic_y_side_build(idx, ys, n, estimator)
    with _Y_SIDE_LOCK:
        _Y_SIDE_MEMO[key] = prep
        while len(_Y_SIDE_MEMO) > _Y_SIDE_MAX:
            _Y_SIDE_MEMO.popitem(last=False)  # evict-ok: a miss rebuilds the y-side terms from the sampled targets
    return prep


def _hsic_y_side_build(idx: np.ndarray, ys: np.ndarray, n: int, estimator: str) -> tuple:
    """The y-side terms of :func:`_hsic_y_side_prep` from the sampled targets ``ys`` (not memoised)."""
    sy = median_heuristic_sigma(ys)
    L = _rbf_gram(ys, sy)
    if estimator == "biased":
        L_row = L.mean(axis=1, keepdims=True)
        L_col = L.mean(axis=0, keepdims=True)
        L_all = L.mean()
        Lc = L - L_row - L_col + L_all
        return (idx, n, Lc, None)
    L_t = L.copy()
    np.fill_diagonal(L_t, 0.0)
    sum_L = float(L_t.sum())
    row_sum_L = L_t.sum(axis=1)
    return (idx, n, None, (L_t, sum_L, row_sum_L))

def _zero_nonfinite_scores(scores: np.ndarray) -> np.ndarray:
    """Replace NaN/inf HSIC scores (a non-finite input value poisons its Gram matrix) with 0.0 so one bad column cannot turn the ranking floors into NaN."""
    bad = ~np.isfinite(scores)
    if bad.any():
        log_throttle(
            logger, "orth_hsic_nonfinite_scores", logging.WARNING,
            "HSIC: %d of %d column scores were non-finite (NaN/inf in the column or in y); scored 0.0.", int(bad.sum()), int(scores.shape[0]),
        )
        scores = np.where(bad, 0.0, scores)
    return scores


def _hsic_batch(
    X: np.ndarray, y: np.ndarray, *,
    n_sample: int = 500, random_state: int = 0,
    estimator: str = "biased",
    y_side: Optional[tuple] = None,
    device_block: "object | None" = None,
) -> np.ndarray:
    """Per-column HSIC(X[:, j]; y).

    Returns shape ``(n_features,)``. Uses the SAME subsample index set for every column so that HSIC values are comparable across features (independent subsamples
    would inject variance from the sampling itself into the cross-column ranking). The y-side bandwidth and centred Gram matrix are computed ONCE and reused across
    all columns - a (n_features - 1)x speedup over the naive per-column implementation.

    ``y_side``: an optional precomputed tuple from :func:`_hsic_y_side_prep` - when the caller already built it (e.g. ``score_features_by_hsic_uplift`` scoring both
    a raw-baseline batch and an engineered-matrix batch against the identical ``y``/``n_sample``/``random_state``), pass it here to skip rebuilding the y-side Gram
    matrix a second time. ``None`` (default) preserves the exact self-contained behavior - byte-identical to before this parameter existed.

    ``device_block``: the same columns resident on the device as a ``(n_features, n_rows)`` block (the bootstrap resample of the auto scorer). With the device twin of the
    biased estimator the subsample rows are cut from it on the device (the values of the host gather), so the host gather and its upload are skipped.
    """
    # the double cast runs on the ``n_sample`` gathered rows (``xs_rows`` / ``xs`` below), not on the whole matrix: a whole-matrix cast was 128 MB at 15000 x 1118 for the rows it read,
    # once per resample thread, and ran out of host RAM in the fit; an element casts to the same double before or after the gather
    X_arr = np.asarray(X)
    if X_arr.dtype.kind not in "fiub":
        X_arr = X_arr.astype(np.float64)  # Intentional float64: an object/other array is converted as before
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    n_total = X_arr.shape[0]
    if y_side is not None:
        idx, n, Lc, unbiased_terms = y_side
    else:
        prep = _hsic_y_side_prep(y, n_total, n_sample=n_sample, random_state=random_state, estimator=estimator)
        if prep is None:
            # Intentional float64: HSIC score vector returned to the ranking (output contract, the scores are sums of Gram-matrix terms).
            return np.zeros(X_arr.shape[1], dtype=np.float64)
        idx, n, Lc, unbiased_terms = prep
    # Intentional float64: HSIC score vector returned to the ranking (output contract, the scores are sums of Gram-matrix terms).
    out = np.empty(X_arr.shape[1], dtype=np.float64)
    if estimator == "biased":
        denom = float((n - 1) * (n - 1))
        # One parallel kernel over the columns (no x-side centring: ``Lc`` is centred), in double precision.
        from ._hsic_gpu import hsic_backend, hsic_biased_columns_gpu
        from ._orthogonal_hsic_fe_twin_gpu import hsic_biased_columns_dev

        on_device = hsic_backend(len(idx), int(X_arr.shape[1])) == "device"
        if on_device and device_block is not None:
            from ._dcor_gpu import subsample_rows_device

            xs_d = subsample_rows_device(device_block, idx, device_block.dtype)  # type: ignore[attr-defined]
            dev = hsic_biased_columns_dev(xs_d, Lc, denom) if xs_d is not None else None
            if dev is not None:
                return _zero_nonfinite_scores(dev)
        xs_rows = np.ascontiguousarray(X_arr[idx].T, dtype=np.float64)  # Intentional float64: Gram sums in double precision
        if on_device:
            dev = hsic_biased_columns_dev(xs_rows, Lc, denom)  # the bandwidths by bisection on the device; the host bandwidths and the shared-memory kernel stand when it does not answer
            if dev is None:
                with parallel_kernel_entry():
                    sig = hsic_column_sigmas(xs_rows)
                dev = hsic_biased_columns_gpu(xs_rows, Lc, sig, denom)
            if dev is not None:
                return _zero_nonfinite_scores(dev)
        with parallel_kernel_entry():
            _hsic_biased_columns_njit(xs_rows, np.ascontiguousarray(Lc, dtype=np.float64), denom, out)  # Intentional float64: Gram sums in double precision
        return _zero_nonfinite_scores(out)
    # Unbiased path - match the single-pair helper for parity.
    L_t, sum_L, row_sum_L = unbiased_terms
    nn = float(n)
    denom = nn * (nn - 3.0)
    for j in range(X_arr.shape[1]):
        xs = np.asarray(X_arr[idx, j], dtype=np.float64)  # Intentional float64: Gram sums and bandwidths in double, a float32 cast quantises columns with a large offset
        sx = median_heuristic_sigma(xs)
        K = _rbf_gram(xs, sx)
        K_t = K.copy()
        np.fill_diagonal(K_t, 0.0)
        tr = float(np.sum(K_t * L_t))
        sum_K = float(K_t.sum())
        row_sum_K = K_t.sum(axis=1)
        cross = float(np.dot(row_sum_K, row_sum_L))
        val = (tr + sum_K * sum_L / ((nn - 1.0) * (nn - 2.0)) - (2.0 / (nn - 2.0)) * cross) / denom
        out[j] = float(val)
    return _zero_nonfinite_scores(out)

def score_features_by_hsic_uplift(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    kernel: str = "rbf",
    n_sample: int = 500,
    random_state: int = 0,
    estimator: str = "biased",
) -> pd.DataFrame:
    """HSIC variant of :func:`score_features_by_mi_uplift`.

    Parameters
    ----------
    raw_X : DataFrame
        Original source columns (used to compute the per-source baseline ``HSIC(source; y)``). Positionally aligned with ``y``.
    engineered_X : DataFrame
        Output of :func:`generate_univariate_basis_features`. Column names must carry the ``"{source}__{basis_code}{degree}"`` suffix so the baseline can be looked up
        by source.
    y : array-like (n,)
        Target. HSIC handles continuous and discrete y uniformly - the RBF Gram matrix on a discrete y resolves to a class-indicator block (``exp(0) = 1`` within class)
        which is the correct kernel-method construction.
    kernel : str
        Only ``"rbf"`` (characteristic) is supported - non-characteristic kernels would lose the HSIC = 0 iff independent guarantee.
    n_sample : int
        Cap on the working sample. See :func:`hsic`.
    random_state : int
        Subsample seed; held constant across the per-source baseline and the per-engineered-col scoring so the uplift ratio is computed on the same rows.

    Returns
    -------
    DataFrame with columns ``[engineered_col, source_col, baseline_mi, engineered_mi, uplift]`` sorted by ``uplift`` descending. Column names use ``baseline_mi`` /
    ``engineered_mi`` for downstream consistency with Layers 21 / 65 / 66 / 67; the VALUES are HSIC (not MI) but the ranking semantics are identical (higher =
    better).
    """
    if kernel != "rbf":
        raise ValueError(f"score_features_by_hsic_uplift: only kernel='rbf' supported, " f"got {kernel!r}.")
    if len(raw_X) != len(engineered_X):
        raise ValueError(
            f"score_features_by_hsic_uplift: raw_X has {len(raw_X)} rows " f"but engineered_X has {len(engineered_X)}; positional row " f"alignment required."
        )
    if len(raw_X) != length_of(y):
        raise ValueError(f"score_features_by_hsic_uplift: raw_X has {len(raw_X)} rows " f"but y has {length_of(y)}; positional row alignment " f"required.")
    y_arr = np.asarray(y).ravel()
    raw_cols = list(raw_X.columns)
    if engineered_X.empty:
        return pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi",
            "engineered_mi", "uplift",
        ])
    # f64 kept: distance/kernel-Gram stability (f32 sums lose precision here) - NOT routed through _crit_np_dtype. y-side dependence primitive (median-heuristic
    # sigma + centred/diagonal-dropped Gram matrix) depends only on (y, n_sample, random_state, estimator) - IDENTICAL for the raw-baseline batch below and the
    # engineered-matrix batch right after it. Build it ONCE and thread it into both _hsic_batch calls instead of each independently recomputing it.
    _y_side = _hsic_y_side_prep(
        y_arr, len(raw_X), n_sample=int(n_sample), random_state=int(random_state), estimator=estimator,
    )
    raw_mi = _hsic_batch(
        raw_X.to_numpy(dtype=np.float64), y_arr,  # Intentional float64: the HSIC batch computes its kernels at double, matching the shared y-side prep
        n_sample=int(n_sample), random_state=int(random_state),
        estimator=estimator, y_side=_y_side,
    )
    raw_mi_map = dict(zip(raw_cols, raw_mi.tolist()))
    eng_mi = _hsic_batch(
        engineered_X.to_numpy(dtype=np.float64), y_arr,  # Intentional float64: the HSIC batch computes its kernels at double, matching the shared y-side prep
        n_sample=int(n_sample), random_state=int(random_state),
        estimator=estimator, y_side=_y_side,
    )
    rows = []
    for j, eng_name in enumerate(engineered_X.columns):
        source = source_of_engineered_name(eng_name)
        baseline = float(raw_mi_map.get(source, 0.0))
        emi = float(eng_mi[j])
        # Near-zero baseline makes the uplift ratio explode past the gate even on a no-signal source; suppress the ratio there and let the absolute MI floor decide
        # (mirrors the JMIM guard). See _orthogonal_ksg_mi_fe.py's matching fix for the full rationale - the fixed _ABS_MI_FLOOR=1e-3 pre-filter could hard-reject a
        # candidate the real dynamic MAD-based abs_floor (gate 2) would have accepted. Always defer to gate 2 here.
        if baseline < _BASELINE_EPS:
            uplift = float("inf")
        else:
            uplift = emi / baseline
        rows.append({
            "engineered_col": eng_name,
            "source_col": source,
            "baseline_mi": baseline,
            "engineered_mi": emi,
            "uplift": uplift,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("uplift", ascending=False).reset_index(drop=True)
    return df

def hybrid_orth_mi_hsic_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    kernel: str = "rbf",
    n_sample: int = 500,
    random_state: int = 0,
    estimator: str = "biased",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HSIC variant of :func:`hybrid_orth_mi_fe`.

    Replaces the plug-in quantile-binned MI estimator with the Gretton HSIC (Gaussian-RBF kernel, median-heuristic bandwidth) and applies the same two-gate
    selection as Layer 21: (1) uplift >= ``min_uplift``,
    (2) engineered_mi >= ``min_abs_mi_frac * max(raw_baseline_mi)``, then
    top-K by uplift.

    The kernel win: HSIC with a CHARACTERISTIC kernel inherits the same iff-independence guarantee dCor provides but operates at a kernel-chosen SCALE. Sharp local
    non-linearities (threshold rules) and high-frequency oscillation are picked up cleanly when the median-heuristic bandwidth resolves the relevant length scale.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with the HSIC-ranked top-K winners appended.
        scores : the full HSIC ranking DataFrame (winners + rejects).
    """
    engineered = generate_univariate_basis_features(
        X, cols=cols, degrees=degrees, basis=basis, y=y,
    )
    if engineered.empty:
        return X, pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi",
            "engineered_mi", "uplift",
        ])
    raw_X = X[[
        c for c in (cols or X.columns)
        if c in X.columns and pd.api.types.is_numeric_dtype(X[c])
    ]]
    scores = score_features_by_hsic_uplift(
        raw_X, engineered, y,
        kernel=kernel, n_sample=int(n_sample),
        random_state=int(random_state), estimator=estimator,
    )
    if scores.empty:
        return X, scores
    # Two-gate selection identical to Layers 65 / 66 / 67 for cross-layer parity.
    raw_baselines = scores["baseline_mi"].to_numpy()
    max_raw_baseline = float(raw_baselines.max()) if raw_baselines.size else 0.0
    legacy_floor = float(min_abs_mi_frac) * max(0.0, max_raw_baseline)
    if raw_baselines.size >= 4:
        med = float(np.median(raw_baselines))
        mad = float(np.median(np.abs(raw_baselines - med)))
        noise_floor = med + 3.5 * 1.4826 * mad
    else:
        noise_floor = 0.0
    eng_mis = scores["engineered_mi"].to_numpy()
    if eng_mis.size >= 4:
        med_e = float(np.median(eng_mis))
        mad_e = float(np.median(np.abs(eng_mis - med_e)))
        eng_noise_floor = med_e + 3.5 * 1.4826 * mad_e
    else:
        eng_noise_floor = 0.0
    abs_floor = max(legacy_floor, noise_floor, eng_noise_floor)
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor)]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores

@fe_timed("orth_mi_hsic")
def hybrid_orth_mi_hsic_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    kernel: str = "rbf",
    n_sample: int = 500,
    random_state: int = 0,
    estimator: str = "biased",
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_hsic_fe` plus a list of ``orth_univariate`` recipes - one per appended column - so that ``MRMR.transform`` can recompute each
    engineered column on test data without re-running the HSIC ranking.

    Recipes are byte-identical to Layer 21 because the engineered VALUES are byte-identical - only the SCORING (and therefore the selection) differs.
    """
    from .engineered_recipes import build_orth_univariate_recipe
    from ._orthogonal_univariate_fe import _evaluate_basis_column

    X_aug, scores = hybrid_orth_mi_hsic_fe(
        X, y,
        cols=cols, degrees=degrees, basis=basis,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        kernel=kernel, n_sample=int(n_sample),
        random_state=int(random_state), estimator=estimator,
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
                "orth_hsic_fe_cannot_parse_basis_degree",
                logging.WARNING,
                "hybrid_orth_mi_hsic_fe_with_recipes: cannot parse " "basis/degree from column name %r; skipping recipe build.",
                name,
            )
            continue
        # freeze the fit-time basis-preprocess params (mirrors the canonical Layer-21 hybrid_orth_mi_fe_with_recipes fix); recomputing on the FULL fit-time source column
        # is safe/exact - it reproduces, not refits, the fit-time params.
        _pp = None
        try:
            _col_full = np.asarray(X[src].to_numpy(), dtype=np.float64)  # Intentional float64: the params the replay applies must be the ones the fit-time values used (float64 basis axis)
            _, _pp = _evaluate_basis_column(_col_full, chosen_basis, int(chosen_degree), return_params=True)
        except Exception as exc:
            # Was a bare except with zero logging, silently reverting this column to the pre-B-17 refit-at-replay behaviour on any exception (including a genuine programming
            # bug), with no diagnostic trace.
            log_throttle(logger, "orthogonal_hsic_fe.hot_loop_warning", logging.WARNING, "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r", exc)
            _pp = None
        recipes.append(build_orth_univariate_recipe(
            name=name, src_name=src,
            basis=chosen_basis, degree=chosen_degree,
            preprocess_params=_pp,
        ))
    return X_aug, scores, recipes
