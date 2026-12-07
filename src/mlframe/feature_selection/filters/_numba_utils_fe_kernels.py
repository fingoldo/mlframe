"""Shared ``@njit`` kernels of the FE families and the batched noise gate, hosted here so the kernel-tuning-cache modules import them from the numba-utils family."""

from __future__ import annotations


from typing import Any
import numpy as np
from numba import njit, prange


@njit(nogil=True, cache=True)
def _gate_from_mi_njit(original_mi: np.ndarray, perm_mat: np.ndarray, npermutations: int, max_failed: int) -> np.ndarray:
    """njit core of :func:`_gate_from_mi`: one pass over the (npermutations, K) MI matrix, the same ``pm >= om`` count on columns with
    ``om > 0`` and the same accept rule (zero a column whose fail count reaches ``max_failed``)."""
    K = original_mi.shape[0]
    nfailed = np.zeros(K, dtype=np.int64)
    for i in range(npermutations):
        for k in range(K):
            om = original_mi[k]
            if om > 0.0 and perm_mat[i, k] >= om:
                nfailed[k] += 1
    fe_mi = np.empty(K, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    for k in range(K):
        om = original_mi[k]
        if om > 0.0 and nfailed[k] >= max_failed:
            fe_mi[k] = 0.0
        else:
            fe_mi[k] = om
    return fe_mi


@njit(cache=True, nogil=True)
def _occupied_cells_hash(base_classes: np.ndarray, factors_data: np.ndarray, vars_indices: np.ndarray, factors_nbins: np.ndarray, span: int) -> int:
    """The open-addressing hash-set count of :func:`_occupied_cells_over` (``-1`` when a code falls outside its bins)."""
    n = base_classes.shape[0]
    size = 1
    while size < 4 * n + 4:
        size <<= 1
    shift = np.uint64(64)
    probe = size
    while probe > 1:
        probe >>= 1
        shift -= np.uint64(1)
    table = np.full(size, -1, dtype=np.int64)
    mask = np.int64(size - 1)
    distinct = 0
    for i in range(n):
        key = np.int64(base_classes[i])
        for k in range(vars_indices.shape[0]):
            v = vars_indices[k]
            code = np.int64(factors_data[i, v])
            if code < 0 or code >= factors_nbins[v]:
                return -1
            key = key * factors_nbins[v] + code
        if key >= span:
            return -1
        slot = np.int64((np.uint64(key) * np.uint64(11400714819323198485)) >> shift)
        while True:
            held = table[slot]
            if held == key:
                break
            if held == -1:
                table[slot] = key
                distinct += 1
                break
            slot = (slot + 1) & mask
    return distinct


@njit(cache=True, nogil=True)
def _occupied_cells_over(base_classes: np.ndarray, factors_data: np.ndarray, vars_indices: np.ndarray, factors_nbins: np.ndarray, span: int) -> int:
    """Number of distinct ``(base class, variables...)`` tuples among the rows, by one pass over the rows and a table of the keys seen.

    ``merge_vars`` folds the variables one at a time into a dense class array with a table of ``classes x bins`` entries per variable, which at ~15000 base classes costs ~20 ms a call for a result
    this count. The count of distinct tuples does not depend on how they are encoded. A bit map of the ``span`` possible cells (zeroed and counted per call: ``span / 64`` words) is used while that is
    not more than eight words per row; a larger space (the conditioning classes times the bins reach millions) is counted with an open-addressing hash set of about four times the rows, which costs the rows
    alone. Returns ``-1`` when a code falls outside its bins (the caller keeps ``merge_vars``).
    """
    n = base_classes.shape[0]
    words = (span + 63) >> 6
    # measured: the bit map of about 5 words per row (52735 words at 10000 rows) still beats the hash set, 70 words per row is 16 times slower
    if words > 8 * n:
        return int(_occupied_cells_hash(base_classes, factors_data, vars_indices, factors_nbins, span))
    bits = np.zeros(words, dtype=np.uint64)
    for i in range(n):
        key = np.int64(base_classes[i])
        for k in range(vars_indices.shape[0]):
            v = vars_indices[k]
            code = np.int64(factors_data[i, v])
            if code < 0 or code >= factors_nbins[v]:
                return -1
            key = key * factors_nbins[v] + code
        if key >= span:
            return -1
        bits[key >> 6] |= np.uint64(1) << np.uint64(key & 63)
    total = 0
    for w in range(words):
        x = bits[w]
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        total += int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))
    return total


@njit(cache=True, parallel=True, nogil=True)
def _partition_hashes(cols: np.ndarray, n_codes: int) -> np.ndarray:
    """FNV-1a hash of the first-appearance relabelling of every row of ``cols`` ``(K, n)`` (rows with the same partition get the same hash)."""
    k, n = cols.shape
    out = np.empty(k, dtype=np.uint64)
    for j in prange(k):
        label = np.full(n_codes, -1, dtype=np.int64)
        nxt = 0
        h = np.uint64(14695981039346656037)
        for i in range(n):
            c = cols[j, i]
            if label[c] < 0:
                label[c] = nxt
                nxt += 1
            h = (h ^ np.uint64(label[c])) * np.uint64(1099511628211)
        out[j] = h
    return out


@njit(cache=True, nogil=True, parallel=True)
def _linear_replay_njit(M: np.ndarray, mean: np.ndarray, std_safe: np.ndarray, signs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Replay aggregate of the raw ``(n, m)`` member block: a non-finite member takes its stored mean, the z-score uses the stored mean / std / sign, the row is dotted with ``w``, and a
    non-finite sum is 0."""
    n, m = M.shape
    out = np.empty(n, dtype=np.float64)  # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    for i in prange(n):
        acc = 0.0
        for j in range(m):
            raw = M[i, j]
            a = raw if np.isfinite(raw) else mean[j]
            acc += ((a - mean[j]) / std_safe[j]) * signs[j] * w[j]
        out[i] = acc if np.isfinite(acc) else 0.0
    return out


@njit(cache=True, nogil=True, parallel=True)
def _finite_mean_njit(v: np.ndarray) -> float:
    """Mean of the finite entries of ``v``; 0.0 when there are none."""
    s = 0.0
    c = 0
    for i in prange(v.shape[0]):
        if np.isfinite(v[i]):
            s += v[i]
            c += 1
    return s / c if c > 0 else 0.0


@njit(cache=True, nogil=True, parallel=True)
def _pair_diff_njit(x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
    """``x_a - x_b`` with each source's non-finite rows mean-filled, then the non-finite differences filled by the mean of the finite ones."""
    n = x_a.shape[0]
    a_fill = _finite_mean_njit(x_a)
    b_fill = _finite_mean_njit(x_b)
    out = np.empty(n)
    for i in prange(n):
        u = x_a[i] if np.isfinite(x_a[i]) else a_fill
        w = x_b[i] if np.isfinite(x_b[i]) else b_fill
        out[i] = u - w
    d_fill = _finite_mean_njit(out)
    for i in prange(n):
        if not np.isfinite(out[i]):
            out[i] = d_fill
    return out


@njit(cache=True, nogil=True)
def _per_cat_centered_moments_njit(inverse: np.ndarray, y: np.ndarray, n_cats: int) -> tuple:
    """One-pass-per-stage, numerically-STABLE per-category ``(cnt, mean, m2, m3, m4)`` where
    ``m2/m3/m4`` are sums of CENTRED powers ``(y - mean[cat])**k``, not raw power sums.

    bench-attempt-rejected (2026-08-04): the original per-category moment path here (and its sibling in
    ``_binned_numeric_agg_fe.py``'s ``_derive_cell_stats``) derived skew/kurt from RAW power sums
    (``sum(y)``/``sum(y**2)``/``sum(y**3)``/``sum(y**4)``) via the textbook binomial expansion -- measured
    CATASTROPHICALLY WRONG (errors up to 5.8e13) on categories whose ``y`` has a large mean relative to its
    spread (e.g. offset~1e4, scale~1e-1..1e-3), the classic large-nearly-equal-numbers cancellation this
    project has already hit and fixed twice this session (``_global_stats_all`` in `_binned_numeric_agg_fe.py`,
    the fused bootstrap bundle). Target-encoding a real regression target (price, revenue, counts - rarely
    centred at 0) with ``stats=(...,"skew","kurt")`` hits this exact regime. Two-pass centred accumulation
    (mean first, then ``(y-mean)**k`` directly - no algebraic expansion, no cancellation) matches what scipy's
    own skew/kurtosis do internally, at the SAME O(n) cost (mean pass + one fused centred-power pass)."""
    n = inverse.shape[0]
    # Intentional float64: two-pass centred moments need double precision to avoid cancellation on large offsets
    cnt = np.zeros(n_cats, dtype=np.float64)
    # Intentional float64: two-pass centred moments need double precision to avoid cancellation on large offsets
    s1 = np.zeros(n_cats, dtype=np.float64)
    for i in range(n):
        c = inverse[i]
        cnt[c] += 1.0
        s1[c] += y[i]
    # Intentional float64: two-pass centred moments need double precision to avoid cancellation on large offsets
    mean = np.zeros(n_cats, dtype=np.float64)
    for c in range(n_cats):
        if cnt[c] > 0.0:
            mean[c] = s1[c] / cnt[c]
    # Intentional float64: two-pass centred moments need double precision to avoid cancellation on large offsets
    m2 = np.zeros(n_cats, dtype=np.float64)
    # Intentional float64: two-pass centred moments need double precision to avoid cancellation on large offsets
    m3 = np.zeros(n_cats, dtype=np.float64)
    # Intentional float64: two-pass centred moments need double precision to avoid cancellation on large offsets
    m4 = np.zeros(n_cats, dtype=np.float64)
    for i in range(n):
        c = inverse[i]
        d = y[i] - mean[c]
        d2 = d * d
        m2[c] += d2
        m3[c] += d2 * d
        m4[c] += d2 * d2
    return cnt, mean, m2, m3, m4


@njit(cache=True, nogil=True)
def _code_entropy_njit(codes: np.ndarray) -> tuple:
    """``(entropy in nats, occupied codes, counted rows)`` of non-negative integer ``codes`` in one counting pass, with no per-call count table of numpy temporaries.

    Negative codes are not counted. The entropy is the plug-in ``-sum(p log p)`` over the occupied codes, accumulated in double (an entropy difference needs it)."""
    n = codes.shape[0]
    top = 0
    for i in range(n):
        if codes[i] > top:
            top = codes[i]
    counts = np.zeros(top + 1, dtype=np.int64)
    total = 0
    for i in range(n):
        c = codes[i]
        if c >= 0:
            counts[c] += 1
            total += 1
    h = 0.0  # Intentional float64: entropy and MI are differences of entropies, which need double
    occupied = 0
    if total > 0:
        for k in range(top + 1):
            if counts[k] > 0:
                p = counts[k] / total
                h -= p * np.log(p)
                occupied += 1
    return h, occupied, total


@njit(cache=True, nogil=True, parallel=True)
def _abs_col_corr_njit(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``|Pearson corr|`` of every column of ``M`` (n, p) against ``v`` (n,), one block of 16 columns per thread and no centred copy of ``M``; a constant column, or a non-finite correlation, scores 0.

    Sums in double whatever the input type, as the numpy form's centred products do for double input."""
    n, p = M.shape
    vm = 0.0  # Intentional float64: the centred sums of a correlation square the conditioning of the column
    for i in range(n):
        vm += v[i]
    vm /= n
    vv = 0.0
    for i in range(n):
        d = v[i] - vm
        vv += d * d
    out = np.zeros(p, dtype=np.float64)  # Intentional float64: correlations are sums of squares of centred columns
    width = 16  # columns per task: a row of the block is 128 contiguous bytes of a row-major M, so every cache line fetched is used
    n_blocks = (p + width - 1) // width
    for b in prange(n_blocks):
        j0 = b * width
        j1 = min(p, j0 + width)
        mu = np.zeros(width, dtype=np.float64)  # Intentional float64: centred sums of a correlation
        sxy = np.zeros(width, dtype=np.float64)  # Intentional float64: as above
        sxx = np.zeros(width, dtype=np.float64)  # Intentional float64: as above
        for i in range(n):
            for j in range(j0, j1):
                mu[j - j0] += M[i, j]
        for k in range(j1 - j0):
            mu[k] /= n
        for i in range(n):
            dv = v[i] - vm
            for j in range(j0, j1):
                d = M[i, j] - mu[j - j0]
                sxy[j - j0] += d * dv
                sxx[j - j0] += d * d
        for j in range(j0, j1):
            den = np.sqrt(sxx[j - j0] * vv)
            if den > 0.0:
                r = sxy[j - j0] / den
                if np.isfinite(r):
                    out[j] = abs(r)
    return out


@njit(cache=True, nogil=True, inline="always")
def _count_below(a, x, inclusive):
    """The number of entries of the sorted ``a`` below ``x`` (at or below when ``inclusive``): ``searchsorted`` left (right) by bisection."""
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x or (inclusive and a[mid] == x):
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _distinct_capped(v, cap):
    """The sorted distinct values of ``v`` when there are at most ``cap`` of them, else an empty array (the scan stops at the first value past the cap)."""
    seen = np.empty(cap, dtype=np.float64)  # Intentional float64: distinct values of the float64 column
    d = 0
    for i in range(v.shape[0]):
        x = v[i]
        j = 0
        while j < d and seen[j] != x:
            j += 1
        if j == d:
            if d == cap:
                return seen[:0]
            seen[d] = x
            d += 1
    return np.sort(seen[:d])


@njit(cache=True, nogil=True, parallel=True)
def _codes_by_bisection(v, a, inclusive):
    """``searchsorted(a, v)`` of every element (side right when ``inclusive``, else left), in parallel over the elements."""
    out = np.empty(v.shape[0], dtype=np.int64)
    for i in prange(v.shape[0]):
        out[i] = _count_below(a, v[i], inclusive)
    return out


def x_codes_host(v: np.ndarray, nbins: int = 10) -> np.ndarray:
    """Host codes of a finite double-precision column, equal to ``_wavelet_basis_fe._x_codes``: the rank among the distinct values when there are at most ``nbins`` of them, else the digitize code against the
    ``nbins - 1`` interior linear quantiles. The distinct count stops at the first value past the cap (no full sort of a continuous column); the quantile edges stay numpy's (one partition); the per-element
    code is a parallel bisection.
    """
    v = np.ascontiguousarray(v, dtype=np.float64)  # Intentional float64: the codes are derived from float64 values, as the numpy path does
    u = _distinct_capped(v, int(nbins))
    if u.shape[0]:
        return _codes_by_bisection(v, u, False)  # type: ignore[no-any-return]
    return _codes_by_bisection(v, np.quantile(v, np.linspace(0.0, 1.0, nbins + 1)[1:-1]), True)  # type: ignore[no-any-return]


@njit(cache=True, nogil=True, parallel=True)
def gram_rhs_njit(A: Any, B: Any, nchunk: Any) -> Any:
    """``(A'A, A'B)`` of a double-precision design ``A`` (rows, p) and target ``B`` (rows, t): row chunks summed in parallel over the upper triangle, mirrored at the end.

    Faster than BLAS ``A.T @ A`` for a narrow design on few rows (p up to about 16 at 10k rows); BLAS wins for wide designs.
    """
    n, p = A.shape
    t = B.shape[1]
    G = np.zeros((nchunk, p, p))  # Intentional float64: the Gram matrix squares the design's condition number
    R = np.zeros((nchunk, p, t))  # Intentional float64: right-hand side in the same precision
    step = (n + nchunk - 1) // nchunk
    for c in prange(nchunk):
        r1 = min(n, (c + 1) * step)
        for r in range(c * step, r1):
            for i in range(p):
                a = A[r, i]
                for j in range(i, p):
                    G[c, i, j] += a * A[r, j]
                for k in range(t):
                    R[c, i, k] += a * B[r, k]
    out = G.sum(0)
    for i in range(p):
        for j in range(i):
            out[i, j] = out[j, i]
    return out, R.sum(0)


@njit(cache=True, nogil=True, parallel=True)
def oof_squared_error_njit(design: Any, y: Any, folds: Any, ridge: Any, n_folds: Any, nchunk: Any) -> Any:
    """Per-row out-of-fold squared error of a ridge fit of ``y`` on an intercept and ``design`` (double-precision), folds given by ``folds`` (0..n_folds-1).

    One parallel pass over row chunks accumulates, per fold, the held-out Gram and moment of ``[1, design, y]``; each fold's training system is the total minus its held-out part plus the ridge penalty
    ``ridge * n`` on the slopes, solved with ``np.linalg.solve``; a second parallel pass gives each row's squared error under its own fold's weights. Faster than the BLAS form up to about 64 design columns.
    """
    n, k = design.shape
    p = k + 1
    Hc = np.zeros((nchunk, n_folds, p, p + 1))  # Intentional float64: Gram and moment of the ridge system in double precision
    step = (n + nchunk - 1) // nchunk
    for c in prange(nchunk):
        z = np.empty(p + 1)  # Intentional float64: one row of [1, design, y]
        for r in range(c * step, min(n, (c + 1) * step)):
            f = folds[r]
            z[0] = 1.0
            for i in range(k):
                z[i + 1] = design[r, i]
            z[p] = y[r]
            for i in range(p):
                a = z[i]
                for j in range(i, p + 1):
                    Hc[c, f, i, j] += a * z[j]
    H = Hc.sum(0)
    tot = H.sum(0)
    W = np.empty((n_folds, p))  # Intentional float64: weights in double precision
    for f in range(n_folds):
        A = np.empty((p, p))  # Intentional float64: training Gram of the fold
        rhs = np.empty(p)  # Intentional float64: training moment of the fold
        for i in range(p):
            for j in range(i, p):
                v = tot[i, j] - H[f, i, j]
                A[i, j] = v
                A[j, i] = v
            rhs[i] = tot[i, p] - H[f, i, p]
        for i in range(1, p):
            A[i, i] += ridge * n
        W[f] = np.linalg.solve(A, rhs)
    out = np.empty(n)  # Intentional float64: squared errors in double precision
    for r in prange(n):
        w = W[folds[r]]
        pred = w[0]
        for i in range(k):
            pred += w[i + 1] * design[r, i]
        e = y[r] - pred
        out[r] = e * e
    return out


@njit(cache=True, nogil=True, parallel=True)
def sir_moments_njit(X: Any, lab: Any, n_slices: Any, nchunk: Any) -> Any:
    """Mean, covariance and between-slice covariance of a double-precision matrix ``X`` (rows, p) whose rows carry slice labels ``lab`` in ``0..n_slices-1``: ``(mean, Sigma, M)`` as the SIR fit forms them.

    Two parallel passes over row chunks: the column sums per slice (the mean, the slice means and counts), then the centred cross-products of the upper triangle (mirrored at the end), so the covariance is
    centred before it is summed, as the host's ``Xc.T @ Xc`` is. ``M = sum_h (n_h / n) (mean_h - mean)(mean_h - mean)'`` over the non-empty slices.
    """
    n, p = X.shape
    step = (n + nchunk - 1) // nchunk
    Sc = np.zeros((nchunk, n_slices, p))  # Intentional float64: column sums per slice in double precision
    Cc = np.zeros((nchunk, n_slices))  # Intentional float64: slice counts
    for c in prange(nchunk):
        for r in range(c * step, min(n, (c + 1) * step)):
            h = lab[r]
            Cc[c, h] += 1.0
            for i in range(p):
                Sc[c, h, i] += X[r, i]
    S = Sc.sum(0)
    cnt = Cc.sum(0)
    mean = S.sum(0) / n
    Gc = np.zeros((nchunk, p, p))  # Intentional float64: centred cross-products in double precision
    for c in prange(nchunk):
        z = np.empty(p)  # Intentional float64: one centred row
        for r in range(c * step, min(n, (c + 1) * step)):
            for i in range(p):
                z[i] = X[r, i] - mean[i]
            for i in range(p):
                a = z[i]
                for j in range(i, p):
                    Gc[c, i, j] += a * z[j]
    Sigma = Gc.sum(0) / n
    for i in range(p):
        for j in range(i):
            Sigma[i, j] = Sigma[j, i]
    M = np.zeros((p, p))  # Intentional float64: between-slice covariance in double precision
    for h in range(n_slices):
        if cnt[h] < 1.0:
            continue
        w = cnt[h] / n
        for i in range(p):
            di = S[h, i] / cnt[h] - mean[i]
            for j in range(p):
                M[i, j] += w * di * (S[h, j] / cnt[h] - mean[j])
    return mean, Sigma, M


@njit(cache=True, nogil=True, parallel=True)
def huber_residual_njit(B: Any, y: Any, coef: Any) -> Any:
    """``y - B @ coef`` of a double-precision design ``B`` (rows, d), summed column by column per row, in parallel over the rows."""
    n, d = B.shape
    out = np.empty(n)  # Intentional float64: residuals of a double precision solve
    for i in prange(n):
        s = y[i]
        for k in range(d):
            s -= B[i, k] * coef[k]
        out[i] = s
    return out


@njit(cache=True, nogil=True, parallel=True)
def huber_normal_njit(B: Any, y: Any, resid: Any, rw: Any, has_rw: Any, thr: Any, nchunk: Any) -> Any:
    """Huber-weighted normal equations ``(G, b)`` of a double-precision design ``B`` (rows, d): ``G = sum w x x'`` and ``b = sum w x y`` with ``w = min(1, thr / |resid|) * rw`` (``rw`` read only when ``has_rw``), the
    upper triangle summed over row chunks in parallel and mirrored at the end. ``thr = inf`` gives the plain (``rw``-weighted) normal equations."""
    n, d = B.shape
    step = (n + nchunk - 1) // nchunk
    Gc = np.zeros((nchunk, d, d))  # Intentional float64: weighted Gram in double precision
    bc = np.zeros((nchunk, d))  # Intentional float64: weighted moment in double precision
    for c in prange(nchunk):
        for i in range(c * step, min(n, (c + 1) * step)):
            a = abs(resid[i])
            w = thr / a if a > thr else 1.0
            if has_rw:
                w *= rw[i]
            if not w > 0.0:
                w = 0.0
            wy = w * y[i]
            for p in range(d):
                wp = w * B[i, p]
                bc[c, p] += B[i, p] * wy
                for q in range(p, d):
                    Gc[c, p, q] += wp * B[i, q]
    G = Gc.sum(0)
    for p in range(d):
        for q in range(p):
            G[p, q] = G[q, p]
    return G, bc.sum(0)
