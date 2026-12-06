"""GPU twin of ``_pair_residual_screen._score_pairs``: for each pair of binned variables, the t statistic of the odd-row reduction of the squared residual
by the even-row cell means of the pair, in one fused launch.

One thread per pair. The thread accumulates the even-row cell sums and counts of its pair in a scratch row of the device (``n_bins**2`` cells),
then runs the same Welford pass over the odd rows as the host, and writes the t statistic. A pair with fewer than two odd rows scores 0, and a zero
standard error scores ``mean * 1e300``, as on the host. Returns None when no CUDA device is available, so the host path stays.

Type-generic source: ``{REAL}`` is the type of the residual, the cell sums and the statistic; it is double because the statistic is compared with a
threshold that the host decides in double (``_score_pairs`` is double throughout).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void score_pairs_{REAL}(const long long* __restrict__ Q, const long long nrows, const {REAL}* __restrict__ resid,
                                             const unsigned char* __restrict__ even, const long long* __restrict__ pairs, const long long P,
                                             const long long n_bins, const {REAL} shrink, {REAL}* __restrict__ scratch, {REAL}* __restrict__ out)
{
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= P) return;
    const long long a = pairs[2 * k];
    const long long b = pairs[2 * k + 1];
    const long long nb2 = n_bins * n_bins;
    {REAL}* s = scratch + k * 2 * nb2;
    {REAL}* c = s + nb2;
    for (long long t = 0; t < nb2; ++t) {
        s[t] = ({REAL})0;
        c[t] = ({REAL})0;
    }
    for (long long i = 0; i < nrows; ++i) {
        if (even[i]) {
            const long long cell = Q[a * nrows + i] * n_bins + Q[b * nrows + i];
            s[cell] += resid[i];
            c[cell] += ({REAL})1;
        }
    }
    {REAL} m1 = ({REAL})0;
    {REAL} m2 = ({REAL})0;
    long long cnt = 0;
    for (long long i = 0; i < nrows; ++i) {
        if (!even[i]) {
            const long long cell = Q[a * nrows + i] * n_bins + Q[b * nrows + i];
            const {REAL} mc = s[cell] / (c[cell] + shrink);
            const {REAL} e = resid[i];
            const {REAL} d = e * e - (e - mc) * (e - mc);
            cnt += 1;
            const {REAL} delta = d - m1;
            m1 += delta / (({REAL})cnt);
            m2 += delta * (d - m1);
        }
    }
    {REAL} result = ({REAL})0;
    if (cnt > 1) {
        const {REAL} var = fmax(m2 / (({REAL})cnt), ({REAL})0);
        const {REAL} se = sqrt(var / (({REAL})cnt));
        result = (se > ({REAL})0) ? m1 / se : m1 * ({REAL})1e300;
    }
    out[k] = result;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real``; only ``"double"`` is requested (see the module docstring)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("1e300", "1e30f" if real == "float" else "1e300"), options=("--std=c++14",)).get_function(f"score_pairs_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def score_pairs_gpu(Q: Any, resid: Any, even: Any, pairs: Any, n_bins: int, shrink: float) -> "np.ndarray | None":
    """Device form of ``_score_pairs(Q, resid, even, pairs, n_bins, shrink)``: the ``(P,)`` host array of t statistics, or None without a CUDA device
    or without room for the per-pair scratch (``P * 2 * n_bins**2`` doubles, capped at half the free device memory)."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    real = "double"
    # Intentional float64: the residual and the cell sums are accumulated in double, as the host Welford pass is
    Q_h = np.ascontiguousarray(np.asarray(Q, dtype=np.int64))
    # Intentional float64: the residual and the cell sums are accumulated in double, as the host Welford pass is
    resid_h = np.ascontiguousarray(np.asarray(resid, dtype=np.float64).ravel())
    even_h = np.ascontiguousarray(np.asarray(even, dtype=np.bool_).ravel()).view(np.uint8)
    pairs_h = np.ascontiguousarray(np.asarray(pairs, dtype=np.int64).reshape(-1, 2))
    P = int(pairs_h.shape[0])
    nb2 = int(n_bins) * int(n_bins)
    if P == 0:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    free_bytes, _ = cp.cuda.runtime.memGetInfo()
    # Intentional float64: the scratch holds the cell sums and counts in double, as the host does
    if P * 2 * nb2 * 8 > free_bytes // 2:
        return None
    Qd = cp.asarray(Q_h)
    rd = cp.asarray(resid_h)
    ed = cp.asarray(even_h)
    pd = cp.asarray(pairs_h)
    # Intentional float64: the per-pair scratch of cell sums and counts is double, as the host arrays are
    scratch = cp.zeros(P * 2 * nb2, dtype=cp.float64)
    # Intentional float64: the statistic is returned in double, as the host returns it
    out = cp.empty(P, dtype=cp.float64)
    k = _kernel(cp, real)
    threads = threads_for(k, P)
    k(
        ((P + threads - 1) // threads,),
        (threads,),
        (Qd, np.int64(Q_h.shape[1]), rd, ed, pd, np.int64(P), np.int64(n_bins), np.float64(shrink), scratch, out),  # Intentional float64: the twin's statistic is compared with the host at double precision
    )
    return out.get()  # type: ignore[no-any-return]


__all__ = ["score_pairs_gpu"]
