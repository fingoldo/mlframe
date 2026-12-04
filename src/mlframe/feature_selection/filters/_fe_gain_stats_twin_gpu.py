"""GPU twin of the plug-in MI functions of ``_fe_gain_stats``: ``pointwise_mi``, ``plugin_mi_of_codes`` and ``paired_gain_se``.

Three fused kernels. ``pmi_count`` takes one thread per row and builds the joint counts and both marginals with integer atomics (exact).
``pmi_rows`` takes one thread per row and writes the pointwise MI ``log(joint * n / (px * py))`` of the row's own cell. ``pmi_diff`` writes the
per-row difference of the pointwise MIs of two code sets in one launch. The mean and the standard deviation are a single reduction each over
the row vector. Arithmetic is in the ``{REAL}`` type, one compiled module per type. Returns ``None`` when no CUDA device is present.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it. The joint tables are (codes x target classes).
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading

_SRC = r"""
// one thread per row: joint count of (codes[i], y[i]) and the two marginal counts; out-of-range codes raise a flag and are not counted
extern "C" __global__ void pmi_count(const long long* __restrict__ codes, const long long* __restrict__ y_codes, const long long n,
        const long long n_codes, const long long ky, unsigned long long* __restrict__ joint, unsigned long long* __restrict__ px,
        unsigned long long* __restrict__ py, int* __restrict__ bad)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long c = codes[i], t = y_codes[i];
    if (c < 0 || c >= n_codes || t < 0 || t >= ky) { atomicOr(bad, 1); return; }
    atomicAdd(&joint[c * ky + t], 1ULL);
    atomicAdd(&px[c], 1ULL);
    atomicAdd(&py[t], 1ULL);
}

// one thread per row: the pointwise MI of the row's occupied cell, in {REAL}
extern "C" __global__ void pmi_rows_{REAL}(const long long* __restrict__ codes, const long long* __restrict__ y_codes, const long long n,
        const long long ky, const unsigned long long* __restrict__ joint, const unsigned long long* __restrict__ px,
        const unsigned long long* __restrict__ py, const {REAL} total, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long c = codes[i], t = y_codes[i];
    const {REAL} jt = ({REAL})joint[c * ky + t];
    out[i] = log(jt * total / (({REAL})px[c] * ({REAL})py[t]));
}

// one thread per row: pointwise MI of the candidate minus pointwise MI of the baseline, both over the same y
extern "C" __global__ void pmi_diff_{REAL}(const long long* __restrict__ cand, const long long* __restrict__ base,
        const long long* __restrict__ y_codes, const long long n, const long long ky, const unsigned long long* __restrict__ jc,
        const unsigned long long* __restrict__ pxc, const unsigned long long* __restrict__ pyc, const {REAL} total_c,
        const unsigned long long* __restrict__ jb, const unsigned long long* __restrict__ pxb, const unsigned long long* __restrict__ pyb,
        const {REAL} total_b, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long t = y_codes[i];
    const long long cc = cand[i], cb = base[i];
    const {REAL} vc = log(({REAL})jc[cc * ky + t] * total_c / (({REAL})pxc[cc] * ({REAL})pyc[t]));
    const {REAL} vb = log(({REAL})jb[cb * ky + t] * total_b / (({REAL})pxb[cb] * ({REAL})pyb[t]));
    out[i] = vc - vb;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> "tuple[Any, Any, Any]":
    """``(pmi_count, pmi_rows, pmi_diff)`` compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function("pmi_count"), mod.get_function(f"pmi_rows_{real}"), mod.get_function(f"pmi_diff_{real}"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _counts(cp: Any, count_k: Any, codes: Any, n_codes: int, y_codes: Any, ky: int) -> "tuple[Any, Any, Any, Any, Any, int]":
    """``(codes, y, joint, px, py, n)`` device arrays of one code set after the count kernel; raises ``ValueError`` on an out-of-range code."""
    c = cp.ascontiguousarray(cp.asarray(codes, dtype=cp.int64).ravel())
    t = cp.ascontiguousarray(cp.asarray(y_codes, dtype=cp.int64).ravel())
    n = int(c.shape[0])
    if int(t.shape[0]) != n:
        raise ValueError("pointwise_mi_dev: codes and y_codes must have the same length")
    joint = cp.zeros(int(n_codes) * int(ky), dtype=cp.uint64)
    px = cp.zeros(int(n_codes), dtype=cp.uint64)
    py = cp.zeros(int(ky), dtype=cp.uint64)
    bad = cp.zeros(1, dtype=cp.int32)
    if n:
        threads = threads_for(count_k, n)
        count_k(((n + threads - 1) // threads,), (threads,), (c, t, cp.int64(n), cp.int64(int(n_codes)), cp.int64(int(ky)), joint, px, py, bad))
    if int(bad.get()[0]):
        raise ValueError("pointwise_mi_dev: a code lies outside its range")
    return c, t, joint, px, py, n


def _val_dtype(cp: Any, real: str) -> Any:
    """The device float type of ``real``."""
    return cp.dtype(cp.float64 if real == "double" else cp.float32)  # Intentional float64: the twin's statistic is compared with the host at double precision


def pointwise_mi_dev(codes: Any, n_codes: int, y_codes: Any, ky: int, real: str = "double") -> "Optional[Any]":
    """Device twin of ``pointwise_mi(codes, n_codes, y_codes, ky)``: per-row pointwise MI as a device vector of the ``real`` type, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    count_k, rows_k, _ = _kernels(cp, real)
    c, t, joint, px, py, n = _counts(cp, count_k, codes, n_codes, y_codes, ky)
    out = cp.empty(n, dtype=_val_dtype(cp, real))
    if n:
        threads = threads_for(rows_k, n)
        rows_k(((n + threads - 1) // threads,), (threads,), (c, t, cp.int64(n), cp.int64(int(ky)), joint, px, py, _val_dtype(cp, real).type(n), out))
    return out


def plugin_mi_of_codes_dev(codes: Any, n_codes: int, y_codes: Any, ky: int, real: str = "double") -> "Optional[float]":
    """Device twin of ``plugin_mi_of_codes``: the plug-in MI in nats as a float, or ``None`` without CUDA."""
    pm = pointwise_mi_dev(codes, n_codes, y_codes, ky, real)
    return None if pm is None else float(pm.mean())


def paired_gain_se_dev(cand_codes: Any, base_codes: Any, y_codes: Any, ky: int, n_codes: int = 10, real: str = "double") -> "Optional[float]":
    """Device twin of ``paired_gain_se``: the standard error of the per-row difference of the two pointwise MIs, as a float, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    count_k, _, diff_k = _kernels(cp, real)
    cc, t, jc, pxc, pyc, n = _counts(cp, count_k, cand_codes, n_codes, y_codes, ky)
    cb, _, jb, pxb, pyb, _ = _counts(cp, count_k, base_codes, n_codes, y_codes, ky)
    d = cp.empty(n, dtype=_val_dtype(cp, real))
    if n:
        vt = _val_dtype(cp, real).type
        threads = threads_for(diff_k, n)
        diff_k(((n + threads - 1) // threads,), (threads,), (cc, cb, t, cp.int64(n), cp.int64(int(ky)), jc, pxc, pyc, vt(n), jb, pxb, pyb, vt(n), d))
    return float(d.std() / cp.sqrt(_val_dtype(cp, real).type(n)))


__all__ = ["pointwise_mi_dev", "plugin_mi_of_codes_dev", "paired_gain_se_dev"]
