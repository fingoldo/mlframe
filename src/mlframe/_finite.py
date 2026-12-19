"""``np.isfinite(a).all()`` without the boolean temporary.

``np.isfinite(a).all()`` builds an ``a``-sized boolean array and then reduces it: a 100000 x 123 float32 block of the honest null's device presort made a 12 MB temporary per block, a
100000-row column 100 KB per check, and the fit runs such checks thousands of times. :func:`all_finite` scans a numpy float array once, without allocating, and stops at the first value
that is not finite; a large array is scanned in parallel chunks. Any other argument (a cupy or pandas object, a scalar, an object / float16 / datetime array) gets the numpy expression
itself, so every caller sees the answer it saw before. A leaf module (numpy and numba only), importable from anywhere in the package.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange

#: Values per parallel chunk; arrays up to twice this are scanned on the calling thread.
_CHUNK = 1 << 16


@njit(nogil=True, cache=True)
def _all_finite_serial(v: np.ndarray) -> bool:
    """Whether every value of the 1-D float array ``v`` is finite, stopping at the first that is not."""
    for i in range(v.shape[0]):
        if not np.isfinite(v[i]):
            return False
    return True


@njit(nogil=True, cache=True, parallel=True)
def _all_finite_chunks(v: np.ndarray) -> bool:
    """:func:`_all_finite_serial` of a long ``v`` in parallel chunks; a chunk stops at its first non-finite value, and the others stop at their next check once one has found one."""
    n = v.shape[0]
    nb = (n + _CHUNK - 1) // _CHUNK
    bad = np.zeros(nb, dtype=np.uint8)
    found = np.zeros(1, dtype=np.uint8)
    for b in prange(nb):
        if found[0]:
            continue
        for i in range(b * _CHUNK, min(n, (b + 1) * _CHUNK)):
            if not np.isfinite(v[i]):
                bad[b] = 1
                found[0] = 1
                break
    for b in range(nb):
        if bad[b]:
            return False
    return True


def _numpy_answer(a: Any) -> Any:
    """``np.isfinite(a).all()`` as a python bool when it is a single verdict; a DataFrame's per-column Series is handed back as numpy gives it."""
    r = np.isfinite(a).all()
    return bool(r) if getattr(r, "ndim", 0) == 0 else r


def all_finite(a: Any) -> Any:
    """``np.isfinite(a).all()``: a numpy float32 / double array is scanned without the boolean temporary (in parallel chunks when long), an integer or boolean array is finite,
    and anything else is answered by the numpy expression itself (a single verdict as a python bool)."""
    if type(a) is not np.ndarray:
        return _numpy_answer(a)
    kind = a.dtype.kind
    if kind in "iub":
        return True
    # Intentional float64: dtype dispatch, not a cast
    if a.dtype != np.float32 and a.dtype != np.float64:
        return _numpy_answer(a)
    if a.size == 0:
        return True
    if a.ndim != 1:
        if not (a.flags.c_contiguous or a.flags.f_contiguous):
            return _numpy_answer(a)
        a = a.ravel(order="K")  # a view of a contiguous array: the order of the values does not change the answer
    if a.shape[0] <= 2 * _CHUNK:
        return bool(_all_finite_serial(a))
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():  # callers run on thread pools
        return bool(_all_finite_chunks(a))
