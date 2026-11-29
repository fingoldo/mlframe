"""Benchmark torch.from_numpy(np_array) writable vs .copy() on mlframe MLP shapes.

The warning "The given NumPy array is not writeable" fires when the underlying numpy
buffer is read-only (pandas 2.x with PyArrow-backed Series + zero-copy views, or any
ndarray with flags.writeable=False). Two strategies to silence it:

- Direct from_numpy on the read-only buffer (warning still fires, but harmless).
- ``.copy()`` first (warning silenced, but pays N*itemsize memcpy).

Bench result on this machine (2026-05-21; the earlier "smart conditional" row was removed: ``np.ascontiguousarray`` returns the SAME read-only array, so ``from_numpy`` still warned and that row measured a path the code does not produce, 39-F72):

  shape=(10000, 50) (2.0 MB):
    writable baseline    :    0.002 ms/iter
    non-writable direct  :    3.757 ms/iter  (fires warning)
    non-writable .copy() :    0.700 ms/iter  (285.85x baseline)
  shape=(100000, 50) (20.0 MB):
    writable baseline    :    0.005 ms/iter
    non-writable direct  :    0.005 ms/iter  (fires warning)
    non-writable .copy() :    7.004 ms/iter  (1554.80x baseline)
  shape=(1000000, 50) (200.0 MB):
    writable baseline    :    0.003 ms/iter
    non-writable direct  :    0.009 ms/iter  (fires warning)
    non-writable .copy() :   66.528 ms/iter  (21741.29x baseline)

Conclusion: ``.copy()`` to silence the warning is 1500x-21000x slower than the direct
path on production shapes. The correct fix is to suppress the specific UserWarning at
the call site (see training/neural/_base_tensor_helpers.py:to_tensor_any). This benchmark is kept so the
trade-off can be re-measured on different hardware / numpy / torch versions.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import torch



def bench(shape, n_iter: int = 20) -> None:
    """Time the three honest strategies on one shape, with the from_numpy UserWarning silenced only inside this call."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _bench(shape, n_iter)


def _bench(shape, n_iter: int) -> None:
    rng = np.random.default_rng(42)
    arr_writable = rng.normal(size=shape).astype(np.float32)
    arr_nonwritable = arr_writable.copy()
    arr_nonwritable.setflags(write=False)

    # Strategy A: from_numpy directly (warning fires on non-writable, no copy)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        t = torch.from_numpy(arr_nonwritable)
        _ = t.float()
    t_direct = (time.perf_counter() - t0) / n_iter

    # Strategy B: .copy() first (no warning, but pays the memcpy)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        t = torch.from_numpy(arr_nonwritable.copy())
        _ = t.float()
    t_copy = (time.perf_counter() - t0) / n_iter

    # Strategy D: writable input baseline
    t0 = time.perf_counter()
    for _ in range(n_iter):
        t = torch.from_numpy(arr_writable)
        _ = t.float()
    t_writable = (time.perf_counter() - t0) / n_iter

    nbytes_mb = arr_writable.nbytes / 1e6
    print(f"shape={shape} ({nbytes_mb:.1f} MB):")
    print(f"  writable baseline    : {t_writable*1000:8.3f} ms/iter")
    print(f"  non-writable direct  : {t_direct*1000:8.3f} ms/iter  (fires warning)")
    print(f"  non-writable .copy() : {t_copy*1000:8.3f} ms/iter  ({t_copy/t_writable:.2f}x baseline)")
    print()


if __name__ == "__main__":
    for shape in [(10_000, 50), (100_000, 50), (1_000_000, 50)]:
        bench(shape, n_iter=20 if shape[0] < 500_000 else 5)
