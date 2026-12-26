"""One thread at a time inside a numba ``parallel=True`` region.

numba's default threading layer is not safe to enter concurrently from several Python threads. On Linux that mostly goes unnoticed; on macOS it aborts the
process outright -- mlframe's first three-OS CI run crashed 92 xdist workers with ``Fatal Python error: Aborted``, every faulthandler dump showing multiple pool
threads stopped at the same ``parallel=True`` call site.

This repository has several places where that can happen: a ``ThreadPoolExecutor`` fans work out over columns or feature pairs, and each worker's path reaches a
prange kernel. A static scan found eleven such paths across five modules, so the remedy belongs in one place rather than at each call site -- and
``tests/test_meta/test_no_unguarded_nested_parallel.py`` fails on a twelfth appearing unguarded.

Serialising ENTRY costs little: the kernel already parallelises across every core internally, so a second thread waiting to enter is a thread that had no cores
to run on anyway. Everything OUTSIDE the kernel -- sorting, binning, candidate counting, cache lookups -- keeps overlapping, which is where the measured
speedups of these fan-outs actually come from.

Reentrant on purpose: shared dispatchers guard themselves at their own boundary (the module's own guidance), and callers a few hops up sometimes ALSO guard the
same call for defense-in-depth or because the call graph isn't obvious from the caller's vantage point. A plain ``Lock`` would deadlock the SAME thread against
its own outer acquisition the moment two such guards nest -- confirmed directly (fit_pair_ prewarp_als wrapping build_basis_matrix, and
_dispatch_batch_mi_with_noise_gate wrapping the GPU-resident path's own inner guard, both hung immediately under test). An ``RLock`` costs nothing extra here:
the guarantee that matters is "no two DIFFERENT threads inside at once", and re-entry from the thread already holding it is by definition still only one thread
inside.
"""

from __future__ import annotations

import contextlib
import threading
import logging

logger = logging.getLogger(__name__)

__all__ = ["concurrent_entry_ok", "parallel_kernel_entry", "pin_requested_threading_layer"]

#: Process-wide, deliberately: numba's threading layer is a process-wide resource, so a per-module lock
#: would let two different fan-outs enter it at the same time and reproduce the crash between them.
#: RLock, not Lock: see the reentrancy note above -- nested guards on the SAME thread must not deadlock.
_ENTRY_LOCK: "threading.RLock | None" = None
_ONCE_GUARD = threading.Lock()


def _entry_lock() -> threading.RLock:
    """The one process-wide RLock, created under a guard so concurrent first callers all receive the same object.

    ``lru_cache`` does not serialise its first call, so two threads could each build an RLock and keep different ones.
    """
    global _ENTRY_LOCK
    with _ONCE_GUARD:
        if _ENTRY_LOCK is None:
            _ENTRY_LOCK = threading.RLock()
        return _ENTRY_LOCK


_LAYER_PROBE = None


def _layer_probe_kernel():
    """The smallest ``prange`` kernel, compiled once at module scope with ``cache=True``: compiling and running it makes numba pick its threading layer. A closure
    defined inside the probe could not be cached on disk, so every process paid a 1.4 s compile at the start of a fit while the device waited."""
    global _LAYER_PROBE
    if _LAYER_PROBE is None:
        from numba import njit, prange

        @njit(parallel=True, cache=True)
        def _layer_probe(a):  # pragma: no cover - compiled, not traced
            """Sum of ``a`` in a ``prange`` loop."""
            s = 0.0
            for i in prange(a.size):
                s += a[i]
            return s

        _LAYER_PROBE = _layer_probe
    return _LAYER_PROBE


def _layer_allows_concurrent_entry() -> bool:
    """Whether numba's ACTIVE threading layer is one that tolerates several Python threads inside ``parallel=True`` regions at once.

    The Intel TBB layer does (its scheduler is a shared, thread-safe pool); ``workqueue``, numba's fallback, does not, and the OpenMP layer depends on the runtime. The layer is only chosen when the first
    parallel kernel is compiled, so a tiny one is compiled here to ask. ``MLFRAME_NUMBA_PARALLEL_GUARD=always`` keeps the lock whatever the layer (the previous behaviour); the answer is computed once.
    """
    import os

    if os.environ.get("MLFRAME_NUMBA_PARALLEL_GUARD", "").strip().lower() == "always":
        return False
    try:
        import numba
        import numpy as np

        _layer_probe_kernel()(np.ones(8))
        return str(numba.threading_layer()) == "tbb"
    except Exception as _silent_exc:
        logger.warning("numba threading-layer probe failed (%r); the parallel kernels keep the entry lock", _silent_exc)
        return False


_CONCURRENT_ENTRY_OK: "bool | None" = None


def _concurrent_entry_ok() -> bool:
    """Cached :func:`_layer_allows_concurrent_entry`; the probe compiles a kernel, so concurrent first callers run it once."""
    global _CONCURRENT_ENTRY_OK
    with _ONCE_GUARD:
        if _CONCURRENT_ENTRY_OK is None:
            _CONCURRENT_ENTRY_OK = _layer_allows_concurrent_entry()
        return _CONCURRENT_ENTRY_OK


def _reset_concurrent_entry_ok() -> None:
    """Forget the cached threading-layer answer so the next :func:`_concurrent_entry_ok` asks again (tests force the answer through the environment)."""
    global _CONCURRENT_ENTRY_OK
    with _ONCE_GUARD:
        _CONCURRENT_ENTRY_OK = None


_concurrent_entry_ok.cache_clear = _reset_concurrent_entry_ok  # type: ignore[attr-defined]  # the ``functools.cache`` spelling the callers of a cached probe expect


def concurrent_entry_ok() -> bool:
    """Whether several threads may be inside ``parallel=True`` regions at once: what code asks before it starts a thread whose peers do not hold the guard."""
    return _concurrent_entry_ok()


def pin_requested_threading_layer() -> None:
    """Load the numba threading layer the environment asked for NOW, before a library can silently change the request.

    ``pynndescent`` (and ``umap-learn`` through it) rewrites ``numba.config.THREADING_LAYER`` at import: when ``NUMBA_THREADING_LAYER=omp`` and numba's ``tbbpool`` cannot be imported -- always the case on
    macOS arm64, where PyPI has no tbb wheel -- it sets ``workqueue``. The layer is chosen once, at the first parallel compile or cached-kernel load, so a process that imported pynndescent first ran the
    non-thread-safe ``workqueue`` layer although the job asked for ``omp``, and aborted with "Concurrent access has been detected". Launching the layer first makes the choice final. Call this before importing
    such a library; it does nothing when no concrete layer is requested, and a layer that cannot load is left to numba to report at the first kernel call.
    """
    import os

    requested = os.environ.get("NUMBA_THREADING_LAYER", "").strip().lower()
    if requested not in ("omp", "tbb", "workqueue"):
        return
    try:
        from numba.np.ufunc import parallel as _numba_parallel

        _numba_parallel._launch_threads()
    except Exception as _silent_exc:
        logger.warning("could not pre-load the requested numba threading layer %r (%r); numba will choose at the first parallel kernel", requested, _silent_exc)


def parallel_kernel_entry() -> "contextlib.AbstractContextManager[object]":
    """The context to hold while calling a ``parallel=True`` kernel from a thread that may not be alone.

    Used as ``with parallel_kernel_entry(): out = some_prange_kernel(...)``. With a thread-safe threading layer (TBB) it is a no-op, so concurrent stages do overlap their parallel kernels; otherwise it is the
    process-wide RLock: reentrant (the same thread may hold it across nested guarded calls without deadlocking), and a DIFFERENT thread blocks until every level on the holding thread exits.
    """
    if _concurrent_entry_ok():
        return contextlib.nullcontext()
    return _entry_lock()
