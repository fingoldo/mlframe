"""Pinned-memory policy for cupy host-to-device uploads.

``cp.asarray(numpy_array)`` stages the upload through a page-locked (pinned) host buffer of the array's size, taken from cupy's pinned pool.
Two problems with that default on a RAM-tight host:

* When ``cudaHostAlloc`` fails, the Windows driver can report ``cudaErrorAlreadyMapped`` instead of ``cudaErrorMemoryAllocation``. cupy
  falls back to a synchronous pageable copy only on the latter, so the upload raised and every GPU MI batch of a wide fit failed.
* Staging is an extra host copy into a freshly page-locked buffer; measured on a pageable numpy source, it is slower than the pageable copy
  at every size (1 MB 0.31 vs 0.24 ms, 16 MB 4.84 vs 3.31 ms, 128 MB 32.8 vs 23.1 ms), and the pool keeps the locked, unswappable blocks.

The policy wraps cupy's pinned allocator: requests above ``MLFRAME_PINNED_STAGING_MAX_MB`` and any failed allocation are
reported as ``cudaErrorMemoryAllocation``, which makes cupy take its own synchronous-copy path. The default cap is 0: staging was slower at
every measured size, so pinned memory is kept for sources that are page-locked from the start (no staging copy), where it can be faster.

The synchronous copy does not always return at once: a pageable upload above about 2 MB waits until the GPU queue ahead of it has drained (2048 KB returned
in 0.28 ms and 3072 KB in 603 ms behind 0.6 s of queued kernels; a pinned 16 MB upload returned in 1.4 ms). Staging everything did not pay at the fit level
all the same: 100000 x 1000 warm cooled fits, cap 1024 MB against 0, took 149.6 / 147.5 s against 153.0 s (inside the run-to-run spread) with GPU
utilisation 54.6 % against 57.1 % and 160-690 MB more host RAM at the low point, so the cap stays 0.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from mlframe.utils.env_flags import env_int
from mlframe.utils.warning_filters import install_filter_once

logger = logging.getLogger(__name__)

_CUDA_ERROR_MEMORY_ALLOCATION = 2
_installed = False
_install_lock = threading.Lock()
_PINNED_POOL: list = []  # the pinned pool of the policy and of the explicit buffers (one entry once made)


def _make_pool(pinned_memory):
    """The pinned pool the wrapper draws from (a function so tests can substitute a failing pool)."""
    return pinned_memory.PinnedMemoryPool()


def install_pinned_policy() -> None:
    """Install the pinned-allocator wrapper once per process (no-op without cupy or a device)."""
    if _installed:
        return
    with _install_lock:
        if not _installed:
            _install_locked()


def _install_locked() -> None:
    """Do the install under ``_install_lock``; the flag is set only once the work finished (a failed import leaves it unset so the next call retries)."""
    global _installed
    try:
        import cupy as cp
        from cupy.cuda import pinned_memory
        from cupy_backends.cuda.api import runtime
    except Exception as e:  # nosec B110 - no cupy means no pinned uploads to manage
        logger.debug("pinned policy not installed: %s", e)
        return
    cap = env_int("MLFRAME_PINNED_STAGING_MAX_MB", 0, minimum=0) << 20
    pool = _pool(pinned_memory)

    def _alloc(nbytes: int):
        """Pinned block from the pool, or the out-of-memory status that sends cupy to its synchronous pageable copy."""
        if nbytes > cap:
            raise runtime.CUDARuntimeError(_CUDA_ERROR_MEMORY_ALLOCATION)
        try:
            return pool.malloc(nbytes)
        except runtime.CUDARuntimeError as e:
            logger.debug("pinned staging of %d bytes failed (%s); synchronous copy instead", nbytes, e)
            raise runtime.CUDARuntimeError(_CUDA_ERROR_MEMORY_ALLOCATION) from e

    cp.cuda.set_pinned_memory_allocator(_alloc)
    # cupy warns on every synchronous fallback; here it is the chosen path, not a degradation.
    install_filter_once("ignore", message="Using synchronous transfer as pinned memory")
    _installed = True


def _pool(pinned_memory: Any) -> Any:
    """The one pinned pool of the process (made on first use, under ``_install_lock`` for a first use outside the install)."""
    if not _PINNED_POOL:
        _PINNED_POOL.append(_make_pool(pinned_memory))
    return _PINNED_POOL[0]


def alloc_pinned(nbytes: int) -> Any:
    """Page-locked host memory for a buffer its caller fills or reads itself (a staging buffer of its own, a D2H target), from the policy's pool and not subject to the staging cap.

    The cap is for cupy's implicit staging copy of a pageable source (see the module docstring); with it installed ``cupy.cuda.alloc_pinned_memory`` and ``cupyx.empty_pinned`` go through the
    capped allocator and failed for every request at the default cap of 0, so a deliberate page-locked buffer (the MDLP presort's, the resident materialise's double-buffered D2H) never got one.
    Raises cupy's ``CUDARuntimeError`` when the memory cannot be locked."""
    from cupy.cuda import pinned_memory

    with _install_lock:
        pool = _pool(pinned_memory)
    return pool.malloc(int(nbytes))


def empty_pinned(shape: "int | tuple[int, ...]", dtype: Any) -> "np.ndarray":
    """``cupyx.empty_pinned(shape, dtype)`` from :func:`alloc_pinned`: a numpy array in page-locked memory whatever the staging policy."""
    import numpy as np

    dtype = np.dtype(dtype)
    dims: tuple[int, ...] = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)
    count = int(np.prod(dims)) if dims else 1
    mem = alloc_pinned(max(1, count * dtype.itemsize))
    return np.frombuffer(mem, dtype=dtype, count=count).reshape(dims)


__all__ = ["alloc_pinned", "empty_pinned", "install_pinned_policy"]
