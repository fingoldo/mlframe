"""GPU twin of the O(n p) part of the lasso / elastic-net pre-selection: NaN scrub, z-scoring, centring and the Gram products of the design matrix.

``_elastic_net_cd.elastic_net_coef`` already runs the coordinate descent on the Gram matrix ``G = Xc^T Xc`` and ``q = Xc^T yc`` (a sweep costs O(p^2), independent of the row count), so the part that grows with ``n`` is
all that is left on the host: the scrub and standardisation of the stacked design (about 55 % of 0.53 s at 100000 x 200), the centring copy and the BLAS Gram product. Here those run on the device in row blocks:

1. the column means of the scrubbed design (one fused reduction, double precision),
2. one fused elementwise pass that scrubs, centres and writes the block as float32, then the Gram ``Z^T Z`` and ``Z^T Y`` through cuBLAS, accumulated in double precision across blocks,
3. with ``standardize``, the z-scoring in Gram space (the diagonal of the centred Gram is ``n`` times each variance).

The block is centred before the gemm, so the centred Gram needs no correction term and a column with a large offset keeps its accuracy. Only ``G`` (p x p) and ``Q`` (p x k)
come back; the coordinate descent then runs on the host through the same ``_cd_gram_kernel``. A design that fits the room is uploaded once and the passes read the resident copy; a larger one is streamed in row blocks
sized from the bytes a block needs against the room (``fit_items``) and uploaded once per pass. The Gram in float32 is accurate to about 1e-6 relative to its diagonal; the coefficients and the ranking by ``|coef|`` agree
with the host result to that level (``tests/feature_selection/fe/test_elastic_net_gram_twin.py``), which is the equivalence the project asks of its device twins.

Win axis: rows above a few thousand, any column count the Gram form takes (``_GRAM_MAX_COLUMNS``). Measured on the 1050 Ti, host against device at 100000 x 200: 0.46 s against 0.07 s (the host-to-device copy of the
double-precision design is about 40 % of the device time; the design is uploaded in double precision because a float32 upload loses the digits of a column with a large offset).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

#: Bytes of device memory one cell of the design needs beside its block: the float64 upload and the float32 block handed to the gemm.
_BYTES_PER_CELL = 8 + 4
#: Factor on the per-row figure for what the figure does not list (the gemm workspace, the sibling stages that allocate in the same pool).
_TEMP_SLACK = 1.5
_MIN_BLOCK_ROWS = 1024

_KERNELS: "dict[str, Any]" = {}
_KERNELS_LOCK = threading.Lock()


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernels of the twin (built once per process). A non-finite entry of the design counts as zero, as in the host's ``np.where(np.isfinite(X), X, 0.0)``, inside each kernel, so no scrubbed double copy of the design is ever written.

    ``sum``: column sums of the scrubbed design. ``z``: the centred, scaled, scrubbed block written straight as float32 for the gemm. (The expression form of the same passes took
    59 ms of device time per call at 100000 x 200 against about 40 ms here, ``nvprof --print-gpu-trace``.)"""
    with _KERNELS_LOCK:
        ker = _KERNELS.get(name)
        if ker is None:
            ker = _KERNELS[name] = _build_kernel(cp, name)
    return ker


def _build_kernel(cp: Any, name: str) -> Any:
    """The compiled kernel ``name`` (see ``_kernel``)."""
    if name == "sum":
        ker = cp.ReductionKernel("float64 x", "float64 y", "isfinite(x) ? x : 0.0", "a + b", "y = a", "0", "elastic_net_sum")  # Intentional float64: double-precision accumulators and statistics of the Gram (the gemm itself runs in float32 on the centred block)
    else:
        ker = cp.ElementwiseKernel("float64 x, float64 m, float64 s", "float32 z", "z = (float)((isfinite(x) ? x - m : -m) * s)", "elastic_net_z")  # Intentional float64: double-precision accumulators and statistics of the Gram (the gemm itself runs in float32 on the centred block)
    return ker


@oom_resilient
def standardized_gram(X: np.ndarray, Y: np.ndarray, *, standardize: bool) -> Optional["tuple[np.ndarray, np.ndarray, float]"]:
    """``(G, Q, n)``: the centred Gram ``Z_c^T Z_c`` ``(p, p)`` and ``Z_c^T Y_c`` ``(p, k)`` as host double arrays of the scrubbed (and, with ``standardize``, z-scored) design ``Z`` and the targets ``Y`` ``(n, k)``.

    A column with a standard deviation of at most 1e-12 becomes zero, as on the host. ``None`` when there is no usable device or no block of at least 1024 rows fits (the caller keeps the host path).
    """
    try:
        import cupy as cp

        from ._device_budget import fit_items
        from ._device_sort_safe import device_room
        from ._gpu_policy import gpu_globally_disabled
    except ImportError as exc:
        log_throttle(logger, "elastic_net_gram_imports", logging.DEBUG, "elastic-net Gram twin unavailable (%s: %s)", type(exc).__name__, exc)
        return None
    if gpu_globally_disabled():
        return None
    n, p = int(X.shape[0]), int(X.shape[1])
    k = int(Y.shape[1])
    if n == 0 or p == 0:
        return None
    try:
        room = int(device_room(cp))
        rows = fit_items(room, p * _BYTES_PER_CELL + 8 * k, n, slack=_TEMP_SLACK)
        if rows < min(n, _MIN_BLOCK_ROWS):
            return None
        spans = [(lo, min(n, lo + rows)) for lo in range(0, n, rows)]
        if rows >= n:
            whole = cp.asarray(np.ascontiguousarray(X, dtype=np.float64))  # Intentional float64: the design keeps its digits for the centring; one upload, every pass reads the resident copy

            def get(lo: int, hi: int) -> Any:
                """The resident rows ``lo:hi``."""
                return whole[lo:hi]

        else:

            def get(lo: int, hi: int) -> Any:
                """The rows ``lo:hi`` uploaded for this pass."""
                return cp.asarray(np.ascontiguousarray(X[lo:hi], dtype=np.float64))  # Intentional float64: the design keeps its digits for the centring

        total = cp.zeros(p, dtype=cp.float64)  # Intentional float64: column sums over all rows
        sum_kernel = _kernel(cp, "sum")
        for lo, hi in spans:
            total += sum_kernel(get(lo, hi), axis=0)
        mean = total / n
        y_dev = cp.asarray(np.ascontiguousarray(Y, dtype=np.float64))  # Intentional float64: the targets keep their digits for the centring
        y32 = (y_dev - y_dev.mean(axis=0)).astype(cp.float32)
        z_kernel = _kernel(cp, "z")
        one = cp.ones(p, dtype=cp.float64)  # Intentional float64: double-precision accumulators and statistics of the Gram (the gemm itself runs in float32 on the centred block)
        gram = cp.zeros((p, p), dtype=cp.float64)  # Intentional float64: the Gram accumulates float32 block products across blocks
        zq = cp.zeros((p, k), dtype=cp.float64)  # Intentional float64: the cross products accumulate float32 block products across blocks
        for lo, hi in spans:
            z32 = z_kernel(get(lo, hi), mean[None, :], one[None, :])  # (rows, p) float32, centred and scrubbed: the Gram needs no correction term
            gram += cp.matmul(z32.T, z32).astype(cp.float64)  # Intentional float64: double-precision accumulators and statistics of the Gram (the gemm itself runs in float32 on the centred block)
            zq += cp.matmul(z32.T, y32[lo:hi]).astype(cp.float64)  # Intentional float64: double-precision accumulators and statistics of the Gram (the gemm itself runs in float32 on the centred block)
        if standardize:
            # z-scoring in Gram space: the diagonal of the centred Gram is n times the variance of each column (a sum of squares of centred values, never E[x^2] - E[x]^2), so the scaled Gram is D^-1/2 G D^-1/2 and the
            # scaled cross products are D^-1/2 q. This replaces a whole pass over the design for the variance (4.7 ms of 40 at 100000 x 200, 31 GB/s and double-precision arithmetic on a card with 1/32 double rate).
            std = cp.sqrt(cp.maximum(cp.diagonal(gram), 0.0) / n)
            keep = std > 1e-12
            scale = cp.where(keep, 1.0 / cp.where(keep, std, 1.0), 0.0)
            gram *= scale[:, None] * scale[None, :]
            zq *= scale[:, None]
        return cp.asnumpy(gram), cp.asnumpy(zq), float(n)
    except Exception as exc:  # a device fault or an out-of-memory hands the design back to the host path
        reraise_oom(exc)
        log_throttle(logger, "elastic_net_gram_failed", logging.WARNING, "elastic-net Gram on the device failed (%s: %s); the host path serves", type(exc).__name__, exc)
        return None
