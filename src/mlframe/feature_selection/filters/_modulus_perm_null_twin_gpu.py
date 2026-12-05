"""GPU twin of ``_modulus_perm_null.residue_mi_per_perm``: the MI of one binned residue against every permuted target, one fused kernel.

The residue is quantile-binned once on the host with the shared ``_quantile_bin_njit`` (an O(n) pass per modulus, the same bins the host path
uses). Kernel ``perm_mi_{ACC}``: one block per permutation; the block builds the joint, row and column count tables in shared memory with integer
atomics, then thread 0 reduces the plug-in MI in double precision in the host's loop order. Block size comes from ``threads_for``. The tables must
fit in 48 KB of shared memory, otherwise the call returns ``None`` and the host path decides. Returns ``None`` when no CUDA device is usable.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._numba_utils import _quantile_bin_njit
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void perm_mi_{ACC}(const int* __restrict__ xb, const int* __restrict__ yp, const long long n, const int n_bins,
        const int y_min, const int n_classes, {ACC}* __restrict__ out)
{
    extern __shared__ int sh[];
    const int nb = n_bins, nc = n_classes;
    int* hxy = sh;
    int* hx = sh + nb * nc;
    int* hy = hx + nb;
    const int p = blockIdx.x;
    const int total = nb * nc + nb + nc;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) sh[idx] = 0;
    __syncthreads();
    const int* yrow = yp + (long long)p * n;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const int b = xb[i];
        const int c = yrow[i] - y_min;
        atomicAdd(&hxy[b * nc + c], 1);
        atomicAdd(&hx[b], 1);
        atomicAdd(&hy[c], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        {ACC} mi = 0;
        const {ACC} dn = ({ACC})n;
        const {ACC} log_n = log(dn);
        for (int b = 0; b < nb; ++b) {
            if (hx[b] == 0) continue;
            const {ACC} log_hx = log(({ACC})hx[b]);
            for (int c = 0; c < nc; ++c) {
                const int nxy = hxy[b * nc + c];
                if (nxy == 0 || hy[c] == 0) continue;
                mi += (({ACC})nxy / dn) * (log(({ACC})nxy) + log_n - log_hx - log(({ACC})hy[c]));
            }
        }
        out[p] = mi < ({ACC})0 ? ({ACC})0 : mi;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_SHARED_LIMIT = 48 * 1024


def _kernel(cp: Any) -> Any:
    """The permutation MI kernel, compiled once."""
    with _CACHE_LOCK:
        if "perm" not in _MODULES:
            # Intentional float64: the permutation-null statistic is double precision, compared against the observed value
            _MODULES["perm"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("perm_mi_double")
        return _MODULES["perm"]


def residue_mi_per_perm_dev(r: np.ndarray, yi_perms: np.ndarray, n_bins: int) -> "np.ndarray | None":
    """Device twin of ``residue_mi_per_perm``: ``MI(r; yi_perms[p])`` for every permutation, or ``None`` without a usable device or when the tables exceed shared memory."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    r_host = cp.asnumpy(r) if hasattr(r, "__cuda_array_interface__") else r
    x_binned = np.ascontiguousarray(_quantile_bin_njit(np.ascontiguousarray(r_host, dtype=np.float64), int(n_bins)), dtype=np.int32)  # Intentional float64: the residue is binned from its double values, as the host does
    yp = cp.asarray(yi_perms)
    n_perm, n = yp.shape
    y_min = int(yp.min())
    n_classes = int(yp.max()) - y_min + 1
    nb = int(n_bins)
    shared_bytes = (nb * n_classes + nb + n_classes) * 4
    if shared_bytes > _SHARED_LIMIT:
        return None
    yp32 = cp.ascontiguousarray(yp, dtype=cp.int32)
    kern = _kernel(cp)
    t = threads_for(kern, n)
    out = cp.empty(n_perm, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kern((n_perm,), (t,), (cp.asarray(x_binned), yp32, cp.int64(n), cp.int32(nb), cp.int32(y_min), cp.int32(n_classes), out), shared_mem=shared_bytes)
    return out.get()  # type: ignore[no-any-return]
