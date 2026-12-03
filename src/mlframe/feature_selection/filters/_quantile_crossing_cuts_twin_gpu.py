"""GPU twin of ``_quantile_crossing_cuts`` (``_quantile_bin_stages``): the equi-frequency cut values and the boundary-crossing flags of a column.

The host selects the order statistics at the ranks ``starts[b] - 1`` and ``starts[b]`` with ``multiselect_inplace``. The device sorts the column once with the
bitonic network of ``_gpu_bitonic_rank`` and one kernel reads every rank: thread ``b`` computes ``starts[b] = b * base + min(b, rem)`` (``base = n // n_bins``,
``rem = n % n_bins``), and for ``b >= 1`` the cut ``sorted[starts[b]]`` and the flag ``not (sorted[starts[b] - 1] < sorted[starts[b]])``. Values at a rank are the
exact order statistics, so the cuts match the host bit for bit. Returns ``None`` without a usable CUDA device or for non-finite input.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._gpu_bitonic_rank import pad_rows, sort_rows
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void crossing_cuts(const {REAL}* __restrict__ s, const long long n, const int n_bins,
        {REAL}* __restrict__ cuts, int* __restrict__ crossing, long long* __restrict__ starts)
{
    const int b = (int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (b >= n_bins) return;
    const long long base = n / n_bins;
    const long long rem = n % n_bins;
    const long long st = (long long)b * base + (((long long)b < rem) ? (long long)b : rem);
    starts[b] = st;
    if (b >= 1) {
        cuts[b - 1] = s[st];
        crossing[b - 1] = (s[st - 1] < s[st]) ? 0 : 1;
    }
}
"""

_MODULES: dict = {}


def _mods(cp: Any) -> dict:
    """The crossing-cut kernel compiled once for double."""
    if not _MODULES:
        # Intentional float64: the cut values are returned as the host's float64 edges, compared at full precision
        mod = cp.RawModule(code=_SRC.replace("{REAL}", "double"), options=("--std=c++14",))
        _MODULES["crossing_cuts"] = mod.get_function("crossing_cuts")
    return _MODULES


def quantile_crossing_cuts_dev(n: int, n_bins: int, x: np.ndarray) -> "tuple | None":
    """Device twin of ``_quantile_crossing_cuts``: ``(any_crossing, crossing, cuts, starts)`` as the host returns them, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the column is compared at double precision, as the host path is
    xh = np.asarray(x, dtype=np.float64).ravel()
    if xh.size != int(n) or int(n_bins) < 2 or int(n) < int(n_bins) or not np.isfinite(xh).all():
        return None
    K = _mods(cp)
    M, _lens, N = pad_rows(cp, [xh])
    sort_rows(cp, M, N)
    nb = int(n_bins)
    cuts = cp.empty(nb - 1, dtype=cp.float64)
    crossing = cp.zeros(nb - 1, dtype=cp.int32)
    starts = cp.empty(nb, dtype=cp.int64)
    t = threads_for(K["crossing_cuts"], nb)
    K["crossing_cuts"](((nb + t - 1) // t,), (t,), (M[0], cp.int64(int(n)), cp.int32(nb), cuts, crossing, starts))
    flags = crossing.get().astype(bool)
    return bool(flags.any()), flags, cuts.get(), starts.get()
