"""Sync-free ``bincount`` for GPU-resident code.

``cupy.bincount`` unconditionally computes ``size = int(cupy.max(x)) + 1`` - a blocking device-to-host scalar drain on EVERY call (cupy 13.x even flags the line
``# synchronize!``). Even when ``minlength`` is passed the max read still runs. In the strict-resident FE path the bin count is ALREADY known (equi-frequency
codes live in ``[0, nc-1]``; joint cell ids in ``[0, n_cells-1]``), so the max read is pure waste - it was the single largest contributor to the residency gap
(the kernel-timeline gap analysis attributed ~1,000 of the remaining scalar D2H stalls to the five bincounts in the per-cell moments pass alone).

``resident_bincount`` scatters directly into a pre-sized ``(nc,)`` buffer via ``cupyx.scatter_add`` - no max, no sync. The unweighted count is bit-identical to
``cupy.bincount``; the weighted sum differs only by floating-point reduction order (~1e-13, atomic accumulation), which is inside the 1e-10
selection-equivalence band the resident gates assert against.

CONTRACT: every index must satisfy ``0 <= x < nc``. This holds for equi-frequency bin codes / joint cell ids
by construction. unlike ``cupy.bincount`` (which raises a loud ``ValueError`` immediately on any negative index), ``cupyx.scatter_add`` does NO bounds checking
at all - a negative index silently WRAPS (numpy/cupy fancy-indexing semantics: ``-1`` scatters into ``out[nc-1]``), producing a plausible-looking but silently
WRONG histogram/MI count instead of crashing, and an index ``>= nc`` is a genuine unchecked out-of-bounds device write (cupy disables device-side bounds checks
by default) - i.e. potential memory corruption, not merely "a bad answer". A caller-side off-by-one in bin-code generation that would have crashed loudly via
``cupy.bincount`` instead degrades silently through this sync-free twin. Pass ``debug_check_bounds=True`` (adds one cheap ``x.min()``/``x.max()`` sync - opt-in
only, since the whole point of this function is avoiding that sync on the hot path) to fail loudly instead.
"""

from __future__ import annotations

import threading
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike

from mlframe.feature_selection.filters._fe_gpu_batch._devices import crit_float_dtype

if TYPE_CHECKING:
    import cupy


_COUNT_TYPES = (np.dtype(np.int32), np.dtype(np.uint32), np.dtype(np.uint64), np.dtype(np.float32), np.dtype(np.float64))  # the types atomicAdd takes  # Intentional float64: a count buffer callers ask for
_COUNT_KERNEL: Any = None


def _count_kernel(cp: ModuleType) -> Any:
    """The elementwise kernel ``out[x] += 1`` with one atomic increment a key (``out`` of an atomicAdd type, zeroed by the caller)."""
    global _COUNT_KERNEL
    if _COUNT_KERNEL is None:
        _COUNT_KERNEL = cp.ElementwiseKernel("I x", "raw O out", "atomicAdd(&out[x], (O)1);", "mlframe_resident_count", no_return=True)
    return _COUNT_KERNEL


def resident_bincount(
    cp: ModuleType,
    x: cupy.ndarray,
    nc: int,
    weights: cupy.ndarray | None = None,
    dtype: DTypeLike | None = None,
    debug_check_bounds: bool = False,
) -> cupy.ndarray:
    """``cupy.bincount(x, weights, minlength=nc)[:nc]`` without the internal ``int(cupy.max(x))`` sync.

    Parameters
    ----------
    cp : the cupy module (passed in so this stays import-light and testable).
    x : 1-D cupy int array of bin indices, all in ``[0, nc)``.
    nc : number of bins (the exact output length).
    weights : optional 1-D cupy array aligned with ``x``; unweighted count when None.
    dtype : output dtype; defaults to the criterion float dtype (weighted; float32 unless the fit asks for double) / int32 (unweighted).
    debug_check_bounds : opt-in bounds assert (costs one D2H sync - never enable on the hot path); raises
        ``ValueError`` if any index in ``x`` is outside ``[0, nc)``, matching ``cupy.bincount``'s own
        loud-failure behaviour instead of this function's default silent-wrap/OOB-write UB.
    """
    import cupyx

    n = int(nc)
    if debug_check_bounds:
        lo, hi = int(x.min()), int(x.max())
        if lo < 0 or hi >= n:
            raise ValueError(f"resident_bincount: index out of [0, {n}) range: min={lo}, max={hi}")
    if weights is None:
        # int32 (not int64): cupy.add.at / scatter_add rejects int64 (supports int32/uint32/uint64/floats). Counts are bounded by n < 2**31, so int32 is exact and uses
        # half the bandwidth. Callers that need another width pass ``dtype`` (e.g. float64 to feed a ratio directly).
        out = cp.zeros(n, dtype=(cp.int32 if dtype is None else dtype))
        if out.dtype in _COUNT_TYPES and x.dtype.kind in "iu":
            # one increment per key: scatter_add broadcast the scalar 1 to a full array of x's length first (a fill launch and an allocation the size of x); counts of ones are exact
            # in any order, so the result is the same
            _count_kernel(cp)(x, out)
        else:
            cupyx.scatter_add(out, x, 1)
    else:
        out = cp.zeros(n, dtype=(crit_float_dtype() if dtype is None else dtype))
        cupyx.scatter_add(out, x, weights)
    return out


# Fixed-point accumulation: every weight is scaled by a power of two picked from its group's largest magnitude and split into two int64 parts (whole and fractional) that are
# summed with integer atomics. Integer addition is associative, so the cell sums do not depend on the order the atomics land in, unlike the double atomics of cupy.bincount and
# cupyx.scatter_add, whose last bits change from run to run (and with the column partition of a blocked scan).
_EXACT_KERNELS: dict = {}
_EXACT_KERNELS_LOCK = threading.Lock()

_EXACT_ACCUMULATE = r"""
const long long k = (long long)key;
if (k >= 0 && k < n_cells) {
    const int s = sh[k / per_group];
    const double v = ldexp((double)w[i % w_len], s);
    const double h = trunc(v);
    const long long hi = (long long)h;
    const long long lo = (long long)trunc(ldexp(v - h, lob));
    if (hi != 0) atomicAdd(&acc[2 * k], (unsigned long long)hi);
    if (lo != 0) atomicAdd(&acc[2 * k + 1], (unsigned long long)lo);
}
"""

_EXACT_COMBINE = r"""
long long hi = (long long)acc[2 * i];
long long lo = (long long)acc[2 * i + 1];
const long long carry = lo >> lob;
hi += carry;
lo -= carry * (1LL << lob);
const int s = sh[i / per_group];
out = ldexp((double)hi, -s) + ldexp((double)lo, -s - lob);
"""


def _exact_kernels(cp: ModuleType) -> tuple:
    """The accumulate and combine kernels of :func:`exact_weighted_bincount`, compiled once per process."""
    with _EXACT_KERNELS_LOCK:
        got = _EXACT_KERNELS.get(cp)
        if got is None:
            accumulate = cp.ElementwiseKernel(
                "K key, raw W w, raw int32 sh, int64 n_cells, int64 per_group, int64 w_len, int32 lob",
                "raw uint64 acc",
                _EXACT_ACCUMULATE,
                "mlframe_exact_weighted_bincount_accumulate",
            )
            combine = cp.ElementwiseKernel(
                "raw uint64 acc, raw int32 sh, int64 per_group, int32 lob",
                "float64 out",  # Intentional float64: the cell sums, rounded once from the exact fixed-point totals
                _EXACT_COMBINE,
                "mlframe_exact_weighted_bincount_combine",
            )
            got = _EXACT_KERNELS[cp] = (accumulate, combine)
        return got


def exact_weighted_bincount(cp: ModuleType, keys: cupy.ndarray, weights: cupy.ndarray, n_cells: int, per_group: int, rows_per_group: int) -> cupy.ndarray:
    """``cupy.bincount(keys, weights, minlength=n_cells)[:n_cells]`` in double whose sums do not depend on the order of the additions: run to run, and over any split of the groups into blocks.

    ``keys`` is flat over ``groups x rows_per_group`` elements; the element ``i`` belongs to the group ``i // rows_per_group`` and its key is either one of that group's cells
    ``[g * per_group, (g + 1) * per_group)`` or outside ``[0, n_cells)`` (skipped: the dump slot of left-out rows). ``weights`` is either aligned with ``keys`` or one ``(rows_per_group,)``
    vector shared by every group; it must be finite. Each group's weights are summed in fixed point with ``2 * (62 - L)`` bits below its largest magnitude (``L`` = bits of ``rows_per_group``),
    so the result is the exact sum rounded to double for any data short of a dynamic range of about 80 bits inside one group. No host synchronisation.
    """
    n_cells = int(n_cells)
    per_group = int(per_group)
    rows_per_group = int(rows_per_group)
    groups = max(1, -(-n_cells // per_group))
    head = max(1, rows_per_group.bit_length())
    lob = 62 - head
    w = weights.ravel()
    if int(w.size) == rows_per_group:
        amax = cp.broadcast_to(cp.abs(w).max(), (groups,))
    else:
        amax = cp.abs(w.reshape(groups, rows_per_group)).max(axis=1)
    sh = (lob - cp.frexp(amax)[1]).astype(cp.int32)  # |w| < 2**e, so |w * 2**sh| < 2**lob and a cell's sum of at most rows_per_group of them stays under 2**62
    acc = cp.zeros(2 * n_cells, dtype=cp.uint64)
    accumulate, combine = _exact_kernels(cp)
    accumulate(keys.ravel(), w, sh, cp.int64(n_cells), cp.int64(per_group), cp.int64(w.size), cp.int32(lob), acc)
    out = cp.empty(n_cells, dtype=cp.float64)  # Intentional float64: the cell sums
    combine(acc, sh, cp.int64(per_group), cp.int32(lob), out)
    return out
