"""The dense joint renumbering of integer class arrays (fused factorize walks and the multi-column ``_renumber_joint``), carved out of ``_mi_greedy_cmi_fe_steps`` to keep that module under its size budget."""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
    from numba.core import types as _nb_types
    from numba.typed import Dict as _NbDict
except ImportError:  # pragma: no cover - numba is a hard dep in practice
    _nb_types = None
    _NbDict = None

    from mlframe._numba_fallback import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._mi_greedy_cmi_fe_binning import _FAC_ARRAY_CAP, _factorize_dense_njit

_FAC_PAR_MEMSET_MIN = 500_000


@njit(cache=True, parallel=True, nogil=True)
def _combine_factorize_njit(joint: np.ndarray, c: np.ndarray, mult: int) -> tuple:
    """Fused ``factorize(joint + c*mult)`` in ONE pass, no temporaries.

    Equivalent to ``_factorize_dense_njit(joint + c*mult)`` but folds the
    multiply-add into the factorize walk - avoids the two numpy temp arrays
    (``c*mult`` and the sum) the `_renumber_joint` per-column step allocated, and
    walks the data once instead of three times. First-seen dense ids, so the
    induced partition + nclasses match the numpy form exactly (bit-identical).

    The first-seen WALK stays serial (data-dependent on the running ``seen``/``nc`` state - see the
    iter16 GPU bench-note below). The only parallel part is the large dense ``seen`` initialisation, prange-
    filled when ``kmax+1 >= _FAC_PAR_MEMSET_MIN`` (gate keeps small buffers serial -> bit-identical, no spin-
    up tax). Result is bit-identical to :func:`_combine_factorize_serial_njit` for every input (parity-tested).

    bench-note (iter16, 2026-06-23, resident-GPU /loop): NOT routed to GPU. The dense renumber is a
    first-seen sequential scan - each output id depends on the running ``seen`` table + ``nc`` counter, a
    data-dependent sequential dependency with no parallel form that preserves the FIRST-SEEN id assignment
    ORDER. A GPU sort+unique+searchsorted twin would assign ids in VALUE order, not first-seen order, changing
    the dense codes (the partition is equivalent but the integer labels differ) -> downstream joint-MI bin
    indices shift, breaking bit-identity. cProfile ~0.87s is single-pass njit already; the resident win this
    iter went to the maxT permutation-null floor instead (see _permutation_null_resident.py).

    bench-attempt-rejected (2026-06-29): full ``parallel=True`` over the factorize walk is impossible (first-
    seen race); parallel max-scan reduction via ``prange`` + ``if v>kmax`` hung/mis-compiled (numba does not
    recognise conditional-max as a parallel reduction) so the cheap ~1ms max scan stays serial."""
    n = joint.size
    if n == 0:
        return joint, 0
    kmax = 0
    for i in range(n):
        v = joint[i] + c[i] * mult
        if v > kmax:
            kmax = v
    inv = np.empty(n, dtype=np.int64)
    nc = 0
    if 0 <= kmax < _FAC_ARRAY_CAP:
        span = kmax + 1
        seen = np.empty(span, dtype=np.int64)
        if span >= _FAC_PAR_MEMSET_MIN:
            for i in prange(span):  # parallel fill of the large dense lookup buffer
                seen[i] = -1
        else:
            for i in range(span):
                seen[i] = -1
        for i in range(n):
            v = joint[i] + c[i] * mult
            s = seen[v]
            if s >= 0:
                inv[i] = s
            else:
                seen[v] = nc
                inv[i] = nc
                nc += 1
    else:
        d = _NbDict.empty(key_type=_nb_types.int64, value_type=_nb_types.int64)
        for i in range(n):
            v = joint[i] + c[i] * mult
            s = d.get(v, -1)
            if s >= 0:
                inv[i] = s
            else:
                d[v] = nc
                inv[i] = nc
                nc += 1
    return inv, nc


@njit(cache=True, nogil=True)
def _renumber_two_dense_njit(a: np.ndarray, b: np.ndarray) -> tuple:
    """Densify the joint of TWO non-negative int class arrays in ONE pass, skipping the
    separate ``factorize(a)`` pass the generic per-column path runs first.

    When ``(max_a+1)*(max_b+1)`` keeps a flat ``seen`` buffer under the array cap, index it by
    ``a[i]*(max_b+1)+b[i]`` - the same fast array-counting trick as ``_factorize_dense_njit``,
    applied directly to the pair so the pair is densified in a single data walk (~1.7-2.5x over
    factorize-then-combine at the FE call volume). First-seen dense ids: the induced partition +
    nclasses are identical to the two-step path (verified), so every consumer (plug-in entropy,
    further renumbering) is bit-identical. Returns ``(inv, nc)``; ``nc == -1`` signals the caller
    to fall back to the generic path (negative ids or a cartesian span over the cap)."""
    n = a.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0
    amax = a[0]; amin = a[0]; bmax = b[0]; bmin = b[0]
    for i in range(1, n):
        av = a[i]; bv = b[i]
        if av > amax: amax = av
        if av < amin: amin = av
        if bv > bmax: bmax = bv
        if bv < bmin: bmin = bv
    if amin < 0 or bmin < 0:
        return np.empty(0, dtype=np.int64), -1
    stride = bmax + 1
    span = (amax + 1) * stride
    if span < 0 or span >= _FAC_ARRAY_CAP:
        return np.empty(0, dtype=np.int64), -1
    seen = np.full(span, -1, dtype=np.int64)
    inv = np.empty(n, dtype=np.int64)
    nc = 0
    for i in range(n):
        k = a[i] * stride + b[i]
        s = seen[k]
        if s >= 0:
            inv[i] = s
        else:
            seen[k] = nc
            inv[i] = nc
            nc += 1
    return inv, nc


def _renumber_joint(*cols: np.ndarray) -> tuple[np.ndarray, int]:
    """Collapse multiple integer class arrays into a single dense class id.

    Returns ``(joint_classes, nclasses)``. Empty bins are pruned so the
    resulting ids are densely numbered 0..nclasses-1 - this is what makes
    multivariate Z trackable: even with d=8 support cols * 10 bins each
    (10**8 cartesian space) the actual occupied bins are <= n_samples, so
    we never allocate the cartesian space.

    Per-fold renumbering uses the njit hash-factorize (first-seen dense ids)
    instead of ``np.unique`` - see :func:`_factorize_dense_njit`.

    # bench-attempt-rejected (2026-07-18): per-call GPU dispatch of THIS host entry point (upload cols,
    # call :func:`_renumber_joint_gpu`, D2H the scalar cardinality) was A/B'd against the njit path at the
    # actual call shapes (n=100k, k=2..8 conditioning columns - see the wellbore-100k cProfile that flagged
    # 51.9s/6766 calls here). ``bench_renumber_joint_gpu_dispatch.py``: host 0.28-1.42ms (k=2..4) vs GPU
    # 3.4-5.8ms even with columns ALREADY resident (no H2D) - GPU is 4-16x SLOWER at the k<=4 shapes that
    # dominate the call sites (pairwise xy/xz/yz/xyz joins, one-sibling-at-a-time budget loops with an
    # early-exit that makes cross-candidate batching change the amount of work done, not just its shape).
    # GPU only wins (1.4x) at k=8+ columns, wider than any call site actually builds. The already-shipped
    # ``_renumber_joint_gpu`` remains correctly used wherever callers already hold device-resident operands
    # (``_fe_raw_redundancy_helpers.py``, ``_fe_cmi_redundancy_gate.py``); this host path is the genuine
    # residual for fresh-host-array / sequential-early-exit call sites, not a missed dispatch.
    """
    if not cols:
        # No conditioning -> caller handles the marginal-MI case explicitly.
        return np.zeros(0, dtype=np.int64), 1
    n = cols[0].size
    # Two-column joints (the marginal xy + the conditional xz / yz) dominate the call volume; densify
    # the pair in ONE pass via the array-counting fast path, skipping the separate factorize(col0) pass.
    # ``nc < 0`` signals an unsupported case (negative ids / cartesian span over the cap) -> generic path.
    if len(cols) == 2 and n:
        a = np.ascontiguousarray(cols[0], dtype=np.int64).ravel()
        b = np.ascontiguousarray(cols[1], dtype=np.int64).ravel()
        inv, nc = _renumber_two_dense_njit(a, b)
        if nc >= 0:
            return inv, int(nc)
    # First column: with ``joint`` all-zeros and ``mult`` == 1 the original
    # ``joint + c64 * mult`` reduced to ``c64``, so seed directly from col 0 and
    # skip both the ``np.zeros(n)`` allocation and the redundant add (2.9x on the
    # common single-col conditioning case; bit-identical).
    # Conditioning cols are 1-D class arrays; a stray singleton 2nd dim ((n, 1) from an upstream reshape) would make
    # the njit factorize see a 2-D array -> numba "Cannot unify Literal[int](0) and array(int64)" at compile. ravel()
    # normalises (no-op for 1-D, squeezes (n, 1)); a genuine (n, k>1) col surfaces downstream as a shape error.
    joint = np.ascontiguousarray(cols[0], dtype=np.int64).ravel()
    if n:
        joint, mult = _factorize_dense_njit(joint)
    else:
        mult = 1
    for c in cols[1:]:
        if n and mult == n:
            # every row is its own class: the first-seen ids are 0..n-1 in row order, and folding any further column keeps every key distinct, so the ids stay 0..n-1 - the rest of
            # the fold changes nothing (a wide support joint folded hundreds of columns past this point: 2.5 s of one core at 100000 x 1000)
            break
        c64 = np.ascontiguousarray(c, dtype=np.int64).ravel()
        # Fused multiply-add + refactorize: one njit walk, no ``c64*mult`` /
        # sum temp arrays. Renumber after every fold so ``mult`` stays bounded by
        # the actual occupied joint cardinality (~ <= n) instead of the cartesian
        # product (which would blow up at d=4+ support cols * 10 bins).
        if n:
            with parallel_kernel_entry():
                joint, mult = _combine_factorize_njit(joint, c64, mult)
        else:
            joint = joint + c64 * mult
    return joint, int(mult)
