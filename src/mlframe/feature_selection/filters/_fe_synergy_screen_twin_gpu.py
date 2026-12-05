"""GPU twin of ``_fe_synergy_screen._combo_mm_mi_njit``: Miller-Madow-corrected MI (nats, >= 0) between the joint of ``order`` code columns and the target.

Two fused kernels. ``mm_count`` takes one thread per row, computes the mixed-radix cell of the row from its ``order`` codes and adds integer
counts to the joint table, the cell marginal and the target marginal (exact integer atomics). ``mm_terms_{REAL}`` takes one thread per
(cell, target) slot and writes the plug-in term ``p * log(p / (px * py))`` of every occupied slot, and counts the occupied cells and the occupied
marginals with integer atomics. The Miller-Madow debit ``(occ_x - 1 + occ_y - 1 - (occ_cells - 1)) / (2n)`` is then applied on the host from the three
integers. The sum of the term vector is one cupy reduction. Arithmetic is in the ``{REAL}`` type, one compiled module per type.

Returns ``None`` when no CUDA device is present, so the host path stays.

Device memory: the codes of one combo (at most a handful of columns, a column block of the combo's order) and the target, plus the joint table of the combo's cells; the caller's row block bounds the rest.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ._twin_launch import threads_for
import threading

_SRC = r"""
// one thread per row: mixed-radix cell of the row's order codes, then integer counts of (cell, target), cell and target
// coalescing-ok: one thread per row of a row-major matrix built for this call; a copy made for one call costs more than the strided read (twin_wiring_candidates.md, strided-read table); a shared column-major copy is read by joint_counts_cm
extern "C" __global__ void mm_count(const long long* __restrict__ codes, const long long* __restrict__ cards, const int order,
        const long long* __restrict__ target, const long long n, const long long kt, const long long n_cells,
        unsigned long long* __restrict__ joint, unsigned long long* __restrict__ px, unsigned long long* __restrict__ py)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    long long cell = 0;
    for (int c = 0; c < order; ++c) cell = cell * cards[c] + codes[r * order + c];
    const long long t = target[r];
    atomicAdd(&joint[cell * kt + t], 1ULL);
    atomicAdd(&px[cell], 1ULL);
    atomicAdd(&py[t], 1ULL);
}

// one thread per (cell, target) slot: plug-in term of an occupied slot; occupancy counts in integers
extern "C" __global__ void mm_terms_{REAL}(const unsigned long long* __restrict__ joint, const unsigned long long* __restrict__ px,
        const unsigned long long* __restrict__ py, const long long kt, const long long n_slots, const {REAL} inv_n,
        {REAL}* __restrict__ terms, unsigned long long* __restrict__ occ)
{
    const long long k = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n_slots) return;
    const long long cell = k / kt, t = k - cell * kt;
    const unsigned long long cnt = joint[k];
    terms[k] = ({REAL})0;
    if (cnt > 0ULL) {
        const {REAL} pj = ({REAL})cnt * inv_n;
        const {REAL} pxc = ({REAL})px[cell] * inv_n;
        const {REAL} pyt = ({REAL})py[t] * inv_n;
        terms[k] = pj * log(pj / (pxc * pyt));
        atomicAdd(&occ[0], 1ULL);
    }
    if (t == 0 && px[cell] > 0ULL) atomicAdd(&occ[1], 1ULL);
    if (cell == 0 && py[t] > 0ULL) atomicAdd(&occ[2], 1ULL);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> "tuple[Any, Any]":
    """``(mm_count, mm_terms)`` compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function("mm_count"), mod.get_function(f"mm_terms_{real}"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def combo_mm_mi_dev(combo_codes: Any, cards: Sequence[int], target: Any, kt: int, n_cells: int, real: str = "double") -> "Optional[float]":
    """Device twin of ``_combo_mm_mi_njit(combo_codes, cards, target, kt, n_cells)``: the MM-corrected joint MI as a float (>= 0), or ``None`` without CUDA.

    ``combo_codes`` is ``(n, order)`` non-negative integer codes, ``cards`` the per-column cardinalities (``n_cells`` is their product), ``target``
    the ``(n,)`` target codes in ``[0, kt)``.
    """
    if not _cuda_available():
        return None
    import cupy as cp

    count_k, terms_k = _kernels(cp, real)
    val = cp.dtype(cp.float64 if real == "double" else cp.float32)  # Intentional float64: the twin's statistic is compared with the host at double precision
    codes = cp.ascontiguousarray(cp.asarray(combo_codes, dtype=cp.int64))
    if codes.ndim == 1:
        codes = codes.reshape(-1, 1)
    n, order = int(codes.shape[0]), int(codes.shape[1])
    if n == 0 or int(kt) <= 0 or int(n_cells) <= 0:
        return 0.0
    cards_d = cp.asarray(cards, dtype=cp.int64)
    t = cp.ascontiguousarray(cp.asarray(target, dtype=cp.int64).ravel())
    n_slots = int(n_cells) * int(kt)
    joint = cp.zeros(n_slots, dtype=cp.uint64)
    px = cp.zeros(int(n_cells), dtype=cp.uint64)
    py = cp.zeros(int(kt), dtype=cp.uint64)
    threads = threads_for(count_k, n)
    count_k(((n + threads - 1) // threads,), (threads,), (codes, cards_d, cp.int32(order), t, cp.int64(n), cp.int64(int(kt)), cp.int64(int(n_cells)), joint, px, py))
    terms = cp.empty(n_slots, dtype=val)
    occ = cp.zeros(3, dtype=cp.uint64)
    threads = threads_for(terms_k, n_slots)
    terms_k(((n_slots + threads - 1) // threads,), (threads,), (joint, px, py, cp.int64(int(kt)), cp.int64(n_slots), val.type(1.0 / n), terms, occ))
    occ_cells, occ_x, occ_y = (int(v) for v in occ.get())
    mi = float(terms.sum())
    mm = (occ_x - 1 + occ_y - 1 - (occ_cells - 1)) / (2.0 * n)
    v = mi + mm
    return v if v > 0.0 else 0.0


__all__ = ["combo_mm_mi_dev"]
