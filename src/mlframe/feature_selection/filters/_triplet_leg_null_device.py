"""Device route of the shuffled-leg null of the triplet leg gate (``_orthogonal_triplet_fe._weakest_leg_gain``).

For one leg of a candidate triplet the gate draws 49 permutations of the rows, rebuilds the triplet with that leg's basis column permuted, quantile-codes each rebuild and
reads ``I(codes; y | codes of the product of the other two legs)``. On the host that is 49 sorts of the whole column per leg (the GPU sat idle 3.3 s at a stretch in the
triplet stage of the 100000 x 1000 fit, the samples inside ``_quantile_codes``). Here a block of permutations goes up at once:

- one elementwise launch forms the permuted products in the basis precision (the permutation is a keyed Feistel bijection of the rows computed in the launch, the host's
  ``leg_permutations_host`` row for row), scrubs a non-finite product to 0 and rounds to float32, as the host does;
- one radix order-statistics pass (``_quantile_codes_gpu._order_statistics_f32``) reads the ranks the quantile edges need for every row; the edges are formed on the host by the host's own
  interpolation (``_sorted_linear_quantiles``), so they are the host's bit for bit, and the count launch of ``_quantile_codes_columns_device`` codes the values against them;
- one elementwise launch adds every row into its (permutation, stratum, code, class) cell; the tables come back and ``_cmi_from_counts`` reads each, as ``stratified_cmi`` does on the host.

A row whose selected order statistics hold at most ``nbins`` distinct values may have few distinct values in all, where the host uses its exact-level rule; such a block, and a row with a
product that does not fit float32, is left to the host (``None``). The null equals the host's.

Measured (GTX 1050 Ti, 61-65 C, SM 1733 MHz, one leg = a 49 x 100000 block, nvprof): product 1.86 ms (achieved occupancy 0.87, IPC 2.70, load efficiency 47%: the
gather of the permuted leg), table 1.09 ms (occupancy 0.83, IPC 2.11), count 1.58 ms, radix order statistics 1.4 ms; five launches of this module and the radix pass a leg.
One candidate (three legs) 0.090 s against 4.4 s for the per-shuffle rebuild through the frame generator and 2.5 s for the host loop. Rejected on the way: permutations from
``rng.permutation`` (2 ms a draw), from a per-row ``cp.argsort`` of random keys (42.8 ms a block) and from one flat sort of row-prefixed keys (13.3 ms a block); a Feistel
domain of an even bit width (2.62 walks a row at 100000 rows, 3.04 ms) and 64-bit round keys (11.5 ms, a 64-bit multiply is several 32-bit ones on sm_61).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# The block of permutations a launch covers is bounded by the bytes it holds per element (float32 product, int8 code): 16M elements is 80 MB (and under the 2 ** 31 the 32-bit index needs).
_BLOCK_ELEMENTS = 16 * 1024 * 1024

_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_FEISTEL_ROUNDS = 4


def _mix64(z: np.ndarray) -> np.ndarray:
    """The splitmix64 finaliser, elementwise on uint64 (wrapping)."""
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    return np.asarray(z ^ (z >> np.uint64(31)))


def _round_keys(base: int, k: int) -> np.ndarray:
    """``(k, rounds)`` uint32: the round keys of permutation ``p``, the high halves of ``mix64((base + p) * golden + round)``."""
    with np.errstate(over="ignore"):
        z = (np.uint64(base) + np.arange(k, dtype=np.uint64))[:, None] * _GOLDEN + np.arange(_FEISTEL_ROUNDS, dtype=np.uint64)[None, :]
        return np.ascontiguousarray((_mix64(z) >> np.uint64(32)).astype(np.uint32))


def _feistel_bits(n: int) -> tuple:
    """``(high, low)``: the bit widths of the two parts of the Feistel domain ``[0, 2 ** (high + low))``, the smallest power of two that holds ``n`` rows (under twice ``n``, so
    cycle walking takes under two rounds on average; an even split of the next even width took 2.62 at 100000 rows)."""
    m = max(1, int(n - 1).bit_length())
    return m - m // 2, m // 2


def _lowbias32(x: np.ndarray) -> np.ndarray:
    """A 32-bit integer hash (xor-shift-multiply), elementwise on uint32 (wrapping)."""
    x = x ^ (x >> np.uint32(16))
    x = x * np.uint32(0x7FEB352D)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x846CA68B)
    return x ^ (x >> np.uint32(16))


def _feistel(x: np.ndarray, keys: np.ndarray, high: int, low: int) -> np.ndarray:
    """A keyed bijection of ``[0, 2 ** (high + low))`` on uint32: rounds alternate ``H ^= lowbias32(L ^ key) & mask_high`` and ``L ^= lowbias32(H ^ key) & mask_low``
    (each round is its own inverse given the untouched part, so the composition is a bijection for any split), one round per key."""
    mask_h = np.uint32((1 << high) - 1)
    mask_l = np.uint32((1 << low) - 1)
    sh = np.uint32(low)
    hi, lo = x >> sh, x & mask_l
    for j, key in enumerate(keys):
        if j % 2 == 0:
            hi = hi ^ (_lowbias32(lo ^ key) & mask_h)
        else:
            lo = lo ^ (_lowbias32(hi ^ key) & mask_l)
    return (hi << sh) | lo


def leg_permutations_host(base: int, k: int, n: int) -> np.ndarray:
    """``(k, n)`` int64: permutation ``p`` sends row ``r`` to the source row ``f_p(r)``, ``f_p`` the Feistel bijection with the round keys :func:`_round_keys` gives ``p``, walked
    until it lands below ``n`` (cycle walking keeps it a bijection of ``[0, n)``). The device computes the same rows inside its product launch (:func:`_product_kernel`), so no
    permutation is drawn, sorted or uploaded: ``rng.permutation`` cost 2 ms a draw at 100000 rows, and the stable sort of 49 x 100000 random keys 13.3 ms of device time a leg."""
    if not 0 < n < 2**31:
        raise ValueError(f"leg permutations need 0 < n < 2**31 rows, got {n}")
    high, low = _feistel_bits(n)
    rk = _round_keys(base, k)
    out = np.empty((k, n), dtype=np.int64)
    rows = np.arange(n, dtype=np.uint32)
    for p in range(k):
        x = _feistel(rows, rk[p], high, low)
        bad = np.flatnonzero(x >= np.uint32(n))
        while bad.size:
            x[bad] = _feistel(x[bad], rk[p], high, low)
            bad = bad[x[bad] >= np.uint32(n)]
        out[p] = x
    return out


def _product_kernel(cp: Any) -> Any:
    """``v[p, r] = h0 * h1 * h2`` at row ``r``, the leg ``li`` read at row ``f_p(r)`` of :func:`leg_permutations_host` (``rk`` the round keys of the block's permutations); a
    non-finite product is 0 (``np.nan_to_num``), then rounded to the output type, and a value the rounding makes non-finite sets ``bad``. ``T`` is the basis precision of the legs,
    ``O`` the criterion type the codes are read from; the two multiplies run in the host's order. The permutation is 32-bit integer arithmetic: the first version mixed 64-bit keys
    in every round, 11.5 ms a 49 x 100000 block on sm_61, where a 64-bit multiply is several 32-bit ones."""
    with _KERNELS_LOCK:
        kern = _KERNELS.get("product")
        if kern is None:
            kern = _KERNELS["product"] = cp.ElementwiseKernel(
                "raw T h0, raw T h1, raw T h2, raw uint32 rk, int32 high, int32 low, int32 li, uint32 n",
                "O v, raw int32 bad",
                """
                // coalescing-ok: the permuted leg is a gather by design (a random permutation); the other two legs and the output are read and written at the thread's own row
                // 32-bit index arithmetic: the block holds under 2 ** 31 elements, and a 64-bit division was a large share of the integer instructions
                const unsigned int ii = (unsigned int)i;
                const unsigned int p = ii / n;
                const unsigned int r = ii - p * n;
                const unsigned int* key = &rk[p * 4u];
                const unsigned int mask_h = (1u << high) - 1u;
                const unsigned int mask_l = (1u << low) - 1u;
                unsigned int x = r;
                do {
                    unsigned int hi = x >> low, lo = x & mask_l;
                    #pragma unroll
                    for (int rnd = 0; rnd < 4; ++rnd) {
                        unsigned int z = ((rnd & 1) ? hi : lo) ^ key[rnd];
                        z ^= z >> 16; z *= 0x7FEB352Du; z ^= z >> 15; z *= 0x846CA68Bu; z ^= z >> 16;
                        if (rnd & 1) lo ^= z & mask_l; else hi ^= z & mask_h;
                    }
                    x = (hi << low) | lo;
                } while (x >= n);
                const long long src = (long long)x;
                const T a = (li == 0) ? h0[src] : h0[r];
                const T b = (li == 1) ? h1[src] : h1[r];
                const T c = (li == 2) ? h2[src] : h2[r];
                T prod = a * b;
                prod = prod * c;
                if (!isfinite(prod)) prod = (T)0;
                v = (O)prod;
                if (!isfinite(v)) bad[0] = 1;
                """,
                "mlframe_triplet_leg_null_product",
            )
    return kern


def _table_kernel(cp: Any) -> Any:
    """``counts[((p * S + s[r]) * X + code) * Y + y[r]] += 1`` for every element ``(p, r)`` of the code block."""
    with _KERNELS_LOCK:
        kern = _KERNELS.get("table")
        if kern is None:
            kern = _KERNELS["table"] = cp.ElementwiseKernel(
                "int8 code, raw int32 s, raw int32 y, int64 n, int32 S, int32 X, int32 Y",
                "raw uint64 counts",
                """
                // coalescing-ok: the codes, strata and classes are read at the thread's own row; the table cell is a data-dependent atomic
                const long long p = i / n;
                const long long r = i % n;
                const long long cell = ((p * S + s[r]) * (long long)X + (long long)code) * Y + y[r];
                atomicAdd(&counts[cell], 1ULL);
                """,
                "mlframe_triplet_leg_null_table",
            )
    return kern


def leg_null_device(h: Sequence[np.ndarray], li: int, base: int, k: int, nbins: int, y_codes: np.ndarray, s_codes: np.ndarray, min_rows: int) -> "np.ndarray | None":
    """``I(quantile codes of the triplet with leg li permuted by permutation p; y | s)`` for the ``k`` permutations :func:`leg_permutations_host` draws from ``base``, or ``None`` when the
    device does not apply or a row needs the host's rule (the caller then runs the host loop over the same permutations).

    ``h`` the three basis columns of the cell (the triplet is ``h[0] * h[1] * h[2]``), ``s_codes`` the stratum codes (non-negative), ``y_codes`` the class labels."""
    from ._fe_usability_signal import _crit_np_dtype
    from ._quantile_codes_gpu import _device_wanted

    n = int(h[0].shape[0])
    k = int(k)
    if k == 0 or n < 2 or n >= 2**31 or int(nbins) > 126 or np.dtype(_crit_np_dtype()) != np.float32:
        return None
    if not _device_wanted(np.float32, k * n, host_consumer=True):
        return None
    try:
        return _leg_null_on_device(h, int(li), int(base), k, int(nbins), y_codes, s_codes, int(min_rows))
    except Exception as exc:  # cupy missing / driver error: the host loop runs  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("triplet leg null on the device not used (%s: %s)", type(exc).__name__, exc)
        return None


def _leg_null_on_device(h: Sequence[np.ndarray], li: int, base: int, k: int, nbins: int, y_codes: np.ndarray, s_codes: np.ndarray, min_rows: int) -> "np.ndarray | None":
    """The body of :func:`leg_null_device` once the device is chosen."""
    import cupy as cp

    from ._grouped_quantile_ranks import _sorted_linear_quantiles
    from ._internals import dense_codes
    from ._numba_utils_cross_module import _cmi_from_counts
    from ._quantile_codes_columns_device import _count_kernel, _quantile_ranks, _RankedValues
    from ._quantile_codes_gpu import _RADIX_MAX_RANKS, _order_statistics_f32

    n = int(h[0].shape[0])
    qs = np.linspace(0.0, 1.0, nbins + 1)[1:-1].tolist()
    ranks = _quantile_ranks(n, qs)
    if ranks.size > _RADIX_MAX_RANKS:
        return None
    y_d = dense_codes(y_codes)
    s_d = np.asarray(s_codes, dtype=np.int64).ravel()
    S, X, Y = int(s_d.max()) + 1, nbins + 1, int(y_d.max()) + 1
    hd = [cp.asarray(np.ascontiguousarray(x)) for x in h]
    s_dev = cp.asarray(s_d.astype(np.int32))
    y_dev = cp.asarray(y_d.astype(np.int32))
    product, table, count = _product_kernel(cp), _table_kernel(cp), _count_kernel(cp)
    high, low = _feistel_bits(n)
    rk = _round_keys(base, k)
    bad = cp.zeros(1, dtype=cp.int32)
    out = np.empty(k, dtype=np.float64)  # Intentional float64: the statistic _cmi_from_counts returns
    block = max(1, _BLOCK_ELEMENTS // max(1, n))
    for p0 in range(0, k, block):
        kb = min(block, k - p0)
        v = cp.empty((kb, n), dtype=cp.float32)
        product(hd[0], hd[1], hd[2], cp.asarray(rk[p0 : p0 + kb]), np.int32(high), np.int32(low), np.int32(li), np.uint32(n), v, bad)
        stats = cp.asnumpy(_order_statistics_f32(cp, v, ranks))
        if int(bad.get()[0]):
            return None  # a product beyond float32: the host's non-finite rule
        edges_table = np.full((kb, nbins), np.inf)  # Intentional float64: the host's edges are double precision
        for r in range(kb):
            if np.unique(stats[r]).size <= nbins:
                return None  # possibly few distinct values: the host's exact-level rule
            edges = np.unique(_sorted_linear_quantiles(_RankedValues(n, dict(zip(ranks.tolist(), stats[r]))), qs))
            edges_table[r, : edges.size] = edges
        codes = count(v, cp.asarray(edges_table), cp.ones(kb, dtype=cp.int8), np.int64(n), np.int32(nbins))
        del v
        counts = cp.zeros(kb * S * X * Y, dtype=cp.uint64)
        table(codes, s_dev, y_dev, np.int64(n), np.int32(S), np.int32(X), np.int32(Y), counts)
        del codes
        tables = cp.asnumpy(counts).view(np.int64).reshape(kb, S, X, Y)
        for r in range(kb):
            out[p0 + r] = _cmi_from_counts(tables[r], n, min_rows)
    return out


__all__ = ["leg_null_device"]
