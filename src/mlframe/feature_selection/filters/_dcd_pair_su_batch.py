"""Layer 51: batched pairwise-SU sibling for ``_dynamic_cluster_discovery``.

The pair joint entropies have a device twin, ``_dcd_pair_su_gpu`` (pairs streamed in blocks, each uploading only its column block of the code matrix).

Carved out of ``_dynamic_cluster_discovery.py`` (already > 1k LOC, per memory rule) so the batched-entry path stays a focused module.

WHY
---
DCD computes pairwise SU one pair at a time via ``pair_su(state, a, b)``. For p features there are O(p^2) potential pairs. With L47 tau-auto calibration
sampling 100 random pairs that's 100 individual function calls; with the L48 hierarchy at 20 anchors that's 190 calls; the live in-greedy-loop discover step
touches even more. Each call pays:

- Python attribute / cache lookups on the shared ``DCDState`` object.
- An entropy() call per UNIQUE column appearing in the batch (already cached by ``state.column_entropy_cache`` from iter587, but the cache miss costs a
  merge_vars + entropy call).
- A merge_vars + entropy on the joint (genuinely per-pair).

``pair_su_batch`` shaves the marginal-entropy cost by sweeping all UNIQUE column indices that appear in the requested pair list FIRST, populating
``state.column_entropy_cache`` in one pass. The marginal sweep reuses the same merge_vars + entropy primitives as the single-pair API, so H(X_a)/H(X_b) are
bit-identical. The genuinely per-pair joint H(X_a, X_b) is precomputed in one prange-over-pairs kernel and read back through ``pair_su``; that joint is
SELECTION-EQUIVALENT and agrees to ~1 ULP with the serial kernel (a single-pair batch is bit-identical; a multi-pair batch may reorder the reduction by one ULP
under numba's parallel codegen - see the kernel docstring below).

Net win: the unique-column sweep avoids the merge_vars + entropy per-column cost being paid multiple times when a column appears in many pairs (which is the
common case for tau-auto's ~100-pair sample and the L48 hierarchy's anchors-cross-anchors O(K^2) sweep).

The function ALSO honours ``state.pairwise_su_cache``: pairs already in the cache return their stored value instead of recomputing. This lets a caller warm part
of the cache via single calls then batch a larger sweep with cache hits for the warm subset.

Contract:

  - Selection-equivalent to looped ``pair_su(state, a, b)`` for any pair list, any ``distance`` ('su' / 'vi' / 'auto' / 'sotoca_pla'), and any cache state; SU
    values agree to ~1 ULP (marginals bit-identical, the parallel joint reduction may differ by one ULP on a multi-pair batch).
  - Returns a 1-D double ndarray of length len(pair_indices).
  - Mutates ``state.pairwise_su_cache`` and ``state.column_entropy_cache`` in-place (cache-warming is a feature: subsequent single-pair calls hit the cache).
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

import numpy as np
from mlframe.feature_selection.filters._fast_host_ops import columns_as_rows
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

try:
    from numba import njit, prange

    @njit(nogil=True, cache=True, parallel=True)
    def _batch_joint_entropy_pairs(fd, a_arr, b_arr, nb_arr):
        """H(X_a, X_b) for every (a_arr[i], b_arr[i]) pair, prange over the OUTER pair index. Each iteration runs the same single-thread joint-histogram +
        ascending-class-id entropy reduction that ``info_theory._class_encoding.joint_entropy_2var`` runs - only the pair loop is parallel (independent outputs).
        Results are SELECTION-EQUIVALENT to calling that kernel per pair and agree to ~1 ULP: a single-pair batch is bit-identical, but under a real multi-pair batch
        numba's parallel=True codegen may reorder the inner -(p*log p) reduction by one ULP (~2e-16) on some bin patterns. That is far below any downstream
        tau/threshold margin. The DCD hot loop scores one anchor against K candidates, so K joints share the anchor column -> parallelising over pairs amortises the one
        thread-spawn across all K and keeps operands hot in cache. Wins 7.1x @30k / 8.55x @300k / 5.11x @1M (bench_pair_su_batch_over_pairs).
        """
        k = a_arr.shape[0]
        out = np.empty(k, dtype=np.float64)  # Intentional float64: symmetric-uncertainty output buffer (statistic)
        n = fd.shape[0]
        for i in prange(k):
            ia = a_arr[i]
            ib = b_arr[i]
            nb_a = nb_arr[ia]
            size = nb_a * nb_arr[ib]
            hist = np.zeros(size, dtype=np.int64)
            for r in range(n):
                hist[fd[r, ia] + fd[r, ib] * nb_a] += 1
            h = 0.0
            for c in range(size):
                cnt = hist[c]
                if cnt != 0:
                    p = cnt / n
                    h += np.log(p) * p
            out[i] = -h
        return out

    @njit(nogil=True, cache=True, parallel=True)
    def _batch_joint_entropy_columns(cols, a_slot, b_slot, nb_a_arr, nb_b_arr):
        """:func:`_batch_joint_entropy_pairs` over contiguous per-column rows: ``cols[s]`` is a column's codes, ``a_slot`` / ``b_slot`` index ``cols`` and ``nb_a_arr`` /
        ``nb_b_arr`` hold the bin counts of each pair's two columns. Same histogram and the same ascending-cell reduction, so the values are identical to the strided kernel's.
        """
        k = a_slot.shape[0]
        out = np.empty(k, dtype=np.float64)  # Intentional float64: symmetric-uncertainty output buffer (statistic)
        n = cols.shape[1]
        for i in prange(k):
            ca = cols[a_slot[i]]
            cb = cols[b_slot[i]]
            nb_a = nb_a_arr[i]
            size = nb_a * nb_b_arr[i]
            hist = np.zeros(size, dtype=np.int64)
            for r in range(n):
                hist[ca[r] + cb[r] * nb_a] += 1
            h = 0.0
            for c in range(size):
                cnt = hist[c]
                if cnt != 0:
                    p = cnt / n
                    h += np.log(p) * p
            out[i] = -h
        return out

    @njit(nogil=True, cache=True, parallel=True)
    def _batch_column_histograms(cols, nb_arr):
        """Counts of the codes of every row of ``cols`` (one contiguous column per row), prange over the columns: ``(k, max_nb)`` int64 with ``counts[j, v]`` the number of rows of column ``j`` holding ``v``.

        ``bad[j]`` is set when a column holds a code outside ``[0, nb_arr[j])`` (the caller then leaves that column to the serial path, which raises as it always did).
        """
        k = cols.shape[0]
        n = cols.shape[1]
        max_nb = 1
        for j in range(k):
            if nb_arr[j] > max_nb:
                max_nb = nb_arr[j]
        counts = np.zeros((k, max_nb), dtype=np.int64)
        bad = np.zeros(k, dtype=np.bool_)
        for j in prange(k):
            nb = nb_arr[j]
            for r in range(n):
                v = np.int64(cols[j, r])
                if v < 0 or v >= nb:
                    bad[j] = True
                    break
                counts[j, v] += 1
        return counts, bad

    @njit(nogil=True, cache=True)
    def _column_entropies(counts, nb_arr, bad, n, entropy):
        """``entropy(c[c > 0] / n, 0.0)`` of every row ``c = counts[j, :nb_arr[j]]`` not marked ``bad`` (NaN there): the host loop's values, through the same kernel."""
        out = np.full(counts.shape[0], np.nan)
        for j in range(counts.shape[0]):
            if not bad[j]:
                c = counts[j, : nb_arr[j]]
                out[j] = entropy(c[c > 0] / n, 0.0)
        return out

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - numba always present in prod
    _HAVE_NUMBA = False


def _validate_batch_joint_entropy_pairs_inputs(a_arr: np.ndarray, b_arr: np.ndarray, nb_arr: np.ndarray) -> None:
    """Host-side pre-launch guard for :func:`_batch_joint_entropy_pairs` ( ). The njit kernel indexes ``hist[fd[r, ia] + fd[r, ib]*nb_a]`` with ``boundscheck=False``
    and no validation of its own - a non-positive nbins for a referenced column silently corrupts memory instead of raising, unlike every CUDA kernel in this
    cluster (which pre-validate exactly this class of input before launch). Deliberately O(k) (k = number of pairs), not a per-row code-range scan - the latter
    would cost O(n*k) and defeat the point of this batched kernel; not reachable via the normal ``categorize_dataset`` contract, but this function's signature lets
    a caller supply its own ``nb_arr`` override, so at least the cheap nbins>=1 precondition should fail loudly here instead of corrupting memory silently."""
    if int(nb_arr[a_arr].min(initial=1)) < 1 or int(nb_arr[b_arr].min(initial=1)) < 1:
        raise ValueError("_batch_joint_entropy_pairs: nbins must be >= 1 for every referenced column")


#: Row width (bytes) and pair count from which the codes of the pairs' columns are copied into contiguous rows before the histograms are built. The strided kernel reads two codes
#: per row at a stride of one full row of the matrix; measured at 100000 rows (int32 codes): 200 columns 60 pairs 113 -> 80 ms, 256 columns 32 pairs 74 -> 44 ms, 400 columns 60 pairs
#: 155 -> 85 ms, 100 columns 100 pairs 81 -> 82 ms (equal), 100 columns 30 pairs 27 -> 35 ms (the copy loses), and from 150 pairs even 100 columns win (178 -> 119 ms at 200).
_CONTIGUOUS_MIN_ROW_BYTES = 800
_CONTIGUOUS_MIN_PAIRS_WIDE = 32
_CONTIGUOUS_MIN_PAIRS_ANY = 150


def joint_entropies_of_pairs(fd: np.ndarray, a_arr: np.ndarray, b_arr: np.ndarray, nb_arr: np.ndarray) -> np.ndarray:
    """``H(X_a, X_b)`` of every pair: on the device when the kernel-tuning entry ``dcd_pair_entropy_backend`` says so (``_dcd_pair_su_gpu``, pairs in column blocks), else ``_joint_entropies_host``."""
    from ._dcd_pair_su_gpu import joint_entropies_dispatch

    return joint_entropies_dispatch(fd, a_arr, b_arr, nb_arr, _joint_entropies_host)


def _joint_entropies_host(fd: np.ndarray, a_arr: np.ndarray, b_arr: np.ndarray, nb_arr: np.ndarray) -> np.ndarray:
    """``H(X_a, X_b)`` of every pair on the host: the strided kernel, or the same histograms over contiguous copies of the referenced columns where that measured faster (see the thresholds above)."""
    k = int(a_arr.shape[0])
    row_bytes = int(fd.shape[1]) * int(fd.dtype.itemsize)
    contiguous = k >= _CONTIGUOUS_MIN_PAIRS_ANY or (k >= _CONTIGUOUS_MIN_PAIRS_WIDE and row_bytes >= _CONTIGUOUS_MIN_ROW_BYTES)
    if not contiguous:
        out: np.ndarray = _batch_joint_entropy_pairs(fd, a_arr, b_arr, nb_arr)
        return out
    used, inverse = np.unique(np.concatenate([a_arr, b_arr]), return_inverse=True)
    cols = columns_as_rows(fd, used)
    joint: np.ndarray = _batch_joint_entropy_columns(cols, inverse[:k], inverse[k:], nb_arr[a_arr], nb_arr[b_arr])
    return joint


_BATCH_MARGINALS_MIN_COLUMNS = 8
_BATCH_MARGINALS_BLOCK_BYTES = 64 * 1024 * 1024


def _warm_marginals_in_blocks(ec: dict, cols: list, fd: np.ndarray, fn_arr: np.ndarray, entropy: Any) -> list:
    """Marginal entropies of ``cols`` into ``ec`` from batched histograms; the columns it could not do (a code out of its declared range, or a failed block) are returned for the serial path.

    The columns go through in blocks of contiguous copies (the strided read of one column of an (n, p) matrix costs a cache line a row): one parallel histogram pass per block, then the entropy of each column from the
    same frequencies ``merge_vars`` returns (non-empty classes in ascending order, counts / n) through the same ``entropy``, so every value equals the serial one bit for bit.
    """
    n = int(fd.shape[0])
    leftover: list = []
    if n == 0:
        return list(cols)
    step = max(1, int(_BATCH_MARGINALS_BLOCK_BYTES // max(1, n * int(fd.dtype.itemsize))))
    for i0 in range(0, len(cols), step):
        block = cols[i0 : i0 + step]
        try:
            idx = np.asarray(block, dtype=np.int64)
            nbs = np.ascontiguousarray(fn_arr[idx], dtype=np.int64)
            counts, bad = _batch_column_histograms(columns_as_rows(fd, idx), nbs)
            # one compiled pass for the block's entropies (a host loop of a slice, a mask and a kernel call per column was 11 us a column over 10008 columns)
            hs = _column_entropies(counts, nbs, bad, np.int64(n), entropy)
        except Exception as e:  # nosec B110 - best effort: the serial path does the block
            logger.debug("batched marginal-entropy block failed (%s: %s); serial path", type(e).__name__, e)
            leftover.extend(block)
            continue
        good = ~bad
        ec.update(zip(idx[good].tolist(), hs[good].tolist()))
        leftover.extend(idx[bad].tolist())
    return leftover


def _warm_marginal_entropies(state: Any, pairs_list: list, fd: Optional[np.ndarray], fn: Optional[np.ndarray], dtype: type) -> None:
    """Populate ``state.column_entropy_cache`` for every column of the requested pairs that is not cached yet (best-effort; ``pair_su`` fills misses itself)."""
    # Batched marginal-entropy warmup: collect the unique column indices that participate in any pair AND are not already in state.column_entropy_cache, then compute
    # their marginal entropies in one sweep. Subsequent per-pair dispatches hit the warm cache for both marginals, leaving only the genuinely-unique joint H(X_a, X_b)
    # work to run per pair.
    if fd is not None and fn is not None:
        ec = state.column_entropy_cache
        needed: set = set()
        for ab in pairs_list:
            try:
                a, b = int(ab[0]), int(ab[1])
            except (TypeError, ValueError, IndexError):
                continue
            if a == b:
                continue
            if a not in ec:
                needed.add(a)
            if b not in ec:
                needed.add(b)
        if needed:
            # Re-use the same merge_vars / entropy primitives + the state-owned fn_arr / pair_buf scratch buffers that pair_su uses. Bit-equivalent: identical merge_vars call
            # shape (vars_indices=[col], var_is_nominal=None, fn_arr, dtype) -> identical freqs -> identical entropy().
            col_idx: Any = None
            try:
                from .info_theory import entropy, merge_vars
                fn_arr = state._fn_arr_cached
                if fn_arr is None:
                    fn_arr = np.asarray(fn, dtype=np.int64)
                    state._fn_arr_cached = fn_arr
                pair_buf = state._pair_idx_buf
                if pair_buf is None:
                    pair_buf = np.empty(2, dtype=np.int64)
                    state._pair_idx_buf = pair_buf
                serial_cols: "Iterable[int]" = needed
                if _HAVE_NUMBA and len(needed) >= _BATCH_MARGINALS_MIN_COLUMNS and fd.dtype.kind in "iu":
                    serial_cols = _warm_marginals_in_blocks(ec, sorted(needed), fd, fn_arr, entropy)  # what the batch could not do stays for the loop below
                for col_idx in serial_cols:
                    pair_buf[0] = int(col_idx)
                    # no argument left to its default: numba's dispatcher then resolves the call in the interpreter every time (60 us instead of 1 us, see ``evaluate_gain``'s call)
                    _, freqs_c, _ = merge_vars(fd, pair_buf[:1], None, fn_arr, dtype, 1, None, False)
                    ec[int(col_idx)] = float(entropy(freqs_c, 0.0))
            except Exception as e:  # nosec B110 - non-trivial body; best-effort/optional path, no module logger
                logger.debug("column-entropy cache warmup failed for column %r: %s", col_idx, e)
                # Defensive: if the warmup hits an unexpected shape (caller-supplied fd with wrong dtype, etc), drop the warmup and let pair_su handle each pair fresh. The final
                # SU values are still bit-equivalent because the warmup only POPULATES the cache; pair_su would have populated the same entries on miss.
                pass


def _precompute_joint_entropies(state: Any, pairs_list: list, fd: Optional[np.ndarray], fn: Optional[np.ndarray]) -> Optional[dict]:
    """Compute every not-yet-cached joint entropy in one prange-over-pairs kernel and stash it on ``state``; returns the cache dict (``None`` when not applicable)."""
    # Batch-over-pairs joint-entropy precompute (distance == 'su' only). The genuinely per-pair term is H(X_a, X_b); every other quantity is state-cached. Compute all
    # the not-yet-cached joints in ONE prange-over-pairs kernel and stash them on ``state._joint_entropy_batch_cache`` so the per-pair ``pair_su`` dispatch below
    # reads the joint instead of running the serial kernel. BIT-IDENTICAL (same float per pair) so all SU / pairwise-cache / counter semantics of the single-pair path
    # are preserved exactly; only the source of ``h_ab`` changes. Skipped for 'vi'/'auto'/ 'sotoca_pla' (different formulas) and when numba is unavailable.
    _joint_cache = None
    if _HAVE_NUMBA and getattr(state, "distance", "su") == "su" and fd is not None and fn is not None:
        pcache = getattr(state, "pairwise_su_cache", None)
        keys_a = []
        keys_b = []
        seen_keys: set = set()
        for ab in pairs_list:
            try:
                a, b = int(ab[0]), int(ab[1])
            except (TypeError, ValueError, IndexError):
                continue
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if pcache is not None and key in pcache:
                continue  # already cached -> pair_su returns early, no joint read
            if key in seen_keys:
                continue
            seen_keys.add(key)
            keys_a.append(key[0])
            keys_b.append(key[1])
        if keys_a:
            try:
                fn_arr = state._fn_arr_cached
                if fn_arr is None:
                    fn_arr = np.asarray(fn, dtype=np.int64)
                    state._fn_arr_cached = fn_arr
                a_arr = np.asarray(keys_a, dtype=np.int64)
                b_arr = np.asarray(keys_b, dtype=np.int64)
                _validate_batch_joint_entropy_pairs_inputs(a_arr, b_arr, fn_arr)
                h_ab_vals = joint_entropies_of_pairs(fd, a_arr, b_arr, fn_arr)
                _joint_cache = {(int(a_arr[i]), int(b_arr[i])): float(h_ab_vals[i]) for i in range(a_arr.shape[0])}
                state._joint_entropy_batch_cache = _joint_cache
            except Exception as e:  # pragma: no cover - defensive: fall back to serial joints
                logger.warning("batched joint-entropy computation failed, falling back to serial joints: %s", e)
                _joint_cache = None
                state._joint_entropy_batch_cache = None
    return _joint_cache


def pair_su_batch(
    state: Any,
    pair_indices: Iterable[tuple[int, int]],
    factors_data: Optional[np.ndarray] = None,
    factors_nbins: Optional[np.ndarray] = None,
    entropy_cache: Optional[dict] = None,
    dtype: type = np.int32,
) -> np.ndarray:
    """Compute SU(a, b) for every (a, b) in ``pair_indices`` via a batched marginal-entropy warmup + per-pair joint dispatch.

    Parameters
    ----------
    state
        ``DCDState`` instance owning the pairwise-SU cache + column entropy cache.
    pair_indices
        Iterable of (a, b) integer pairs. Order preserved in the output. Duplicate pairs are allowed; each returns the same cached value. Self-pairs ``a == b`` return
        ``1.0`` for ``distance in ('su', 'vi', 'auto', 'sotoca_pla')`` (matches ``pair_su``).
    factors_data, factors_nbins, dtype
        Optional overrides for the state-owned data / bin counts /
        per-sample class-id dtype. Default to ``state.factors_data`` /
        ``state.factors_nbins`` / ``np.int32`` - mirrors ``pair_su``.
    entropy_cache
        Forwarded to the single-pair ``pair_su`` dispatch (unused by the SU/VI branches that consume the per-column cache on state, accepted for symmetric API with
        ``pair_su``).

    Returns
    -------
    np.ndarray
        ``double`` array of shape ``(len(pair_indices),)`` holding
        ``SU(a, b)`` for each input pair in the input order.
    """
    # Lazy-import to break the circular dep with the parent module.
    from ._dynamic_cluster_discovery import pair_su

    pairs_list = list(pair_indices)
    n_pairs = len(pairs_list)
    out = np.empty(n_pairs, dtype=np.float64)  # Intentional float64: symmetric-uncertainty output buffer (statistic)
    if n_pairs == 0:
        return out

    from ._dynamic_cluster_discovery._dcd_metrics import _is_foreign, _scratch_state

    if _is_foreign(state, factors_data, factors_nbins):
        # data that is not the state's own is scored on its scratch state, as ``pair_su`` does; the warm-up has to fill THAT state's caches or the per-pair calls below recompute everything
        state = _scratch_state(state, factors_data, factors_nbins)
        factors_data = factors_nbins = None

    fd = factors_data if factors_data is not None else state.factors_data
    fn = factors_nbins if factors_nbins is not None else state.factors_nbins

    _warm_marginal_entropies(state, pairs_list, fd, fn, dtype)

    _joint_cache = _precompute_joint_entropies(state, pairs_list, fd, fn)

    # Per-pair joint dispatch. ``pair_su`` honours the same cache the warmup populated, so this is the bit-equivalent fall-through.
    unreadable_pairs: list = []  # pairs whose indices cannot be read score 0.0, set after the loop
    try:
        for i, ab in enumerate(pairs_list):
            try:
                a, b = int(ab[0]), int(ab[1])
            except (TypeError, ValueError, IndexError):
                unreadable_pairs.append(i)
                continue
            out[i] = float(pair_su(
                state, a, b,
                entropy_cache=entropy_cache,
                factors_data=fd, factors_nbins=fn,
                dtype=dtype,
            ))
    finally:
        if _joint_cache is not None:
            state._joint_entropy_batch_cache = None
    for i in unreadable_pairs:
        log_throttle(logger, "dcd_pair_su_batch.unreadable_pair", logging.WARNING, "pair %d is not an index pair; its score is 0.0", i)
        out[i] = 0.0
    return out


__all__ = ["pair_su_batch"]
