"""DCD pairwise metrics + pruning predicates (carved from ``_dynamic_cluster_discovery.py``).

Leaf module: MI-based pairwise symmetric uncertainty / variation of information, the binary aggregate helper, and the multi-order ``should_be_pruned``
predicate. The info-theory kernels (``mi``/``entropy``/``merge_vars``/``symmetric_uncertainty``) are lazy-imported in-body as in the original, so this module
imports no DCD parent symbol.
"""

from __future__ import annotations

import functools
import logging
import threading
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from . import DCDState

from mlframe.utils.log_throttle import log_throttle

from .._fe_usability_signal import _crit_np_dtype

logger = logging.getLogger(__name__)


@functools.cache
def _info_theory_modules() -> "tuple[Any, Any]":
    """``(info_theory, info_theory.shared)``, imported on first use (this module imports no info-theory symbol at load time). The pair metrics read their kernels off these modules on
    each call, so a patched module attribute is still the one called; a ``from ... import`` statement inside the pair functions ran on every pair (0.3 s of import machinery over the
    30000 pairs of a 10000-column fit)."""
    from .. import info_theory
    from ..info_theory import shared

    return info_theory, shared


def _same_view(a, b) -> bool:
    """Whether ``a`` and ``b`` are the same array view: same shape, strides and first element. Sharing memory is not enough: another column block or a reversed view of one buffer shares it too."""
    if getattr(a, "shape", None) != getattr(b, "shape", None):
        return False
    try:
        return bool(a.strides == b.strides and a.__array_interface__["data"][0] == b.__array_interface__["data"][0])
    except (AttributeError, KeyError) as exc:
        logger.warning("_same_view: no data pointer for a view (%s); falling back to may_share_memory, which can only over-report sharing", exc)
        return bool(np.may_share_memory(a, b))


def _is_foreign(state, factors_data, factors_nbins) -> bool:
    """Whether the caller passed a factors matrix or bin counts that describe different data from the state's own.

    The state's caches (pair SU, per-column entropy, the cached ``fn`` array) describe ITS matrix: served for another dataset they returned the state's SU, and
    written with it they poisoned later lookups, so foreign data is scored on a scratch copy. Not an identity test: the state stores ``np.asarray(factors_nbins)``,
    a new object whenever the caller passed a list or another dtype, and every DCD hot-path call hands the ORIGINAL arrays back in. Identity sent each of those
    through the uncached scratch path and doubled the fit time. The matrix counts as the state's own when it is the same view of the same buffer; the bin counts, a
    handful of ints, are compared by value.
    """
    own_fd, own_fn = state.factors_data, state.factors_nbins
    if factors_data is not None and factors_data is not own_fd:
        if own_fd is None or not _same_view(factors_data, own_fd):
            return True
    if factors_nbins is not None and factors_nbins is not own_fn:
        if own_fn is None or not np.array_equal(np.asarray(factors_nbins), np.asarray(own_fn)):
            return True
    return False

# Reentrant: a weakref.finalize callback can run on the thread that holds it while a collection happens inside the locked block.
_SCRATCH_LOCK = threading.RLock()
_SCRATCH_BY_STATE: "dict[int, dict]" = {}  # id(state) -> {(id(factors_data), id(factors_nbins)): (scratch state, factors_data, factors_nbins)}; dropped with the state
_SCRATCH_PER_STATE_MAX = 4


def _scratch_state(state, factors_data, factors_nbins):
    """A shallow copy of ``state`` pointed at the override data, with empty caches so nothing crosses datasets.

    The copy is kept per (state, override arrays): the screen hands the same row-subsample matrix to every call of a cluster-discovery pass, and a fresh copy per call had empty caches, so the batch
    warm-up (joint entropies, per-column entropies, pair SU) was computed on a copy that was thrown away and every later call recomputed the same pairs (half of the SU calls of a 40000-row fit).
    The arrays are held by the entry, so the ids stay valid while it lives."""
    import weakref

    with _SCRATCH_LOCK:
        per_state = _SCRATCH_BY_STATE.get(id(state))
        if per_state is None:
            per_state = _SCRATCH_BY_STATE[id(state)] = {}
            weakref.finalize(state, _SCRATCH_BY_STATE.pop, id(state), None)
        key = (id(factors_data), id(factors_nbins))
        hit = per_state.get(key)
        if hit is not None and hit[1] is factors_data and hit[2] is factors_nbins:
            return hit[0]
        scratch = _new_scratch_state(state, factors_data, factors_nbins)
        if len(per_state) >= _SCRATCH_PER_STATE_MAX:
            per_state.pop(next(iter(per_state)))  # evict-ok: a miss builds a fresh scratch state for that array pair
        per_state[key] = (scratch, factors_data, factors_nbins)
    return scratch


def _new_scratch_state(state, factors_data, factors_nbins):
    """The uncached construction of :func:`_scratch_state`."""
    import copy
    from collections import OrderedDict

    scratch = copy.copy(state)
    scratch.factors_data = factors_data if factors_data is not None else state.factors_data
    scratch.factors_nbins = factors_nbins if factors_nbins is not None else state.factors_nbins
    scratch.pairwise_su_cache = OrderedDict()
    scratch.column_entropy_cache = {}
    scratch._fn_arr_cached = None
    scratch._pair_idx_buf = None
    return scratch

def _no_matrix(fn_name: str, a: int, b: int) -> float:
    """NaN for a pair that cannot be scored because the state carries no factors matrix, said once per process.

    0.0 would claim "not redundant at all" (SU) or "functionally equivalent" (VI) - a measurement nobody made.
    """
    log_throttle(
        logger, f"dcd_{fn_name}_without_matrix", logging.WARNING,
        "%s(%s, %s): the state has no factors matrix, so nothing can be computed; returning NaN (unknown).", fn_name, a, b,
    )
    return float("nan")


def _pair_su_auto(state: DCDState, a: int, b: int, key: tuple, cache: Any, entropy_cache: Optional[dict], fd: np.ndarray, fn: np.ndarray, dtype: type) -> float:
    """``distance="auto"``: the tighter of the SU and VI similarity scores for the pair (cached under the pair key)."""
    # Layer 46: ``"auto"`` runs the SU and VI branches in sequence and reports the tighter redundancy score. The two underlying scores share the per-column entropy
    # cache + fn_arr / pair_buf scratch buffers, so the extra work over a pure SU pair is one extra mi() njit call + the final max(). The VI branch already caches
    # H(X_a), H(X_b); SU caches them too; the only net-new work is the mi(a, b) joint computation.
    _orig_distance = state.distance
    # Roll back the counter increments we did above; the two recursive calls below will re-increment them once each (one pair counts as one auto-call worth of SU/MI
    # work).
    state.n_cache_misses -= 1
    state.n_su_calls -= 1
    try:
        state.distance = "su"
        su_score = pair_su(
            state, a, b,
            entropy_cache=entropy_cache,
            factors_data=fd, factors_nbins=fn, dtype=dtype,
        )
        # Pop the SU score from the cache so the VI computation below does not return the SU score on lookup; the final max() will repopulate the cache under the same
        # key.
        state.pairwise_su_cache.pop(key, None)
        state.distance = "vi"
        vi_score = pair_su(
            state, a, b,
            entropy_cache=entropy_cache,
            factors_data=fd, factors_nbins=fn, dtype=dtype,
        )
        state.pairwise_su_cache.pop(key, None)
    finally:
        state.distance = _orig_distance
    su_combined = float(max(su_score, vi_score))
    cache[key] = su_combined
    state.cache_evict_lru()
    return su_combined


def _pair_su_symmetric(state: DCDState, a: int, b: int, key: tuple, fd: np.ndarray, fn: np.ndarray, dtype: type) -> float:
    """Symmetric uncertainty of columns ``a`` and ``b`` from the per-column entropy cache plus the (possibly batch-precomputed) joint entropy."""
    # 2026-06-03 bench-attempt-rejected (bench_miller_madow_su_edges): wiring a Miller-Madow entropy correction into this SU edge gives NO actionable win. At DCD's
    # binning cap (~10 bins) and realistic n, independent high-cardinality pairs already score SU ~0.01-0.03 (far below tau), so there is no plug-in over-clustering
    # to correct; MM only shaves ~0.01 off true-redundancy SU. Plug-in entropy stays. iter587: avoid the 3-merge_vars cost of calling ``symmetric_uncertainty(x=[a],
    # y=[b], ...)`` for every pair. H(X_a) and H(X_b) are functions of a single column each, so the marginal merge_vars + entropy work is identical for every pair
    # containing that column. Cache per-column entropies in state (lazy, populated on miss); only the joint H(X_a, X_b) is genuinely pair-unique and runs every call.
    # Net work per pair:
    # 3 merge_vars + 3 entropy --> 1 merge_vars + 1 entropy + 2 dict lookups (cold) or 0 + 0 + 2 (warm), preserving bit-equivalent SU since both formulations compute
    # the same H(X_a) + H(X_b) + H(X_a, X_b) -> 2*(H_a + H_b - H_ab)/(H_a + H_b).
    _it, _its = _info_theory_modules()
    entropy, merge_vars, joint_entropy_2var = _it.entropy, _it.merge_vars, _its.joint_entropy_2var_auto
    # iter589: cache the int64 view of factors_nbins on state so it is not re-asarray'd every call. ``fn`` is typically already int64 but np.asarray still pays a
    # dispatch.
    fn_arr = state._fn_arr_cached
    if fn_arr is None:
        fn_arr = np.asarray(fn, dtype=np.int64)
        state._fn_arr_cached = fn_arr
    # iter589: reuse a 2-element int64 scratch buffer instead of allocating ``np.array([a, b], dtype=np.int64)`` every call. merge_vars takes vars_indices by-value
    # (its njit body iterates the contents and accumulates classes in a separate output), so mutating the buffer between successive calls is safe.
    pair_buf = state._pair_idx_buf
    if pair_buf is None:
        pair_buf = np.empty(2, dtype=np.int64)
        state._pair_idx_buf = pair_buf
    ec = state.column_entropy_cache
    h_a = ec.get(a)
    if h_a is None:
        pair_buf[0] = a
        _, freqs_a, _ = merge_vars(
            fd, pair_buf[:1], None, fn_arr, dtype=dtype,
        )
        h_a = float(entropy(freqs_a))
        ec[a] = h_a
    h_b = ec.get(b)
    if h_b is None:
        pair_buf[0] = b
        _, freqs_b, _ = merge_vars(
            fd, pair_buf[:1], None, fn_arr, dtype=dtype,
        )
        h_b = float(entropy(freqs_b))
        ec[b] = h_b
    # iter: the joint H(X_a, X_b) is the ONLY genuinely per-pair term (the marginals are state-cached above), so it runs on every cache-miss pair - ~24k pairs at 600
    # rows / ~345k at full scene. ``merge_vars`` here builds a length-n ``final_classes`` array + a lookup-table remap pass that this SU path discards (it only
    # consumes the pruned freqs for ``entropy``); the dedicated 2-var ``joint_freqs_2var`` kernel returns the IDENTICAL normalized nonzero freqs without that wasted
    # alloc+remap, ~23x faster per pair at BIT-IDENTICAL numerics (verified max-abs-diff 0.0 vs merge_vars across uniform/sparse/skew/const data, all n; bench
    # D:/Temp/microbench_pairsu2.py). iter (wasted-work sweep): the per-pair joint freqs array is consumed by NOTHING but the very next ``entropy`` call ->
    # ``joint_entropy_2var`` FUSES the histogram->entropy reduction, dropping the intermediate normalized-freqs array, the ``freqs[freqs > 0]`` mask, and entropy's
    # ``log(freqs) * freqs`` temporary. ~1.24x per pair, BIT-IDENTICAL (max-abs-diff 0.0 vs entropy(joint_freqs_2var(...)) over 960 cases; bench
    # D:/Temp/ww_micro_jointentropy.py, test_joint_entropy_2var.py). iter (2026-07 batch-over-pairs): the joint H(X_a, X_b) is the ONLY memory-bandwidth-bound term
    # left (marginals are state-cached above). When ``pair_su_batch`` drives a whole pair list it precomputes all the joints in ONE prange-over-pairs kernel (each
    # thread runs the same serial ``joint_entropy_2var`` reduction for a different pair), stashing them on ``state._joint_entropy_batch_cache`` keyed by the same
    # (min,max) tuple. Read it here so the per-pair dispatch skips the serial joint kernel; miss -> compute inline exactly as before. SELECTION-EQUIVALENT, not
    # strictly bit-identical: under a real multi-pair batch numba's parallel=True codegen may reorder the inner -(p*log p) reduction by ~1 ULP vs the serial kernel (a
    # single-pair batch is bit-identical). That ~2e-16 is far below any tau_cluster margin, so cluster membership is unaffected. See bench_pair_su_batch_over_pairs.py
    # (7.1x @30k / 8.55x @300k) and test_dcd_discover_batch_warm_equivalence.py (asserts identical selection + ~1-ULP value agreement).
    _jbc = getattr(state, "_joint_entropy_batch_cache", None)
    h_ab = None if _jbc is None else _jbc.get(key)
    if h_ab is None:
        h_ab = float(joint_entropy_2var(fd, a, b, int(fn_arr[a]), int(fn_arr[b])))
    else:
        h_ab = float(h_ab)
    denom = h_a + h_b
    if denom <= 1e-12:
        su = 0.0
    else:
        su = 2.0 * (h_a + h_b - h_ab) / denom
    return su


def _pair_vi_similarity(state: DCDState, a: int, b: int, fd: np.ndarray, fn: np.ndarray, dtype: type) -> float:
    """``distance="vi"``: the normalised Variation-of-Information similarity ``1 - VI/log(K_a * K_b)`` clamped to [0, 1]."""
    # Proper Variation of Information distance. Pre-fix this branch was a silent alias of ``"su"``: it called ``symmetric_uncertainty`` and returned SU, ignoring the
    # user's opt-in to VI semantics. The in-source comment even confessed "Here we approximate via SU"; user got zero of the documented VI behaviour.
    #
    # Implementation: VI(X, Y) = H(X) + H(Y) - 2 I(X; Y) = H(X, Y)
    # - I(X; Y). Normalised by ``log(K_x * K_y)`` -> stays in
    # [0, 1] (Meila 2007 normalization). Returned as a similarity score ``1 - VI_norm`` so the membership rule ``score > tau_cluster`` stays semantically aligned with
    # the SU branch ("higher = more redundant -> prune from pool").
    _it, _its = _info_theory_modules()
    mi, entropy, merge_vars = _it.mi, _it.entropy, _it.merge_vars
    import math
    # iter590: same buffer-reuse + fn_arr cache as the iter589 SU branch above. Replaces per-call np.array([a]) / np.array([b]) / np.asarray(fn) allocations with the
    # cached state-side buffers.
    fn_arr = state._fn_arr_cached
    if fn_arr is None:
        fn_arr = np.asarray(fn, dtype=np.int64)
        state._fn_arr_cached = fn_arr
    pair_buf = state._pair_idx_buf
    if pair_buf is None:
        pair_buf = np.empty(2, dtype=np.int64)
        state._pair_idx_buf = pair_buf
    # mi(fd, x, y, ...) takes 1-D vars arrays. Use two non-overlapping 1-element views into the same 2-element pair_buf so x=pair_buf[0:1] and y=pair_buf[1:2]; the mi
    # njit body reads both views and never mutates them, so aliasing into one backing buffer is safe.
    pair_buf[0] = a
    pair_buf[1] = b
    mi_ab = float(mi(fd, pair_buf[0:1], pair_buf[1:2], fn_arr, dtype=dtype))
    # iter587: same per-column entropy cache as the SU branch above - H(X_a) / H(X_b) recomputation was the dominant per-call cost.
    ec = state.column_entropy_cache
    h_a = ec.get(a)
    if h_a is None:
        pair_buf[0] = a
        _, freqs_a, _ = merge_vars(fd, pair_buf[:1], None, fn_arr, dtype=dtype)
        h_a = float(entropy(freqs_a))
        ec[a] = h_a
    h_b = ec.get(b)
    if h_b is None:
        pair_buf[0] = b
        _, freqs_b, _ = merge_vars(fd, pair_buf[:1], None, fn_arr, dtype=dtype)
        h_b = float(entropy(freqs_b))
        ec[b] = h_b
    vi = max(0.0, h_a + h_b - 2.0 * mi_ab)
    norm = math.log(max(2, int(fn_arr[a]) * int(fn_arr[b])))
    # clamp upper bound to 1.0 defensively. Numerical FP noise can push vi/norm below 0, allowing the score to exceed 1.0 even though the analytical bound holds.
    su = max(0.0, min(1.0, 1.0 - vi / norm)) if norm > 0 else 0.0
    return su


def _pair_su_sotoca_membership(state: DCDState, a: int, b: int, fd: np.ndarray, fn: np.ndarray, dtype: type) -> float:
    """``distance="sotoca_pla"``: unsupervised SU fallback for membership decisions (the target-aware distance would leak ``y`` into the support)."""
    # LEAKAGE FIREWALL. The Sotoca-Pla 2010 distance is TARGET-AWARE - it reads I(X_i; Y) and I(X_j; Y):
    #   d(X_i, X_j) = 2 H(X_i, X_j) - I(X_i; X_j) - I(X_i; Y) - I(X_j; Y)
    # But ``pair_su`` is used ONLY to decide UNSUPERVISED cluster membership / pool pruning (discover_cluster_members, tau auto-calibration, the hierarchy analyser).
    # Letting a y-aware score choose which candidates get pruned lets the target decide the feature support - and a pruned candidate never gets a later y-aware
    # accept/reject re-screen, so this is exactly the leak the rest of the clustering machinery forbids (_cluster_aggregate.py: "Aggregation is UNSUPERVISED; only the
    # accept/reject GATE sees y"). So for membership we ALWAYS fall back to the unsupervised symmetric uncertainty here, regardless of target availability. A
    # legitimate target-aware comparison belongs in the swap accept-gate (evaluate_swap_candidate), which is permitted to see y; it does not route through this
    # distance.
    if not getattr(state, "_warned_sotoca_membership", False):
        logger.warning(
            "DCD distance 'sotoca_pla' is target-aware and cannot drive "
            "unsupervised cluster membership without leaking y into the "
            "feature support; using symmetric uncertainty (SU) for pruning "
            "instead. Set dcd_distance to 'su'/'vi'/'auto' to silence this."
        )
        state._warned_sotoca_membership = True  # type: ignore[attr-defined]
    _it, _its = _info_theory_modules()
    symmetric_uncertainty = _it.symmetric_uncertainty
    # iter616 caching pattern (fn_arr + pair_buf scratch) retained.
    fn_arr = state._fn_arr_cached
    if fn_arr is None:
        fn_arr = np.asarray(fn, dtype=np.int64)
        state._fn_arr_cached = fn_arr
    pair_buf = state._pair_idx_buf
    if pair_buf is None:
        pair_buf = np.empty(2, dtype=np.int64)
        state._pair_idx_buf = pair_buf
    pair_buf[0] = a
    pair_buf[1] = b
    su = float(symmetric_uncertainty(
        fd, pair_buf[0:1], pair_buf[1:2], fn_arr, dtype=dtype,
    ))
    return su


def pair_su(state: DCDState, a: int, b: int, entropy_cache: Optional[dict] = None, factors_data: Optional[np.ndarray]=None, factors_nbins: Optional[np.ndarray]=None, dtype: type=np.int32) -> float:
    """Cached symmetric-uncertainty between columns ``a`` and ``b``.

    Returns SU(X_a, X_b) in [0, 1] under ``distance='su'`` (default). For ``distance='vi'`` returns ``1 - VI/log(K_a * K_b)``
    (clamped to [0, 1]); for ``'sotoca_pla'`` it deliberately returns the UNSUPERVISED SU (leakage firewall: a target-aware distance must not choose the support). ``distance='auto'`` returns
    ``max(SU, VI_sim)`` per pair - linear-friendly duplicates (SU strong) and non-linear functional equivalences (VI
    tighter), at the cost of one extra MI computation per pair. Cache key: ``(min(a,b), max(a,b))`` (4x cheaper than a
    frozenset). Foreign ``factors_*`` overrides are scored on a scratch copy (``_is_foreign``); no matrix gives NaN.
    """
    if a == b:
        return 1.0
    if _is_foreign(state, factors_data, factors_nbins):
        return pair_su(_scratch_state(state, factors_data, factors_nbins), a, b, dtype=dtype)
    key = (a, b) if a < b else (b, a)
    cache = state.pairwise_su_cache
    if key in cache:
        cache.move_to_end(key)
        state.n_cache_hits += 1
        return float(cache[key])
    fd = factors_data if factors_data is not None else state.factors_data
    fn = factors_nbins if factors_nbins is not None else state.factors_nbins
    if fd is None or fn is None:
        return _no_matrix("pair_su", a, b)
    state.n_cache_misses += 1
    state.n_su_calls += 1
    if state.distance == "auto":
        return _pair_su_auto(state, a, b, key, cache, entropy_cache, fd, fn, dtype)
    if state.distance == "su":
        su = _pair_su_symmetric(state, a, b, key, fd, fn, dtype)
    elif state.distance == "vi":
        su = _pair_vi_similarity(state, a, b, fd, fn, dtype)
    elif state.distance == "sotoca_pla":
        su = _pair_su_sotoca_membership(state, a, b, fd, fn, dtype)
    else:
        raise ValueError(f"DCD: unknown distance {state.distance!r}")
    cache[key] = su
    state.cache_evict_lru()
    return float(su)

def pair_vi(state: DCDState, a: int, b: int, factors_data: Optional[np.ndarray]=None, factors_nbins: Optional[np.ndarray]=None, dtype: type=np.int32) -> float:
    """Variation-of-Information distance between columns ``a`` and ``b`` in nats: ``VI(X_a, X_b) = H(X_a) + H(X_b) - 2 I(X_a; X_b)``.

    VI is a proper metric (Meila 2007): non-negative, symmetric, zero iff X_a and X_b are functionally equivalent, and satisfies the triangle inequality. The
    ``"vi"`` and ``"auto"`` branches of ``pair_su`` consume the SAME H_a, H_b and I_ab via the per-column entropy cache, then normalise to a [0,1] similarity score.

    This helper returns raw VI in nats for users who need the metric interpretation (cluster cohesion plots, comparison with SU). Reuses
    ``state.column_entropy_cache`` and the ``_pair_idx_buf`` / ``_fn_arr_cached`` scratch buffers populated by ``pair_su``; foreign ``factors_*`` overrides are
    scored on a scratch copy for the same reason as there. NaN when there is no matrix: VI = 0.0 would mean "functionally equivalent".
    """
    if a == b:
        return 0.0
    if _is_foreign(state, factors_data, factors_nbins):
        return pair_vi(_scratch_state(state, factors_data, factors_nbins), a, b, dtype=dtype)
    fd = factors_data if factors_data is not None else state.factors_data
    fn = factors_nbins if factors_nbins is not None else state.factors_nbins
    if fd is None or fn is None:
        return _no_matrix("pair_vi", a, b)
    _it, _its = _info_theory_modules()
    mi, entropy, merge_vars = _it.mi, _it.entropy, _it.merge_vars
    fn_arr = state._fn_arr_cached
    if fn_arr is None:
        fn_arr = np.asarray(fn, dtype=np.int64)
        state._fn_arr_cached = fn_arr
    pair_buf = state._pair_idx_buf
    if pair_buf is None:
        pair_buf = np.empty(2, dtype=np.int64)
        state._pair_idx_buf = pair_buf
    ec = state.column_entropy_cache
    h_a = ec.get(a)
    if h_a is None:
        pair_buf[0] = a
        _, freqs_a, _ = merge_vars(fd, pair_buf[:1], None, fn_arr, dtype=dtype)
        h_a = float(entropy(freqs_a))
        ec[a] = h_a
    h_b = ec.get(b)
    if h_b is None:
        pair_buf[0] = b
        _, freqs_b, _ = merge_vars(fd, pair_buf[:1], None, fn_arr, dtype=dtype)
        h_b = float(entropy(freqs_b))
        ec[b] = h_b
    pair_buf[0] = a
    pair_buf[1] = b
    mi_ab = float(mi(fd, pair_buf[0:1], pair_buf[1:2], fn_arr, dtype=dtype))
    return max(0.0, h_a + h_b - 2.0 * mi_ab)

def should_be_pruned(state: DCDState, candidate: int | tuple[int, ...]) -> bool:
    """Return True iff ``candidate`` (int column index OR tuple of indices for higher-order interactions) is DCD-pruned.

    For tuples (interactions_order >= 2), returns True iff ALL components are pruned (Critic1/B-3 fix). A partially-pruned tuple stays scoreable.
    """
    if state is None or state.pool_pruned_mask is None:
        return False
    mask = state.pool_pruned_mask
    n_cols = mask.shape[0]
    if isinstance(candidate, (int, np.integer)):
        idx = int(candidate)
        return 0 <= idx < n_cols and bool(mask[idx])
    # Iterable / tuple / array of indices.
    try:
        components = list(candidate)
    except TypeError as _exc:
        logger.debug("should_be_pruned fell back to its default after %s", type(_exc).__name__)
        return False
    if not components:
        return False
    for comp in components:
        idx = int(comp)
        if not (0 <= idx < n_cols and bool(mask[idx])):
            return False
    return True

def _aggregate_fit_edges(values: np.ndarray, *, method: str, n_bins: int) -> np.ndarray:
    """Bin edges that reproduce ``_binarize_aggregate``'s codes via ``searchsorted(edges[1:-1], v, side="right")`` (same rule, same fallbacks)."""
    values = np.asarray(values, dtype=_crit_np_dtype()).ravel()
    n_bins = max(2, int(n_bins))
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros(2, dtype=np.float64)  # Intentional float64: edge vector output contract
    if method == "quantile":
        edges = np.unique(np.quantile(finite, np.linspace(0, 1, n_bins + 1)))
        if edges.size >= 3:
            return np.asarray(edges, dtype=np.float64)  # Intentional float64: edge vector output contract
    mn, mx = float(finite.min()), float(finite.max())
    if mx <= mn:
        return np.array([mn, mx], dtype=np.float64)  # Intentional float64: edge vector output contract; no inner edges -> constant code 0
    return np.linspace(mn, mx, n_bins + 1)


def _binarize_aggregate(values: np.ndarray, *, method: str, n_bins: int, dtype) -> np.ndarray:
    """Discretise a continuous aggregate to integer bin codes matching the MRMR quantization style. Conservative fallback: uniform binning when quantile produces
    degenerate edges."""
    values = np.asarray(values, dtype=_crit_np_dtype()).ravel()
    n_bins = max(2, int(n_bins))
    if values.size == 0:
        return np.zeros(0, dtype=dtype)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros(values.shape, dtype=dtype)
    # NaN/Inf rows were excluded only from the EDGE computation above - the `values` array passed to searchsorted/the uniform-binning arithmetic below still included
    # them, so a non-finite row got silently routed into a REAL bin (searchsorted places NaN past every finite edge -> the last bin in quantile mode;
    # NaN.astype(int64) -> garbage, clamped to 0 by np.clip in uniform mode) instead of a dedicated out-of-band code, unlike the discretization module's own
    # convention elsewhere in this codebase. Not currently live (every call site pre-sanitizes with nan_to_num), but this is the defense-in-depth fix regardless.
    nonfinite_mask = ~np.isfinite(values)
    if method == "quantile":
        try:
            edges = np.quantile(finite, np.linspace(0, 1, n_bins + 1))
            edges = np.unique(edges)
            if edges.size < 3:
                raise ValueError("degenerate quantile edges")
            binned = np.searchsorted(edges[1:-1], values, side="right")
        except Exception as e:
            logger.warning("quantile-edge binning failed, result degraded to min-max linear binning: %s", e)
            mn, mx = float(finite.min()), float(finite.max())
            if mx <= mn:
                return np.zeros(values.shape, dtype=dtype)
            binned = np.clip(((values - mn) / (mx - mn) * n_bins).astype(np.int64), 0, n_bins - 1)
    else:
        mn, mx = float(finite.min()), float(finite.max())
        if mx <= mn:
            return np.zeros(values.shape, dtype=dtype)
        # Route non-finite values to 0.0 BEFORE the float->int cast (avoids a NaN->int64 "invalid value
        # encountered in cast" RuntimeWarning); the real code gets overwritten by the NaN mask below anyway.
        safe_values = np.where(nonfinite_mask, mn, values)
        binned = np.clip(((safe_values - mn) / (mx - mn) * n_bins).astype(np.int64), 0, n_bins - 1)
    if nonfinite_mask.any():
        binned = binned.astype(np.int64)
        binned[nonfinite_mask] = n_bins  # dedicated out-of-band NaN/Inf code, one past every real bin
    return binned.astype(dtype)
