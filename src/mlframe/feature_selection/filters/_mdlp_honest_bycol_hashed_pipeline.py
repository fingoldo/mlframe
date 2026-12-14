"""Counter-hash bycol pipeline: the host reference ``honest_null_columns_bycol_hashed_ref`` and the device path ``honest_null_columns_bycol_dev``.

Every random draw is the counter hash of ``_mdlp_honest_bycol_hashed_gpu``: the outer label permutation of row ``b`` is keyed by
``node_key(seed, _OUTER_NODE)`` and permutation ``b``; the per-node permutation test of the MDLP tree is keyed by ``node_key(seed, node_id)``
with ``node_id = (depth << 32) | split_index``.

Tie rule (changed on host and device both): a null gain counts as reaching the observed gain when it is within ``TIE_TOL = 1e-12`` (relative)
of it. Device and host gains differ by rounding, so an exact tie must not flip a decision. ``_accept_ref`` and the device accept use the same rule.

Reference: every node gain runs in numba, and the root is tested without the precheck (the host documents that the precheck does not change the result).

Device path, per column: the root precheck is ``root_decision_packed_dev`` over the permutations (packed labels and dedup on the host, no draws); the
node tests of the tree are ``perm_gain_hashed`` launches (one per node test, host-driven DFS); the supervised edges are ``supervised_edges_branch`` /
``supervised_edges_dedup`` through ``supervised_edges_sorted_dev``; the joint counts are ``joint_from_sorted`` through ``joint_from_sorted_dev``; the
occupied X bins are ``occupied_rows_dev``. The MI and corrected value are computed on the host from the device joint tables (``mi_from_joint_batch_auto``).
The device path is not one fused launch: its launch count is reported.
"""

from __future__ import annotations


from typing import Any
import math

import numpy as np
from numba import njit

from ._mdlp_honest_bycol_hashed_gpu import TIE_TOL, node_key, perm_gains_hashed_dev
from ._mah_ktc import mi_from_joint_batch_auto
from ._mdlp_honest_bycol_njit import _supervised_edges_sorted
from ._mdlp_honest_bycol_njit_sorted_twin_gpu import joint_from_sorted_dev, occupied_rows_dev, supervised_edges_sorted_dev
from ._numba_utils_cross_module import _analytic_p_value, _compact_labels, _count_candidates_njit, _mi_codes, _n_unique_codes
from ._numba_utils_root_decision import column_tie_runs, dedup_label_bits, pack_label_rows, pack_sorted_labels_from_bits
from ._numba_utils_root_decision_twin_gpu import root_decision_packed_dev
from ._numba_utils_cross_module import _mdlp_best_split_njit

_OUTER_NODE = 1 << 62
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)


@njit(cache=True, nogil=True, inline="always")
def _sm(z):
    """SplitMix64 finaliser applied to a uint64 value; the counter hash that every permutation draw of this pipeline is built from."""
    z = z + _GOLDEN
    z = (z ^ (z >> np.uint64(30))) * _C1
    z = (z ^ (z >> np.uint64(27))) * _C2
    return z ^ (z >> np.uint64(31))


@njit(cache=True, nogil=True)
def _shuffled_labels(y, nk, p):
    """Labels ``y`` read through the counter-hash Fisher-Yates of permutation ``p`` under node key ``nk`` (the device arithmetic of ``perm_gain_hashed``)."""
    n = y.shape[0]
    lab = np.empty(n, dtype=np.int64)
    for i in range(n):
        lab[i] = y[i]
    pk = _sm(nk + np.uint64(p) * _GOLDEN)
    for i in range(n - 1, 0, -1):
        h = _sm(pk + np.uint64(i) * _GOLDEN)
        j = np.int64(((h >> np.uint64(32)) * np.uint64(i + 1)) >> np.uint64(32))
        t = lab[i]
        lab[i] = lab[j]
        lab[j] = t
    return lab


@njit(cache=True, nogil=True)
def _perm_gains_njit(x, y, n_classes, min_split, n_perm, nk):
    """Null gains of the hashed permutations of ``y`` (host numba twin of ``perm_gain_hashed``)."""
    gains = np.empty(n_perm, dtype=np.float64)  # Intentional float64: null gain vector
    for p in range(n_perm):
        lab = _shuffled_labels(y, nk, p)
        _, g, _, _, _ = _mdlp_best_split_njit(x, lab, n_classes, min_split)
        gains[p] = g
    return gains


@njit(cache=True, nogil=True)
def _outer_labels(y, nk, n_perm):
    """Return an ``(n_perm, n)`` int64 matrix whose row ``b`` is the label vector ``y`` shuffled by permutation ``b`` under node key ``nk``."""
    out = np.empty((n_perm, y.shape[0]), dtype=np.int64)
    for b in range(n_perm):
        out[b] = _shuffled_labels(y, nk, b)
    return out


def _reach_rule(gains: np.ndarray, gain: float, alpha: float) -> bool:
    """Accepted when at most ``B - 1 - q_idx`` null gains reach the observed gain (within ``TIE_TOL``): the ``_mdlp_permutation_batch_njit`` rule."""
    n_perm = gains.shape[0]
    q_idx = max(0, min(math.ceil((1.0 - alpha) * n_perm) - 1, n_perm - 1))
    return bool(int(np.count_nonzero(gains >= gain - TIE_TOL * max(1.0, abs(gain)))) <= n_perm - 1 - q_idx)


def _tree_cuts(xs, ys, n_classes, min_split, max_depth, alpha, n_perm, seed, a_min_n, a_min_cell, gains_of, skip_root, counter, rec, key):
    """MDLP cut search of one sorted column with the hashed node test (``_mdlp_dfs``'s decisions). ``gains_of(x, yc, nc, ms, B, nk)`` gives the null gains of a node;
    ``skip_root`` ends the tree before the root test (the device precheck rejected it)."""
    cuts = []
    if skip_root:
        return np.empty(0, dtype=np.float64)  # Intentional float64: cut points
    stack = [(0, xs.shape[0], 0)]
    while stack:
        s, e, d = stack.pop()
        n = e - s
        if n < 2 * min_split or d >= max_depth:
            continue
        x = xs[s:e]
        yc, nc = _compact_labels(ys[s:e].astype(np.int64), n_classes)
        if nc <= 1:
            continue
        bi, g, _, _, _ = _mdlp_best_split_njit(x, yc, nc, min_split)
        if bi < 0 or g <= 0.0:
            continue
        split = 0.5 * (x[bi] + x[bi + 1])
        node = (d << 32) | int(bi)
        if n >= a_min_n and (float(n) / max(1.0, 2.0 * nc)) >= a_min_cell:
            n_cand = _count_candidates_njit(x, yc, min_split)
            acc = min(1.0, _analytic_p_value(g, n, nc) * max(1, n_cand)) < alpha
        else:
            counter[0] += 1
            gains = gains_of(x, yc, nc, min_split, n_perm, seed, node)
            rec[(key, node)] = gains
            acc = _reach_rule(gains, g, alpha)
        if acc:
            cuts.append(split)
            stack.append((s + bi + 1, e, d + 1))
            stack.append((s, s + bi + 1, d + 1))
    return np.sort(np.asarray(cuts, dtype=np.float64))  # Intentional float64: cut points


def _host_gains(x, yc, nc, min_split, n_perm, seed, node):
    """Host reference of the null gains of one MDLP node: runs ``_perm_gains_njit`` with the node key derived from ``seed`` and ``node``."""
    return _perm_gains_njit(x, yc.astype(np.int64), nc, min_split, n_perm, np.uint64(node_key(seed, node)))


def _dev_gains(x, yc, nc, min_split, n_perm, seed, node, counter_ref):
    """Device counterpart of ``_host_gains``: calls ``perm_gains_hashed_dev`` for one node and increments ``counter_ref[0]`` to count the launches."""
    counter_ref[0] += 1
    return perm_gains_hashed_dev(np.ascontiguousarray(x, dtype=np.float64), yc.astype(np.int32), nc, min_split, n_perm, seed, node)  # Intentional float64: the statistic runs in double precision, as the host reference


def _ref_pass(raw_cont, y, n_classes, q_fb, q_fb_len, q_rf, q_rf_len, n_perm, seed, min_split, max_depth, alpha, a_min_n, a_min_cell):
    """Reference: cuts ``{(j, b): cuts}``, node gains ``{(j, b, node): gains}``, plain and corrected ``(B, k)``."""
    n, k = raw_cont.shape
    y = np.ascontiguousarray(y, dtype=np.int64)
    yb_all = _outer_labels(y, np.uint64(node_key(seed, _OUTER_NODE)), n_perm)
    ky_eff = np.array([len(np.unique(yb_all[b])) for b in range(n_perm)], dtype=np.float64)  # Intentional float64: statistic input
    plain = np.zeros((n_perm, k), dtype=np.float64)  # Intentional float64: MI statistic
    corrected = np.zeros((n_perm, k), dtype=np.float64)  # Intentional float64: corrected MI statistic
    cuts_out: dict = {}
    gains_out: dict = {}
    nan_none = np.zeros(n, dtype=np.bool_)
    counter = [0]
    for j in range(k):
        col = np.ascontiguousarray(raw_cont[:, j], dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
        order = np.argsort(col, kind="stable")
        xsrt = col[order]
        qf = q_fb[j, : q_fb_len[j]]
        qr = q_rf[j, : q_rf_len[j]]
        for b in range(n_perm):
            ysrt = yb_all[b][order]
            cuts = _tree_cuts(xsrt, ysrt, n_classes, min_split, max_depth, alpha, n_perm, seed, a_min_n, a_min_cell, _host_gains, False, counter, gains_out,
                              (j, b))
            cuts_out[(j, b)] = cuts
            final = _supervised_edges_sorted(xsrt, cuts, qf, qr)
            nb = final.shape[0] + 1
            codes = np.empty(n, dtype=np.int64)
            from ._mdlp_honest_bycol_njit import _codes_at_rows_nan

            _codes_at_rows_nan(col, nan_none, np.arange(n, dtype=np.int64), final, nb, codes)
            mi = _mi_codes(codes, nb, yb_all[b], n_classes)
            kx = float(_n_unique_codes(codes))
            plain[b, j] = mi
            corrected[b, j] = mi - (kx - 1.0) * (ky_eff[b] - 1.0) / (2.0 * n)
    return plain, corrected, cuts_out, gains_out


def honest_null_columns_bycol_hashed_ref(raw_cont: Any, y: Any, n_classes: Any, q_fb: Any, q_fb_len: Any, q_rf: Any, q_rf_len: Any, n_perm: Any, seed: Any, min_split: int=5, max_depth: int=8, alpha: float=0.05,
                                         a_min_n: Any=10**9, a_min_cell: float=5.0) -> Any:
    """Host reference: ``(plain, corrected)``, each ``(n_perm, k)``, every draw from the counter hash, node gains in numba."""
    plain, corrected, _, _ = _ref_pass(raw_cont, y, n_classes, q_fb, q_fb_len, q_rf, q_rf_len, n_perm, seed, min_split, max_depth, alpha, a_min_n, a_min_cell)
    return plain, corrected


def honest_null_columns_bycol_ref_cuts(raw_cont: Any, y: Any, n_classes: Any, q_fb: Any, q_fb_len: Any, q_rf: Any, q_rf_len: Any, n_perm: Any, seed: Any, min_split: int=5, max_depth: int=8, alpha: float=0.05,
                                       a_min_n: Any=10**9, a_min_cell: float=5.0) -> Any:
    """Reference cut outputs ``{(j, b): cuts}`` and node gains ``{(j, b, node): gains}`` (for the device parity test)."""
    _, _, cuts, gains = _ref_pass(raw_cont, y, n_classes, q_fb, q_fb_len, q_rf, q_rf_len, n_perm, seed, min_split, max_depth, alpha, a_min_n, a_min_cell)
    return cuts, gains


def _precheck_bits(xsrt, yb_all, order, n_classes, min_split, alpha, a_min_n, a_min_cell):
    """Packed deduplicated label streams of the permutations for ``root_decision_packed_dev``: host numba packing, no draws."""
    n = xsrt.shape[0]
    run_start, run_end = column_tie_runs(xsrt)
    rows_packed = pack_label_rows(yb_all)
    W = (n + 63) >> 6
    raw_bits = np.empty(W, dtype=np.uint64)
    dd = np.empty(W + 1, dtype=np.uint64)
    forb = np.empty(run_start.shape[0] + 1, dtype=np.int64)
    B = yb_all.shape[0]
    bits = np.zeros((B, W + 1), dtype=np.uint64)
    m = np.zeros(B, dtype=np.int64)
    forb_all = np.zeros((B, forb.shape[0]), dtype=np.int64)
    nf = np.zeros(B, dtype=np.int64)
    for b in range(B):
        pack_sorted_labels_from_bits(rows_packed[b], order, raw_bits)
        mb, nfb = dedup_label_bits(raw_bits, n, run_start, run_end, dd, forb)
        bits[b, : dd.shape[0]] = dd
        m[b] = mb
        forb_all[b, :] = forb
        nf[b] = nfb
    return bits, m, forb_all, nf


def _dev_pass(raw_cont, y, n_classes, q_fb, q_fb_len, q_rf, q_rf_len, n_perm, seed, min_split, max_depth, alpha, a_min_n, a_min_cell):
    """Device path: cuts, node gains and plain / corrected statistics. Returns the outputs and the launch count."""
    from ._numba_utils_root_decision_twin_gpu import REJECTED

    n, k = raw_cont.shape
    y = np.ascontiguousarray(y, dtype=np.int64)
    yb_all = _outer_labels(y, np.uint64(node_key(seed, _OUTER_NODE)), n_perm)
    ky_eff = np.array([len(np.unique(yb_all[b])) for b in range(n_perm)], dtype=np.float64)  # Intentional float64: statistic input
    plain = np.zeros((n_perm, k), dtype=np.float64)  # Intentional float64: MI statistic
    corrected = np.zeros((n_perm, k), dtype=np.float64)  # Intentional float64: corrected MI statistic
    cuts_out: dict = {}
    gains_out: dict = {}
    launches = [0]
    for j in range(k):
        col = np.ascontiguousarray(raw_cont[:, j], dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
        order = np.argsort(col, kind="stable")
        xsrt = col[order]
        ysrt_all = np.ascontiguousarray(yb_all[:, order])
        qf = q_fb[j, : q_fb_len[j]]
        qr = q_rf[j, : q_rf_len[j]]
        # 1. root precheck on the device, one launch over all permutations of this column
        bits, m, forb, nf = _precheck_bits(xsrt, yb_all, order, n_classes, min_split, alpha, a_min_n, a_min_cell)
        verdict = root_decision_packed_dev(bits, m, forb, nf, min_split, alpha, a_min_n, a_min_cell)
        launches[0] += 1
        rejected = np.asarray(verdict == REJECTED)
        # 2. tree of each permutation, node gains on the device (one launch per node test)
        counter = [0]
        cuts_list = []
        for b in range(n_perm):
            cuts = _tree_cuts(xsrt, ysrt_all[b], n_classes, min_split, max_depth, alpha, n_perm, seed, a_min_n, a_min_cell,
                              lambda x, yc, nc, ms, B, sd, nd: _dev_gains(x, yc, nc, ms, B, sd, nd, launches), bool(rejected[b]), counter, gains_out, (j, b))
            cuts_out[(j, b)] = cuts
            cuts_list.append(cuts)
        # 3. supervised edges on the device, one launch over the permutations
        edges = supervised_edges_sorted_dev(np.broadcast_to(xsrt, (n_perm, n)), cuts_list, [qf] * n_perm, [qr] * n_perm)
        launches[0] += 1
        if edges is None:
            raise RuntimeError("supervised_edges_sorted_dev declined: the device pipeline is unavailable")
        # 4. joint counts on the device, one launch over the permutations
        joints = joint_from_sorted_dev(np.broadcast_to(xsrt, (n_perm, n)), ysrt_all, edges, n_classes)
        launches[0] += 1
        if joints is None:
            raise RuntimeError("joint_from_sorted_dev declined: the device pipeline is unavailable")
        NX = max(j_.shape[0] for j_ in joints)
        joint_pad = np.zeros((n_perm, NX, n_classes), dtype=np.int64)
        nx = np.array([j_.shape[0] for j_ in joints], dtype=np.int64)
        for b in range(n_perm):
            joint_pad[b, : nx[b]] = joints[b]
        occ = occupied_rows_dev(joint_pad, nx)
        launches[0] += 1
        if occ is None:
            raise RuntimeError("occupied_rows_dev declined: the device pipeline is unavailable")
        mi_all = mi_from_joint_batch_auto(joint_pad, np.full(n_perm, n, dtype=np.int64))
        for b in range(n_perm):
            mi = float(mi_all[b])
            kx = float(occ[b])
            plain[b, j] = mi
            corrected[b, j] = mi - (kx - 1.0) * (ky_eff[b] - 1.0) / (2.0 * n)
    return plain, corrected, cuts_out, gains_out, launches[0]


def honest_null_columns_bycol_dev(raw_cont: Any, y: Any, n_classes: Any, q_fb: Any, q_fb_len: Any, q_rf: Any, q_rf_len: Any, n_perm: Any, seed: Any, min_split: int=5, max_depth: int=8, alpha: float=0.05,  # audit-exempt: duplicate_function_body_subset -- the device path shares a prefix with its host reference by design; the two are compared by the equivalence tests
                                  a_min_n: Any=10**9, a_min_cell: float=5.0) -> Any:
    """Device path of the hashed bycol pipeline.

    Returns ``(plain, corrected, info)`` with ``info = {"cuts": {(j, b): cuts}, "gains": {(j, b, node): gains}, "launches": int}``, or ``None``
    without a usable CUDA device or above 16 classes. The launch count is per call and is not one fused kernel."""
    from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled

    if gpu_globally_disabled() or not cuda_available_for_run() or n_classes > 16:
        return None
    plain, corrected, cuts, gains, launches = _dev_pass(raw_cont, y, n_classes, q_fb, q_fb_len, q_rf, q_rf_len, n_perm, seed, min_split, max_depth,
                                                       alpha, a_min_n, a_min_cell)
    return plain, corrected, {"cuts": cuts, "gains": gains, "launches": launches}


__all__ = ["honest_null_columns_bycol_dev", "honest_null_columns_bycol_hashed_ref", "honest_null_columns_bycol_ref_cuts"]
