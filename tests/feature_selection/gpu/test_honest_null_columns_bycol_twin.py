"""Device twin of the per-node permutation test of ``honest_null_columns_bycol`` (step a): the counter-hash draws give the same null gains and the same accept decision as the host reference, for two seeds.

The numba-RNG node test (``_mdlp_permutation_batch_njit``) draws its own permutations; the number of node decisions that differ from it is printed, not asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._cuda_probe import cuda_available
from mlframe.feature_selection.filters._mdlp_honest_bycol_hashed_gpu import (
    accept_split_hashed_dev,
    accept_split_hashed_ref,
    perm_gains_hashed_dev,
    perm_gains_hashed_ref,
)

pytestmark = pytest.mark.skipif(not cuda_available(), reason="no usable CUDA device")

N_ROWS = 1500
N_PERM = 200
MIN_SPLIT = 5
ALPHA = 0.05


def _node_fixture(seed: int, n_classes: int):
    """Build one node: a normal feature ``x`` and a class label ``y`` binned from a noisy copy of ``x``, both sorted by ``x``."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N_ROWS)
    signal = x + 0.8 * rng.normal(size=N_ROWS)
    y = np.digitize(signal, np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1])).astype(np.int32)
    order = np.argsort(x, kind="stable")
    return np.ascontiguousarray(x[order]), np.ascontiguousarray(y[order])


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("seed", [11, 2024])
def test_hashed_null_gains_match_host_reference(seed: int, n_classes: int) -> None:
    """Device counter-hash permutation gains match the host reference to within 1e-9."""
    x, y = _node_fixture(seed, n_classes)
    node_id = (1 << 32) | 3
    dev = perm_gains_hashed_dev(x, y, n_classes, MIN_SPLIT, N_PERM, seed, node_id)
    assert dev is not None, "the device twin returned nothing on a machine with a CUDA device"
    ref = perm_gains_hashed_ref(x, y, n_classes, MIN_SPLIT, N_PERM, seed, node_id)
    err = float(np.max(np.abs(dev - ref)))
    print(f"[hashed null gains] seed={seed} K={n_classes} max abs err={err:.3e}")
    assert err < 1e-9


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("seed", [11, 2024])
def test_hashed_accept_decision_matches_host_reference(seed: int, n_classes: int) -> None:
    """Device hashed accept decision for the observed root split equals the host reference."""
    from mlframe.feature_selection.filters.supervised_binning import _mdlp_best_split_inc_njit

    x, y = _node_fixture(seed, n_classes)
    _, observed, _, _, _ = _mdlp_best_split_inc_njit(x, y.astype(np.int64), n_classes, MIN_SPLIT)
    node_id = 5
    dev = accept_split_hashed_dev(x, y, n_classes, observed, MIN_SPLIT, N_PERM, seed, node_id, ALPHA)
    assert dev is not None, "the device twin returned nothing on a machine with a CUDA device"
    ref = accept_split_hashed_ref(x, y, n_classes, observed, MIN_SPLIT, N_PERM, seed, node_id, ALPHA)
    assert dev == ref


def test_hashed_vs_numba_rng_node_decisions_printed() -> None:
    """Print how many node decisions of the hashed device test differ from the numba-RNG test over 40 nodes; and bounds the disagreement."""
    from mlframe.feature_selection.filters._mdlp_validated_split import _mdlp_permutation_batch_njit
    from mlframe.feature_selection.filters.supervised_binning import _mdlp_best_split_inc_njit

    differ = 0
    total = 0
    for seed in (11, 2024):
        for n_classes in (2, 3):
            x, y = _node_fixture(seed, n_classes)
            _, observed, _, _, _ = _mdlp_best_split_inc_njit(x, y.astype(np.int64), n_classes, MIN_SPLIT)
            for node_id in range(10):
                dev = accept_split_hashed_dev(x, y, n_classes, observed, MIN_SPLIT, N_PERM, seed, node_id, ALPHA)
                assert dev is not None, "the device twin returned nothing on a machine with a CUDA device"
                y64 = y.astype(np.int64)
                numba_rng = bool(
                    _mdlp_permutation_batch_njit(
                        x[None, :].copy(), y64[None, :].copy(), np.array([x.shape[0]], dtype=np.int64), np.array([observed]), np.array([n_classes], dtype=np.int64), MIN_SPLIT, N_PERM,
                        np.array([seed + node_id], dtype=np.int64), ALPHA,
                    )[0]
                )
                total += 1
                differ += int(dev != numba_rng)
    print(f"[hashed vs numba-RNG node decisions] differ={differ} of {total}")
    assert differ <= total // 4, f"the hashed device test disagrees with the numba-RNG test on {differ} of {total} nodes (measured 0 of 40)"


def _pipeline_fixture(seed: int, n: int, k: int):
    """Build ``n`` rows and ``k`` normal columns with a binary label, and 15 feature-bin and 15 refine quantile edges per column."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = ((X[:, 0] + 0.7 * X[:, 1] + 0.5 * rng.normal(size=n)) > 0).astype(np.int64)
    qs_fb = np.linspace(1 / 16, 15 / 16, 15)
    qs_rf = np.linspace(1 / 32, 31 / 32, 15)
    q_fb = np.stack([np.quantile(X[:, j], qs_fb) for j in range(k)])
    q_rf = np.stack([np.quantile(X[:, j], qs_rf) for j in range(k)])
    lens = np.full(k, 15, dtype=np.int64)
    return X, y, q_fb, lens, q_rf, lens.copy()


@pytest.mark.parametrize("a_min_n", [5000, 10**9], ids=["analytic_on", "node_tests"])
@pytest.mark.parametrize("seed", [11, 2024])
def test_bycol_device_cut_and_gain_parity_20000x20(seed: int, a_min_n: int) -> None:
    """Device by-column null cuts and node gains match the host reference on 20000x20 data, and the cuts are compared with the numba-RNG cuts (printed)."""
    from mlframe.feature_selection.filters._mdlp_honest_bycol_hashed_pipeline import (
        _outer_labels,
        honest_null_columns_bycol_dev,
        honest_null_columns_bycol_ref_cuts,
    )
    from mlframe.feature_selection.filters._mdlp_honest_bycol_hashed_gpu import node_key
    from mlframe.feature_selection.filters._mdlp_honest_bycol_njit import _mdlp_cuts_presorted

    X, y, q_fb, fb_len, q_rf, rf_len = _pipeline_fixture(seed, 20000, 20)
    n_perm = 8
    a_min_cell = 5.0
    dev = honest_null_columns_bycol_dev(X, y, 2, q_fb, fb_len, q_rf, rf_len, n_perm, seed, a_min_n=a_min_n, a_min_cell=a_min_cell)
    assert dev is not None, "the device twin returned nothing on a machine with a CUDA device"
    _, _, info = dev
    ref_cuts, ref_gains = honest_null_columns_bycol_ref_cuts(X, y, 2, q_fb, fb_len, q_rf, rf_len, n_perm, seed, a_min_n=a_min_n, a_min_cell=a_min_cell)
    cut_err, shape_mismatch = 0.0, 0
    for key, rc in ref_cuts.items():
        dc = info["cuts"][key]
        if dc.shape != rc.shape:
            shape_mismatch += 1
        else:
            cut_err = max(cut_err, float(np.max(np.abs(dc - rc))) if rc.size else 0.0)
    common = [k_ for k_ in ref_gains if k_ in info["gains"]]
    gain_err = max((float(np.max(np.abs(info["gains"][k_] - ref_gains[k_]))) for k_ in common), default=0.0)
    nonempty = sum(1 for c in info["cuts"].values() if c.size)
    print(f"[bycol device cut parity] a_min_n={a_min_n} nonempty={nonempty} seed={seed} cut max abs err={cut_err:.3e} shape mismatches={shape_mismatch} of {len(ref_cuts)}"
          f" gain max abs err={gain_err:.3e} over {len(common)} node tests, launches={info['launches']}")
    assert shape_mismatch == 0 and cut_err < 1e-9 and gain_err < 1e-9

    from mlframe.feature_selection.filters._numba_utils_root_decision import column_tie_runs  # noqa: F401  -- import check only
    yb = _outer_labels(y.astype(np.int64), np.uint64(node_key(seed, 1 << 62)), n_perm)
    differ = 0
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs = np.ascontiguousarray(X[order, j])
        for b in range(n_perm):
            numba_rng = _mdlp_cuts_presorted(xs, yb[b][order], 2, 5, 8, 0.05, n_perm, seed, a_min_n, a_min_cell)
            dc = info["cuts"][(j, b)]
            differ += int(dc.shape != numba_rng.shape or not np.array_equal(dc, numba_rng))
    print(f"[bycol device vs numba-RNG cut differences] a_min_n={a_min_n} seed={seed} differ={differ} of {X.shape[1] * n_perm}")
