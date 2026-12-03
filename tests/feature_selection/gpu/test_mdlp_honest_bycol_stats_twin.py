"""Device per-permutation code counts, occupied codes and same-labels test match the host ``_bycol_perm_label_stats`` for two seeds; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._mdlp_honest_bycol_stats import _bycol_perm_label_stats
from mlframe.feature_selection.filters._mdlp_honest_bycol_stats_twin_gpu import bycol_perm_label_stats_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, P=5, n=2000, K=7):
    """Permuted label codes, the raw labels (equal to the codes in some permutations), and a subset of evaluation rows."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, K, size=(P, n)).astype(np.int64)
    raw = codes.copy()
    raw[1::2] = rng.integers(0, K, size=(raw[1::2].shape[0], n))
    eval_rows = np.sort(rng.choice(n, size=n // 2, replace=False)).astype(np.int64)
    return P, codes, eval_rows, raw, n


@pytest.mark.parametrize("seed", [0, 1])
def test_bycol_perm_label_stats_device_matches_host(seed):
    """Device per-column permutation label statistics match the host values exactly, including the same_labels flag."""
    _needs_gpu()
    P, codes, eval_rows, raw, n = _data(seed)
    h_ky, h_ny, h_same = _bycol_perm_label_stats(P, codes, eval_rows.size, eval_rows, n, raw)
    d = bycol_perm_label_stats_dev(P, codes, eval_rows.size, eval_rows, n, raw)
    assert d is not None
    d_ky, d_ny, d_same = d
    max_err = max(float(np.max(np.abs(np.asarray(h_ky) - d_ky))), float(np.max(np.abs(np.asarray(h_ny) - d_ny))))
    print(f"seed {seed} max abs error {max_err} same_labels host {bool(h_same)} device {d_same}")
    assert max_err == 0
    assert bool(h_same) == d_same


@pytest.mark.parametrize("seed", [0, 1])
def test_bycol_perm_label_stats_device_same_labels_true(seed):
    """Device label statistics match the host when the labels equal the codes, exercising the same_labels path."""
    _needs_gpu()
    P, codes, _, _, n = _data(seed)
    all_rows = np.arange(n, dtype=np.int64)
    h_ky, h_ny, h_same = _bycol_perm_label_stats(P, codes, n, all_rows, n, codes.copy())
    d = bycol_perm_label_stats_dev(P, codes, n, all_rows, n, codes.copy())
    assert d is not None
    d_ky, d_ny, d_same = d
    max_err = max(float(np.max(np.abs(np.asarray(h_ky) - d_ky))), float(np.max(np.abs(np.asarray(h_ny) - d_ny))))
    print(f"seed {seed} identical labels max abs error {max_err} same_labels host {bool(h_same)} device {d_same}")
    assert max_err == 0
    assert bool(h_same) and d_same
