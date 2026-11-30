"""Cluster 11 regression: smoke tests for the stat_study kernels family_eval and preset_matrix_best on a tiny interaction (audit 2026-11-20, finding 11-F20)."""

import numpy as np

from mlframe.feature_selection._benchmarks.fe_operator_factory.stat_study import core


def _interaction(n=600, seed=0):
    """Operand matrices (x, |x|) / (z, |z|) and a binary target that depends only on sign(x * z)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    UX = np.ascontiguousarray(np.stack([x, np.abs(x)]))
    UZ = np.ascontiguousarray(np.stack([z, np.abs(z)]))
    y = (x * z > 0).astype(np.int64)
    return UX, UZ, y


def test_family_eval_plain_mode_scores_the_true_product_pair_highest():
    """Mode 0 (plain product): the (x, z) pair of role 0 carries the interaction and gets the largest MI, with zero shift."""
    UX, UZ, y = _interaction()
    mis, ts = core.family_eval(UX, UZ, y.astype(np.int64), y.astype(float), 0, 8, 2, False, 8, 0.0, False, False, 0.0, False, 5)
    assert mis.shape == (8,) and ts.shape == (8,)
    assert int(np.argmax(mis)) == 0
    assert mis[0] > 0.3
    assert np.all(ts == 0.0)


def test_preset_matrix_best_finds_the_multiplicative_operator():
    """With a product and a sum operator on offer, the best combination for a sign(x * z) target is the product of the raw operands."""
    UX, UZ, y = _interaction(seed=1)
    BI = {"mul": lambda a, b: a * b, "add": lambda a, b: a + b}
    best, ids = core.preset_matrix_best(UX, UZ, BI, y.astype(np.int64), k=8)
    assert ids == (0, 0, "mul")
    assert best > 0.3
