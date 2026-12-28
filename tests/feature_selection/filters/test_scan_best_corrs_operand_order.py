"""_scan_best_corrs hands the dispatcher the operands in order of first appearance and each pair's local indices, the layout the np.unique numbering built."""

import itertools

import numpy as np

from mlframe.feature_selection.filters import batch_pair_usability_corr_gpu as B
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_prevalence as M


def test_operand_matrix_in_first_seen_order(monkeypatch):
    """Rows in first-appearance order and local pair indices pointing at each pair's own operands."""
    rng = np.random.default_rng(0)
    pks = list(itertools.combinations(range(60), 2))
    rng.shuffle(pks)
    pks = pks[:900]
    rows = rng.standard_normal((60, 500)).astype(np.float32)
    calls = []

    def stub(y, X, a, b, form_ids=None, **_kwargs):
        """Record the call and score nothing."""
        calls.append((X.copy(), a.copy(), b.copy()))
        return np.zeros((a.shape[0], 3), np.float32), "stub"

    monkeypatch.setattr(B, "dispatch_batch_pair_usability_corr", stub)
    M._scan_best_corrs(pks, rng.standard_normal(500), lambda i: rows[i])
    assert len(calls) == 1
    X, a, b = calls[0]
    ab = np.asarray(pks)
    uniq, first = np.unique(ab, return_index=True)
    order = uniq[np.argsort(first, kind="stable")]
    np.testing.assert_array_equal(X, rows[order])
    np.testing.assert_array_equal(order[a], ab[:, 0])
    np.testing.assert_array_equal(order[b], ab[:, 1])
