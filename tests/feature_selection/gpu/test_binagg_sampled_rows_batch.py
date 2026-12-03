"""The sampled rows of the device candidates of a (group, agg) pair come back in one transfer and equal the per-candidate reads; the verdicts do not change."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def test_batched_rows_equal_the_per_candidate_reads():
    """Same arrays as ``_rows_to_host`` candidate by candidate, in the criterion dtype; the cases that do not apply return None."""
    from mlframe.feature_selection.filters._binned_agg_linear_usability import _rows_to_host, _sampled_rows_batch

    rng = np.random.default_rng(0)
    n = 500
    cands = {"a": cp.asarray(rng.integers(0, 12, n).astype(np.int8)), "b": cp.asarray(rng.standard_normal(n).astype(np.float32)), "c": cp.asarray(rng.integers(0, 40, n).astype(np.int64))}
    rows = np.sort(rng.choice(n, 200, replace=False))
    rows_dev = cp.asarray(rows)
    got = _sampled_rows_batch(cands, rows_dev)
    assert got is not None
    for name, v in cands.items():
        np.testing.assert_array_equal(got[name], _rows_to_host(v, rows_dev))
    assert _sampled_rows_batch({"a": cands["a"]}, rows_dev) is None  # one candidate: nothing to batch
    assert _sampled_rows_batch({"a": cands["a"], "h": np.zeros(n)}, rows_dev) is None  # a host candidate
    assert _sampled_rows_batch(cands, None) is None
    assert _sampled_rows_batch({"a": cands["a"], "m": cands["b"][:, None]}, rows_dev) is None  # not one-dimensional
