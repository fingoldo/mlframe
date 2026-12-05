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


def test_a_mixed_dtype_batch_comes_back_in_the_criterion_dtype_not_the_promoted_double(monkeypatch):
    """Candidates of mixed integer and float dtypes stack to double on the device; the block is cast to the criterion dtype before the copy back, so the read is not double."""
    from mlframe.feature_selection.filters._binned_agg_linear_usability import _rows_to_host, _sampled_rows_batch
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    rng = np.random.default_rng(1)
    n = 400
    cands = {"a": cp.asarray(rng.integers(0, 12, n).astype(np.int8)), "b": cp.asarray(rng.standard_normal(n).astype(np.float32)), "c": cp.asarray(rng.integers(0, 40, n).astype(np.int64))}
    rows_dev = cp.asarray(np.sort(rng.choice(n, 150, replace=False)))
    reads = []
    real_get = cp.ndarray.get

    def spy(self, *a, **kw):
        """Record the dtype of every device-to-host read, then read."""
        reads.append(str(self.dtype))
        return real_get(self, *a, **kw)

    monkeypatch.setattr(cp.ndarray, "get", spy)
    got = _sampled_rows_batch(cands, rows_dev)
    assert reads == [str(np.dtype(_crit_np_dtype()))]
    for name, v in cands.items():
        np.testing.assert_array_equal(got[name], _rows_to_host(v, rows_dev))
