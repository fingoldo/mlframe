"""The batched heavy-tail flags equal the exact per-column gate on the same columns; a column the cache does not hold takes the exact gate."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _columns(seed=0):
    """Clean, spike-contaminated, heavy-tailed and NaN-holding columns of one length."""
    rng = np.random.default_rng(seed)
    n = 40_000
    cols = []
    for k in range(16):
        x = rng.standard_normal(n)
        if k % 3 == 0:
            x[rng.integers(0, n, 6)] *= 1000.0
        if k % 4 == 1:
            x = np.exp(rng.standard_normal(n))
        if k % 5 == 2:
            x[::97] = np.nan
        cols.append(x)
    return cols


def test_batched_flags_equal_the_exact_gate():
    """Every column the batch stores answers True/False as the exact gate does."""
    import mlframe.feature_selection.filters.hermite_fe._hermite_robust as R

    cols = _columns()
    R._HEAVY_TAIL_FLAGS.clear()
    stored = R.precompute_heavy_tail_flags(cols)
    assert stored == len(cols)
    mismatches = [i for i, c in enumerate(cols) if R._detect_heavy_tail(c) != R._detect_heavy_tail_exact(c)]
    assert mismatches == []


def test_a_column_outside_the_cache_takes_the_exact_gate():
    """A miss (an unseen column) answers as the exact gate, not from a stale entry."""
    import mlframe.feature_selection.filters.hermite_fe._hermite_robust as R

    R._HEAVY_TAIL_FLAGS.clear()
    x = np.random.default_rng(9).standard_normal(5000)
    assert R._detect_heavy_tail(x) == R._detect_heavy_tail_exact(x)


def test_the_univariate_generator_fills_the_batch_flags_and_keeps_its_output(monkeypatch):
    """The generator prefills the flags of its columns in a device batch, clears them after the sweep, and emits the same frame as with the batch off."""
    import pandas as pd

    import mlframe.feature_selection.filters._orthogonal_univariate_fe as U
    import mlframe.feature_selection.filters.hermite_fe._hermite_robust as R

    rng = np.random.default_rng(3)
    n = 3000
    X = pd.DataFrame({f"c{i}": rng.standard_normal(n) for i in range(8)})
    X.loc[rng.integers(0, n, 4), "c1"] = 5000.0
    y = X["c0"].to_numpy() ** 2 + X["c1"].to_numpy() * 1e-3
    seen = []
    real = R.precompute_heavy_tail_flags

    def spy(columns, **_kw):
        """Record the batch size, then run the real batch."""
        seen.append(len(columns))
        return real(columns, **_kw)

    import mlframe.feature_selection.filters.hermite_fe.shared as S

    monkeypatch.setattr(S, "precompute_heavy_tail_flags", spy)
    with_batch = U._generate_univariate_basis_features_impl(X, y=y, degrees=(2, 3))
    assert seen and sum(seen) == 8
    assert not R._HEAVY_TAIL_FLAGS
    import mlframe.feature_selection.filters._orthogonal_univariate_fe._heavy_tail_prefill as H

    monkeypatch.setattr(H, "_prefill_heavy_tail_flags", lambda X_, cols_: None)
    without = U._generate_univariate_basis_features_impl(X, y=y, degrees=(2, 3))
    pd.testing.assert_frame_equal(with_batch, without)


def test_flags_of_a_second_sweep_are_restored_without_an_upload(monkeypatch):
    """A column whose flag an earlier sweep computed is restored from the process memo: the second precompute uploads nothing and the flags equal the exact gate."""
    import mlframe.feature_selection.filters.hermite_fe._hermite_robust as R

    cols = _columns(seed=4)
    R._HEAVY_TAIL_FLAGS.clear()
    R._HEAVY_TAIL_SEEN.clear()
    assert R.precompute_heavy_tail_flags(cols) == len(cols)
    assert all(R.heavy_tail_flag_seen(c) for c in cols)
    R.clear_heavy_tail_flags()
    uploads = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the host arrays that go up."""
        if isinstance(a, np.ndarray):
            uploads.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    assert R.precompute_heavy_tail_flags(cols) == len(cols)
    assert uploads == []
    assert [R._detect_heavy_tail(c) for c in cols] == [R._detect_heavy_tail_exact(c) for c in cols]
