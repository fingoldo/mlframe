"""The HSIC y-side terms are built once per sampled target and reused, with the same values as a fresh build; the device twin keeps the memoised centred
Gram resident and scores as with a fresh upload."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _orthogonal_hsic_fe as H


def test_y_side_prep_is_memoised_and_equals_a_fresh_build(monkeypatch):
    """A second call with the same target returns the same tuple without building it again; another target or estimator builds its own."""
    H._Y_SIDE_MEMO.clear()
    builds = []
    real = H._hsic_y_side_build
    monkeypatch.setattr(H, "_hsic_y_side_build", lambda *a, **k: builds.append(1) or real(*a, **k))
    y = np.random.default_rng(0).normal(size=5000)
    a = H._hsic_y_side_prep(y, 5000, n_sample=300, random_state=1, estimator="biased")
    b = H._hsic_y_side_prep(y.copy(), 5000, n_sample=300, random_state=1, estimator="biased")
    assert a is b and len(builds) == 1
    idx = a[0]
    fresh = real(idx, y[idx], a[1], "biased")
    np.testing.assert_array_equal(a[2], fresh[2])
    H._hsic_y_side_prep(y, 5000, n_sample=300, random_state=1, estimator="unbiased")
    H._hsic_y_side_prep(y + 1.0, 5000, n_sample=300, random_state=1, estimator="biased")
    H._hsic_y_side_prep(y, 5000, n_sample=300, random_state=2, estimator="biased")
    assert len(builds) == 4


def test_memo_is_bounded():
    """At most ``_Y_SIDE_MAX`` targets are held."""
    H._Y_SIDE_MEMO.clear()
    r = np.random.default_rng(1)
    for _ in range(H._Y_SIDE_MAX + 3):
        H._hsic_y_side_prep(r.normal(size=600), 600, n_sample=100, random_state=0, estimator="biased")
    assert len(H._Y_SIDE_MEMO) == H._Y_SIDE_MAX


def test_hsic_batch_scores_unchanged_by_the_memo():
    """``_hsic_batch`` on a memoised y-side gives the scores of the build from scratch (the memo emptied first)."""
    r = np.random.default_rng(2)
    X = r.normal(size=(3000, 6))
    y = X[:, 0] ** 2 + r.normal(0, 0.3, 3000)
    H._Y_SIDE_MEMO.clear()
    first = H._hsic_batch(X, y, n_sample=300, random_state=0)
    second = H._hsic_batch(X, y, n_sample=300, random_state=0)
    np.testing.assert_array_equal(first, second)
    assert int(np.argmax(first)) == 0


def test_device_twin_reuses_the_resident_gram():
    """The device twin uploads the centred Gram once for the same host array and scores as with a fresh one."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _orthogonal_hsic_fe_twin_gpu as TW
    from mlframe.feature_selection.filters._cuda_probe import cuda_ok

    if not cuda_ok(cp):
        pytest.skip("no usable CUDA device")
    TW._LC_RESIDENT.clear()
    r = np.random.default_rng(3)
    y = r.normal(size=2000)
    idx, n, lc, _ = H._hsic_y_side_prep(y, 2000, n_sample=200, random_state=0, estimator="biased")
    xs = np.ascontiguousarray(r.normal(size=(5, 2000))[:, idx])
    denom = float((n - 1) ** 2)
    a = TW.hsic_biased_columns_dev(xs, lc, denom, real="double")
    assert len(TW._LC_RESIDENT) == 1
    b = TW.hsic_biased_columns_dev(xs, lc, denom, real="double")
    assert len(TW._LC_RESIDENT) == 1
    c = TW.hsic_biased_columns_dev(xs, lc.copy(), denom, real="double")  # another host array: its own upload
    assert len(TW._LC_RESIDENT) == 2
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, c, rtol=0, atol=0)
