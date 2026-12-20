"""The Fourier legs that the extra-basis hybrid scores device-born stay on the device: only the appended winners come back, and the output is the same."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")


def _need_cuda() -> bool:
    """Whether a usable CUDA device is available (used to skip the module when it is not)."""
    try:
        from pyutilz.core.pythonlib import is_cuda_available

        return is_cuda_available()
    except Exception:
        return False


pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


def _strict(monkeypatch):
    """STRICT residency with the device-born extra-basis scorer on, its backend forced to the device."""
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT_RESIDENT", "1")
    monkeypatch.setenv("MLFRAME_CMI_GPU", "1")
    monkeypatch.setenv("MLFRAME_FE_GPU_DEVICE_BORN_EXTRA_BASIS", "1")
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _extra_basis_legs_batch as legs_mod

    monkeypatch.setattr(legs_mod, "block_preferred", lambda k: True)  # the legs are built by the device kernel whatever the tuned choice


def _frame(n: int = 6000, seed: int = 0) -> "tuple[pd.DataFrame, np.ndarray]":
    """Four float32 columns and a binary target that is a sine of the first one."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, 4)).astype(np.float32), columns=[f"x{i}" for i in range(4)])
    y = ((np.sin(3.0 * X["x0"].to_numpy()) + 0.3 * rng.standard_normal(n)) > 0).astype(np.int64)
    return X, y


def test_deferred_legs_stand_in_as_zeros_and_fill_with_the_values_the_host_copy_holds(monkeypatch):
    """With a sink, the device-built legs are recorded instead of copied (the frame column is the shared zero stand-in), and filling them gives the very values the
    copied-back legs have."""
    _strict(monkeypatch)
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._extra_basis_legs_batch import DeferredLegs
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe_generate import generate_extra_basis_features

    X, _y = _frame()
    eng, meta = generate_extra_basis_features(X, extra_bases=("fourier",), dedup_collinear_sources=False)
    sink = DeferredLegs()
    eng_d, meta_d = generate_extra_basis_features(X, extra_bases=("fourier",), dedup_collinear_sources=False, deferred_legs=sink)
    assert list(eng_d.columns) == list(eng.columns) and list(meta_d) == list(meta)
    names = list(sink.rows)
    assert names, "the device build must leave its legs in the sink"
    assert all(not eng_d[nm].to_numpy().any() for nm in names)
    sink.fill(eng_d, names[:3])
    for nm in names[:3]:
        np.testing.assert_array_equal(eng_d[nm].to_numpy(), eng[nm].to_numpy())
    assert set(sink.rows) == set(names[3:])
    sink.fill(eng_d)
    for nm in names:
        np.testing.assert_array_equal(eng_d[nm].to_numpy(), eng[nm].to_numpy())
    assert not sink.rows


def _hybrid(X, y):
    """The hybrid extra-basis selection over the Fourier basis, no subsampling."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe_generate import hybrid_orth_extra_basis_fe_with_recipes

    return hybrid_orth_extra_basis_fe_with_recipes(X, y, extra_bases=("fourier",), top_k=3)


def test_hybrid_copies_back_only_the_winners_and_selects_the_same(monkeypatch):
    """The hybrid appends the same columns with the same values whether the legs stay on the device or not, and with them on the device it copies back less than
    the legs it built."""
    _strict(monkeypatch)
    from mlframe.feature_selection.filters._gpu_strict_fe import residency_audit
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_extra_basis_fe_generate as gen

    X, y = _frame()
    monkeypatch.setattr(gen, "_legs_scored_on_device", lambda raw_X: False)
    with residency_audit() as rep_host:
        X_host, scores_host, rec_host = _hybrid(X, y)
    monkeypatch.setattr(gen, "_legs_scored_on_device", lambda raw_X: True)
    with residency_audit() as rep_dev:
        X_dev, scores_dev, rec_dev = _hybrid(X, y)
    assert list(X_dev.columns) == list(X_host.columns) and len(X_dev.columns) > X.shape[1]
    pd.testing.assert_frame_equal(X_dev, X_host)
    pd.testing.assert_frame_equal(scores_dev, scores_host)
    assert [r.name for r in rec_dev] == [r.name for r in rec_host]
    appended = (len(X_dev.columns) - X.shape[1]) * len(X) * 4
    assert sum(rep_dev.d2h) < sum(rep_host.d2h), (rep_dev.summary(), rep_host.summary())
    assert max(rep_dev.d2h, default=0) <= max(appended, 1 << 20), rep_dev.summary()


def test_a_failed_device_scorer_fills_the_legs_before_the_host_scorer_reads_them(monkeypatch):
    """When the device-born scorer gives up after the legs were left on the device, the host scorer still sees their values: the scores equal the host run's."""
    _strict(monkeypatch)
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _extra_basis_resident as res
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_extra_basis_fe_generate as gen

    X, y = _frame()
    monkeypatch.setattr(res, "extra_basis_eng_mi_resident", lambda *a, **k: None)
    monkeypatch.setattr(gen, "_legs_scored_on_device", lambda raw_X: False)
    X_host, scores_host, _ = _hybrid(X, y)
    monkeypatch.setattr(gen, "_legs_scored_on_device", lambda raw_X: True)
    X_dev, scores_dev, _ = _hybrid(X, y)
    pd.testing.assert_frame_equal(scores_dev, scores_host)
    pd.testing.assert_frame_equal(X_dev, X_host)
