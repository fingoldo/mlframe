"""Input-guard regressions for spatial, holiday, lag augmentation, graph spectral, numerical entropy and ensemble features."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering.ensemble_features import predictor_disagreement_features, predictor_top2_mode_gap
from mlframe.feature_engineering.graph_spectral_features import graph_spectral_features
from mlframe.feature_engineering.holiday_calendar_features import holiday_calendar_features
from mlframe.feature_engineering.numerical import cont_entropy
from mlframe.feature_engineering.random_lag_augmentation import randomize_as_of_lag
from mlframe.feature_engineering.spatial import knn_aggregate


def test_knn_aggregate_q_groups_without_ref_groups_is_ignored():
    """Only q_group_ids given: group filtering is skipped instead of raising UnboundLocalError."""
    rng = np.random.default_rng(0)
    ref = rng.random((50, 2))
    q = rng.random((5, 2))
    out = knn_aggregate(q, ref, rng.random(50), k=3, q_group_ids=np.arange(5))
    assert out["_nearest_distance"].shape == (5,)


def test_holiday_calendar_features_tz_aware_input():
    """tz-aware dates give the same result as naive ones."""
    naive = pd.Series(pd.to_datetime(["2024-12-25", "2024-12-26"]))
    aware = naive.dt.tz_localize("UTC")
    a = holiday_calendar_features(naive, "US")
    b = holiday_calendar_features(aware, "US")
    assert len(b) == 2
    pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))


def test_randomize_as_of_lag_rejects_bad_bounds():
    """Negative min_lag and max_lag < min_lag raise ValueError."""
    df = pd.DataFrame({"cutoff": pd.to_datetime(["2024-01-10", "2024-01-11"])})
    with pytest.raises(ValueError, match="min_lag"):
        randomize_as_of_lag(df, "cutoff", max_lag=pd.Timedelta(days=5), min_lag=pd.Timedelta(days=-3))
    with pytest.raises(ValueError, match="max_lag"):
        randomize_as_of_lag(df, "cutoff", max_lag=pd.Timedelta(days=1), min_lag=pd.Timedelta(days=3))
    num = pd.DataFrame({"cutoff": [10.0, 11.0]})
    with pytest.raises(ValueError, match="min_lag"):
        randomize_as_of_lag(num, "cutoff", max_lag=5, min_lag=-3)


def test_graph_spectral_weighted_counts_are_unweighted():
    """Weights 0.4 do not zero n_edges or distort n_triangles."""
    edges = np.array([[0, 1], [1, 2], [0, 2]])
    out = graph_spectral_features(3, edges, weights=np.full(3, 0.4))
    assert out["n_edges"] == 3.0
    assert out["n_triangles"] == 1.0


def test_cont_entropy_ignores_nan():
    """A NaN in the sample no longer turns the entropy into NaN."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    x[3] = np.nan
    assert np.isfinite(cont_entropy(x))


def test_ensemble_n_bins_one_raises_value_error():
    """n_bins=1 raises a clear ValueError, not IndexError."""
    preds = np.random.default_rng(0).random((10, 4))
    with pytest.raises(ValueError, match="n_bins"):
        predictor_top2_mode_gap(preds, n_bins=1)
    with pytest.raises(ValueError, match="n_bins"):
        predictor_disagreement_features(preds, n_bins=1)


def test_apriori_in1d_shim_does_not_leak_into_numpy():
    """Importing the apriori module leaves numpy's namespace untouched (no permanent np.in1d patch)."""
    import mlframe.feature_engineering.transformer.apriori_itemsets as mod

    before = hasattr(np, "in1d")
    with mod._numpy_in1d_shim():
        assert hasattr(np, "in1d")
    assert hasattr(np, "in1d") == before


def test_autoencoder_bottleneck_width_mismatch_raises():
    """A bottleneck whose width differs from bottleneck_dim raises instead of zero-padding."""
    from types import SimpleNamespace

    from mlframe.feature_engineering.transformer.autoencoder import _extract_bottleneck

    rng = np.random.default_rng(0)
    ae = SimpleNamespace(coefs_=[rng.random((3, 4)), rng.random((4, 2))], intercepts_=[np.zeros(4), np.zeros(2)])
    scaler = SimpleNamespace(transform=lambda X: X)
    with pytest.raises(ValueError, match="bottleneck"):
        _extract_bottleneck(ae, scaler, rng.random((5, 3)), 4)


def test_far_block_helper_used_by_degenerate_folds():
    """The degenerate-fold block is the shared far/zero convention."""
    from mlframe.feature_engineering.transformer._utils import FAR_DISTANCE, far_pos_loggap_columns

    block = far_pos_loggap_columns(3, 2)
    assert block.shape == (3, 4)
    assert np.all(block[:, :2] == np.float32(FAR_DISTANCE))
    assert np.all(block[:, 2:] == 0.0)


def test_stage4_cupy_rejects_out_of_range_neighbour_ids():
    """A -1 neighbour id is refused on the host before any device launch."""
    from mlframe.feature_engineering.transformer._kernels_cupy import row_attention_stage4_cupy

    q = np.zeros((2, 4), dtype=np.float32)
    k_proj = np.zeros((5, 4), dtype=np.float32)
    ids = np.array([[0, -1], [1, 2]])
    out = (np.zeros(2, np.float32), np.zeros(2, np.float32), np.zeros((2, 4), np.float32))
    with pytest.raises(ValueError, match="topk_ids"):
        row_attention_stage4_cupy(q, k_proj, np.zeros(5, np.float32), ids, 1.0, *out)


def test_gradient_fallback_does_not_mutate_caller_array(monkeypatch):
    """The finite-difference path leaves the caller's array untouched, even mid-prediction."""
    import mlframe.feature_engineering.transformer.gradient_direction_agreement as mod

    monkeypatch.setattr(mod, "_MAX_STACK_ELEMS", 0)
    X = np.random.default_rng(0).random((6, 3)).astype(np.float32)
    snapshot = X.copy()
    seen = []

    def fake_predict(model, Xp, is_binary):
        """Record whether the probe matrix is the caller's own buffer."""
        seen.append(Xp is X)
        return Xp.sum(axis=1)

    monkeypatch.setattr(mod, "_predict", fake_predict)
    grad = mod._gradient(None, X, False, 0.05)
    assert len(seen) == 1 + X.shape[1]
    assert not any(seen[1:])  # the first call is the unperturbed base prediction
    np.testing.assert_array_equal(X, snapshot)
    np.testing.assert_allclose(grad, 1.0, atol=1e-3)
