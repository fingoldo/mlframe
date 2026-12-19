"""
Integration tests for feature selection components.

Tests MRMR, RFECV, and combined pipeline functionality.
"""

from mlframe.training import FeatureSelectionConfig, OutputConfig

import pytest
import numpy as np
import pandas as pd

from mlframe.training.core import train_mlframe_models_suite
from mlframe.training.configs import TargetTypes
from mlframe.feature_selection.filters import MRMR
from mlframe.feature_selection.wrappers import RFECV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from .shared import SimpleFeaturesAndTargetsExtractor

# Deterministic RNG (single seed per module).
_W53_RNG = __import__("numpy").random.default_rng(0)


# ================================================================================================
# Test Class 1: MRMR Feature Selection
# ================================================================================================


class TestMRMRFeatureSelection:
    """Tests for MRMR feature selector."""

    def test_mrmr_basic_fit(self, sample_regression_data):
        """Test basic MRMR fit on regression data."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names]

        # Create MRMR selector with minimal settings for speed
        selector = MRMR(
            verbose=0,
            max_runtime_mins=1,
            quantization_nbins=5,
            binning_kwargs={"mdlp_fast_mode": True},  # smoke-tests MRMR mechanics, not MDLP accuracy -- the
            # validated-split default (20-80x slower per column, see supervised_binning.py's own docstring) turns this into a multi-minute test for no benefit; confirmed live
            # under NUMBA_DISABLE_JIT=1 (1.24M _entropy_from_counts_njit calls, ~670s under cProfile) that this was crashing/timing out slow CI legs.
            use_simple_mode=True,
            n_workers=1,
        )

        # Fit
        selector.fit(X, y)

        # Verify attributes are set
        assert hasattr(selector, "n_features_in_")
        assert selector.n_features_in_ == len(feature_names)

    def test_mrmr_transform(self, sample_regression_data):
        """Test MRMR transform after fit."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names]

        selector = MRMR(
            verbose=0,
            max_runtime_mins=1,
            quantization_nbins=5,
            binning_kwargs={"mdlp_fast_mode": True},  # smoke-tests MRMR mechanics, not MDLP accuracy -- the
            # validated-split default (20-80x slower per column, see supervised_binning.py's own docstring) turns this into a multi-minute test for no benefit; confirmed live
            # under NUMBA_DISABLE_JIT=1 (1.24M _entropy_from_counts_njit calls, ~670s under cProfile) that this was crashing/timing out slow CI legs.
            use_simple_mode=True,
            n_workers=1,
        )

        selector.fit(X, y)

        assert selector.support_ is not None
        support = np.asarray(selector.support_)
        n_selected = int(support.sum()) if support.dtype == bool else int(support.size)
        assert n_selected >= 1
        X_transformed = selector.transform(X)
        # transform() emits the selected raw columns followed by the engineered features (get_feature_names_out documents that order), so the width is the
        # number of output names, not the raw support size
        assert X_transformed.shape == (X.shape[0], len(selector.get_feature_names_out()))

    def test_mrmr_with_classification(self, sample_classification_data):
        """Test MRMR on classification data."""
        df, feature_names, _, y = sample_classification_data
        X = df[feature_names]

        selector = MRMR(
            verbose=0,
            max_runtime_mins=1,
            quantization_nbins=5,
            binning_kwargs={"mdlp_fast_mode": True},  # smoke-tests MRMR mechanics, not MDLP accuracy -- the
            # validated-split default (20-80x slower per column, see supervised_binning.py's own docstring) turns this into a multi-minute test for no benefit; confirmed live
            # under NUMBA_DISABLE_JIT=1 (1.24M _entropy_from_counts_njit calls, ~670s under cProfile) that this was crashing/timing out slow CI legs.
            use_simple_mode=True,
            n_workers=1,
        )

        selector.fit(X, y)

        assert hasattr(selector, "n_features_in_")

    def test_mrmr_with_categorical_features(self, sample_categorical_data):
        """Test MRMR with categorical features."""
        df, feature_names, cat_features, y = sample_categorical_data

        # Use only numeric features for MRMR (categorical handling varies)
        numeric_features = [f for f in feature_names if f not in cat_features]
        X = df[numeric_features]

        selector = MRMR(
            verbose=0,
            max_runtime_mins=1,
            quantization_nbins=5,
            binning_kwargs={"mdlp_fast_mode": True},  # smoke-tests MRMR mechanics, not MDLP accuracy -- the
            # validated-split default (20-80x slower per column, see supervised_binning.py's own docstring) turns this into a multi-minute test for no benefit; confirmed live
            # under NUMBA_DISABLE_JIT=1 (1.24M _entropy_from_counts_njit calls, ~670s under cProfile) that this was crashing/timing out slow CI legs.
            use_simple_mode=True,
            n_workers=1,
        )

        selector.fit(X, y)

        assert selector.n_features_in_ == len(numeric_features)

    def test_mrmr_skip_retraining_same_shape(self, sample_regression_data, caplog):
        """Test MRMR skips retraining on same shape data."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names]

        selector = MRMR(
            verbose=0,
            max_runtime_mins=1,
            quantization_nbins=5,
            binning_kwargs={"mdlp_fast_mode": True},  # smoke-tests MRMR mechanics, not MDLP accuracy -- the
            # validated-split default (20-80x slower per column, see supervised_binning.py's own docstring) turns this into a multi-minute test for no benefit; confirmed live
            # under NUMBA_DISABLE_JIT=1 (1.24M _entropy_from_counts_njit calls, ~670s under cProfile) that this was crashing/timing out slow CI legs.
            skip_retraining_on_same_content=True,
            n_workers=1,
        )

        # First fit
        selector.fit(X, y)

        # Second fit on the same inputs is served from the process-wide fit cache: no new entry is stored and the selection is unchanged.
        cache_size_before = len(MRMR._FIT_CACHE)
        support_before = np.asarray(selector.support_).copy()
        selector.fit(X, y)
        assert len(MRMR._FIT_CACHE) == cache_size_before, "a same-input refit must not store a new cache entry"
        np.testing.assert_array_equal(np.asarray(selector.support_), support_before)
        assert selector.signature is not None

    @pytest.mark.parametrize("method", ["quantile", "uniform"])
    def test_mrmr_different_quantization_methods(self, sample_regression_data, method):
        """Each supported quantization method must fit cleanly -- a crash IS the failure (the prior loop-with-except-warn swallowed every exception incl. the assertion, so
        the test could never fail)."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names].iloc[:200]  # Small subset for speed
        y_subset = y[:200]

        selector = MRMR(
            verbose=0,
            max_runtime_mins=0.5,
            quantization_method=method,
            quantization_nbins=5,
            binning_kwargs={"mdlp_fast_mode": True},  # smoke-tests MRMR mechanics, not MDLP accuracy -- the
            # validated-split default (20-80x slower per column, see supervised_binning.py's own docstring) turns this into a multi-minute test for no benefit; confirmed live
            # under NUMBA_DISABLE_JIT=1 (1.24M _entropy_from_counts_njit calls, ~670s under cProfile) that this was crashing/timing out slow CI legs.
            use_simple_mode=True,
            n_workers=1,
        )
        selector.fit(X, y_subset)  # no try/except: a crash is a real failure
        assert selector.n_features_in_ == X.shape[1]
        assert selector.n_features_ >= 1


# ================================================================================================
# Test Class 2: RFECV Feature Selection
# ================================================================================================


@pytest.mark.slow
class TestRFECVFeatureSelection:
    """Tests for RFECV feature selector."""

    def test_rfecv_basic_regression(self, sample_regression_data):
        """Test basic RFECV with regression estimator."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names].iloc[:200]  # Small subset for speed
        y_subset = y[:200]

        estimator = RandomForestRegressor(n_estimators=5, random_state=42)

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=1,
            max_refits=3,
        )

        selector.fit(X, y_subset)

        assert hasattr(selector, "n_features_in_")

    def test_rfecv_basic_classification(self, sample_classification_data):
        """Test basic RFECV with classification estimator."""
        df, feature_names, _, y = sample_classification_data
        X = df[feature_names].iloc[:200]
        y_subset = y[:200]

        estimator = RandomForestClassifier(n_estimators=5, random_state=42)

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=1,
            max_refits=3,
        )

        selector.fit(X, y_subset)

        assert hasattr(selector, "n_features_in_")

    def test_rfecv_with_catboost_regressor(self, sample_regression_data):
        """Test RFECV with CatBoost regressor."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names].iloc[:200]
        y_subset = y[:200]

        estimator = CatBoostRegressor(
            iterations=10,
            verbose=0,
            allow_writing_files=False,
        )

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=1,
            max_refits=3,
        )

        selector.fit(X, y_subset)

        assert hasattr(selector, "n_features_in_")

    def test_rfecv_with_catboost_classifier(self, sample_classification_data):
        """Test RFECV with CatBoost classifier."""
        df, feature_names, _, y = sample_classification_data
        X = df[feature_names].iloc[:200]
        y_subset = y[:200]

        estimator = CatBoostClassifier(
            iterations=10,
            verbose=0,
            allow_writing_files=False,
        )

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=1,
            max_refits=3,
        )

        selector.fit(X, y_subset)

        assert hasattr(selector, "n_features_in_")

    def test_rfecv_transform(self, sample_regression_data):
        """Test RFECV transform after fit."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names].iloc[:200]
        y_subset = y[:200]

        estimator = RandomForestRegressor(n_estimators=5, random_state=42)

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=1,
            max_refits=3,
        )

        selector.fit(X, y_subset)

        assert selector.support_ is not None
        n_selected = int(np.asarray(selector.support_).sum())
        assert n_selected >= 1
        X_transformed = selector.transform(X)
        assert X_transformed.shape == (X.shape[0], n_selected)
        assert X_transformed.shape[1] <= X.shape[1]

    def test_rfecv_with_early_stopping(self, sample_regression_data):
        """Test RFECV with early stopping configuration."""
        df, feature_names, y = sample_regression_data
        X = df[feature_names].iloc[:200]
        y_subset = y[:200]

        estimator = CatBoostRegressor(
            iterations=20,
            verbose=0,
            allow_writing_files=False,
        )

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=1,
            max_refits=3,
            early_stopping_rounds=5,
        )

        selector.fit(X, y_subset)

        assert hasattr(selector, "n_features_in_")


# ================================================================================================
# Test Class 3: Integration with train_mlframe_models_suite
# ================================================================================================


class TestFeatureSelectionIntegration:
    """Test feature selection integration with training suite."""

    def test_rfecv_classification(self, sample_classification_data, temp_data_dir, common_init_params, fast_iterations):
        """Test RFECV with classification task."""
        df, feature_names, cat_features, _y = sample_classification_data
        # Remove categorical for simplicity
        numeric_df = df[[f for f in feature_names if f not in cat_features] + ["target"]]

        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=False)

        models, _metadata = train_mlframe_models_suite(
            df=numeric_df,
            target_name="test_target",
            model_name="rfecv_classification",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            feature_selection_config=FeatureSelectionConfig(rfecv={"models": ["cb_rfecv"]}),
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
        )

        assert TargetTypes.BINARY_CLASSIFICATION in models
        assert "target" in models[TargetTypes.BINARY_CLASSIFICATION]

    def test_multiple_rfecv_models(
        self,
        sample_regression_data,
        temp_data_dir,
        common_init_params,
        fast_iterations,
        check_lgb_gpu_available,
    ):
        """Test training with multiple RFECV estimators."""
        df, _feature_names, _y = sample_regression_data
        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        # Use models that are available
        rfecv_models = ["cb_rfecv", "xgb_rfecv"]
        if check_lgb_gpu_available:
            rfecv_models.append("lgb_rfecv")

        models, _metadata = train_mlframe_models_suite(
            df=df,
            target_name="test_target",
            model_name="multi_rfecv",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
            feature_selection_config=FeatureSelectionConfig(rfecv={"models": rfecv_models}),
        )

        assert TargetTypes.REGRESSION in models
        assert "target" in models[TargetTypes.REGRESSION]

    def test_use_mrmr_fs_true(self, sample_regression_data, temp_data_dir, common_init_params, fast_iterations):
        """Test training with MRMR feature selection enabled."""
        df, _feature_names, _y = sample_regression_data
        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        models, _metadata = train_mlframe_models_suite(
            df=df,
            target_name="test_target",
            model_name="with_mrmr",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
            feature_selection_config=FeatureSelectionConfig(mrmr={'verbose': 0, 'max_runtime_mins': 1, 'n_workers': 1, 'quantization_nbins': 5, 'use_simple_mode': True, 'binning_kwargs': {'mdlp_fast_mode': True}}),
        )

        assert TargetTypes.REGRESSION in models
        assert "target" in models[TargetTypes.REGRESSION]

    def test_mrmr_with_classification(self, sample_classification_data, temp_data_dir, common_init_params, fast_iterations):
        """Test MRMR feature selection with classification task."""
        df, feature_names, cat_features, _y = sample_classification_data
        # Use only numeric features
        numeric_df = df[[f for f in feature_names if f not in cat_features] + ["target"]]

        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=False)

        models, _metadata = train_mlframe_models_suite(
            df=numeric_df,
            target_name="test_target",
            model_name="mrmr_classification",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
            feature_selection_config=FeatureSelectionConfig(mrmr={'verbose': 0, 'max_runtime_mins': 1, 'n_workers': 1, 'quantization_nbins': 5, 'binning_kwargs': {'mdlp_fast_mode': True}}),
        )

        assert TargetTypes.BINARY_CLASSIFICATION in models
        assert "target" in models[TargetTypes.BINARY_CLASSIFICATION]


# ================================================================================================
# Test Class 4: Combined Pipeline Tests
# ================================================================================================


class TestCombinedPipelines:
    """Test combined feature selection and pipeline scenarios."""

    def test_mrmr_combined_with_rfecv(self, sample_regression_data, temp_data_dir, common_init_params, fast_iterations):
        """Test using MRMR + RFECV together in the same training run."""
        df, _feature_names, _y = sample_regression_data
        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        # Train with both MRMR (filter) and RFECV (wrapper) feature selection
        models, _metadata = train_mlframe_models_suite(
            df=df,
            target_name="test_target",
            model_name="mrmr_plus_rfecv",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
            feature_selection_config=FeatureSelectionConfig(mrmr={'verbose': 0, 'max_runtime_mins': 1, 'n_workers': 1, 'quantization_nbins': 5, 'use_simple_mode': True, 'binning_kwargs': {'mdlp_fast_mode': True}}, rfecv={'models': ['cb_rfecv']}),
        )

        assert TargetTypes.REGRESSION in models
        assert "target" in models[TargetTypes.REGRESSION]
        # Should have models from both regular training and RFECV
        assert len(models[TargetTypes.REGRESSION]["target"]) >= 1

    def test_feature_selection_with_fairness(self, temp_data_dir, common_init_params, fast_iterations):
        """Test feature selection combined with fairness_features parameter."""
        np.random.seed(42)
        n_samples = 200

        df = pd.DataFrame(
            {
                "feature_0": np.random.randn(n_samples),
                "feature_1": np.random.randn(n_samples),
                "feature_2": np.random.randn(n_samples),
                "group_feature": _W53_RNG.choice(["A", "B", "C"], n_samples),
                "target": np.random.randn(n_samples),
            }
        )

        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        models, _metadata = train_mlframe_models_suite(
            df=df,
            target_name="test_target",
            model_name="fs_with_fairness",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            behavior_config={"fairness_features": ["group_feature"], "fairness_min_pop_cat_thresh": 10},
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
            feature_selection_config=FeatureSelectionConfig(mrmr={'verbose': 0, 'max_runtime_mins': 1, 'n_workers': 1, 'binning_kwargs': {'mdlp_fast_mode': True}}),
        )

        assert TargetTypes.REGRESSION in models
        assert "target" in models[TargetTypes.REGRESSION]

    def test_rfecv_with_polars(self, sample_polars_data, temp_data_dir, common_init_params, fast_iterations):
        """Test RFECV with Polars DataFrame input."""
        pl_df, _feature_names, _y = sample_polars_data
        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        models, _metadata = train_mlframe_models_suite(
            df=pl_df,
            target_name="test_target",
            model_name="rfecv_polars",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            feature_selection_config=FeatureSelectionConfig(rfecv={"models": ["cb_rfecv"]}),
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
        )

        assert TargetTypes.REGRESSION in models

    def test_mrmr_with_polars(self, sample_polars_data, temp_data_dir, common_init_params, fast_iterations):
        """Test MRMR with Polars DataFrame input."""
        pl_df, _feature_names, _y = sample_polars_data
        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        models, _metadata = train_mlframe_models_suite(
            df=pl_df,
            target_name="test_target",
            model_name="mrmr_polars",
            features_and_targets_extractor=fte,
            mlframe_models=["cb"],
            hyperparams_config={"iterations": fast_iterations},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
            feature_selection_config=FeatureSelectionConfig(mrmr={'verbose': 0, 'max_runtime_mins': 1, 'n_workers': 1, 'binning_kwargs': {'mdlp_fast_mode': True}}),
        )

        assert TargetTypes.REGRESSION in models

    def test_rfecv_with_small_dataset(self, temp_data_dir, common_init_params):
        """Test RFECV with very small dataset."""
        # Create small dataset
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "feature_0": np.random.randn(50),
                "feature_1": np.random.randn(50),
                "feature_2": np.random.randn(50),
                "target": np.random.randn(50),
            }
        )

        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        models, _metadata = train_mlframe_models_suite(
            df=df,
            target_name="test_target",
            model_name="rfecv_small",
            features_and_targets_extractor=fte,
            mlframe_models=["ridge"],
            feature_selection_config=FeatureSelectionConfig(rfecv={"models": ["cb_rfecv"]}),
            hyperparams_config={"iterations": 5},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
        )

        assert TargetTypes.REGRESSION in models

    @pytest.mark.slow
    def test_rfecv_with_many_features(self, temp_data_dir, common_init_params):
        """Test RFECV with many features (feature selection stress test)."""
        # Create dataset with many features
        np.random.seed(42)
        n_features = 30
        X = np.random.randn(200, n_features)
        y = 2 * X[:, 0] + 3 * X[:, 1] + np.random.randn(200) * 0.5

        df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(n_features)])
        df["target"] = y

        fte = SimpleFeaturesAndTargetsExtractor(target_column="target", regression=True)

        models, _metadata = train_mlframe_models_suite(
            df=df,
            target_name="test_target",
            model_name="rfecv_many_features",
            features_and_targets_extractor=fte,
            mlframe_models=["ridge"],
            feature_selection_config=FeatureSelectionConfig(rfecv={"models": ["cb_rfecv"]}),
            hyperparams_config={"iterations": 5},
            reporting_config=common_init_params,
            use_ordinary_models=True,
            use_mlframe_ensembles=False,
            output_config=OutputConfig(data_dir=temp_data_dir, models_dir="models"),
            verbose=0,
        )

        assert TargetTypes.REGRESSION in models


# ================================================================================================
# Test Class 5: Edge Cases
# ================================================================================================


class TestFeatureSelectionEdgeCases:
    """Test edge cases in feature selection."""

    def test_mrmr_with_constant_feature(self):
        """MRMR must fit with a constant column present (MI=0 surfaces it; the column is not rejected at entry per FS-P2-2) and must NOT select it while the two
        genuinely-informative features exist."""
        rng = np.random.default_rng(42)
        f0 = rng.standard_normal(100)
        f2 = rng.standard_normal(100)
        X = pd.DataFrame({"feature_0": f0, "constant": np.ones(100), "feature_2": f2})
        y = 2.0 * f0 - 1.5 * f2 + 0.1 * rng.standard_normal(100)  # signal in f0,f2 only

        selector = MRMR(verbose=0, max_runtime_mins=0.5, quantization_nbins=3, n_workers=1)
        selector.fit(X, y)  # no skip-on-exception: a crash is a real failure
        assert selector.n_features_in_ == 3
        assert "constant" not in set(selector.get_feature_names_out())

    def test_mrmr_with_nan_values(self):
        """MRMR handles NaN in X natively (nan_strategy) -- fit must SUCCEED and the NaN-bearing informative feature stays selectable (no silent except-pass)."""
        rng = np.random.default_rng(42)
        f0 = rng.standard_normal(100)
        f1 = rng.standard_normal(100)
        X = pd.DataFrame({"feature_0": f0, "feature_1": f1})
        X.loc[10:15, "feature_0"] = np.nan  # Add NaN values
        y = 2.0 * f0 + 0.1 * rng.standard_normal(100)  # signal driven by feature_0

        selector = MRMR(verbose=0, max_runtime_mins=0.5, quantization_nbins=3, n_workers=1)
        selector.fit(X, y)  # native NaN handling -- must not raise
        assert selector.n_features_in_ == 2
        assert "feature_0" in set(selector.get_feature_names_out())

    def test_rfecv_with_single_feature(self):
        """Test RFECV with single feature."""
        np.random.seed(42)
        X = pd.DataFrame({"feature_0": np.random.randn(100)})
        y = np.random.randn(100)

        estimator = RandomForestRegressor(n_estimators=5, random_state=42)

        selector = RFECV(
            estimator=estimator,
            cv=2,
            verbose=0,
            max_runtime_mins=0.5,
            max_refits=2,
        )

        # Should work with single feature
        selector.fit(X, y)
        assert selector.n_features_in_ == 1

    def test_rfecv_stops_on_timeout(self, monkeypatch):
        """RFECV stops on max_runtime_mins and records the budget as the stop reason."""
        np.random.seed(42)
        n_features = 20
        X = pd.DataFrame(np.random.randn(500, n_features), columns=[f"f{i}" for i in range(n_features)])
        # Real signal in f0, so the first subset beats the dummy baseline and the loop reaches the runtime check
        # (on pure noise the dummy-baseline rule stops the run first, and the budget is never the stop reason).
        y = 2.0 * X["f0"].to_numpy() + 0.1 * np.random.randn(500)

        estimator = RandomForestRegressor(n_estimators=10, random_state=42)

        selector = RFECV(
            estimator=estimator,
            cv=3,
            verbose=0,
            max_runtime_mins=0.0001,  # 6 ms budget: exhausted before the first full elimination round completes
            max_refits=100,  # High refits that won't be reached
        )

        # The stop reason is handed to the fit summary; spy on that hand-off rather than the log text.
        from mlframe.feature_selection.wrappers.rfecv import _fit as _rfecv_fit

        stop_reasons: list = []
        real_summary = _rfecv_fit.log_rfecv_fit_summary

        def _spy_summary(self, *, stop_reason, **kwargs):
            """Record the stop reason, then delegate to the real summary."""
            stop_reasons.append(stop_reason)
            return real_summary(self, stop_reason=stop_reason, **kwargs)

        monkeypatch.setattr(_rfecv_fit, "log_rfecv_fit_summary", _spy_summary)
        selector.fit(X, y)

        assert stop_reasons and "max_runtime_mins=0.0 reached" in stop_reasons[-1]


# ================================================================================================
# Test Class 6: Model Cloning in Training Suite
# ================================================================================================


class TestModelCloningInTrainingSuite:
    """Tests that models are properly cloned in train_mlframe_models_suite.

    Without proper cloning, all models of the same type would share the same underlying sklearn model object, making in-memory predictions incorrect.
    """

    def test_different_feature_selectors_produce_independent_models(self):
        """Test that models trained with different feature selectors are independent.

        This test verifies the fix for the bug where all models of the same type (e.g., all CatBoost classifiers) would share the same sklearn model object, causing
        in-memory predictions to return the last-trained model's results.
        """
        from sklearn.base import clone

        # Create simple dataset
        np.random.seed(42)
        n_samples, n_features = 200, 20
        X = pd.DataFrame(np.random.randn(n_samples, n_features), columns=[f"feat_{i}" for i in range(n_features)])
        y = np.random.randint(0, 2, n_samples)

        # Test with CatBoostClassifier which is commonly used
        cb1 = CatBoostClassifier(iterations=10, verbose=False, random_seed=42)
        cb2 = clone(cb1)

        # Train on different subsets (simulating different feature selections)
        X1 = X.iloc[:, :10]  # First 10 features
        X2 = X.iloc[:, 10:]  # Last 10 features

        cb1.fit(X1, y)
        cb2.fit(X2, y)

        # Probe ALL samples (not just the first 10) so the differ-assertion is a real sensor: two models fit on disjoint feature blocks must disagree on at least one of
        # 200 rows. The old `... or True` made this unfalsifiable.
        pred1 = cb1.predict(X1)
        pred2 = cb2.predict(X2)

        assert cb1 is not cb2, "clone() must produce a distinct object"
        assert not np.array_equal(pred1, pred2), "models fit on disjoint feature blocks should differ on >=1 sample"

    def test_mrmr_not_prefitted_after_creation(self):
        """Test that MRMR is not detected as pre-fitted after creation.

        This is a regression test for the bug where MRMR's __init__ set fitted attributes as default parameters, causing sklearn's check_is_fitted to think it was
        already fitted.
        """
        from sklearn.utils.validation import check_is_fitted
        from sklearn.exceptions import NotFittedError

        mrmr = MRMR(n_jobs=2, verbose=0)

        # Should raise NotFittedError - not be silently "fitted"
        with pytest.raises(NotFittedError):
            check_is_fitted(mrmr)
