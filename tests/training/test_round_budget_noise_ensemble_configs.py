"""CatBoost round budget, noise-ensemble clone/predict, composite config validation, quantile config defaults."""

import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier

from mlframe.training._noise_ensemble import NoiseAugmentedEnsemble
from mlframe.training._oof_round_budget import deployed_round_budget


class _FakeCatBoost:
    """CatBoost-like model: best_iteration_ is 0-based, equal to get_best_iteration()."""

    best_iteration_ = 48

    def get_best_iteration(self):
        """Return the 0-based best iteration."""
        return 48


def test_catboost_budget_is_one_based_count():
    """49 deployed trees mean a budget of 49, not 48."""
    assert deployed_round_budget(_FakeCatBoost()) == 49


def test_noise_ensemble_clones_and_predicts_class_labels():
    """clone works and predict returns genuine class labels for a 3-class base."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((90, 3))
    y = np.repeat([0, 1, 2], 30)
    ens = NoiseAugmentedEnsemble(KNeighborsClassifier(3), k=5)
    assert clone(ens).k == 5
    pred = ens.fit(X, y).predict(X)
    assert set(np.unique(pred)) <= {0, 1, 2}


def test_composite_config_rejects_typos_and_bad_fractions():
    """Mistyped string knobs and out-of-range fractions fail at construction."""
    from mlframe.training._composite_target_discovery_config import CompositeTargetDiscoveryConfig as Cfg

    for bad in ({"gate_kind": "shapely"}, {"oof_holdout_frac": 1.5}, {"mi_nbins": 0}, {"mi_aggregation": "avg"}):
        with pytest.raises(ValidationError):
            Cfg(**bad)
    assert Cfg(gate_kind="shapley", oof_holdout_frac=0.0).gate_kind == "shapley"


def test_quantile_config_accepts_alphas_without_default_pair():
    """Alphas lacking the default (0.1, 0.9) coverage pair validate while the inert field is unset."""
    from mlframe.training._model_configs_behavior import QuantileRegressionConfig

    assert QuantileRegressionConfig(alphas=(0.25, 0.5, 0.75)).alphas == (0.25, 0.5, 0.75)
    with pytest.raises(ValidationError):
        QuantileRegressionConfig(alphas=(0.25, 0.5, 0.75), coverage_pairs=((0.1, 0.9),))
