"""An estimator pickled by an older release comes back with every attribute that a fit sets now."""

from __future__ import annotations

import importlib

import pytest

# (label, source package directory, roster module, estimator module, estimator class, core marker attribute)
_SELECTORS = (
    ("RFECV", "mlframe/feature_selection/wrappers/rfecv", "mlframe.feature_selection.wrappers.rfecv._state_compat",
     "mlframe.feature_selection.wrappers.rfecv", "RFECV", "support_"),
    ("BorutaShap", "mlframe/feature_selection/boruta_shap", "mlframe.feature_selection.boruta_shap._estimator_protocol",
     "mlframe.feature_selection.boruta_shap", "BorutaShap", "selected_features_"),
    ("ShapProxiedFS", "mlframe/feature_selection/shap_proxied_fs", "mlframe.feature_selection.shap_proxied_fs._state_compat",
     "mlframe.feature_selection.shap_proxied_fs", "ShapProxiedFS", "support_"),
)
_IDS = [s[0] for s in _SELECTORS]


@pytest.mark.parametrize("label,package,roster_module,est_module,est_class,marker", _SELECTORS, ids=_IDS)
def test_setstate_backfills_the_whole_roster_on_a_fitted_legacy_pickle(label, package, roster_module, est_module, est_class, marker):
    """Loading a fitted state that carries only core attributes yields every roster attribute with its declared default."""
    roster = importlib.import_module(roster_module)
    cls = getattr(importlib.import_module(est_module), est_class)
    est = cls.__new__(cls)
    est.__setstate__({marker: [True]})
    missing = [name for name in roster._SETSTATE_LEGACY_DEFAULTS if name not in est.__dict__]
    assert not missing, f"{label}.__setstate__ left {missing} unset on a fitted legacy pickle"
    assert roster._SETSTATE_LEGACY_DEFAULTS, "the legacy-default roster must not be empty"
    for name, default in roster._SETSTATE_LEGACY_DEFAULTS.items():
        assert est.__dict__[name] == default


@pytest.mark.parametrize("label,package,roster_module,est_module,est_class,marker", _SELECTORS, ids=_IDS)
def test_setstate_does_not_invent_fitted_state_for_an_unfitted_pickle(label, package, roster_module, est_module, est_class, marker):
    """A state without the core fitted marker is restored untouched, so the estimator keeps reporting itself unfitted."""
    roster = importlib.import_module(roster_module)
    cls = getattr(importlib.import_module(est_module), est_class)
    est = cls.__new__(cls)
    est.__setstate__({})
    assert not (set(roster._SETSTATE_LEGACY_DEFAULTS) & set(est.__dict__))


def test_the_roster_defaults_are_not_shared_between_instances():
    """Mutable defaults must be copied per instance, not aliased across every unpickled estimator."""
    from mlframe.feature_selection.wrappers.rfecv import RFECV

    a, b = RFECV.__new__(RFECV), RFECV.__new__(RFECV)
    a.__setstate__({"support_": [True]})
    b.__setstate__({"support_": [True]})
    a.estimators_.append("x")
    assert b.estimators_ == []
