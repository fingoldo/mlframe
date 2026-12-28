"""What the order of the sklearn mixins changes, seen on real estimators; ``tests/test_meta/test_sklearn_mixins_come_first.py`` reads the order itself."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    "dotted,kind",
    [
        ("mlframe.estimators.custom:PureRandomClassifier", "classifier"),
        ("mlframe.estimators.custom:IdentityClassifier", "classifier"),
        ("mlframe.estimators.custom:IdentityRegressor", "regressor"),
        ("mlframe.estimators.base:ClassifierWithEarlyStopping", "classifier"),
        ("mlframe.estimators.base:RegressorWithEarlyStopping", "regressor"),
        ("mlframe.training.composite.classification:CompositeClassificationEstimator", "classifier"),
        ("mlframe.training.composite.estimator._estimator:CompositeTargetEstimator", "regressor"),
    ],
)
def test_sklearn_recognises_the_estimator_type(dotted, kind):
    """The behaviour the shape gate protects, asserted on real instances."""
    import importlib

    from sklearn.base import is_classifier, is_regressor

    module_name, cls_name = dotted.split(":")
    obj = getattr(importlib.import_module(module_name), cls_name)()
    assert is_classifier(obj) if kind == "classifier" else is_regressor(obj), f"{cls_name} is not recognised as a {kind}"


def test_the_dummy_baseline_helper_accepts_our_own_estimators():
    """The concrete breakage the audit surfaced: this helper rejected every in-repo estimator."""
    from sklearn.base import is_classifier

    from mlframe.estimators.custom import PureRandomClassifier

    assert is_classifier(PureRandomClassifier()), "get_best_dummy_score raises TypeError for anything failing this"


def test_every_estimator_in_the_registry_is_instantiable():
    """`SelectorMixin` declares `_get_support_mask` abstract, so a local mixin supplying it must come FIRST.

    Getting that backwards leaves the class abstract, and the failure surfaces far away -- `MRMR` became uninstantiable through the registry factory with
    `TypeError: Can't instantiate abstract class MRMR without an implementation for abstract method '_get_support_mask'`, from a suite-level end-to-end test. A
    base-order gate that only reads source shape cannot see this; instantiating can.
    """
    from mlframe.feature_selection.filters import MRMR
    from mlframe.feature_selection.shap_proxied_fs import ShapProxiedFS

    assert not MRMR.__abstractmethods__, sorted(MRMR.__abstractmethods__)
    assert MRMR() is not None
    assert ShapProxiedFS() is not None


def test_the_local_implementation_wins_over_the_sklearn_mixin():
    """The quieter half of the same defect: `SelectorMixin` also DEFINES `transform`, so a mixin placed after it
    keeps the class concrete-looking while its own `transform` is silently shadowed."""
    from mlframe.feature_selection.filters.mrmr._mrmr_class_transform import _MRMRTransformMixin
    from mlframe.feature_selection.filters import MRMR
    from mlframe.feature_selection.shap_proxied_fs import ShapProxiedFS
    from mlframe.feature_selection.shap_proxied_fs._shap_proxied_methods import ShapProxiedMethodsMixin

    assert MRMR._get_support_mask is _MRMRTransformMixin._get_support_mask
    assert ShapProxiedFS.transform is ShapProxiedMethodsMixin.transform


def test_both_sklearn_init_subclass_chains_still_run():
    """Moving a mixin ahead of `BaseEstimator` changes which `__init_subclass__` is the entry point (`_SetOutputMixin` instead of `_MetadataRequester`). Both must
    still run, or metadata routing or the set_output transform wrapping goes missing with no error anywhere."""
    from mlframe.feature_selection.ace import ACESelector

    inst = ACESelector()
    assert inst._get_metadata_request() is not None
    assert getattr(type(inst), "_sklearn_auto_wrap_output_keys", None) == {"transform"}
