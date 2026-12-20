"""The fit-scoped GC policy freezes the pre-fit heap and raises gen0 on the first concurrent fit, and undoes both after the last one."""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _fit_gc_scope as scope


@pytest.fixture
def clean_gc(monkeypatch):
    """Run each test from an unfrozen heap with a default threshold, and put the process back afterwards."""
    saved = gc.get_threshold()
    was_enabled = gc.isenabled()
    frozen_before = gc.get_freeze_count()
    gc.unfreeze()
    gc.set_threshold(700, 10, 10)
    gc.enable()
    for name, value in (("_DEPTH", 0), ("_FROZE", False), ("_SAVED_THRESHOLD", None), ("_SET_THRESHOLD", None)):
        monkeypatch.setattr(scope, name, value)
    monkeypatch.delenv("MLFRAME_FIT_GC_FREEZE", raising=False)
    yield
    gc.unfreeze()
    gc.set_threshold(*saved)
    (gc.enable if was_enabled else gc.disable)()
    if frozen_before:
        gc.freeze()


def test_nested_fits_freeze_once_and_restore_after_the_last(clean_gc):
    """A nested fit neither freezes again nor restores early; the last exit unfreezes and restores the threshold."""
    scope.enter_fit_gc_scope()
    frozen = gc.get_freeze_count()
    assert frozen > 0
    assert gc.get_threshold() == (scope.FIT_GEN0_THRESHOLD, 10, 10)
    scope.enter_fit_gc_scope()
    assert gc.get_freeze_count() == frozen
    scope.exit_fit_gc_scope()
    assert gc.get_freeze_count() == frozen and gc.get_threshold()[0] == scope.FIT_GEN0_THRESHOLD
    scope.exit_fit_gc_scope()
    assert gc.get_freeze_count() == 0
    assert gc.get_threshold() == (700, 10, 10)


def test_a_caller_frozen_heap_stays_frozen(clean_gc):
    """A heap the caller froze before the fit is not unfrozen by the fit."""
    gc.freeze()
    frozen = gc.get_freeze_count()
    scope.enter_fit_gc_scope()
    scope.exit_fit_gc_scope()
    assert gc.get_freeze_count() >= frozen


def test_a_threshold_changed_during_the_fit_is_kept(clean_gc):
    """A threshold the caller set during the fit survives the fit end."""
    scope.enter_fit_gc_scope()
    gc.set_threshold(1234, 5, 5)
    scope.exit_fit_gc_scope()
    assert gc.get_threshold() == (1234, 5, 5)


@pytest.mark.parametrize("case", ["env_off", "gc_disabled"])
def test_switched_off_or_disabled_collector_is_left_alone(clean_gc, monkeypatch, case):
    """MLFRAME_FIT_GC_FREEZE=0 or a disabled collector: no freeze, no threshold change."""
    if case == "env_off":
        monkeypatch.setenv("MLFRAME_FIT_GC_FREEZE", "0")
    else:
        gc.disable()
    scope.enter_fit_gc_scope()
    assert gc.get_freeze_count() == 0
    assert gc.get_threshold() == (700, 10, 10)
    scope.exit_fit_gc_scope()


def test_fit_runs_inside_the_scope_and_leaves_the_collector_as_found(clean_gc, monkeypatch):
    """A real MRMR fit enters the scope (frozen heap, raised gen0) and leaves the collector as it found it."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    seen = []
    real_enter = scope.enter_fit_gc_scope

    def spy_enter():
        """Record the collector state right after the real enter."""
        real_enter()
        seen.append((gc.get_freeze_count() > 0, gc.get_threshold()[0]))

    monkeypatch.setattr("mlframe.feature_selection.filters.mrmr._mrmr_class_fit_helpers.enter_fit_gc_scope", spy_enter)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    y = (X["a"] + 0.1 * rng.normal(size=300) > 0).astype(int)
    MRMR(random_seed=0, verbose=0, full_npermutations=3, baseline_npermutations=3).fit(X, y)
    assert seen == [(True, scope.FIT_GEN0_THRESHOLD)]
    assert gc.get_freeze_count() == 0
    assert gc.get_threshold() == (700, 10, 10)
