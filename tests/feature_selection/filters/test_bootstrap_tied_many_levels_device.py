"""Tied float32 columns with more levels than the tied kernel's shared table holds are scored on the device by global-memory count tables (``_many_level_hists``) and agree
with the host walk, which scored them before."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _bootstrap_rank_mi_njit as BR
from mlframe.feature_selection.filters import _bootstrap_rank_mi_tied_gpu as TG
from mlframe.feature_selection.filters._orthogonal_bootstrap_mi_fe import seeded_bootstrap_rows


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _wide_tied_case(monkeypatch, n_classes: int):
    """Five tied columns above a lowered ``MAX_LEVELS`` and one few-level column, with their resample tables."""
    rng = np.random.default_rng(1)
    n = 30_000
    monkeypatch.setattr(TG, "MAX_LEVELS", 500)  # many levels relative to the cap at a test-sized frame
    cols = [np.round(rng.standard_normal(n) * 400).astype(np.float32) for _ in range(5)] + [np.round(rng.standard_normal(n) * 2).astype(np.float32)]
    arr = np.column_stack(cols)
    y = rng.integers(0, n_classes, n).astype(np.int64)
    reps = seeded_bootstrap_rows(0, y, n, int(0.8 * n), 6)
    return arr, n, reps, BR._resample_tables(reps, y, n, 10, True)


@pytest.mark.skipif(not _device_ok(), reason="no CUDA device")
def test_many_level_columns_stay_on_the_host_walk_when_switched_off(monkeypatch):
    """With ``MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE=0`` the wide columns are not ``done`` by the device (the host walk scores them) and the few-level column still takes the kernel."""
    monkeypatch.setenv("MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE", "0")
    arr, _n, reps, prep = _wide_tied_case(monkeypatch, 2)
    _mi, done, _ok = BR._tied_on_device(arr, prep, 10, len(reps))
    assert not done[:5].any() and done[5]


@pytest.mark.skipif(not _device_ok(), reason="no CUDA device")
def test_many_level_columns_are_counted_on_the_device_by_default(monkeypatch):
    """Without the switch the wide columns come back ``done`` by the device."""
    monkeypatch.delenv("MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE", raising=False)
    arr, _n, reps, prep = _wide_tied_case(monkeypatch, 2)
    _mi, done, _ok = BR._tied_on_device(arr, prep, 10, len(reps))
    assert done[:6].all()


@pytest.mark.skipif(not _device_ok(), reason="no CUDA device")
@pytest.mark.parametrize("n_classes", [2, 3])
def test_many_level_tied_columns_match_the_host_walk(monkeypatch, n_classes):
    """On the device (the default, set explicitly here) columns above ``MAX_LEVELS`` levels (with repeats) come back ``done`` and equal the host walk's MI to rounding; a few-level column still takes the kernel."""
    monkeypatch.setenv("MLFRAME_BOOTSTRAP_MANY_LEVELS_DEVICE", "1")
    arr, n, reps, prep = _wide_tied_case(monkeypatch, n_classes)
    calls = []
    from mlframe.feature_selection.filters import _bootstrap_many_levels_gpu as ML

    real = ML.many_level_hists_fused

    def spy(*a, **k):
        """Record that the many-level path ran, then run it."""
        calls.append(len(a[2]))
        return real(*a, **k)

    monkeypatch.setattr(ML, "many_level_hists_fused", spy)
    host_mi, host_ok = BR._host_walk_f32(arr, prep, n, 10)
    mi, done, ok = BR._tied_on_device(arr, prep, 10, len(reps))
    assert calls and sum(calls) == 5  # the five wide columns took the new path
    assert done.all() and ok.all() and host_ok.all()
    np.testing.assert_allclose(mi, host_mi, rtol=0, atol=1e-12)
