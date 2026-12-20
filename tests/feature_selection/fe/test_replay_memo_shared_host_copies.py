"""The host readers of replayed engineered columns (credit parsimony, the unary credit's controls) share one host copy per column and frame within a replay scope: a copy
``apply_recipe`` already made is reused, a device replay read back once is recorded for the next reader, and the credit's row sample is the same frame object on both of its
calls. The strict residency audit caught each of these copying one column back twice."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _fe_retention_subsumption as rs
from mlframe.feature_selection.filters.engineered_recipes import _recipe_dispatch as rd


def _recipe(name: str = "mul(identity(a),identity(b))") -> SimpleNamespace:
    """A ``unary_binary`` recipe stand-in: the memo reads only its kind, name and quantization."""
    return SimpleNamespace(name=name, kind="unary_binary", quantization=None)


def _frame() -> pd.DataFrame:
    """A small two-column frame."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.standard_normal(50), "b": rng.standard_normal(50)})


def test_a_recorded_device_copy_answers_the_next_apply_recipe_without_a_replay(monkeypatch):
    """A host copy recorded in the scope is what ``apply_recipe`` returns there; the handler is not called."""
    calls = []
    monkeypatch.setitem(rd._KIND_HANDLERS, "unary_binary", lambda recipe, X, cc, bc: calls.append(1) or np.zeros(len(X), dtype=np.float32))
    X, rec = _frame(), _recipe()
    values = np.arange(len(X), dtype=np.float32)
    with rd.replay_value_cache():
        rd.record_replayed_host_values(rec, X, values)
        out = rd.apply_recipe(rec, X)
    assert not calls and np.array_equal(out, values)
    with rd.replay_value_cache():  # a new scope starts empty
        rd.apply_recipe(rec, X)
    assert calls == [1]


def test_only_unary_binary_replays_are_recorded():
    """The device replay exists only for ``unary_binary``; a read-back of another kind is not recorded."""
    X = _frame()
    other = SimpleNamespace(name="x", kind="hinge", quantization=None)
    with rd.replay_value_cache():
        rd.record_replayed_host_values(other, X, np.ones(len(X)))
        assert rd.replayed_host_values(other, X) is None


def test_replay_candidate_host_reuses_the_scope_copy_and_does_not_replay(monkeypatch):
    """With a copy in the scope, the host reader neither replays nor copies; a non-finite cell is scrubbed as the replay would."""
    X, rec = _frame(), _recipe()
    monkeypatch.setattr(rs, "replay_candidate_continuous", lambda *a, **k: pytest.fail("replayed again"))
    values = np.arange(len(X), dtype=np.float32)
    values[3] = np.nan
    with rd.replay_value_cache():
        rd.record_replayed_host_values(rec, X, values)
        out = rs.replay_candidate_host(rec, X, apply_fn=None)
    assert out[3] == 0.0 and np.array_equal(np.delete(out, 3), np.delete(values, 3))


def _has_cuda_device() -> bool:
    """True when cupy imports and a CUDA device is usable (evaluated at collection time, so the skip is declared rather than raised mid-test)."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


@pytest.mark.skipif(not _has_cuda_device(), reason="needs cupy and a CUDA device")
def test_a_device_replay_is_read_back_once_for_two_readers(monkeypatch):
    """The first reader copies the device column back and records it; the second reuses that copy."""
    import cupy as cp

    X, rec = _frame(), _recipe()
    replays = []

    def device_replay(recipe, frame, apply_fn):
        """A device replay, counted."""
        replays.append(1)
        return cp.arange(len(frame), dtype=cp.float32)

    monkeypatch.setattr(rs, "replay_candidate_continuous", device_replay)
    with rd.replay_value_cache():
        first = rs.replay_candidate_host(rec, X, apply_fn=None)
        second = rs.replay_candidate_host(rec, X, apply_fn=None)
    assert replays == [1] and isinstance(first, np.ndarray) and np.array_equal(first, second)


def test_the_credit_row_frame_is_one_object_per_scope():
    """In a scope the same rows of the same frame give the same frame object (the replay key); other rows or no scope give a new one."""
    X = _frame()
    rows = np.arange(0, 50, 2)
    with rd.replay_value_cache():
        a = rd.scoped_row_frame(X, rows)
        b = rd.scoped_row_frame(X, rows.copy())
        c = rd.scoped_row_frame(X, rows[:-1])
    assert a is b and c is not a and a.equals(X.iloc[rows])
    assert rd.scoped_row_frame(X, rows) is not rd.scoped_row_frame(X, rows)
