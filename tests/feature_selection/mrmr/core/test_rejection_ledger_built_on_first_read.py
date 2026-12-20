"""The rejection ledger is built when ``fe_rejection_ledger_`` is first read, not at the end of ``fit``: the same frame, assignable, picklable, and absent on an unfitted estimator."""

import pickle

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _fe_rejection_ledger as L
from mlframe.feature_selection.filters.mrmr import MRMR


def _records():
    """Pair rejections of four raw columns plus one plain row (the cap marker shape)."""
    cols = ["a", "b", "c", "d"]
    recs = [L.PairRejection((i, j), "order2_maxt_floor", 0.01 * i, 0.05, "below_maxt_floor", 1, cols) for i in range(4) for j in range(i + 1, 4)]
    recs.append({"candidate": "x", "operands": "(0, 1)", "operator": "ratio", "gate": "cmi", "observed": 0.1, "threshold": 0.2, "margin": -0.1, "reason": "r", "step": 1})
    return recs


def _pending_estimator():
    """An estimator in the state the end of ``fit`` leaves: names, records and a pending ledger."""
    fs = MRMR(verbose=0)
    fs.feature_names_in_ = np.array(["a", "b", "c", "d"])
    fs._fe_rejection_records_ = _records()
    L.populate_fe_rejection_ledger(fs)
    return fs


def test_populate_defers_and_first_read_builds_the_same_frame(monkeypatch):
    """After populate the frame is pending (no build); the first read builds it once and equals the eager build."""
    calls = []
    real = L.compute_fe_rejection_ledger
    monkeypatch.setattr(L, "compute_fe_rejection_ledger", lambda *a, **k: calls.append(1) or real(*a, **k))
    fs = _pending_estimator()
    assert not calls and L.PENDING_LEDGER_KEY in fs.__dict__
    led = fs.fe_rejection_ledger_
    assert fs.fe_rejection_ledger_ is led and len(calls) == 1
    eager = real(fs, _records())
    pd.testing.assert_frame_equal(led, eager)
    assert len(led) == 7 and led["operand_names"].iloc[0] == "(a, b)"


def test_assignment_and_pickle():
    """An assigned frame wins over a pending one, and a pickled estimator carries the built frame."""
    fs = _pending_estimator()
    blob = pickle.loads(pickle.dumps(fs))  # nosec B301 - our own bytes
    assert L.PENDING_LEDGER_KEY not in blob.__dict__
    pd.testing.assert_frame_equal(blob.fe_rejection_ledger_, fs.fe_rejection_ledger_)
    fs2 = _pending_estimator()
    marker = pd.DataFrame({"candidate": ["z"]})
    fs2.fe_rejection_ledger_ = marker
    assert fs2.fe_rejection_ledger_ is marker and L.PENDING_LEDGER_KEY not in fs2.__dict__


def test_unfitted_estimator_has_no_ledger():
    """An unfitted estimator reads as one without the attribute (``getattr`` with a default still works)."""
    fs = MRMR(verbose=0)
    assert getattr(fs, "fe_rejection_ledger_", None) is None
    with pytest.raises(AttributeError):
        _ = fs.fe_rejection_ledger_


def test_object_without_the_property_is_built_eagerly():
    """A plain object (no class property) still gets the frame at populate time."""

    class Plain:
        """A stand-in estimator."""

    p = Plain()
    p._fe_rejection_records_ = _records()
    p.feature_names_in_ = np.array(["a", "b", "c", "d"])
    L.populate_fe_rejection_ledger(p)
    assert isinstance(p.__dict__["fe_rejection_ledger_"], pd.DataFrame) and len(p.fe_rejection_ledger_) == 7
