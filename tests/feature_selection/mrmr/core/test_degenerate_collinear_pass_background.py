"""The audit's streamed collinearity pass runs beside the fit: the scan's verdicts are recorded at once, and reading ``degenerate_columns_`` waits for the pass and gives the
one-pass result, in the same order."""

from __future__ import annotations

import pickle
import threading

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate as dg
from mlframe.feature_selection.filters.mrmr import MRMR
from mlframe.feature_selection.filters.mrmr._mrmr_class_degenerate import _MRMRDegenerateAuditMixin


class _Est(_MRMRDegenerateAuditMixin):
    """The property alone, without a whole estimator."""


def _frame(n: int = 400, p: int = 30) -> pd.DataFrame:
    """Independent columns, a constant, an all-NaN, a byte copy and two linear copies."""
    rng = np.random.default_rng(0)
    cols = {f"c{j}": rng.standard_normal(n) for j in range(p)}
    cols["const"] = np.full(n, 2.5)
    cols["nan"] = np.full(n, np.nan)
    cols["dup"] = cols["c4"].copy()
    cols["scaled"] = 3.0 * cols["c0"] + 7.0
    cols["flipped"] = -2.0 * cols["c1"] + 0.5
    return pd.DataFrame(cols)


@pytest.fixture
def streamed(monkeypatch):
    """The streamed collinearity pass for every frame of these tests."""
    monkeypatch.setattr(dg, "_COLLINEARITY_PASS_MAX_COLS", 3)
    monkeypatch.delenv("MLFRAME_DEGENERATE_AUDIT_BACKGROUND", raising=False)


def test_pass_runs_on_its_own_thread_and_the_read_merges_it(streamed, monkeypatch):
    """The scan's verdicts are there at once without the collinear ones; the first read waits and gives the inline audit's dict, items in order."""
    X = _frame()
    expected = dg.audit_degenerate_columns(X, max_collinearity_cols=3)
    assert expected["scaled"] == "collinear_with:c0" and expected["dup"] == "duplicate_of:c4"
    gate = threading.Event()
    threads: list = []
    real = dg._collinear_hits_streaming

    def _held(*a, **k):
        """The real pass, run once the gate opens; its thread's name kept."""
        threads.append(threading.current_thread().name)
        assert gate.wait(60)
        return real(*a, **k)

    monkeypatch.setattr(dg, "_collinear_hits_streaming", _held)
    est = _Est()
    dg.record_degenerate_column_audit(est, X)  # returns while the pass waits on the gate
    assert dg.PENDING_DEGENERATE_KEY in est.__dict__
    so_far = dg.degenerate_verdicts_so_far(est)
    assert so_far["const"] == "constant" and so_far["nan"] == "all_nan" and so_far["dup"] == "duplicate_of:c4"
    assert not any(v.startswith("collinear_with:") for v in so_far.values())
    gate.set()
    assert list(est.degenerate_columns_.items()) == list(expected.items())
    assert threads == ["mrmr_degenerate_collinear"]
    assert dg.PENDING_DEGENERATE_KEY not in est.__dict__ and est.degenerate_audit_failed_ is False


def test_env_off_runs_the_pass_inline(streamed, monkeypatch):
    """``MLFRAME_DEGENERATE_AUDIT_BACKGROUND=0``: no pending pass, the same verdicts."""
    monkeypatch.setenv("MLFRAME_DEGENERATE_AUDIT_BACKGROUND", "0")
    X = _frame()
    est = _Est()
    dg.record_degenerate_column_audit(est, X)
    assert dg.PENDING_DEGENERATE_KEY not in est.__dict__
    assert list(est.__dict__["degenerate_columns_"].items()) == list(dg.audit_degenerate_columns(X, max_collinearity_cols=3).items())


def test_a_failed_pass_keeps_the_scan_verdicts_and_is_flagged(streamed, monkeypatch):
    """A pass that raises: the read keeps the scan's verdicts and flags the audit as failed, never raises."""

    def _boom(*a, **k):
        """A pass that fails."""
        raise RuntimeError("simulated")

    monkeypatch.setattr(dg, "_collinear_hits_streaming", _boom)
    est = _Est()
    dg.record_degenerate_column_audit(est, _frame())
    got = est.degenerate_columns_
    assert got["const"] == "constant" and "scaled" not in got
    assert est.degenerate_audit_failed_ is True


def test_unfitted_reads_as_missing_and_assignment_drops_a_pending_pass(streamed):
    """No audit: ``AttributeError`` (``getattr`` default works). An assigned dict replaces a pending pass."""
    est = _Est()
    assert getattr(est, "degenerate_columns_", None) is None
    dg.record_degenerate_column_audit(est, _frame())
    est.degenerate_columns_ = {"x": "constant"}
    assert dg.PENDING_DEGENERATE_KEY not in est.__dict__ and est.degenerate_columns_ == {"x": "constant"}


def test_mrmr_pickles_with_the_pass_merged(streamed):
    """``MRMR.__getstate__`` waits for the pass: the pickle holds the verdicts, not a thread."""
    X = _frame()
    sel = MRMR(random_seed=0)
    dg.record_degenerate_column_audit(sel, X)
    back = pickle.loads(pickle.dumps(sel))  # nosec B301 -- round-trip of a locally-created, trusted object
    assert dg.PENDING_DEGENERATE_KEY not in back.__dict__
    assert list(back.degenerate_columns_.items()) == list(dg.audit_degenerate_columns(X, max_collinearity_cols=3).items())


def test_fit_ends_with_the_pass_merged(streamed):
    """After ``fit`` no pass is pending and the collinear verdicts are in ``degenerate_columns_``."""
    X = _frame()
    y = pd.Series((X["c0"] + 0.5 * X["c2"] > 0).astype(int), name="y")
    sel = MRMR(random_seed=0, verbose=0)
    sel.fit(X, y)
    assert dg.PENDING_DEGENERATE_KEY not in sel.__dict__
    assert sel.degenerate_columns_["scaled"] == "collinear_with:c0" and sel.degenerate_columns_["flipped"] == "collinear_with:c1"
