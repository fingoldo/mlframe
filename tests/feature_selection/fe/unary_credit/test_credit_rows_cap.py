"""``MLFRAME_FE_CREDIT_MAX_ROWS`` caps the rows the credit tests run on: 10000 rows by default (0 runs all rows), the fit's shared FE subsample when it is within the cap, else a deterministic draw."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.filters import _fe_unary_credit as credit


def test_default_cap_is_ten_thousand_rows(monkeypatch):
    """No variable: the credit tests run on at most 10000 rows (a draw of them for a larger frame, all rows for a smaller one)."""
    monkeypatch.delenv("MLFRAME_FE_CREDIT_MAX_ROWS", raising=False)
    assert credit.credit_max_rows() == 10_000
    assert len(credit.credit_rows(SimpleNamespace(), 1_000_000)) == 10_000
    assert credit.credit_rows(SimpleNamespace(), 10_000) is None


def test_the_shared_subsample_is_reused_when_it_fits_the_cap(monkeypatch):
    """The rows every other FE consumer reads are the credit's rows (the frame is cut once)."""
    monkeypatch.setenv("MLFRAME_FE_CREDIT_MAX_ROWS", "5000")
    shared = np.arange(0, 100_000, 25)  # 4000 rows
    est = SimpleNamespace(_fe_shared_subsample_idx=shared, random_seed=3)
    np.testing.assert_array_equal(credit.credit_rows(est, 100_000), shared)


def test_a_frame_within_the_cap_is_left_whole(monkeypatch):
    """No cut when the frame already fits."""
    monkeypatch.setenv("MLFRAME_FE_CREDIT_MAX_ROWS", "5000")
    assert credit.credit_rows(SimpleNamespace(), 4000) is None


def test_a_shared_subsample_above_the_cap_is_not_used_and_the_draw_is_deterministic(monkeypatch):
    """The 30000-row shared subsample is above a 5000 cap: a seeded draw of 5000 sorted distinct rows, the same every call."""
    monkeypatch.setenv("MLFRAME_FE_CREDIT_MAX_ROWS", "5000")
    est = SimpleNamespace(_fe_shared_subsample_idx=np.arange(30_000), random_seed=7)
    first = credit.credit_rows(est, 100_000)
    again = credit.credit_rows(est, 100_000)
    assert first is not None and first.shape == (5000,) and np.array_equal(first, again)
    assert np.all(np.diff(first) > 0) and first.max() < 100_000


def test_a_bad_value_means_no_cap(monkeypatch):
    """Anything that is not a non-negative integer leaves the default cap."""
    monkeypatch.setenv("MLFRAME_FE_CREDIT_MAX_ROWS", "lots")
    assert credit.credit_max_rows() == 10_000


def test_dry_run_cap_is_lower_than_the_global_one(monkeypatch):
    """A dry run of the target-link choice carries its own cap: the lower of it and the global cap, also where the global cap is off (0)."""
    monkeypatch.setenv("MLFRAME_FE_CREDIT_MAX_ROWS", "10000")
    stub = SimpleNamespace(_credit_rows_cap=6000, _fe_shared_subsample_idx=None, random_seed=0)
    assert len(credit.credit_rows(stub, 10_000)) == 6000
    monkeypatch.setenv("MLFRAME_FE_CREDIT_MAX_ROWS", "0")
    assert len(credit.credit_rows(stub, 10_000)) == 6000
    assert credit.credit_rows(stub, 5_000) is None
    plain = SimpleNamespace(_fe_shared_subsample_idx=None, random_seed=0)
    assert credit.credit_rows(plain, 10_000) is None
