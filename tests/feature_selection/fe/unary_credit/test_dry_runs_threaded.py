"""The two dry credit runs of the target-link choice give the same pair on threads and one after the other."""

from __future__ import annotations

import threading

import pytest

from mlframe.feature_selection.filters import _unary_credit_null_gpu as null_gpu
from mlframe.feature_selection.filters._target_transform_record import _both_forms_mae


@pytest.mark.parametrize("threads", ["0", "1", "4"])
def test_both_runs_return_their_own_values_in_order(monkeypatch, threads):
    """Whatever the thread count, ``(plain, linked)`` is the first and the second callable's value."""
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", threads)
    assert _both_forms_mae(lambda: 1.5, lambda: 2.5) == (1.5, 2.5)


def test_an_error_of_a_run_propagates(monkeypatch):
    """A failing dry run raises through the pool as it does when serial (the caller keeps the target itself)."""
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", "4")

    def boom() -> float:
        """Fail like a broken dry run."""
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        _both_forms_mae(lambda: 1.0, boom)


def test_sign_cache_is_per_thread():
    """The device copy of the sign matrix is cached per thread: another thread never reads the array of this one."""
    assert isinstance(null_gpu._LAST_SIGNS, threading.local)
    null_gpu._LAST_SIGNS.pair = ("mine", object())
    seen: list = []
    worker = threading.Thread(target=lambda: seen.append(getattr(null_gpu._LAST_SIGNS, "pair", None)))
    worker.start()
    worker.join()
    assert seen == [None]
    del null_gpu._LAST_SIGNS.pair
