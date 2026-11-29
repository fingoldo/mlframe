"""AUD23-53: the confirmations a walk abandoned (a swap or an early exit) are cancelled or finished before the walk returns, so none keeps reading ``ctx`` afterwards."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from mlframe.feature_selection.filters._confirm_predictor_helpers import _ConfirmPrefetch


def _prefetch_with(futures: dict) -> _ConfirmPrefetch:
    """A prefetch holding ``futures`` (the constructor reads a context that needs a whole fit)."""
    p = object.__new__(_ConfirmPrefetch)
    p.futures = futures
    return p


def test_close_waits_for_a_running_confirmation_and_cancels_queued_ones():
    """With one worker, the running verdict is awaited and the queued one never starts."""
    started, release, ran = threading.Event(), threading.Event(), []

    def slow() -> int:
        """A confirmation that is running when the walk exits."""
        started.set()
        release.wait(5)
        ran.append("slow")
        return 1

    def queued() -> int:
        """A confirmation that has not started."""
        ran.append("queued")
        return 2

    with ThreadPoolExecutor(max_workers=1) as pool:
        p = _prefetch_with({0: pool.submit(slow), 1: pool.submit(queued)})
        assert started.wait(5)
        threading.Timer(0.2, release.set).start()
        p.close()
        assert ran == ["slow"], "close returned before the running confirmation ended"  # the running one is finished when close returns, the queued one never ran
    assert ran == ["slow"] and p.futures == {}


def test_close_drops_the_error_of_an_abandoned_confirmation():
    """A failing abandoned verdict is of no use to the walk and must not raise out of ``close``."""
    def boom() -> None:
        """A confirmation that fails."""
        raise RuntimeError("abandoned")

    with ThreadPoolExecutor(max_workers=1) as pool:
        failing = pool.submit(boom)
        p = _prefetch_with({0: failing})
        p.close()
    assert p.futures == {}
    assert failing.done() and isinstance(failing.exception(), RuntimeError)
