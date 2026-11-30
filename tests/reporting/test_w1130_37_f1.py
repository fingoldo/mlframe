"""Audit 37-F1: a timed-out ``join`` must not run hooks of unfinished futures and must keep them registered."""

from __future__ import annotations

import threading

from mlframe.reporting._async_render import ReportRenderQueue


def test_timed_out_join_keeps_hook_of_pending_future() -> None:
    """The hook of a still-running task is not invoked by a timed-out join, and fires on the later join."""
    q = ReportRenderQueue(backend="thread", workers=1)
    release = threading.Event()
    seen: list = []

    def hook(fut) -> None:
        """Record that the hook ran with a resolved future."""
        seen.append(fut.done())

    try:
        q.submit(release.wait, name="blocked", on_done=hook)
        q.join(timeout=0.2)
        assert seen == []
        release.set()
        q.join(timeout=10)
        assert seen == [True]
    finally:
        release.set()
        q.close()
