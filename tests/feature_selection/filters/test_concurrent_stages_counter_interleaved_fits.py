"""Two fits that open ``concurrent_stages`` waves in parallel threads add and remove their own share of the count."""

from __future__ import annotations

from mlframe.feature_selection.filters import _edge_pool


def test_interleaved_waves_return_to_one_in_either_exit_order():
    """Waves of 3 and 2 cascades open together and close in the opposite order; the count returns to one."""
    first = _edge_pool.concurrent_stages(3)
    second = _edge_pool.concurrent_stages(2)
    first.__enter__()
    second.__enter__()
    assert _edge_pool._ACTIVE_STAGES[0] == 4
    first.__exit__(None, None, None)
    assert _edge_pool._ACTIVE_STAGES[0] == 2
    second.__exit__(None, None, None)
    assert _edge_pool._ACTIVE_STAGES[0] == 1
    assert _edge_pool._OWED[0] == 0


def test_stage_finished_lowers_count_and_exit_returns_only_the_rest():
    """A finished cascade lowers the count at once and the wave exit returns only the share still owed."""
    with _edge_pool.concurrent_stages(3):
        _edge_pool.stage_finished()
        assert _edge_pool._ACTIVE_STAGES[0] == 2
    assert _edge_pool._ACTIVE_STAGES[0] == 1
    assert _edge_pool._OWED[0] == 0


def test_stage_finished_outside_a_wave_keeps_the_count_at_one():
    """Without an open wave a finished-stage call leaves the count at one."""
    _edge_pool.stage_finished()
    assert _edge_pool._ACTIVE_STAGES[0] == 1
