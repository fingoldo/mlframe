"""Objects of the FE planner and pair sweep that hold a lock or a condition pickle (the live resource is dropped and rebuilt), and keep their state."""

import pickle
import threading

import numpy as np

from mlframe.feature_selection.filters._fe_plan._durations import StageDurationStore
from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_concurrent import PairDrawTicket
from mlframe.feature_selection.filters._lazy_engineered import LazyEngineeredColumn
from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_dispatch import StageDispatcher


def test_a_duration_store_round_trips_with_its_entries_and_a_working_lock():
    """The averages survive the pickle and the restored store records again under its own lock."""
    store = StageDurationStore(None, persist=False)
    store.record("mid_a", "gpu", 10.0, 1000, 10)
    clone = pickle.loads(pickle.dumps(store))  # nosec B301 - a round trip of an object this test built
    assert clone._entries == store._entries and clone._lock is not store._lock
    clone.record("mid_a", "gpu", 12.0, 1000, 10)
    assert clone.estimate("mid_a", "gpu", 1000, 10) is not None


def test_a_draw_ticket_round_trips_with_its_progress_and_a_working_condition():
    """A ticket that resolved pair 0 comes back with pair 1 next in line, and its condition works."""
    ticket = PairDrawTicket()
    ticket.wait_turn(0)
    ticket.resolve(0)
    clone = pickle.loads(pickle.dumps(ticket))  # nosec B301 - a round trip of an object this test built
    assert clone._next == 1 and isinstance(clone._cond, type(threading.Condition()))
    clone.wait_turn(1)
    clone.resolve(1)
    assert clone._next == 2


def test_a_stage_dispatcher_round_trips_with_its_order_and_admits_after_the_restore():
    """The restored dispatcher keeps the order and the capacity and admits the next stage."""
    d = StageDispatcher([1, 0], [{"r": 1.0}, {"r": 1.0}], {"r": 2.0})
    d.enter(1)
    clone = pickle.loads(pickle.dumps(d))  # nosec B301 - a round trip of an object this test built
    assert clone.admitted == [1]
    clone.leave(1)
    clone.enter(0)
    assert clone.admitted == [1, 0]


def test_a_lazy_engineered_column_round_trips_as_a_held_column():
    """The values survive; the restored column is held (no replay closure) and usable."""
    col = LazyEngineeredColumn.from_values(np.arange(5, dtype=np.float32))
    clone = pickle.loads(pickle.dumps(col))  # nosec B301 - a round trip of an object this test built
    assert np.array_equal(np.asarray(clone), np.arange(5, dtype=np.float32)) and len(clone) == 5
