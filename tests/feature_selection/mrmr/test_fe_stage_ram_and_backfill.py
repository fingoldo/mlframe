"""The planner holds the host RAM each stage was measured to use (the store's figure, ``StageRamWatch``) instead of 0.8 frames of the fit for every stage, and the dispatcher lets a short stage
that fits pass a head stage waiting for memory (backfilling). At 100000 x 10000 the old demand ran the five hybrid variant lanes one after another, each held 53 to 143 s."""

import threading

from mlframe.feature_selection.filters._fe_plan._durations import RAM_MARGIN, StageDurationStore, stage_ram_frames
from mlframe.feature_selection.filters._fe_plan._machines import MachineFacts, StageSpec, build_stage_model
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_planned as P
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_ram_watch as W
from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_dispatch import StageDispatcher

GB = 1 << 30


def test_the_store_keeps_a_measured_peak_raising_at_once_and_lowering_by_the_average():
    """A run beside others only seeds a stage without a figure; the first run alone replaces that seed; later runs alone raise the figure at once and lower it by the average."""
    st = StageDurationStore(None, persist=False)
    st.record_ram("g:s", "gpu", 0.3, 100_000, 10_000, alone=True)  # no wall recorded yet: nothing to attach it to
    assert st.ram_frames("g:s", "gpu", 100_000, 10_000) is None
    st.record("g:s", "gpu", 10.0, 100_000, 10_000)
    st.record_ram("g:s", "gpu", 0.5, 100_000, 10_000, alone=False)
    assert st.ram_frames("g:s", "gpu", 100_000, 10_000) == 0.5
    st.record_ram("g:s", "gpu", 0.1, 100_000, 10_000, alone=False)  # beside others: their frees may hide its own use
    assert st.ram_frames("g:s", "gpu", 100_000, 10_000) == 0.5
    st.record_ram("g:s", "gpu", 0.2, 100_000, 10_000, alone=True)
    assert st.ram_frames("g:s", "gpu", 100_000, 10_000) == 0.2  # the seed measured the other stages too
    st.record_ram("g:s", "gpu", 0.1, 100_000, 10_000, alone=True)
    assert abs(st.ram_frames("g:s", "gpu", 100_000, 10_000) - (0.7 * 0.2 + 0.3 * 0.1)) < 1e-12
    st.record_ram("g:s", "gpu", 0.9, 100_000, 10_000, alone=True)
    assert st.ram_frames("g:s", "gpu", 100_000, 10_000) == 0.9
    assert st.ram_frames("g:s", "gpu", 120_000, 9_000) == 0.9  # the same shape class
    assert stage_ram_frames("g:s", "gpu", 100_000, 10_000, 0.8, store=st) == (0.9 * RAM_MARGIN, "store")
    assert stage_ram_frames("g:other", "gpu", 100_000, 10_000, 0.8, store=st) == (0.8, "prior")


def test_the_model_holds_the_measured_frames_not_the_prior():
    """``build_stage_model`` with ``ram_frames`` gives each stage the RAM of its own figure (here 0.1 frame of a 4 GB frame), capped by the free RAM."""
    facts = MachineFacts(cores=8, ram_free=5.0 * GB, gpus=())
    specs = [StageSpec("a", 10.0, 100.0), StageSpec("b", 10.0, 100.0)]
    plain = build_stage_model(specs, facts, rows=100_000, cols=10_000, vram_rows=30_000, seconds=lambda s, k: (10.0, "reference"))
    measured = build_stage_model(specs, facts, rows=100_000, cols=10_000, vram_rows=30_000, seconds=lambda s, k: (10.0, "reference"), ram_frames=lambda s, k: 0.1)
    frame = 100_000 * 10_000 * 4.0
    assert [t.modes[0].demand["ram"] for t in plain.instance.tasks] == [0.8 * frame] * 2  # 3.2 GB each: two never fit 5 GB together
    assert [t.modes[0].demand["ram"] for t in measured.instance.tasks] == [0.1 * frame] * 2


def test_a_short_stage_passes_a_head_waiting_for_memory():
    """Stage 0 runs (planned 100 s) and holds most of the memory; stage 1 (the head) does not fit; stage 2 fits and is planned shorter than what stage 0 has left, so it enters first."""
    d = StageDispatcher([0, 1, 2], [{"r": 3.0}, {"r": 3.0}, {"r": 1.0}], {"r": 4.0}, durations=[100.0, 50.0, 5.0])
    d.enter(0)
    entered = threading.Event()

    def head():
        """The head waits for stage 0 to leave."""
        d.enter(1)
        entered.set()

    t = threading.Thread(target=head)
    t.start()
    d.enter(2)  # backfills at once
    assert not entered.is_set() and d.backfilled == [2]
    d.leave(2)
    d.leave(0)
    t.join(30.0)
    assert entered.is_set() and d.admitted == [0, 2, 1]


def test_no_stage_passes_a_head_without_planned_walls_or_a_long_one():
    """Without durations the order is strict; a later stage planned longer than the running stage's time left does not pass the head."""
    for durations in (None, [10.0, 50.0, 500.0]):
        d = StageDispatcher([0, 1, 2], [{"r": 3.0}, {"r": 3.0}, {"r": 1.0}], {"r": 4.0}, durations=durations)
        d.enter(0)
        assert d._next_to_enter() is None  # the head does not fit and nothing may pass it
        d.leave(0)
        assert d._next_to_enter() == 1


def test_a_head_waiting_for_its_turn_is_not_passed():
    """A head that fits is admitted first even when a later stage would also fit."""
    d = StageDispatcher([0, 1, 2], [{"r": 1.0}, {"r": 1.0}, {"r": 1.0}], {"r": 4.0}, durations=[100.0, 50.0, 5.0])
    d.enter(0)
    assert d._next_to_enter() == 1


def test_the_watch_measures_each_stage_from_its_own_start(monkeypatch):
    """The peak of a stage is the drop of the free RAM from its start to the lowest figure while it ran; a stage that ran beside another is marked shared."""
    free = iter([10.0, 8.0, 7.0, 9.0, 9.0, 9.0])
    monkeypatch.setattr(W, "_free_bytes", lambda: next(free))
    with W.StageRamWatch(sample_s=3600.0) as w:
        w.start(0)  # 10
        w.start(1)  # 8: stage 0 is down 2
        w.stop(1)  # 7: stage 1 down 1, stage 0 down 3
        w.stop(0)  # 9
        w.start(2)  # 9
        w.stop(2)  # 9
    assert (w.peak_bytes(0), w.peak_bytes(1), w.peak_bytes(2)) == (3.0, 1.0, 0.0)
    assert (w.alone(0), w.alone(1), w.alone(2)) == (False, False, True)


def test_planned_lanes_record_the_measured_peaks_in_the_store(monkeypatch):
    """A planned run folds each lane's measured peak into the store, in frames of the fit, and reports it."""
    monkeypatch.setattr(W, "_free_bytes", lambda: 1e12)
    store = StageDurationStore(None, persist=False)
    report: dict = {}
    facts = MachineFacts(cores=128, ram_free=512.0 * GB, gpus=())
    specs = [StageSpec(f"s{i}", 10.0, 100.0) for i in range(2)]
    outs = P.run_planned_lanes([lambda h: 1, lambda h: 2], specs, group="t", rows=100_000, cols=100, vram_rows=100_000, facts=facts, store=store, report=report)
    assert outs == [1, 2]
    assert all(store.ram_frames(f"t:s{i}", "cpu", 100_000, 100) == 0.0 for i in range(2))
    assert all(st["ram_peak_gb"] == 0.0 for st in report["stages"])


def test_the_watch_pickles_without_its_live_resources(monkeypatch):
    """A watch is pickled with its figures and comes back with a fresh lock and stop event."""
    import pickle  # nosec B403 - a round trip of an object this test built

    monkeypatch.setattr(W, "_free_bytes", lambda: 5.0)
    with W.StageRamWatch(sample_s=3600.0) as w:
        w.start(0)
        w.stop(0)
    back = pickle.loads(pickle.dumps(w))  # nosec B301 - a round trip of an object this test built
    assert back.peak_bytes(0) == 0.0 and back.alone(0)
    back.start(1)
    back.stop(1)
    assert back.peak_bytes(1) == 0.0
