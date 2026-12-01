"""The planner's inputs: the stage duration store (average, persistence, sources), the machine model (cores, RAM, cards, decision rows) and the waves of a plan. Pure logic: no device, no fit."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_plan import plan
from mlframe.feature_selection.filters._fe_plan._durations import StageDurationStore, get_store, ktc_prior, set_store, stage_seconds
from mlframe.feature_selection.filters._fe_plan._machines import (
    GpuFacts,
    MachineFacts,
    StageSpec,
    build_stage_model,
    decision_rows,
    device_of,
    plan_waves,
)

GB = 1 << 30
SPECS = [StageSpec("early_b", 14.0, 461.0), StageSpec("mid_a", 34.0, 274.0), StageSpec("mid_b", 18.0, 110.0)]


def _seconds(spec, kind):
    """A deterministic wall: the reference seconds, doubled on the host."""
    return spec.reference_s * (2.0 if kind == "cpu" else 1.0), "reference"


def test_the_store_averages_exponentially_and_scales_by_cells(tmp_path):
    """The first record sets the rate, later ones move it by alpha; the estimate scales with rows x columns."""
    s = StageDurationStore(str(tmp_path / "d.json"), alpha=0.5, persist=False)
    s.record("mid_a", "gpu", 10.0, 1000, 10)
    assert s.estimate("mid_a", "gpu", 1000, 10) == pytest.approx(10.0)
    s.record("mid_a", "gpu", 20.0, 1000, 10)
    assert s.estimate("mid_a", "gpu", 1000, 10) == pytest.approx(15.0)
    assert s.estimate("mid_a", "gpu", 2000, 10) == pytest.approx(30.0)
    assert s.estimate("mid_a", "cpu", 1000, 10) is None and s.estimate("other", "gpu", 1000, 10) is None
    s.record("mid_a", "gpu", 0.0, 1000, 10)  # a non-positive wall is ignored
    assert s.entries()[StageDurationStore.bucket_key("mid_a", "gpu", 1000, 10)]["n"] == 2.0


def test_a_warm_up_fit_of_another_shape_does_not_move_the_estimate_of_the_big_one(tmp_path):
    """The wall per cell is not constant over shapes (fixed overheads make a small frame 4x dearer per cell), so each shape class keeps its own average: a warm-up fit of 20000 x 30 recorded right after
    a fit of 100000 x 108 leaves the estimate for 100000 x 108 where the big fit put it, and a shape never seen is scaled from the nearest class."""
    s = StageDurationStore(str(tmp_path / "d.json"))
    for _ in range(3):
        s.record("group4", "gpu", 9.0, 100_000, 108)
        s.record("group4", "gpu", 1.3, 20_000, 30)
    assert s.estimate("group4", "gpu", 100_000, 108) == pytest.approx(9.0)
    assert s.estimate("group4", "gpu", 20_000, 30) == pytest.approx(1.3)
    assert s.estimate("group4", "gpu", 200_000, 108) == pytest.approx(18.0)  # nearest class (100000 x 108), scaled by the cells
    assert s.estimate("group4", "gpu", 25_000, 32) == pytest.approx(1.3 * 25_000 * 32 / (20_000 * 30))


def test_an_unbucketed_entry_of_an_older_store_is_still_read(tmp_path):
    """A store file written before the shape classes holds one entry per stage and kind; it answers for any shape until a bucketed entry exists."""
    s = StageDurationStore(str(tmp_path / "d.json"))
    s._entries["mid_a@gpu"] = {"rate": 1e-6, "n": 3.0}
    assert s.estimate("mid_a", "gpu", 1000, 10) == pytest.approx(1e-2)


def test_the_store_persists_and_survives_a_corrupt_file(tmp_path):
    """A second store on the same path reads what the first wrote; garbage in the file starts empty."""
    path = str(tmp_path / "d.json")
    a = StageDurationStore(path)
    a.record("early_b", "gpu", 8.0, 500, 20)
    b = StageDurationStore(path)
    assert b.estimate("early_b", "gpu", 500, 20) == pytest.approx(8.0)
    with open(path, "wb") as fh:
        fh.write(b"not json")
    assert StageDurationStore(path).entries() == {}


def test_the_planned_seconds_name_their_source(tmp_path):
    """Store first, then a KTC prior (scaled by its cells), then the reference scaled to the frame."""
    s = StageDurationStore(str(tmp_path / "d.json"), persist=False)
    sec, src = stage_seconds("mid_a", "gpu", 100_000, 100, 34.0, store=s, cache_getter=lambda: None)
    assert src == "reference" and sec == pytest.approx(34.0)
    sec, src = stage_seconds("mid_a", "gpu", 200_000, 100, 34.0, store=s, cache_getter=lambda: None)
    assert sec == pytest.approx(68.0)

    class Cache:
        """A KTC with one entry."""

        def lookup(self, kernel, **dims):
            """The entry for mid_a on a card, 10 s at 1e6 cells."""
            return {"seconds": 10.0, "cells": 1e6} if dims.get("stage") == "mid_a" else None

    assert ktc_prior("mid_a", "gpu", 2_000, 1_000, lambda: Cache()) == pytest.approx(20.0)
    sec, src = stage_seconds("mid_a", "gpu", 2_000, 1_000, 34.0, store=s, cache_getter=lambda: Cache())
    assert src == "ktc" and sec == pytest.approx(20.0)
    s.record("mid_a", "gpu", 5.0, 2_000, 1_000)
    assert stage_seconds("mid_a", "gpu", 2_000, 1_000, 34.0, store=s, cache_getter=lambda: Cache()) == (pytest.approx(5.0), "store")


def test_the_decision_rows_follow_the_shared_subsample_not_the_frame():
    """The shared subsample index sets the rows (never above the frame's); without it the estimator's subsample size; else the frame."""

    class E:
        """An estimator with a shared subsample of 30000 rows."""

        _fe_shared_subsample_idx = np.arange(30_000)

    assert decision_rows(E(), 1_000_000) == 30_000
    assert decision_rows(E(), 10_000) == 10_000

    class F:
        """An estimator that only names the subsample size."""

        fe_check_pairs_subsample_n = 65_536

    assert decision_rows(F(), 1_000_000) == 65_536
    assert decision_rows(object(), 123_456) == 123_456


@pytest.mark.parametrize(
    "gpus, expected",
    [
        ((), {"cpu"}),  # no card: the host mode only
        ((GpuFacts(0, 4 * GB, 6),), {"gpu0"}),  # one card with room
        ((GpuFacts(0, 4 * GB, 6), GpuFacts(1, 12 * GB, 20)), {"gpu0", "gpu1"}),  # two cards of different size
        ((GpuFacts(0, GB // 2, 6),), {"cpu"}),  # a card whose free memory is below the cushion: the host
    ],
)
def test_the_modes_of_a_stage_follow_the_cards_that_hold_it(gpus, expected):
    """A stage has a mode on every card with room for its need, and a host mode only when no card has."""
    m = build_stage_model(SPECS[:1], MachineFacts(cores=8, ram_free=8.0 * GB, gpus=gpus), rows=1_000_000, cols=100, vram_rows=30_000, seconds=_seconds)
    assert {mode.machine for mode in m.instance.by_name()[SPECS[0].name].modes} == expected


def test_the_vram_need_scales_with_the_decision_rows_not_the_frame():
    """At 1M rows with a 30000-row decision subsample the need is the 50000-row peak (the floor of the scaling), so three stages fit a 4 GB card side by side."""
    facts = MachineFacts(cores=8, ram_free=32.0 * GB, gpus=(GpuFacts(0, 4 * GB, 6),))
    small = build_stage_model(SPECS, facts, rows=1_000_000, cols=100, vram_rows=30_000, seconds=_seconds)
    big = build_stage_model(SPECS, facts, rows=1_000_000, cols=100, vram_rows=1_000_000, seconds=_seconds)
    assert all(any(mode.machine == "gpu0" for mode in t.modes) for t in small.instance.tasks)
    assert any(all(mode.machine == "cpu" for mode in t.modes) for t in big.instance.tasks)  # scaled by the full rows no stage would fit the card


def test_a_128_core_host_without_cards_overlaps_three_stages():
    """Three stages each holding a third of the cores run together on a big host: the makespan is the longest stage, not the sum."""
    facts = MachineFacts(cores=128, ram_free=512.0 * GB, gpus=())
    m = build_stage_model(SPECS, facts, rows=100_000, cols=100, vram_rows=100_000, seconds=_seconds)
    p = plan(m.instance, time_limit_s=0.2)
    assert p.makespan == pytest.approx(max(2.0 * s.reference_s for s in SPECS), rel=1e-6)


def test_the_gil_and_the_cores_keep_a_fourth_stage_out():
    """A fourth stage would exceed the interpreter lock's capacity of one (each holds a third): it waits, as the four-lane overlap measured slower."""
    four = [*SPECS, StageSpec("early_a", 25.0, 486.0)]
    m = build_stage_model(four, MachineFacts(cores=128, ram_free=512.0 * GB, gpus=()), rows=100_000, cols=100, vram_rows=100_000, seconds=_seconds)
    p = plan(m.instance, time_limit_s=0.2)
    pl = list(p.placements.values())
    assert max(sum(1 for q in pl if q.start <= x.start + 1e-9 < q.end) for x in pl) <= 3, "four stages ran at once"
    assert max(q.start for q in pl) > 0.0, "the fourth stage did not wait"


def test_plan_waves_groups_stages_that_start_together_in_order():
    """Placements become waves by start time; inside a wave the stage order."""

    class P:
        """A placement."""

        def __init__(self, task, start):
            self.task, self.start = task, start

    names = ["a", "b", "c"]
    assert plan_waves([P("b", 0.0), P("a", 0.0), P("c", 5.0)], names) == [[0, 1], [2]]
    assert plan_waves([P("a", 0.0), P("b", 3.0), P("c", 6.0)], names) == [[0], [1], [2]]
    assert device_of("gpu1") == 1 and device_of("cpu") is None


def test_the_ram_a_stage_holds_is_tunable_by_environment_and_a_bad_value_keeps_the_default(monkeypatch):
    """``MLFRAME_FE_STAGE_RAM_FRAMES`` sets the frames of host RAM a planned stage holds; unset, non-numeric or non-positive keeps the default (0.8)."""
    from mlframe.feature_selection.filters._fe_plan import _machines as M

    monkeypatch.delenv("MLFRAME_FE_STAGE_RAM_FRAMES", raising=False)
    assert StageSpec("s", 1.0, 1.0).ram_frames == pytest.approx(M.DEFAULT_RAM_FRAMES) == pytest.approx(0.8)
    monkeypatch.setenv("MLFRAME_FE_STAGE_RAM_FRAMES", "1.5")
    assert StageSpec("s", 1.0, 1.0).ram_frames == pytest.approx(1.5)
    for bad in ("x", "0", "-1"):
        monkeypatch.setenv("MLFRAME_FE_STAGE_RAM_FRAMES", bad)
        assert M.default_ram_frames() == pytest.approx(M.DEFAULT_RAM_FRAMES)


def test_the_process_store_is_replaceable_and_rebuilt_after_a_reset():
    """``set_store`` installs the given store for ``get_store``; ``None`` makes the next ``get_store`` build a new one (restored at the end so other tests keep their store)."""
    previous = get_store()
    try:
        mine = StageDurationStore(None, persist=False)
        set_store(mine)
        assert get_store() is mine
        set_store(None)
        rebuilt = get_store()
        assert rebuilt is not mine and get_store() is rebuilt
    finally:
        set_store(previous)


def test_a_mode_away_from_the_inputs_pays_their_transfer_unless_the_wall_was_measured(monkeypatch):
    """A stage whose inputs live on the device costs a host mode the download of its frames, a stage on the host costs a device mode the upload, both at the link bandwidth; a wall the store
    measured already holds its copies and gets no extra term. The instance carries the edge delays between the host and every card."""
    from mlframe.feature_selection.filters._fe_plan import _machines as M

    monkeypatch.setenv("MLFRAME_FE_LINK_GBPS", "1")  # 1e9 bytes/s
    rows, cols = 100_000, 100  # one frame: 4e7 bytes, 0.04 s at 1 GB/s
    card = M.MachineFacts(cores=8, ram_free=1e11, gpus=(M.GpuFacts(0, 8 << 30, 6),))
    host_only = M.MachineFacts(cores=8, ram_free=1e11)

    def seconds(spec, kind):
        """A reference estimate of 1 s on either kind."""
        return 1.0, "reference"

    up = M.build_stage_model([M.StageSpec("a", 1.0, 10.0, input_residency="host", input_frames=2.0)], card, rows=rows, cols=cols, vram_rows=rows, seconds=seconds)
    assert up.instance.tasks[0].modes[0].duration == pytest.approx(1.08)
    down = M.build_stage_model([M.StageSpec("a", 1.0, 10.0, input_residency="device")], host_only, rows=rows, cols=cols, vram_rows=rows, seconds=seconds)
    assert down.instance.tasks[0].modes[0].duration == pytest.approx(1.04)
    stay = M.build_stage_model([M.StageSpec("a", 1.0, 10.0, input_residency="device")], card, rows=rows, cols=cols, vram_rows=rows, seconds=seconds)
    assert stay.instance.tasks[0].modes[0].duration == pytest.approx(1.0)
    measured = M.build_stage_model([M.StageSpec("a", 1.0, 10.0)], card, rows=rows, cols=cols, vram_rows=rows, seconds=lambda s, k: (1.0, "store"))
    assert measured.instance.tasks[0].modes[0].duration == pytest.approx(1.0)
    assert up.instance.delay("gpu0", "cpu") == pytest.approx(0.04) and up.instance.delay("cpu", "gpu0") == pytest.approx(0.04)
