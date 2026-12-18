"""The planner holds the measured share of a card's busy time of every stage (``busy{d}``, capacity 1), also for a stage it placed on the host: such a stage still launches on the card
when its families find room there. At 100000 x 10000 the cascades mid_a and mid_b, both planned on the host because the card looked full, ran together at 64 and 54 % of the card and took 316
and 114 s against 206 and 53 s one after the other."""

import pytest

from mlframe.feature_selection.filters._fe_plan._durations import StageDurationStore
from mlframe.feature_selection.filters._fe_plan._machines import GpuFacts, MachineFacts, StageSpec, build_stage_model
from mlframe.feature_selection.filters._fe_plan._solve import plan
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_planned as P
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_ram_watch as W

GB = 1 << 30


def test_the_store_keeps_the_busy_share_by_the_rule_of_the_ram_figure():
    """A shared run seeds a stage without a figure; a run alone raises it at once and lowers it by the average; a share above 1 is read as 1."""
    st = StageDurationStore(None, persist=False)
    st.record("g:s", "cpu", 10.0, 100_000, 10_000)
    st.record_busy("g:s", "cpu", 0.64, 100_000, 10_000, alone=False)
    assert st.busy_share("g:s", "cpu", 100_000, 10_000) == 0.64
    st.record_busy("g:s", "cpu", 0.1, 100_000, 10_000, alone=False)
    assert st.busy_share("g:s", "cpu", 100_000, 10_000) == 0.64
    st.record_busy("g:s", "cpu", 0.2, 100_000, 10_000, alone=True)
    assert st.busy_share("g:s", "cpu", 100_000, 10_000) == pytest.approx(0.7 * 0.64 + 0.3 * 0.2)
    st.record_busy("g:s", "cpu", 1.7, 100_000, 10_000, alone=True)
    assert st.busy_share("g:s", "cpu", 100_000, 10_000) == 1.0
    assert st.busy_share("g:s", "gpu", 100_000, 10_000) is None
    assert st.ram_frames("g:s", "cpu", 100_000, 10_000) is None  # the two figures stay apart


def _model(shares, free_vram):
    """Two stages on one card with ``free_vram`` bytes free and the busy shares ``shares`` (per kind)."""
    facts = MachineFacts(cores=8, ram_free=64.0 * GB, gpus=(GpuFacts(0, int(free_vram), 6),))
    specs = [StageSpec("mid_a", 200.0, 274.0), StageSpec("mid_b", 50.0, 110.0)]
    return build_stage_model(
        specs, facts, rows=100_000, cols=10_000, vram_rows=100_000, seconds=lambda s, k: (s.reference_s, "store"), ram_frames=lambda s, k: 0.0, busy_share=lambda s, k: shares.get((s.name, k))
    )


def test_a_host_stage_holds_its_share_of_the_first_card():
    """With no room on the card the stages run on the host and still hold their measured shares of card 0; an unmeasured stage holds none."""
    m = _model({("mid_a", "cpu"): 0.64}, free_vram=0)
    assert m.instance.capacity["busy0"] == 1.0
    (a,), (b,) = (t.modes for t in m.instance.tasks)
    assert a.machine == b.machine == "cpu"
    assert a.demand["busy0"] == 0.64 and "busy0" not in b.demand


def test_a_card_stage_holds_its_share_of_its_card():
    """On the card the share measured there is held."""
    m = _model({("mid_a", "gpu"): 0.5, ("mid_b", "gpu"): 0.3}, free_vram=8 * GB)
    assert [t.modes[0].demand["busy0"] for t in m.instance.tasks] == [0.5, 0.3]


def test_two_host_stages_that_fill_the_card_are_not_planned_together():
    """mid_a and mid_b at 0.64 and 0.54 of the card run one after the other; at 0.3 each they overlap."""
    heavy = plan(_model({("mid_a", "cpu"): 0.64, ("mid_b", "cpu"): 0.54}, free_vram=0).instance, time_limit_s=0.2)
    a, b = heavy.placements["mid_a"], heavy.placements["mid_b"]
    assert a.end <= b.start + 1e-6 or b.end <= a.start + 1e-6
    light = plan(_model({("mid_a", "cpu"): 0.3, ("mid_b", "cpu"): 0.3}, free_vram=0).instance, time_limit_s=0.2)
    assert light.placements["mid_a"].start == light.placements["mid_b"].start == 0.0


def test_the_watch_averages_the_busy_fraction_over_each_stage(monkeypatch):
    """The share of a stage is the mean of the samples taken while it ran; a stage without a sample has none."""
    busy = iter([0.2, 0.6, 1.0])
    monkeypatch.setattr(W, "_free_bytes", lambda: 1e12)
    monkeypatch.setattr(W, "_busy_fraction", lambda: next(busy))
    with W.StageRamWatch(sample_s=3600.0) as w:
        w.start(0)
        w._observe(None, W._busy_fraction())  # 0.2: stage 0
        w.start(1)
        w._observe(None, W._busy_fraction())  # 0.6: both
        w.stop(0)
        w._observe(None, W._busy_fraction())  # 1.0: stage 1
        w.stop(1)
        w.start(2)
        w.stop(2)
    assert w.busy_share(0) == pytest.approx(0.4)
    assert w.busy_share(1) == pytest.approx(0.8)
    assert w.busy_share(2) is None


def test_planned_lanes_record_the_measured_shares(monkeypatch):
    """A planned run folds each lane's busy share into the store and reports planned and measured shares."""

    class _Watch(W.StageRamWatch):
        """A watch whose every stage measured 0.25 of the card."""

        def busy_share(self, i):
            """The fixed share."""
            return 0.25

    monkeypatch.setattr(W, "_free_bytes", lambda: 1e12)
    monkeypatch.setattr(P, "StageRamWatch", _Watch)
    store = StageDurationStore(None, persist=False)
    report: dict = {}
    facts = MachineFacts(cores=128, ram_free=512.0 * GB, gpus=())
    specs = [StageSpec(f"s{i}", 10.0, 100.0) for i in range(2)]
    assert P.run_planned_lanes([lambda h: 1, lambda h: 2], specs, group="t", rows=100_000, cols=100, vram_rows=100_000, facts=facts, store=store, report=report) == [1, 2]
    assert all(store.busy_share(f"t:s{i}", "cpu", 100_000, 100) == 0.25 for i in range(2))
    assert all(st["busy_measured"] == 0.25 and st["busy_planned"] == 0.0 for st in report["stages"])
