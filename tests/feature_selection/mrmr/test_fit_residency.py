"""Fit-level residency is the planner's decision: the stage chain placed on the machine with the stage store's walls, the transfers and the free VRAM; kernel decisions without a named placement follow the planned
machine of the stage they run in."""

import pytest

from mlframe.feature_selection.filters import _fit_residency as fr
from mlframe.feature_selection.filters._fe_plan._durations import StageDurationStore
from mlframe.feature_selection.filters._fe_plan._fit_chain import CHAIN, plan_fit_chain, store_name
from mlframe.feature_selection.filters._fe_plan._machines import GpuFacts, MachineFacts

GB = 2**30


def _store():
    """An empty in-process store (nothing measured: the reference walls decide)."""
    return StageDurationStore(path=None, persist=False)


@pytest.fixture(autouse=True)
def _clear():
    """Every test starts and ends without a decision."""
    fr.clear_fit_residency()
    yield
    fr.clear_fit_residency()


def test_unmeasured_machine_with_a_card_that_holds_the_chain_runs_every_stage_on_the_card():
    """No walls measured: the reference gives the host the slowdown, one card with room for the working set takes every stage."""
    facts = MachineFacts(cores=8, ram_free=8 * GB, gpus=(GpuFacts(0, 4 * GB, 6, "card"),))
    chain = plan_fit_chain(facts, 10_000, 5, store=_store())
    assert chain.resident and set(chain.machines.values()) == {"gpu0"}


def test_a_host_wall_measured_faster_moves_that_stage_to_the_host():
    """A machine with a weak card or a strong host: once the store holds a host wall below the card's for a stage, the plan puts that stage on the host and the chain is no longer resident."""
    store = _store()
    facts = MachineFacts(cores=16, ram_free=32 * GB, gpus=(GpuFacts(0, 4 * GB, 6, "card"),))
    for stage in CHAIN:
        store.record(store_name(stage.name), "gpu", 20.0, 100_000, 100)
        store.record(store_name(stage.name), "cpu", 5.0 if stage.name == "cascades" else 80.0, 100_000, 100)
    chain = plan_fit_chain(facts, 100_000, 100, store=store)
    assert chain.machines["cascades"] == "cpu"
    assert not chain.resident


def test_a_card_without_room_for_the_working_set_keeps_the_stage_on_the_host():
    """Free VRAM below the cushion plus the stage's need: no card mode, the host runs the stage."""
    facts = MachineFacts(cores=8, ram_free=8 * GB, gpus=(GpuFacts(0, 1 * GB + 100 * 2**20, 6, "tiny"),))
    chain = plan_fit_chain(facts, 10_000, 5, store=_store())
    assert set(chain.machines.values()) == {"cpu"}


def test_no_gpu_means_a_host_plan(monkeypatch):
    """Without a usable GPU the record says so and nothing is resident."""
    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_strict._cuda_usable", lambda: False)
    monkeypatch.setattr("mlframe.feature_selection.filters._gpu_policy.gpu_globally_disabled", lambda: False)
    monkeypatch.delenv("MLFRAME_FIT_RESIDENT", raising=False)
    record = fr.decide_fit_residency(10_000, 5)
    assert not record["resident"] and record["reason"] == "no usable GPU"


def test_switch_off_keeps_the_host_plan(monkeypatch):
    """``MLFRAME_FIT_RESIDENT=0`` records the host plan whatever the machine."""
    monkeypatch.setenv("MLFRAME_FIT_RESIDENT", "0")
    assert fr.decide_fit_residency(10_000, 5)["reason"] == "MLFRAME_FIT_RESIDENT=0"
    assert fr.current_stage_machine() is None


def test_default_placement_follows_the_planned_machine_of_the_stage(monkeypatch):
    """Inside a stage planned on a card an unnamed placement becomes device / device; inside one planned on the host, or outside any stage of a host plan, it stays; a named placement is never touched."""
    monkeypatch.setattr(fr, "_STATE", {"record": {"resident": False, "machines": {"early_a": "gpu0", "cascades": "cpu", "fe_step": "gpu0", "tail": "gpu0"}}})
    assert fr.default_placement(None) is None  # no open stage, not resident
    with _open_interval("stage:fe_step"):
        assert fr.default_placement(None) == {"data_in_residency": "device", "data_out_residency": "device"}
        named = {"data_in_residency": "host"}
        assert fr.default_placement(named) is named
    with _open_interval("stage:cascade_mid_a"):
        assert fr.default_placement(None) is None


def _open_interval(name):
    """The execution-log interval context manager of this build."""
    from mlframe.feature_selection.filters._fe_family_timing import fe_family_timer

    return fe_family_timer(name)


def test_chooser_records_the_residency_it_decided_under(monkeypatch):
    """The KTC note of a decision carries the input and output residency it was asked for."""
    import sys
    import types

    from mlframe.feature_selection.filters._ktc_fallback import ktc_device_chooser

    seen = {}

    class Spec:
        """Answers device and keeps the placement it was asked for."""

        def choose(self, **kw):
            """The device, recording the keywords."""
            seen.update(kw)
            return "device"

    owner = types.ModuleType("fake_owner_for_residency")
    owner.DEVICE_FALLBACK_ROWS = 10**9
    owner._SPEC = Spec()
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    monkeypatch.setattr("mlframe.feature_selection.filters._gpu_policy.gpu_globally_disabled", lambda: False)
    monkeypatch.setattr(fr, "_STATE", {"record": {"resident": True, "machines": {}}})
    notes = []
    monkeypatch.setattr("mlframe.feature_selection.filters._ktc_fallback._note_ktc", lambda *a, **_kwargs: notes.append(a))
    assert ktc_device_chooser(owner.__name__, "fake")(10_000)
    assert seen == {"n_samples": 10_000, "data_in_residency": "device", "data_out_residency": "device"}
    assert notes[-1] == ("fake", 10_000, True, "device", "device")


def test_realized_walls_go_back_to_the_store_under_the_planned_kind(monkeypatch):
    """The head intervals of a fit's stages are folded into the store as card walls for the stages planned on a card."""
    from mlframe.feature_selection.filters._fe_plan import _durations

    store = _store()
    monkeypatch.setattr(_durations, "_STORE", store)
    monkeypatch.setattr(fr, "_STATE", {"record": {"resident": True, "machines": {c.name: "gpu0" for c in CHAIN}}})
    events = [{"name": "stage:fe_step", "wall_s": 12.0, "thread_name": "MainThread"}, {"name": "stage:assign_support_tail", "wall_s": 6.0, "thread_name": "MainThread"}, {"name": "stage:fe_step", "wall_s": 3.0, "thread_name": "Worker"}]
    fr.record_realized(events, 10_000, 5)
    assert store.estimate(store_name("fe_step"), "gpu", 10_000, 5) == pytest.approx(12.0)
    assert store.estimate(store_name("tail"), "gpu", 10_000, 5) == pytest.approx(6.0)
    assert store.estimate(store_name("fe_step"), "cpu", 10_000, 5) is None
