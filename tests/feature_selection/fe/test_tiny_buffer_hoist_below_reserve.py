"""A buffer of a few MiB is hoisted even when free RAM sits just under the reserve (the relative budget is 0 there); the ratio-0 disable knob still declines it."""

from mlframe.feature_selection.filters import _feature_engineering_mem_budget as mb
from mlframe.feature_selection.filters import feature_engineering as fe_mod


def test_tiny_buffer_hoisted_below_reserve(monkeypatch):
    """2.9 GiB free under a 3 GiB reserve: a 5 MB buffer is accepted, a 2 GiB one is not."""
    monkeypatch.setattr(mb, "_available_ram_bytes_cached", lambda: int(2.9 * 2**30))
    for mod in (mb, fe_mod):
        monkeypatch.setattr(mod, "_FE_MIN_FREE_RAM_GB", 3.0, raising=False)
    monkeypatch.delenv("MLFRAME_FE_MIN_FREE_RAM_GB", raising=False)
    assert mb._decide_hoist_shared_buffer(5_280_000)[0]
    assert mb._decide_hoist_shared_buffer(48_000_000)[0]  # the pair-candidate buffer of a 10000-row fit: about 150 MB at peak, 5 percent of the free RAM
    assert not mb._decide_hoist_shared_buffer(2 * 2**30)[0]


def test_disable_knob_still_declines_a_tiny_buffer(monkeypatch):
    """A budget ratio of 0 is the explicit no-hoist signal, whatever the buffer size."""
    monkeypatch.setattr(mb, "_available_ram_bytes_cached", lambda: 16 * 2**30)
    for mod in (mb, fe_mod):  # the live value is read from the package facade when it re-exports it
        monkeypatch.setattr(mod, "_FE_BUFFER_RAM_BUDGET_RATIO", 0.0, raising=False)
    assert not mb._decide_hoist_shared_buffer(5_280_000)[0]
