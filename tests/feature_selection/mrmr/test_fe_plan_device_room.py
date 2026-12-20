"""The device caches report the bytes they hold beside their release (``held``), and ``device_reclaimable_bytes`` adds them to the idle blocks of our pools: the room the stage planner
does not count, which its log reports. Counting it as room was rejected (see ``_fe_plan._machines.VRAM_CUSHION_BYTES``)."""

from mlframe.feature_selection.filters import _fe_gpu_vram as V
from mlframe.feature_selection.filters._fe_plan import _machines as M

MB = 1 << 20


def test_reclaimable_bytes_add_the_caches_to_the_idle_pool_blocks(monkeypatch):
    """Every registered cache's held bytes add to the pools' idle blocks; a cache that cannot answer counts as holding nothing."""

    def broken():
        """A cache whose figure cannot be read."""
        raise RuntimeError("unreadable")

    monkeypatch.setattr(V, "_PRESSURE_HELD", {"a": lambda: 300 * MB, "b": lambda: 200 * MB, "c": broken})
    monkeypatch.setattr(V, "_own_pool_free_bytes", lambda: 50 * MB)
    assert V.device_reclaimable_bytes() == 550 * MB


def test_the_frame_store_and_the_resident_operands_report_what_they_hold():
    """Both device caches register what they hold beside their release (registering again replaces the entry)."""
    from mlframe.feature_selection.filters import _fe_frame_device_store as store
    from mlframe.feature_selection.filters import _fe_resident_operands as ops

    store._register_pressure_release()
    ops._register_pressure_release()

    assert {"frame_store", "resident_operands"} <= set(V._PRESSURE_HELD)
    assert all(int(V._PRESSURE_HELD[n]()) >= 0 for n in ("frame_store", "resident_operands"))


def test_the_planner_keeps_its_gigabyte_cushion():
    """The measured choice: a gigabyte, so a card mid-fit at 100000 x 10000 plans its stages on the host (the shared pool) rather than in private card slots."""
    assert M.VRAM_CUSHION_BYTES == 1 << 30
