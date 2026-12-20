"""A device route that raises inside a kernel-tuning entry falls back to the host answer and says so at warning level."""

from __future__ import annotations

import logging

import numpy as np

from mlframe.feature_selection.filters._ktc_entry import column_entry


class _FakeSpec:
    """A tuning-cache spec that always picks the device."""

    def choose(self, **dims):
        """The device, whatever the dims."""
        return "device"


def test_device_failure_falls_back_to_host_and_warns(monkeypatch, caplog):
    """The host kernel answers and one WARNING names the kernel and the exception, where it used to be a debug line."""
    import pyutilz.performance.kernel_tuning.registry as reg

    monkeypatch.setattr(reg, "kernel_tuner", lambda **kw: _FakeSpec())

    def boom(arr, *a):
        """A device twin that fails."""
        raise RuntimeError("device exploded")

    _spec, auto = column_entry("tests.fake", "fake_ktc_visible", lambda arr, *a: np.asarray(arr) * 2.0, boom, lambda dims: (np.zeros(3),), [10, 100])
    with caplog.at_level(logging.WARNING):
        out = auto(np.arange(4.0))
    assert np.array_equal(out, np.arange(4.0) * 2.0)
    assert any("fake_ktc_visible" in r.getMessage() and "device exploded" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
