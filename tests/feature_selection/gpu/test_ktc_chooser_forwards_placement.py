"""``ktc_device_chooser`` hands the caller's data placement to ``TunerSpec.choose`` so the scenario entry of that placement answers."""

from __future__ import annotations

import sys
import types

import pytest

from mlframe.feature_selection.filters._ktc_fallback import ktc_device_chooser


class _Spec:
    """Records the keys of the last ``choose`` and answers by the input placement."""

    def __init__(self) -> None:
        """No call seen yet."""
        self.seen: dict = {}

    def choose(self, **dims) -> str:
        """Device only for device-resident input."""
        self.seen = dict(dims)
        return "device" if dims.get("data_in_residency") == "device" else "host"


@pytest.fixture()
def owner(monkeypatch):
    """A throwaway owner module with a recording spec and a floor."""
    mod = types.ModuleType("_ktc_chooser_owner")
    mod._SPEC = _Spec()
    mod.DEVICE_FALLBACK_ROWS = 10
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mod


def test_rows_chooser_forwards_placement(owner):
    """The row-count chooser passes the placement keys through and, without them, asks for the host/host entry."""
    choose = ktc_device_chooser(owner.__name__, "t")
    assert choose(1000) is False and owner._SPEC.seen == {"n_samples": 1000}
    assert choose(1000, data_in_residency="device", data_out_residency="host") is True
    assert owner._SPEC.seen == {"n_samples": 1000, "data_in_residency": "device", "data_out_residency": "host"}


def test_pairs_chooser_forwards_placement(owner):
    """The pair chooser multiplies rows by pairs and passes the placement keys through."""
    choose = ktc_device_chooser(owner.__name__, "t", pairs=True)
    assert choose(100, 50) is False and owner._SPEC.seen == {"n_samples": 5000}
    assert choose(100, 50, data_in_residency="device") is True
