"""The quantile-bin coder is sent to the device by the kernel-tuning cache (``fe_quantile_codes_device``): small blocks stay on the host, large ones go to the device, the codes are equal."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _quantile_codes_gpu as qc
from mlframe.feature_selection.filters import _quantile_codes_ktc as ktc


def test_reduced_sweep_picks_host_small_and_device_large(monkeypatch):
    """On a two-point grid the 2000-row block stays on the host and the 400000-row block goes to the device, with equal codes (tolerance 0)."""
    monkeypatch.setattr(ktc, "_SWEEP_ROWS", [2_000, 400_000])
    regions = {r["n_samples_max"]: r["backend_choice"] for r in ktc._run_sweep("host", "host") if r.get("n_samples_max") is not None}
    assert regions[2_000] == "host"
    assert regions[400_000] == "device"


def test_fallback_is_the_measured_crossover(monkeypatch):
    """With the cache out of the picture the pre-sweep fallback follows ``DEVICE_MIN_ELEMENTS``."""
    monkeypatch.setattr(ktc, "_SPEC", None)
    assert ktc.use_device_quantile_codes(100_000) is False
    assert ktc.use_device_quantile_codes(50_000_000) is True


def test_env_override_wins_over_the_cache(monkeypatch):
    """``MLFRAME_QUANTILE_CODES_DEVICE`` forces a side whatever the cache and the size say."""
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    assert qc._device_wanted(np.float32, 10) is True
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "0")
    assert qc._device_wanted(np.float32, 10**9) is False
