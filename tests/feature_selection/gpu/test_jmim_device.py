"""JMIM scores on the device equal the host njit loop (plug-in I((x, z); y), clipped at 0, minimum over the references)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_jmim_fe as M


def test_device_equals_host(monkeypatch):
    """Signal, interaction, constant and noise candidates against a raw reference set."""
    rng = np.random.default_rng(0)
    n = 20000
    raw = pd.DataFrame({f"x{i}": rng.standard_normal(n) for i in range(6)})
    eng = pd.DataFrame({
        "x0__sq": raw["x0"] ** 2,
        "x1__mix": raw["x0"] * raw["x1"],
        "x2__const": np.full(n, 1.5),
        "x3__noise": rng.standard_normal(n),
        "x4__abs": np.abs(raw["x4"]),
    })
    y = ((raw["x0"] ** 2 + raw["x0"] * raw["x1"] + 0.5 * rng.standard_normal(n)) > 1.0).astype(int).to_numpy()
    monkeypatch.setenv("MLFRAME_JMIM_DEVICE", "0")
    want = M.score_features_by_jmim(raw, eng, y)
    monkeypatch.setenv("MLFRAME_JMIM_DEVICE", "1")
    called = []
    real = M._jmim_scores_device
    monkeypatch.setattr(M, "_jmim_scores_device", lambda *a, **k: (lambda r: called.append(r is not None) or r)(real(*a, **k)))
    got = M.score_features_by_jmim(raw, eng, y)
    assert called == [True]
    assert list(got["engineered_col"]) == list(want["engineered_col"])
    np.testing.assert_allclose(got["engineered_mi"].to_numpy(), want["engineered_mi"].to_numpy(), rtol=1e-9, atol=1e-12)
    assert (want["engineered_mi"] > 0).sum() >= 2


def test_small_work_stays_on_the_host(monkeypatch):
    """Below the measured crossover the choice (here the pre-sweep fallback, the cache being out of the picture) is the host loop; above it the device."""
    from mlframe.feature_selection.filters import _jmim_ktc as K

    monkeypatch.delenv("MLFRAME_JMIM_DEVICE", raising=False)
    monkeypatch.setattr(K, "_SPEC", None)
    assert K.use_device_jmim(500, 3) is False
    assert K.use_device_jmim(30_000, 210) is True


def test_the_override_forces_either_side(monkeypatch):
    """``MLFRAME_JMIM_DEVICE=0|1`` forces the host or the device whatever the cache says."""
    from mlframe.feature_selection.filters import _jmim_ktc as K

    monkeypatch.setenv("MLFRAME_JMIM_DEVICE", "1")
    assert K.use_device_jmim(10, 1) is True
    monkeypatch.setenv("MLFRAME_JMIM_DEVICE", "0")
    assert K.use_device_jmim(10**6, 500) is False


def test_the_sweep_picks_the_host_for_few_candidates_and_the_device_for_many(monkeypatch):
    """A reduced sweep grid on this host: a handful of candidates stays on the host, a few hundred go to the device, and the device scores agree with the host's."""
    from mlframe.feature_selection.filters import _jmim_ktc as K

    monkeypatch.setattr(K, "_SWEEP_ROWS", [2000, 30_000])
    monkeypatch.setattr(K, "_SWEEP_CANDIDATES", [3, 210])
    regions = {(r["n_samples_max"], r["n_candidates_max"]): r["backend_choice"] for r in K._run_sweep() if r.get("n_samples_max") is not None and r.get("n_candidates_max") is not None}
    assert regions[(2000, 3)] == "host"
    assert regions[(30_000, 210)] == "device"
