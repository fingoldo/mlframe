"""The three-gate support joint folded on the device (several columns packed per sort) partitions the rows exactly as the host first-seen fold, and the gate's CMI scores agree."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _mi_greedy_cmi_fe_steps as S
from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as T
from mlframe.feature_selection.filters._mi_greedy_cmi_joint import _renumber_joint


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _support(n: int, k: int, seed: int) -> np.ndarray:
    """Correlated 10-level support codes with a block of duplicated rows, so the joint stays below ``n`` classes."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 4, (n, 1))
    m = np.clip(base + rng.integers(-1, 2, (n, k)), 0, 9).astype(np.int64)
    m[: n // 20] = m[n // 20 : n // 10]
    return m


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two dense labelings put the same rows together."""
    pairs = np.unique(np.stack([a, b]), axis=1)
    return pairs.shape[1] == int(a.max()) + 1 == int(b.max()) + 1


@pytest.mark.skipif(not _device_ok(), reason="no CUDA device")
@pytest.mark.parametrize("k", [2, 13, 40])
def test_device_support_joint_has_the_host_partition(monkeypatch, k):
    """Across group boundaries of the packed fold (12 columns per sort at 10 levels) the partition equals the host fold's."""
    monkeypatch.setattr(S, "_cmi_gpu_enabled", lambda **kw: True)
    m = _support(20_000, k, k)
    host, _ = _renumber_joint(*[np.ascontiguousarray(m[:, j]) for j in range(k)])
    dev = T._support_joint(m, 50)
    assert dev.dtype == np.int64 and int(dev.min()) == 0
    assert _same_partition(host, dev)


@pytest.mark.skipif(not _device_ok(), reason="no CUDA device")
def test_gate_scores_match_the_host_joint(monkeypatch):
    """``_cmi_gate_scores`` with the device joint equals the scores with the host joint (the CMI reads only the partition)."""
    rng = np.random.default_rng(3)
    n = 6000
    sup = pd.DataFrame(rng.standard_normal((n, 6)).astype(np.float32), columns=[f"s{i}" for i in range(6)])
    eng = pd.DataFrame(rng.standard_normal((n, 8)).astype(np.float32), columns=[f"e{i}" for i in range(8)])
    y = (sup["s0"] + eng["e0"] > 0).astype(np.int64).to_numpy()
    monkeypatch.setattr(S, "_cmi_gpu_enabled", lambda **kw: True)
    dev_scores = T._cmi_gate_scores(eng, y, sup)
    monkeypatch.setattr(T, "_support_joint", lambda m, c: _renumber_joint(*[np.ascontiguousarray(m[:, j]) for j in range(m.shape[1])])[0])
    host_scores = T._cmi_gate_scores(eng, y, sup)
    assert dev_scores.keys() == host_scores.keys()
    np.testing.assert_allclose([dev_scores[c] for c in eng.columns], [host_scores[c] for c in eng.columns], rtol=1e-9, atol=1e-12)
