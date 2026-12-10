"""The two silent fallbacks of the grouped binned-aggregate path warn when they fall back: a failed read of the grouped CMI (its code bounds) and a failed batched marginal MI."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from mlframe.feature_selection.filters import _binned_numeric_agg_redundancy as redundancy
from mlframe.feature_selection.filters import _grouped_agg_fe as grouped
from mlframe.utils.log_throttle import reset_throttle_counts


@pytest.fixture(autouse=True)
def _fresh_throttle() -> None:
    """Every test starts with the throttle counters of the warnings empty."""
    reset_throttle_counts()


class _Cands:
    """The candidate-code store of the gate: names and their binned columns."""

    def __init__(self, cols: dict) -> None:
        """Hold ``name -> codes``."""
        self._cols = cols
        self.names = list(cols)

    def codes(self, nm: str, _nbins: int) -> np.ndarray:
        """The binned column of ``nm``."""
        return self._cols[nm]


def _grouped_case() -> tuple:
    """Two candidates of one (group, aggregate) pair with their raw recipes, a frame stub and the source bins."""
    rng = np.random.default_rng(0)
    n = 4000
    g = rng.integers(0, 5, n).astype(np.int64)
    a = rng.integers(0, 4, n).astype(np.int64)
    y = ((g + rng.integers(0, 2, n)) % 3).astype(np.int64)
    cols = {f"c{k}": ((g * (k + 1) + rng.integers(0, 3, n)) % 6).astype(np.int64) for k in range(2)}
    raw = {nm: {"group_col": "g", "agg_col": "a"} for nm in cols}
    X = type("F", (), {"columns": ["g", "a"]})()
    bins = {"g": g, "a": a}
    return _Cands(cols), raw, X, (lambda c: bins[c]), y


def test_a_failed_level_count_read_returns_empty_and_warns(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A read of the code bounds that raises gives no grouped values and a warning that names the error, so the candidates are scored one by one."""
    cp = pytest.importorskip("cupy")
    import mlframe.feature_selection.filters._mi_greedy_cmi_fe as greedy

    def boom(*_args: object, **_kwargs: object) -> None:
        """The device read fails."""
        raise RuntimeError("device read failed")

    monkeypatch.setattr(greedy, "_cmi_gpu_enabled", lambda **_kwargs: True)
    monkeypatch.setattr(cp, "asnumpy", boom)
    cands, raw, X, src_bins, y = _grouped_case()
    with caplog.at_level(logging.WARNING, logger=redundancy.logger.name):
        assert redundancy._group_cmis(cands, raw, X, src_bins, 6, y) == {}
    assert any("grouped binned-aggregate CMI failed" in r.getMessage() and "device read failed" in r.getMessage() for r in caplog.records)


def test_grouped_cmi_of_host_codes_stays_silent(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Host codes give a finite value for every candidate and no warning."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._cuda_probe import cuda_ok

    if not cuda_ok(cp):
        pytest.skip("no usable CUDA device")
    import mlframe.feature_selection.filters._mi_greedy_cmi_fe as greedy

    monkeypatch.setattr(greedy, "_cmi_gpu_enabled", lambda **_kwargs: True)
    cands, raw, X, src_bins, y = _grouped_case()
    with caplog.at_level(logging.WARNING, logger=redundancy.logger.name):
        got = redundancy._group_cmis(cands, raw, X, src_bins, 6, y)
    assert set(got) == set(cands.names) and all(np.isfinite(v) for v in got.values())
    assert not caplog.records


def test_a_failed_batched_marginal_mi_returns_none_and_warns(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A batched marginal MI that raises gives None and a warning, so the caller scores the columns one by one."""
    import mlframe.feature_selection.filters._fe_batched_mi as batched
    import mlframe.feature_selection.filters._mi_greedy_cmi_fe_steps as steps

    def boom(*_args: object, **_kwargs: object) -> None:
        """The batched CMI kernel raises."""
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(steps, "_cmi_candidates_on_device", lambda **_kwargs: True)
    monkeypatch.setattr(batched, "batched_cmi_gpu", boom)
    binned = [np.arange(8) % 3, np.arange(8) % 2]
    with caplog.at_level(logging.WARNING, logger=grouped.logger.name):
        assert grouped._marginal_mis_batched(["a", "b"], binned, np.arange(8) % 2) is None
    assert any("batched marginal MI unavailable" in r.getMessage() and "kernel failed" in r.getMessage() for r in caplog.records)
