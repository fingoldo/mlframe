"""The two silent fallbacks of the grouped binned-aggregate path warn when they fall back: a failed level-count read and a failed batched marginal MI."""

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


class _ExplodingCodes:
    """A code matrix whose minimum cannot be read, so the width probe has to fail."""

    def min(self) -> int:
        """The read of the smallest code fails."""
        raise RuntimeError("device read failed")

    def max(self) -> int:
        """The read of the largest code fails."""
        raise RuntimeError("device read failed")


def test_a_failed_level_count_read_returns_none_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    """A level-count read that raises gives None and a warning that names the error."""
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    with caplog.at_level(logging.WARNING, logger=redundancy.logger.name):
        widths = redundancy._known_widths(_ExplodingCodes(), y, None, 3)
    assert widths is None
    assert any("level counts of the candidate codes could not be read" in r.getMessage() and "device read failed" in r.getMessage() for r in caplog.records)


def test_known_widths_still_reads_the_widths_of_host_codes(caplog: pytest.LogCaptureFixture) -> None:
    """Host codes keep their widths and the read stays silent."""
    mat = np.array([[0, 2], [1, 3], [2, 1]], dtype=np.int64)
    y = np.array([0, 1, 1], dtype=np.int64)
    with caplog.at_level(logging.WARNING, logger=redundancy.logger.name):
        assert redundancy._known_widths(mat, y, None, 4) == (4, 2, 4)
    assert not caplog.records


def test_a_failed_batched_marginal_mi_returns_none_and_warns(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A batched marginal MI that raises gives None and a warning, so the caller scores the columns one by one."""
    import mlframe.feature_selection.filters._fe_batched_mi as batched
    import mlframe.feature_selection.filters._mi_greedy_cmi_fe as greedy

    def boom(*_args: object, **_kwargs: object) -> None:
        """The batched CMI kernel raises."""
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(greedy, "_cmi_gpu_enabled", lambda **_kwargs: True)
    monkeypatch.setattr(batched, "batched_cmi_gpu", boom)
    binned = [np.arange(8) % 3, np.arange(8) % 2]
    with caplog.at_level(logging.WARNING, logger=grouped.logger.name):
        assert grouped._marginal_mis_batched(["a", "b"], binned, np.arange(8) % 2) is None
    assert any("batched marginal MI failed" in r.getMessage() and "kernel failed" in r.getMessage() for r in caplog.records)
