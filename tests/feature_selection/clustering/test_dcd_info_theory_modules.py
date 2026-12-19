"""The DCD pair metrics read their info-theory kernels off modules imported once, not through a ``from ... import`` statement per pair, and still call a patched kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import info_theory
from mlframe.feature_selection.filters._dynamic_cluster_discovery import DCDState
from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_metrics as dm


def _state() -> DCDState:
    """A state over two related 4-level columns."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 400).astype(np.int32)
    b = ((a + (rng.random(400) < 0.3)) % 4).astype(np.int32)
    st = DCDState()
    st.factors_data = np.column_stack([a, b])
    st.factors_nbins = np.array([4, 4], dtype=np.int64)
    return st


def test_modules_are_imported_once() -> None:
    """The getter hands back the same two module objects on every call: the import runs on the first one only."""
    first = dm._info_theory_modules()
    second = dm._info_theory_modules()
    assert first[0] is info_theory and first[0] is second[0] and first[1] is second[1]


def test_a_patched_kernel_is_still_the_one_called(monkeypatch: pytest.MonkeyPatch) -> None:
    """``pair_vi`` reads ``mi`` off the module on each call, so a patched module attribute is the one it calls."""
    st = _state()
    want = dm.pair_vi(st, 0, 1)
    calls = []
    real = info_theory.mi

    def spy(*a: object, **k: object) -> float:
        """Count the call and run the real kernel."""
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(info_theory, "mi", spy)
    assert dm.pair_vi(st, 0, 1) == pytest.approx(want)
    assert calls
