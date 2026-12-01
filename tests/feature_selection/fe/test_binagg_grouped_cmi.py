"""The grouped CMI of the binned-aggregate gate equals the per-candidate one."""

import importlib.util

import numpy as np
import pytest

from mlframe.feature_selection.filters import _binned_numeric_agg_redundancy as B
from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_from_binned, _renumber_joint


class _Cands:
    """The candidate-code store of the gate: names and their binned columns."""

    def __init__(self, cols):
        """Hold ``name -> codes``."""
        self._cols = cols
        self.names = list(cols)

    def codes(self, nm, _nbins):
        """The binned column of ``nm``."""
        return self._cols[nm]


@pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="the device CMI needs cupy")
def test_grouped_cmi_equals_the_per_candidate_cmi(monkeypatch):
    """Four statistics of one (group, aggregate) pair and one of another: the values of all groups equal ``_cmi_from_binned`` candidate by candidate."""
    monkeypatch.setenv("MLFRAME_CMI_GPU", "1")
    rng = np.random.default_rng(0)
    n = 6000
    g = rng.integers(0, 6, n).astype(np.int64)
    a = rng.integers(0, 6, n).astype(np.int64)
    y = ((g + rng.integers(0, 3, n)) % 4).astype(np.int64)
    cols = {f"c{k}": ((g * (k + 1) + rng.integers(0, 3, n)) % 8).astype(np.int64) for k in range(4)}
    cols["solo"] = rng.integers(0, 8, n).astype(np.int64)
    raw = {nm: {"group_col": "g", "agg_col": "a"} for nm in cols}
    raw["solo"] = {"group_col": "a", "agg_col": "a"}
    X = type("F", (), {"columns": ["g", "a"]})()
    bins = {"g": g, "a": a}
    got = B._group_cmis(_Cands(cols), raw, X, lambda c: bins[c], 8, y)
    assert set(got) == set(cols)
    z_pair = _renumber_joint(g, a)[0]
    z_solo = _renumber_joint(a)[0]
    for nm, v in got.items():
        z = z_solo if nm == "solo" else z_pair
        assert v == pytest.approx(float(_cmi_from_binned(cols[nm], y, z)), abs=1e-9)
