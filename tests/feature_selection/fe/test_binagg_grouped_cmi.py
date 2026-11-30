"""The grouped CMI of the binned-aggregate gate equals the per-candidate one."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _binned_numeric_agg_redundancy as B
from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_from_binned, _cmi_gpu_enabled, _renumber_joint


class _Cands:
    """The candidate-code store of the gate: names and their binned columns."""

    def __init__(self, cols):
        """Hold ``name -> codes``."""
        self._cols = cols
        self.names = list(cols)

    def codes(self, nm, _nbins):
        """The binned column of ``nm``."""
        return self._cols[nm]


def test_grouped_cmi_equals_the_per_candidate_cmi():
    """Four statistics of one (group, aggregate) pair and one of another: the grouped values equal ``_cmi_from_binned`` candidate by candidate (the singleton is left to the loop)."""
    n = 6000
    if not _cmi_gpu_enabled(n=n, p=4, min_p=2):
        pytest.skip("the device CMI is off on this host")
    rng = np.random.default_rng(0)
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
    assert set(got) == {f"c{k}" for k in range(4)}
    z = _renumber_joint(g, a)[0]
    for nm, v in got.items():
        assert v == pytest.approx(float(_cmi_from_binned(cols[nm], y, z)), abs=1e-9)
