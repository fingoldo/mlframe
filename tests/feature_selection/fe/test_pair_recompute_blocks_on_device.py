"""Without the shared candidate buffer the pair candidates are materialised and binned in blocks on the device, and the search selects what the host blocks select."""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import feature_engineering as fe_mod
from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_score_recompute as recompute
from mlframe.feature_selection.filters.mrmr import MRMR

pytestmark = pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="the device blocks need cupy")


def _frame(n: int = 40000, seed: int = 0) -> tuple:
    """y = a**2/b + log(c)*sin(d) over positive columns plus two noise columns."""
    rng = np.random.default_rng(seed)
    cols = {name: rng.uniform(0.3, 2.0, n) for name in "abcdef"}
    y = cols["a"] ** 2 / cols["b"] + np.log(cols["c"]) * np.sin(cols["d"]) + 0.05 * rng.standard_normal(n)
    return pd.DataFrame(cols), y


def _fit_without_buffer(monkeypatch, device: bool) -> tuple:
    """Selected names of a small FE fit with the shared buffer refused, and how many blocks the device binned."""
    df, y = _frame()
    monkeypatch.setattr(fe_mod, "_can_hoist_shared_buffer", lambda buf, **k: (False, buf, 1 << 20))
    monkeypatch.setenv("MLFRAME_FE_GPU_MATERIALISE", "1" if device else "0")
    monkeypatch.setenv("MLFRAME_FE_GPU_BINNING", "1")  # the GPU binning gate of the pair search (default: the tuning entry decides)
    real = recompute._bin_block_on_device
    done = {"blocks": 0}

    def counting(*args, **kwargs):
        """The real device block, counting the ones that succeeded."""
        ok = real(*args, **kwargs)
        done["blocks"] += int(bool(ok))
        return ok

    monkeypatch.setattr(recompute, "_bin_block_on_device", counting)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MRMR(verbose=0, random_seed=0, n_jobs=1, fe_max_steps=1, redundancy_policy="drop", fit_cache_max=0).fit(df, y)  # no fit cache: the second fit must run
    return sorted(map(str, m.get_feature_names_out())), done["blocks"]


def test_device_blocks_select_what_host_blocks_select(monkeypatch):
    """Same selection with the blocks on the device and on the host; the device run really used device blocks and the host run none."""
    host_names, host_blocks = _fit_without_buffer(monkeypatch, device=False)
    device_names, device_blocks = _fit_without_buffer(monkeypatch, device=True)
    assert host_blocks == 0
    assert device_blocks > 0
    assert device_names == host_names
