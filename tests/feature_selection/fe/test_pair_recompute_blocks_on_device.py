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


def test_device_block_codes_equal_host_block_codes():
    """The codes of one block of candidates, queued by the device block and by the host block (numpy operators, ``_bin_held_block``), are the same arrays: a device block must never queue the unfilled host buffer."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_materialise import _njit_binary_op_codes
    from mlframe.feature_selection.filters.discretization import discretize_array
    from mlframe.feature_selection.filters.feature_engineering import create_binary_transformations

    rng = np.random.default_rng(3)
    n = 30000
    operands = rng.standard_normal((n, 6)).astype(np.float32)
    operands[:, 4] = np.abs(operands[:, 4]) + 0.1
    binary = create_binary_transformations("minimal")
    op_codes = _njit_binary_op_codes(binary)
    assert op_codes is not None
    names = list(binary)
    specs, meta = [], []
    for k, (a, b) in enumerate([(0, 1), (2, 4), (3, 5)]):
        for opn, name in enumerate(names):
            specs.append((a, b, int(op_codes[opn])))
            meta.append((((a, "identity"), (b, "identity")), name, False, k * len(names) + opn))
    nbins = 10
    dev_state = SimpleNamespace(_local_times={})
    dev_pending: list = []
    assert recompute._bin_block_on_device(specs, meta, dev_pending, dev_state, False, None, operands, nbins, np.int32)

    blk = np.empty((len(specs), n), dtype=np.float32)
    with np.errstate(all="ignore"):
        recompute._fill_block_on_host(blk, meta, specs, operands, binary)
    host_state = SimpleNamespace(_local_times={})
    host_pending: list = []
    recompute._bin_held_block(blk, meta, host_pending, host_state, False, None, nbins, np.int32, "quantile", discretize_array)

    assert len(dev_pending) == len(host_pending) == len(specs)
    # the host copy of a device block is filled when a reader needs it (the MI gate reads the resident codes and fills nothing); a family gate or a host reader goes through these two:
    gate_codes = {cfg: np.asarray(col) for cfg, col in dev_state.var_pairs_codes.items()}
    recompute._fill_deferred_codes(dev_pending)
    for (cfg_d, *_rest_d, codes_d), (cfg_h, *_rest_h, codes_h) in zip(dev_pending, host_pending):
        assert cfg_d == cfg_h
        np.testing.assert_array_equal(np.asarray(codes_d).astype(np.int64), np.asarray(codes_h).astype(np.int64), err_msg=str(cfg_d))
        np.testing.assert_array_equal(gate_codes[cfg_d].ravel().astype(np.int64), np.asarray(codes_h).astype(np.int64), err_msg=f"family gate codes of {cfg_d}")
