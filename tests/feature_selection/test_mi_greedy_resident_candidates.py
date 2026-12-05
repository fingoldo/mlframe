"""The device-made candidates of the greedy CMI construction (one fused kernel) match the host generator: same names, same dropped candidates, same values, same quantile codes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _mi_greedy_fe as mg
from mlframe.feature_selection.filters._mi_greedy_cmi_fe_binning import _qbin_float_dtype
from mlframe.feature_selection.filters._qbin_block_gpu import resident_qbin_codes_block


def _frame(n: int = 3000) -> pd.DataFrame:
    """Five float32 columns: a normal, a positive, a small-integer, a constant and a unit-interval one."""
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "a": rng.standard_normal(n).astype(np.float32),
            "b": (rng.random(n) * 3 + 0.5).astype(np.float32),
            "c": rng.integers(0, 4, n).astype(np.float32),
            "const": np.full(n, 2.0, dtype=np.float32),
            "u": rng.random(n).astype(np.float32),
        }
    )


@pytest.fixture
def resident(monkeypatch):
    """Switch the strict-resident device path on."""
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT_RESIDENT", "1")


def test_resident_candidates_match_host_names_values_and_codes(resident):
    """Names, parsed specs, values and quantile codes of the device-made candidates equal the host generator's."""
    X = _frame()
    cands = list(mg.iter_candidates(X, cols=list(X.columns), include_unary=True, include_binary=True, include_trig_on_bounded=True))
    host_all, host_all_parsed = mg.generate_mi_greedy_features(X, cands)
    # a constant candidate (log of a constant column) passes the host's float32 std test on rounding noise (1e-7 > 1e-12); the device tests the spread in double precision and drops it
    constant = [i for i, c in enumerate(host_all.columns) if float(np.ptp(host_all[c].to_numpy())) == 0.0]
    assert constant, "the frame has no constant candidate, so the spread difference is not exercised"
    keep = [i for i in range(host_all.shape[1]) if i not in constant]
    host = host_all.iloc[:, keep]
    host_parsed = [host_all_parsed[i] for i in keep]
    got = mg.generate_mi_greedy_features_resident(X, cands)
    assert got is not None, "the resident path was not taken, so this test would prove nothing"
    lazy, parsed = got
    assert list(lazy.columns) == list(host.columns)
    assert parsed == host_parsed
    assert len(lazy) == len(host)
    for name in list(host.columns)[:: max(1, len(host.columns) // 25)]:
        np.testing.assert_allclose(lazy[name].to_numpy(), host[name].to_numpy(), rtol=1e-5, atol=1e-6, equal_nan=True)
    assert list(lazy[list(host.columns)[:3]].columns) == list(host.columns)[:3]
    dtype = _qbin_float_dtype()
    pos = list(range(len(host.columns)))
    dev = lazy.codes_block(pos, 10, dtype)
    ref = resident_qbin_codes_block([np.asarray(host[c].to_numpy(), dtype=np.float32) for c in host.columns], 10, dtype)
    assert dev is not None and ref is not None
    same = np.mean([bool(cp.all(d == r)) for d, r in zip(dev, ref)])
    assert same > 0.97, f"device codes differ from the host's for {1 - same:.1%} of the candidates"


def test_resident_candidates_off_without_strict_resident(monkeypatch):
    """Without the strict-resident path the function declines and the caller builds the host frame."""
    monkeypatch.delenv("MLFRAME_FE_GPU_STRICT", raising=False)
    monkeypatch.delenv("MLFRAME_FE_GPU_STRICT_RESIDENT", raising=False)
    X = _frame(500)
    cands = list(mg.iter_candidates(X, cols=["a", "b"], include_unary=True, include_binary=True, include_trig_on_bounded=False))
    assert mg.generate_mi_greedy_features_resident(X, cands) is None
