"""``score_features_by_tc_uplift`` gives the host loop's values when the candidates are scored on the device, with and without a support."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_total_correlation_fe as T

pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")


def _data(n=20000, seed=0):
    """Raw columns, engineered columns named after them and a binary target driven by two raw columns."""
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({f"x{j}": rng.standard_normal(n).astype(np.float32) for j in range(6)})
    y = ((raw["x0"] ** 2 + raw["x1"] + 0.3 * rng.standard_normal(n)) > 1).astype(np.int64).to_numpy()
    eng = pd.DataFrame({f"x{j % 6}__He{2 + j % 2}": (raw[f"x{j % 6}"] ** (2 + j % 2) + 0.1 * rng.standard_normal(n)).astype(np.float32) for j in range(24)})
    return raw, eng, y


@pytest.mark.parametrize("with_support", [False, True])
def test_device_equals_host(with_support, monkeypatch):
    """Every candidate's I(c; y | S) from the device equals the host loop's."""
    raw, eng, y = _data()
    support = raw[["x2", "x3"]] if with_support else None
    monkeypatch.setenv("MLFRAME_DCD_MEMBER_RELEVANCE_DEVICE", "1")
    monkeypatch.setenv("MLFRAME_TC_SCORE_DEVICE", "1")
    dev = T.score_features_by_tc_uplift(raw, eng, y, current_support=support).set_index("engineered_col")
    monkeypatch.setenv("MLFRAME_TC_SCORE_DEVICE", "0")
    host = T.score_features_by_tc_uplift(raw, eng, y, current_support=support).set_index("engineered_col")
    assert np.allclose(dev.loc[host.index, "engineered_mi"].to_numpy(), host["engineered_mi"].to_numpy(), rtol=1e-9, atol=1e-11)
