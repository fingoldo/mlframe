"""The device pair state of the binned-agg linear-usability check equals the host form: the same per-fold tables, cell sums, observed gains and kept candidates."""

import numpy as np
import polars as pl
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _binned_agg_linear_usability as B
from mlframe.feature_selection.filters._binned_agg_linear_usability_pair_gpu import observed_gains_dev
from mlframe.feature_selection.filters._cuda_probe import cuda_ok

pytestmark = pytest.mark.skipif(not cuda_ok(cp), reason="no usable CUDA device")


def _case(n=6000, seed=0):
    """A grouped frame whose cell spread of ``a`` predicts ``y``, with the spread, a random per-cell column and a constant as candidates."""
    r = np.random.default_rng(seed)
    g = r.integers(0, 12, n)
    sig = (g % 4).astype(float)
    a = r.normal(0.0, 1.0 + sig, n)
    a[r.random(n) < 0.02] = np.nan
    y = (sig + r.normal(0, 0.5, n) > 1.5).astype(np.int64)
    X = pl.DataFrame({"g": g, "a": a})
    spread = np.array([np.nanstd(a[g == c]) for c in range(12)])[g]
    cands = {"spread": spread, "noise": r.normal(size=12)[g], "const": np.ones(n)}
    return X, y, g, cands


def test_device_tables_and_gains_match_host():
    """The device per-fold tables, cell sums, gains and cell means equal the host pass over the rows."""
    X, y, g, cands = _case()
    dev = observed_gains_dev(X, ["g", "a"], {k: cp.asarray(v) for k, v in cands.items()}, y, g, "pair")
    assert dev is not None and dev["state"] is not None
    host = B._pair_state(X, ["g", "a"], y, g, "pair")
    for key in ("gram", "rhs", "yy", "sst", "sse_base", "a_inv_b"):
        np.testing.assert_allclose(dev["state"]["prep"][key], host["prep"][key], rtol=1e-9, atol=1e-8)
    for key in ("count", "base", "Y"):
        np.testing.assert_allclose(dev["state"]["sums"][key], host["sums"][key], rtol=1e-9, atol=1e-8)
    np.testing.assert_array_equal(dev["state"]["cells_s"], host["cells_s"])
    assert dev["names"] == ["spread", "noise"]  # the constant candidate is dropped, as on the host
    order = host["prep"]["order"]
    counts = np.maximum(np.bincount(host["cells_s"], minlength=host["n_cells"]), 1)
    for i, name in enumerate(dev["names"]):
        cand_s = B._standardised(cands[name].astype(B._crit_np_dtype()))[order]
        np.testing.assert_allclose(dev["per_fold"][i], B._gain(host["prep"], cand_s), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(dev["means"][i], np.bincount(host["cells_s"], weights=cand_s, minlength=host["n_cells"]) / counts, rtol=1e-9, atol=1e-10)


def test_keeps_equal_host_and_device_route_ran(monkeypatch):
    """With the opt-in, device candidates go through the device pair state and keep the same columns as the host form."""
    X, y, g, cands = _case(seed=1)
    host = B.linear_usability_keeps(X, ["g", "a"], cands, y, g, 0.01, "pair2")  # host candidates: the host form
    calls = []
    import mlframe.feature_selection.filters._binned_agg_linear_usability_pair_gpu as P

    real = P.observed_gains_dev
    monkeypatch.setenv("MLFRAME_BINAGG_USABILITY_PAIR_DEVICE", "1")
    monkeypatch.setattr(P, "observed_gains_dev", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(B, "_pair_state", lambda *a, **k: pytest.fail("host pair state ran for device candidates"))
    dev = B.linear_usability_keeps(X, ["g", "a"], {k: cp.asarray(v) for k, v in cands.items()}, y, g, 0.01, "pair2")
    assert calls and dev == host
    assert "spread" in dev


def test_default_keeps_the_host_form(monkeypatch):
    """Without the opt-in the host pair state runs, also for device candidates."""
    import mlframe.feature_selection.filters._binned_agg_linear_usability_pair_gpu as P

    monkeypatch.delenv("MLFRAME_BINAGG_USABILITY_PAIR_DEVICE", raising=False)
    monkeypatch.setattr(P, "observed_gains_dev", lambda *a, **k: pytest.fail("device pair state ran without the opt-in"))
    X, y, g, cands = _case()
    assert "spread" in B.linear_usability_keeps(X, ["g", "a"], {k: cp.asarray(v) for k, v in cands.items()}, y, g, 0.01, "p3")


def test_too_few_cells_returns_empty(monkeypatch):
    """A group of two cells cannot be checked: nothing is kept."""
    monkeypatch.setenv("MLFRAME_BINAGG_USABILITY_PAIR_DEVICE", "1")
    X, y, g, cands = _case()
    g2 = g % 2
    assert B.linear_usability_keeps(X, ["g", "a"], {k: cp.asarray(v) for k, v in cands.items()}, y, g2, 0.01, "p") == set()
